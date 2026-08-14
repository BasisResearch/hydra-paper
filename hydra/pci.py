"""End-to-end orchestrator for Probabilistic Causal Inference.

``PCI`` wires together graph building, prompt encoding, harvesting, and
sampler composition over an already-loaded model. Give it the raw
ingredients; call :meth:`sample` to get a
:class:`~hydra.utils.io.SampleResult`.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Literal, overload

import pyro
import torch
from loguru import logger

from hydra.graph import build_causal_graph, candidate_witnesses, drop_sink_nodes, node_to_site
from hydra.samplers.candidates import CausalCandidateSampler
from hydra.samplers.llm import LLMSampler
from hydra.samplers.prompts import PromptEncoder
from hydra.samplers.witnesses import WitnessSampler
from hydra.utils.heads import resolve_rank_agnostic
from hydra.utils.io import Query, SampleResult


class PCI(pyro.nn.PyroModule):
    """Orchestrates the full PCI pipeline: graph, harvest, sample.

    A :class:`~pyro.nn.PyroModule` so that learnable state from the
    :class:`~hydra.samplers.candidates.CausalCandidateSampler` and
    :class:`~hydra.samplers.witnesses.WitnessSampler` is reachable through
    ``.parameters()``.

    The base/context site (swapping the entire input context) is deliberately
    not handled here: it is never a candidate or a witness, since it is a
    reference measurement, not a causal suspect. It is auto-resolved and
    harvested by :class:`~hydra.samplers.llm.LLMSampler` on its own, from
    ``model``'s registry entry.

    :param model: An already-loaded model. Patched in place with its
        registered rank-agnostic variant (see
        :func:`~hydra.utils.heads.resolve_rank_agnostic`) so it tolerates the
        leading world dimension chirho's counterfactual handlers prepend.
    :param tokenizer: Tokenizer matching ``model``.
    :param i_s: Factual prompt strings, pre-stripped of the answer token --
        the exact pool harvested, with no further subsampling here. Picking a
        smaller working pool out of a larger source collection (e.g.
        ``make_ioi_dataset(N=...)``) is the caller's business;
        :meth:`sample`'s ``batch_size`` handles per-call subsampling of
        whatever pool is harvested at construction.
    :param i_n: Alternative prompt strings, same length as ``i_s``.
    :param candidates: Site names that are causal suspects. Fixes both the
        learnable candidate pool
        (:class:`~hydra.samplers.candidates.CausalCandidateSampler`) and,
        via graph reachability, the witness pool
        (:class:`~hydra.samplers.witnesses.WitnessSampler`).
    :param target_tokens: Token strings whose logits are tracked, one row
        per ``i_s``/``i_n`` pair (e.g. a dataset's IO/S names differ per row).
    :param k: Number of candidates selected per world.
    :param k_drop: Number of eligible witnesses dropped per world.
    :param logits_site: Site from which next-token logits are read
        (e.g. ``"lm_head:out:posEND"``).
    :param witnesses: Restrict the witness pool to this subset. ``None``
        (the default) uses the full graph-computed pool: every node
        downstream of some candidate (see
        :func:`~hydra.graph.candidate_witnesses`). An explicit sequence is
        intersected with that pool via
        :class:`~hydra.samplers.witnesses.WitnessSampler`'s own ``block``
        mechanism -- a name outside it (unreachable from any candidate)
        cannot be manufactured into a witness and is silently dropped. An
        empty sequence (``[]``) means no witnesses at all: unlike any other
        value, this skips constructing a :class:`~hydra.samplers.witnesses.
        WitnessSampler` entirely rather than building one over a pool that
        resolves empty, which ``WitnessSampler`` itself rejects as a likely
        misconfiguration for every other ``witnesses`` value. Requires
        ``k_drop=0`` -- there is nothing to drop.
    :param seed: Optional Pyro RNG seed for reproducibility.
    :param device: Where the model, the encodings and the harvested pools
        live. ``None`` (the default) keeps ``model`` where it already is.
        ``"cuda"`` is worth roughly 40x on a step: the workload is dense
        matmuls over ``(n_worlds + 1) * n_pairs`` rows, which a CPU runs at a
        fraction of a GPU's rate.
    :param freeze_model: Set ``requires_grad=False`` on every model parameter
        once the causal graph is built. The learnable state here is the
        samplers' logits, and the path back to them runs through activations,
        so the per-weight gradients an unfrozen model accumulates are computed
        and discarded. Freezing halves the backward pass and drops the saved
        activations those gradients needed. Pass ``False`` only to train the
        model itself, which nothing in this package does.
        :func:`~hydra.graph.build_causal_graph` reads gradient dependencies and
        needs the weights live, so the freeze happens after it, never before.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        tokenizer,
        i_s: Sequence[str],
        i_n: Sequence[str],
        candidates: Sequence[str],
        target_tokens: Sequence[Sequence[str]],
        *,
        k: int,
        k_drop: int,
        logits_site: str,
        witnesses: Sequence[str] | None = None,
        seed: int | None = None,
        device: str | torch.device | None = None,
        freeze_model: bool = True,
    ) -> None:
        super().__init__()
        start = time.perf_counter()
        self.seed = seed
        self.candidates = list(candidates)

        resolve_rank_agnostic(model)(model)
        # A parameterless model (some toys) has no device of its own to read.
        self._device = torch.device(device) if device is not None else next(model.parameters(), torch.empty(0)).device
        model.to(self._device)

        self.prompt_encoder = PromptEncoder(i_s, i_n, target_tokens, tokenizer, device=self._device)

        self.cand_sampler = CausalCandidateSampler(self.candidates, k=k)

        # build_causal_graph reads gradient history off the weights, and falls
        # back to a firing-order over-approximation without it. Under
        # freeze_model this class owns the flag, so it turns it on for the
        # trace: otherwise a second PCI over an already-frozen model would
        # silently get the coarser graph.
        if freeze_model:
            model.requires_grad_(True)
        self.graph = drop_sink_nodes(
            build_causal_graph(model, self.prompt_encoder.enc_s["input_ids"][:1], expand_heads=True)
        )
        if freeze_model:
            model.requires_grad_(False)

        self.witness_sampler: WitnessSampler | None
        if witnesses is not None and len(witnesses) == 0:
            if k_drop != 0:
                raise ValueError(f"witnesses=[] means no witnesses to drop; k_drop must be 0, got {k_drop}")
            self.witness_sampler = None
            self._witness_site_for_node = {}
        else:
            block: list[str] = []
            if witnesses is not None:
                pool_nodes = set().union(*candidate_witnesses(self.graph, self.candidates).values())
                keep = {node for node in pool_nodes if node_to_site(self.graph, node) in set(witnesses)}
                block = sorted(pool_nodes - keep)
            self.witness_sampler = WitnessSampler(
                graph=self.graph, candidate_names=self.candidates, k_drop=k_drop, block=block
            )
            self._witness_site_for_node = {w: node_to_site(self.graph, w) for w in self.witness_sampler.witness_names}

        self.query = Query(
            i_s=i_s,
            i_n=i_n,
            candidates=candidates,
            witnesses=list(self._witness_site_for_node.values()),
            target_tokens=target_tokens,
        )

        self.llm_sampler = LLMSampler(
            model,
            self.query,
            logits_site,
            self.prompt_encoder.enc_s,
            self.prompt_encoder.enc_n,
            self.prompt_encoder.target_ids,
            tokenizer,
        )
        # Reaches the samplers' logits and buffers. The model is deliberately
        # unregistered (see LLMSampler) and moved above; the harvested pools do
        # not exist yet, and harvest() writes them straight to this device.
        self.to(self._device)
        self.llm_sampler.harvest()

        logger.debug(
            "PCI: {} candidates, {} witnesses, base_site={}, device={}, ready in {:.3f}s",
            len(self.candidates),
            len(self.query.witnesses),
            self.llm_sampler.base_site,
            self._device,
            time.perf_counter() - start,
        )

    @property
    def device(self) -> torch.device:
        """Where the model, the encodings and the harvested pools live."""
        return self._device

    # ------------------------------------------------------------------
    # Sampling
    # ------------------------------------------------------------------

    def _sample_witness_masks(self, candidate_masks: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        if self.witness_sampler is None:
            return {}
        witness_masks_by_node = self.witness_sampler.sample(candidate_masks)
        return {self._witness_site_for_node[node]: mask for node, mask in witness_masks_by_node.items()}

    def _sweep_candidate_masks(self, n_worlds: int) -> dict[str, torch.Tensor]:
        """Deterministic round-robin candidate assignment: one active
        candidate per world, cycling through ``self.candidates`` in order
        and wrapping around once exhausted -- the candidate-axis
        counterpart to ``sweep_pairs``, not a subsample of it.
        ``n_worlds == len(self.candidates)`` covers every candidate exactly
        once; any other value still wraps deterministically, just with
        uneven coverage (some candidates visited one extra time). Requires
        ``k=1`` -- "one candidate active per world" has no meaning once more
        than one candidate can be active at once. Unlike
        ``cand_sampler.sample()``, this returns plain 0/1 tensors with no
        gradient back to ``cand_sampler.logits``: exhaustive enumeration is
        a measurement tool.
        """
        if self.cand_sampler.k != 1:
            raise ValueError(f"sweep_candidates requires cand_sampler.k == 1, got k={self.cand_sampler.k}")
        n_candidates = len(self.candidates)
        idx = torch.arange(n_worlds, device=self._device) % n_candidates
        return {name: (idx == i).float() for i, name in enumerate(self.candidates)}

    def _draw_candidate_masks(self, n_worlds: int, sweep_candidates: bool) -> dict[str, torch.Tensor]:
        return self._sweep_candidate_masks(n_worlds) if sweep_candidates else self.cand_sampler.sample(n_worlds)

    @overload
    def sample(
        self,
        n_worlds: int,
        batch_size: int | None = None,
        world_batch_size: int | None = None,
        trace: bool = False,
        base: Literal["factual", "alternative"] = "factual",
        reseed: bool = True,
        sweep_pairs: bool = True,
        drop_last: bool = False,
        sweep_candidates: bool = False,
        enable_grad: bool = False,
        pair_indices: Sequence[int] | None = None,
    ) -> SampleResult: ...

    @overload
    def sample(
        self,
        n_worlds: int,
        batch_size: int | None = None,
        world_batch_size: int | None = None,
        trace: bool = False,
        *,
        base: Literal["both"],
        reseed: bool = True,
        sweep_pairs: bool = True,
        drop_last: bool = False,
        sweep_candidates: bool = False,
        enable_grad: bool = False,
        pair_indices: Sequence[int] | None = None,
    ) -> tuple[SampleResult, SampleResult]: ...

    def sample(
        self,
        n_worlds: int,
        batch_size: int | None = None,
        world_batch_size: int | None = None,
        trace: bool = False,
        base: Literal["factual", "alternative", "both"] = "factual",
        reseed: bool = True,
        sweep_pairs: bool = True,
        drop_last: bool = False,
        sweep_candidates: bool = False,
        enable_grad: bool = False,
        pair_indices: Sequence[int] | None = None,
    ) -> SampleResult | tuple[SampleResult, SampleResult]:
        """Draw ``n_worlds`` counterfactual worlds and return a
        :class:`~hydra.utils.io.SampleResult` (or, for ``base="both"``, a
        ``(factual, alternative)`` pair of them -- see below).

        :param n_worlds: Number of worlds to draw from the learnable
            candidate/witness samplers.
        :param batch_size: Forwarded to :meth:`~hydra.samplers.llm.LLMSampler.sample`:
            number of harvested ``(i_s, i_n)`` pairs to use this call. ``None``
            uses every harvested pair.
        :param world_batch_size: If given, draws ``n_worlds`` across several
            internal calls of at most this many worlds each (bounding peak
            memory the same way ``batch_size`` bounds the pair axis), then
            concatenates every chunk's result into ONE
            :class:`~hydra.utils.io.SampleResult` covering all ``n_worlds``
            -- the chunking is invisible to the caller, who can use the
            returned result exactly like a single unchunked call's, e.g. to
            compute NIE and PIE separately with no extra bookkeeping.
            ``candidate_masks``/``witness_masks`` are drawn once, for the
            full ``n_worlds``, before any chunk runs -- each chunk slices
            its own share of that one draw rather than resampling; drawing
            them is negligible next to a forward pass, so there is nothing
            to gain by re-drawing per chunk, only less code to read.
            ``None`` (the default) is today's single-call behavior,
            unchanged.
        :param trace: Forwarded to :meth:`~hydra.samplers.llm.LLMSampler.sample`.
            Not supported together with ``world_batch_size`` -- concatenating
            traces across chunks isn't meaningful.
        :param base: Forwarded to :meth:`~hydra.samplers.llm.LLMSampler.sample`:
            which encoding drives the forward pass, and which harvested value
            a candidate/witness mask of 1 resolves to. See that method's
            docstring for the full flip semantics. ``"both"`` draws
            ``candidate_masks``/``witness_masks`` once (shared between the
            two bases) and scores both in a single forward pass, returning
            ``(factual: SampleResult, alternative: SampleResult)``.
        :param reseed: If ``True`` (the default) and ``self.seed`` is set,
            reseeds pyro's ambient RNG to ``self.seed`` at the start of this
            call, making a single call reproducible on its own regardless of
            what ran before it -- ``self.seed`` is otherwise never touched by
            this method. Set to ``False`` to instead let the RNG carry on
            from wherever it already is, e.g. when a caller makes several
            ``sample()`` calls on the same seeded ``pci`` in a loop and wants
            each to draw independently rather than every call replaying the
            same worlds; the caller is then responsible for seeding the RNG
            itself (e.g. via ``pyro.set_rng_seed(pci.seed)``) before the loop
            if it wants the accumulated sequence to be reproducible.
        :param sweep_pairs: Default ``True``. Only actionable together with
            both ``world_batch_size`` and ``batch_size`` set -- otherwise
            silently has no effect, since there is no chunk loop to sweep
            across (a single unchunked call, or a chunked call using the
            whole pool every chunk, has nothing to sweep). When active:
            shuffle the whole pool *once* and partition it into
            ``batch_size``-sized slices, then cycle through those slices one
            per chunk (wrapping back to the first once exhausted) -- every
            pair gets seen exactly once per full pass, and chunk position
            alone determines which pairs a given world lands on. Set
            ``False`` to instead have each chunk independently redraw a
            fresh random ``batch_size``-sized subset of pairs -- no coverage
            guarantee, but no divisibility requirement on the pool size
            either.
        :param drop_last: Only valid when sweeping is actually active
            (``sweep_pairs=True`` together with both ``world_batch_size`` and
            ``batch_size`` set). If the pool size isn't evenly divisible by
            ``batch_size``, truncate it to the largest multiple of
            ``batch_size`` instead of raising.
        :param sweep_candidates: Default ``False``. The candidate-axis
            counterpart to ``sweep_pairs``, but deterministic rather than
            random: instead of drawing which single candidate is active per
            world from the learnable ``cand_sampler`` (a stochastic subset of
            the pool, no coverage guarantee), cycle through ``self.candidates``
            in order, one per world, wrapping around once exhausted --
            ``n_worlds == len(self.candidates)`` covers every candidate
            exactly once. This is for exhaustive enumeration (matching an
            exhaustive per-candidate sweep done some other way, e.g. via
            nnsight), not for training: the resulting masks carry no gradient
            back to ``cand_sampler.logits``. Requires ``cand_sampler.k == 1``.
        :param enable_grad: Build a graph through the patched forward pass, so
            the result carries gradient back to ``cand_sampler.logits``.
            Overrides an enclosing ``torch.no_grad()``: the explicit argument
            wins. Chunking is refused in this mode, see below.
        :param pair_indices: The exact ``(i_s, i_n)`` pairs to score, forwarded
            to :meth:`~hydra.samplers.llm.LLMSampler.sample`. Mutually
            exclusive with ``batch_size``, which draws its pairs at random
            instead, and it makes ``sweep_pairs`` inert. Under
            ``world_batch_size`` chunking every chunk scores these same pairs,
            which is what a caller splitting one training step across several
            calls needs: its subsets are then compared on identical prompts.
        :raises ValueError:
            - ``enable_grad`` is set with ``world_batch_size`` below
              ``n_worlds``.
            - ``pair_indices`` and ``batch_size`` are both set.
            - ``drop_last`` is set without sweeping actually active.
            - ``trace`` is set together with ``world_batch_size``.
            - Sweeping is active and the pool size isn't evenly divisible by
              ``batch_size``, with ``drop_last=False``.
            - ``sweep_candidates=True`` and ``cand_sampler.k != 1``.
        """
        if pair_indices is not None and batch_size is not None:
            raise ValueError("pass at most one of pair_indices (exact pairs) / batch_size (draw pairs randomly)")
        sweep_active = sweep_pairs and world_batch_size is not None and batch_size is not None
        if drop_last and not sweep_active:
            raise ValueError(
                "drop_last only applies when sweeping is active (sweep_pairs=True together with "
                "both world_batch_size and batch_size set)"
            )
        if trace and world_batch_size is not None:
            raise ValueError("trace=True is not supported together with world_batch_size chunking")
        if enable_grad and world_batch_size is not None and world_batch_size != n_worlds:
            raise ValueError(
                f"world_batch_size ({world_batch_size}) below n_worlds ({n_worlds}) cannot bound "
                f"memory under enable_grad: each chunk's graph is retained until backward, so the "
                f"chunks accumulate instead of taking turns. Call sample() once per chunk and run "
                f"backward between the calls."
            )

        with torch.enable_grad() if enable_grad else torch.no_grad():
            if reseed and self.seed is not None:
                pyro.set_rng_seed(self.seed)
            start = time.perf_counter()

            if world_batch_size is None:
                candidate_masks = self._draw_candidate_masks(n_worlds, sweep_candidates)
                witness_masks = self._sample_witness_masks(candidate_masks)
                result = self.llm_sampler.sample(
                    candidate_masks,
                    witness_masks=witness_masks,
                    batch_size=batch_size,
                    pair_indices=pair_indices,
                    trace=trace,
                    base=base,
                )
                logger.trace("PCI.sample(): {} worlds in {:.3f}s", n_worlds, time.perf_counter() - start)
                return result

            pair_slices: list[list[int]] | None = None
            if sweep_pairs and batch_size is not None:
                n_pairs = self.llm_sampler.n_pairs
                if n_pairs % batch_size != 0:
                    if not drop_last:
                        raise ValueError(
                            f"n_pairs ({n_pairs}) is not evenly divisible by batch_size ({batch_size}); "
                            f"pass drop_last=True to truncate the pool instead of raising"
                        )
                    n_pairs = (n_pairs // batch_size) * batch_size
                perm = torch.randperm(self.llm_sampler.n_pairs)[:n_pairs].tolist()
                pair_slices = [perm[i : i + batch_size] for i in range(0, n_pairs, batch_size)]

            both = base == "both"
            # One chunk list per SampleResult "slot": two (factual, alternative)
            # for base="both", one otherwise. The accumulation loop below then
            # zips against however many slots this call produces without
            # branching on `both` itself.
            chunks: tuple[list[SampleResult], ...] = tuple([] for _ in range(2 if both else 1))

            # Drawn once, for the full n_worlds, at a cost negligible next to a
            # forward pass. Chunking below is then pure tensor slicing. Each
            # world's witness draw depends only on that world's own
            # candidate_masks row (WitnessSampler.sample() has no cross-world
            # interaction), so slicing both together afterward matches drawing
            # witness_masks per chunk, in one Gumbel draw.
            candidate_masks_full = self._draw_candidate_masks(n_worlds, sweep_candidates)
            witness_masks_full = self._sample_witness_masks(candidate_masks_full)

            worlds_drawn = 0
            chunk_index = 0
            while worlds_drawn < n_worlds:
                this_batch = min(world_batch_size, n_worlds - worlds_drawn)
                candidate_masks = {
                    s: t[worlds_drawn : worlds_drawn + this_batch] for s, t in candidate_masks_full.items()
                }
                witness_masks = {s: t[worlds_drawn : worlds_drawn + this_batch] for s, t in witness_masks_full.items()}

                call_kwargs: dict = {"witness_masks": witness_masks, "base": base}
                if pair_indices is not None:
                    call_kwargs["pair_indices"] = pair_indices  # the same pairs in every chunk
                elif batch_size is None:
                    pass  # every chunk uses the whole pool, same as an unchunked call would
                elif sweep_pairs:
                    assert pair_slices is not None  # set above whenever sweep_pairs and batch_size is not None
                    call_kwargs["pair_indices"] = pair_slices[chunk_index % len(pair_slices)]
                else:
                    call_kwargs["batch_size"] = batch_size

                result = self.llm_sampler.sample(candidate_masks, **call_kwargs)
                result_slots = result if isinstance(result, tuple) else (result,)
                for chunk_list, chunk_result in zip(chunks, result_slots):
                    chunk_list.append(chunk_result)

                worlds_drawn += this_batch
                chunk_index += 1

            logger.trace(
                "PCI.sample(): {} worlds in {} chunks, {:.3f}s", n_worlds, chunk_index, time.perf_counter() - start
            )
            finished = [SampleResult.concat(chunk_list) for chunk_list in chunks]
            if both:
                factual_result, alternative_result = finished
                return factual_result, alternative_result
            return finished[0]

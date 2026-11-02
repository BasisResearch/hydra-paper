# HUMAN-REFACTORED-AND-APPROVED rfl-urbaniak d8e498d3: future changes need to be made in small steps, and each needs to be approved by a human
"""End-to-end orchestrator for Probabilistic Causal Inference.

``PCI`` wires together graph building, prompt encoding, harvesting, and
sampler composition over an already-loaded model. Give it the raw
ingredients; call :meth:`sample` to get a
:class:`~hydra.utils.io.SampleResult`.
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from typing import Literal, overload

import pyro
import torch
from loguru import logger

from hydra.graph import (
    build_causal_graph,
    candidate_witnesses,
    downstream_of,
    drop_sink_nodes,
    node_to_site,
    site_to_node,
)
from hydra.samplers.candidates import CausalCandidateSampler
from hydra.samplers.llm import LLMSampler
from hydra.samplers.prompts import PromptEncoder
from hydra.samplers.witnesses import WitnessSampler
from hydra.utils.heads import resolve_rank_agnostic
from hydra.utils.io import Query, SampleResult
from hydra.utils.validation import check_mask_coverage


def _check_supplied_masks(
    argname: str,
    masks: Mapping[str, torch.Tensor] | None,
    pool: Sequence[str],
    n_worlds: int,
) -> None:
    """Reject masks that cannot line up with ``pool`` or with ``n_worlds``.

    Chirho blends mask and activation in one multiply, so a shape or key
    mismatch could surface deep in the forward pass otherwise.
    """
    if masks is None:
        return
    check_mask_coverage(argname, masks, pool)
    bad = {name: tuple(m.shape) for name, m in masks.items() if m.shape[-1] != n_worlds}
    if bad:
        name, shape = next(iter(sorted(bad.items())))
        raise ValueError(f"{argname}[{name!r}] has shape {shape}; last dimension must be n_worlds ({n_worlds})")


class PCI(pyro.nn.PyroModule):
    """Samples counterfactual worlds of a model on a fixed pool of prompt pairs.

    Built once per model and prompt pool. It composes three samplers:
    ``cand_sampler`` picks which candidates to patch,
    ``witness_sampler`` picks which witnesses to hold at their factual
    values, and ``llm_sampler`` runs the model on all worlds in one forward pass.
    :meth:`sample` calls them in that order and returns the logits.

    :class:`~hydra.learning.junta.JuntaLearner` calls :meth:`sample` every step and
    trains ``cand_sampler``'s logits. ``docs/source/structure.ipynb`` shows the loop.

    It is a ``PyroModule`` so those logits appear in ``.parameters()``.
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
        candidate_k: int,
        witness_k: int | None = None,
        witness_mode: Literal["drop", "keep"] | None = None,
        witness_fractions: Sequence[float] | None = None,
        logits_site: str,
        witnesses: Sequence[str] | None = None,
        seed: int | None = None,
        device: str | torch.device | None = None,
        freeze_model: bool = True,
    ) -> None:
        """Build the samplers, harvest: cache site activations on all the prompts.

        In order:

        1. tokenize the prompt pairs;
        2. give each candidate a learnable logit;
        3. trace the model's causal graph, so every site downstream of a
           candidate becomes a possible witness;
        4. harvest (:meth:`~hydra.samplers.llm.LLMSampler.harvest`): one forward
           pass over all factual and all alternative prompts, caching every
           site's activation. :meth:`sample` later can patch using the cached values.

        Model and prompts:

        :param model: An already-loaded model, ChiRhoized: its blocks are
            replaced by versions that accept a leading world dimension (see
            :func:`~hydra.utils.heads.resolve_rank_agnostic`), and its weights
            are frozen unless ``freeze_model=False``.
        :param tokenizer: The model's tokenizer.
        :param i_s: Factual prompts without the answer token, e.g. IOI's
            "...Amber decided to give a snack to". All of them are harvested;
            :meth:`sample`'s ``batch_size`` picks a subset per call.
        :param i_n: Alternative prompts, one per factual prompt, of the same token
            length.
        :param target_tokens: Per prompt pair, the tokens whose logits are tracked
            (e.g. the correct and the wrong name), spelled as vocabulary entries:
            GPT-2's is ``"ĠLauren"``, not ``" Lauren"``.
        :param logits_site: Site the logits are read from, e.g.
            ``"lm_head:out:posEND"``.

        Patching-related:

        :param candidates: Site names that can be patched, e.g. every attention
            head. Each gets a learnable logit.
        :param candidate_k: How many candidates are patched per world.

        Factual-value-related:

        :param witnesses: The witness pool. ``None``: every site downstream of a
            candidate (:func:`~hydra.graph.candidate_witnesses`). A list: those
            sites, minus any that no candidate reaches, which are dropped
            silently and recorded in ``witness_block``. ``[]``: no witnesses;
            ``witness_k`` and ``witness_mode`` must then be ``None``.
        :param witness_k: How many witnesses are held (``"keep"``) or
            released (``"drop"``) per world. Required unless ``witnesses=[]``.
        :param witness_mode: ``"keep"`` holds exactly ``witness_k`` of a world's
            eligible witnesses. ``"drop"`` holds all but ``witness_k``, and at
            least one. See :class:`~hydra.samplers.witnesses.WitnessSampler`.
        :param witness_fractions: Hold a share of each world's own eligible
            witnesses instead of a fixed count, one share per world drawn from
            this list. Needs ``"keep"``; ``witness_k`` is then still required
            but unused.

        Run settings:

        :param seed: Pyro RNG seed.
        :param device: Device.
        :param freeze_model: Set ``requires_grad=False`` on the model's weights
            after the graph is traced. Only the samplers' logits are trained, so
            freezing halves the backward pass.
        """
        super().__init__()
        start = time.perf_counter()
        self.seed = seed
        self.candidates = list(candidates)

        resolve_rank_agnostic(model)(model)
        self._device = torch.device(device) if device is not None else next(model.parameters(), torch.empty(0)).device
        model.to(self._device)

        self.prompt_encoder = PromptEncoder(i_s, i_n, target_tokens, tokenizer, device=self._device)

        self.cand_sampler = CausalCandidateSampler(self.candidates, k=candidate_k)

        # build_causal_graph reads gradient history off the weights and falls
        # back to a firing-order over-approximation without it. Under
        # freeze_model this class owns the flag, so it turns it on for the
        # trace; a second PCI over an already-frozen model would otherwise get
        # the coarser graph.
        if freeze_model:
            model.requires_grad_(True)
        self.graph = drop_sink_nodes(
            build_causal_graph(model, self.prompt_encoder.enc_s["input_ids"][:1], expand_heads=True)
        )
        if freeze_model:
            model.requires_grad_(False)

        self.witness_sampler: WitnessSampler | None
        if witnesses is not None and len(witnesses) == 0:
            if witness_k is not None:
                raise ValueError(
                    f"witnesses=[] means no witness pool to configure; witness_k must be None, got {witness_k}"
                )
            if witness_mode is not None:
                raise ValueError(
                    f"witnesses=[] means no witness pool to configure; witness_mode must be None, got {witness_mode!r}"
                )
            self.witness_sampler = None
            self._witness_site_for_node = {}
            self.witness_block: list[str] = []
        else:
            if witness_k is None:
                raise ValueError("witness_k is required unless witnesses=[]")
            if witness_mode is None:
                raise ValueError("witness_mode is required unless witnesses=[]")
            block: list[str] = []
            if witnesses is not None:
                pool_nodes = set().union(*candidate_witnesses(self.graph, self.candidates).values())
                keep = {node for node in pool_nodes if node_to_site(self.graph, node) in set(witnesses)}
                block = sorted(pool_nodes - keep)
            self.witness_block = block
            self.witness_sampler = WitnessSampler(
                graph=self.graph,
                candidate_names=self.candidates,
                k=witness_k,
                mode=witness_mode,
                block=block,
                fractions=witness_fractions,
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
        # Reaches the samplers' logits and buffers. The model is unregistered
        # (see LLMSampler) and was moved above. The harvested pools do not
        # exist yet, and harvest() writes them straight to this device.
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

    @property
    def clean_targets(self) -> torch.Tensor:
        """Target-token logits on the factual prompts, straight from harvest.

        The baseline every mediation estimand measures against. Reading it
        costs nothing: :meth:`~hydra.samplers.llm.LLMSampler.harvest` already
        ran it at construction.
        """
        return self.llm_sampler.clean()["target_logits"]

    @property
    def alternative_targets(self) -> torch.Tensor:
        """Target-token logits on the alternative prompts, straight from harvest.

        :func:`~hydra.estimands.mediation.pure_indirect_effect`'s baseline,
        the alternative-side counterpart to :attr:`clean_targets`. Same
        zero-cost read.
        """
        return self.llm_sampler.alternative()["target_logits"]

    def eligible_witnesses(self, candidates: str | Sequence[str]) -> set[str]:
        """The witness sites downstream of at least one site in ``candidates``.

        :class:`~hydra.samplers.witnesses.WitnessSampler` picks a world's witnesses
        from this set. For GPT-2, ``eligible_witnesses("transformer.h.3.attn.c_proj:in:head5")``
        returns the witness heads in layers 4 to 11.

        :param candidates: The sites a world would patch: one site name or a list,
            e.g. ``["transformer.h.3.attn.c_proj:in:head5"]``. Any site in the
            model's graph works, including ones outside ``self.candidates``.
        :returns: A subset of ``self.query.witnesses``; empty if built with
            ``witnesses=[]``.
        :raises ValueError: if a name is not a site in the model's graph.
        """
        names = [candidates] if isinstance(candidates, str) else list(candidates)
        # A head write's node ID is its site name, a whole-module write's is
        # not, so resolve before asking the graph. See site_to_node.
        nodes = [site_to_node(self.graph, name) for name in names]
        unknown = [name for name, node in zip(names, nodes) if node is None]
        if unknown:
            raise ValueError(f"site name(s) not present in graph: {sorted(unknown)}")
        reach = downstream_of(self.graph, [node for node in nodes if node is not None])
        return {site for node, site in self._witness_site_for_node.items() if node in reach}

    # ------------------------------------------------------------------
    # Sampling
    # ------------------------------------------------------------------

    def witness_masks(
        self,
        candidate_masks: Mapping[str, torch.Tensor],
        k: int | None = None,
        *,
        force_exclude: Mapping[str, torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Draw witness masks given candidate masks.

        :meth:`sample` draws candidates and witnesses together. Use this when the
        candidate masks come from elsewhere, e.g.
        :func:`~hydra.samplers.llm.exhaustive_masks` or a fixed set of heads; pass
        both to :meth:`~hydra.samplers.llm.LLMSampler.sample`.

        :param candidate_masks: ``{candidate_site: 0/1 tensor}``, one per site in
            ``self.candidates``, each of shape ``(..., n)`` for ``n`` worlds: entry
            ``i`` says whether world ``i`` patches that site. Moved to :attr:`device`.
        :param k: How many witnesses to hold, for this call only. ``None``: the
            witness sampler's current ``k``.
        :param force_exclude: Same keys and shape as ``candidate_masks``. Where it
            is 1, that candidate is never held as a witness in that world, even if
            the world does not patch it. See
            :meth:`~hydra.samplers.witnesses.WitnessSampler.sample`.
        :returns: ``{witness_site: 0/1 tensor}`` of the same shape, one per site in
            ``self.query.witnesses``; empty if built with ``witnesses=[]``.
        :raises ValueError: if ``k`` is out of range for the witness pool, or if
            ``witness_sampler`` was replaced by one over a different pool.
        """
        if self.witness_sampler is None:
            return {}
        if k is not None and not 0 <= k <= len(self.witness_sampler.witness_names):
            raise ValueError(f"k must satisfy 0 <= k <= {len(self.witness_sampler.witness_names)}, got {k}")
        on_device = {name: mask.to(self._device) for name, mask in candidate_masks.items()}
        forced_on_device = (
            {name: mask.to(self._device) for name, mask in force_exclude.items()} if force_exclude is not None else None
        )
        unknown = sorted(set(self.witness_sampler.witness_names) - set(self._witness_site_for_node))
        if unknown:
            raise ValueError(
                f"witness_sampler covers {len(unknown)} node(s) this PCI never harvested, starting with "
                f"{unknown[:3]}. A replacement sampler has to be built over the same pool: pass "
                f"block=pci.witness_block to its constructor."
            )
        previous = self.witness_sampler.k
        if k is not None:
            self.witness_sampler.k = k
        try:
            witness_masks_by_node = self.witness_sampler.sample(on_device, force_exclude=forced_on_device)
        finally:
            self.witness_sampler.k = previous
        return {self._witness_site_for_node[node]: mask for node, mask in witness_masks_by_node.items()}

    def _resolve_masks(
        self,
        n_worlds: int,
        candidate_masks: Mapping[str, torch.Tensor] | None,
        witness_masks: Mapping[str, torch.Tensor] | None,
        witness_force_exclude: Mapping[str, torch.Tensor] | None = None,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """Return the candidate and witness masks for one :meth:`sample` call.

        Each set comes from the caller if given, and is drawn otherwise:

        - candidates: ``candidate_masks`` if given, otherwise ``n_worlds`` draws from
          ``cand_sampler``;
        - witnesses: ``witness_masks`` if given, otherwise drawn by
          :meth:`witness_masks` for the candidate masks chosen above, so each world
          holds only witnesses downstream of the candidates it patches.
          ``witness_force_exclude`` applies only to drawn witnesses.

        Masks the caller gives are moved to :attr:`device`.

        :returns: ``(candidate_masks, witness_masks)``, each ``{site: 0/1 tensor}``
            with ``n_worlds`` entries per site.
        """
        if candidate_masks is None:
            candidates = self.cand_sampler.sample(n_worlds)
        else:
            candidates = {site: mask.to(self._device) for site, mask in candidate_masks.items()}
        if witness_masks is None:
            witnesses = self.witness_masks(candidates, force_exclude=witness_force_exclude)
        else:
            witnesses = {site: mask.to(self._device) for site, mask in witness_masks.items()}
        return candidates, witnesses

    # base="factual" or "alternative": one SampleResult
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
        enable_grad: bool = False,
        pair_indices: Sequence[int] | None = None,
        pair_permutation: Sequence[int] | None = None,
        candidate_masks: Mapping[str, torch.Tensor] | None = None,
        witness_masks: Mapping[str, torch.Tensor] | None = None,
        witness_force_exclude: Mapping[str, torch.Tensor] | None = None,
    ) -> SampleResult: ...

    # base="both": a (factual, alternative) pair of SampleResults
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
        enable_grad: bool = False,
        pair_indices: Sequence[int] | None = None,
        pair_permutation: Sequence[int] | None = None,
        candidate_masks: Mapping[str, torch.Tensor] | None = None,
        witness_masks: Mapping[str, torch.Tensor] | None = None,
        witness_force_exclude: Mapping[str, torch.Tensor] | None = None,
    ) -> tuple[SampleResult, SampleResult]: ...

    # for a caller whose `base` is typed as all three values, e.g. passed in from its own caller
    @overload
    def sample(
        self,
        n_worlds: int,
        batch_size: int | None = None,
        world_batch_size: int | None = None,
        trace: bool = False,
        *,
        base: Literal["factual", "alternative", "both"],
        reseed: bool = True,
        sweep_pairs: bool = True,
        drop_last: bool = False,
        enable_grad: bool = False,
        pair_indices: Sequence[int] | None = None,
        pair_permutation: Sequence[int] | None = None,
        candidate_masks: Mapping[str, torch.Tensor] | None = None,
        witness_masks: Mapping[str, torch.Tensor] | None = None,
        witness_force_exclude: Mapping[str, torch.Tensor] | None = None,
    ) -> SampleResult | tuple[SampleResult, SampleResult]: ...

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
        enable_grad: bool = False,
        pair_indices: Sequence[int] | None = None,
        pair_permutation: Sequence[int] | None = None,
        candidate_masks: Mapping[str, torch.Tensor] | None = None,
        witness_masks: Mapping[str, torch.Tensor] | None = None,
        witness_force_exclude: Mapping[str, torch.Tensor] | None = None,
    ) -> SampleResult | tuple[SampleResult, SampleResult]:
        """Draw ``n_worlds`` worlds, patch them, and return their logits.

        Each world patches some candidates and holds some witnesses, drawn from
        ``cand_sampler`` and ``witness_sampler`` unless you pass the masks.
        Returns one :class:`~hydra.utils.io.SampleResult`, or a
        ``(factual, alternative)`` pair for ``base="both"``.

        Worlds and masks:

        :param n_worlds: Number of worlds.
        :param candidate_masks: Patch exactly these candidates, e.g. a named set
            of heads or :func:`~hydra.samplers.candidates.one_per_world_masks`.
            ``{site: 0/1 tensor}`` over ``self.candidates``, last dimension
            ``n_worlds``. Carries no gradient to ``cand_sampler.logits``.
        :param witness_masks: Hold exactly these witnesses. ``{site: 0/1 tensor}``
            over ``self.query.witnesses``. Combines with drawn or given
            candidate masks.
        :param witness_force_exclude: Never hold these candidates as witnesses,
            even in worlds that do not patch them. Same keys as
            ``candidate_masks``. WISE's excluded half needs it, so the candidate
            under test is not held in its own worlds. Only for drawn witnesses.
        :param base: ``"factual"`` runs the clean prompts and patches candidates
            to their alternative values; ``"alternative"`` the reverse; ``"both"``
            runs both on the same masks. See
            :meth:`~hydra.samplers.llm.LLMSampler.sample`.

        Prompt pairs:

        :param batch_size: Score ``batch_size`` of the harvested pairs: a random
            draw, or the next slice when sweeping. ``None``: all of them.
        :param pair_indices: Score exactly these pairs, in every chunk. Not with
            ``batch_size``.
        :param sweep_pairs: With both ``world_batch_size`` and ``batch_size`` set:
            shuffle the pairs once, cut them into ``batch_size`` slices, and give
            chunk ``j`` slice ``j``, wrapping around, so every pair is used
            equally often. ``False``: each chunk draws its own random pairs.
            Ignored otherwise.
        :param pair_permutation: The pair order to sweep, in place of a fresh
            shuffle; a permutation of ``range(n_pairs)``. Pass the same one to
            two calls to score both on the same prompts chunk by chunk, as
            :func:`~hydra.learning.wise.score_paired` does for its two halves.
        :param drop_last: When sweeping and the number of pairs is not a
            multiple of ``batch_size``, drop the remainder instead of raising.

        Memory, randomness and gradients:

        :param world_batch_size: Run at most this many worlds per forward pass
            and concatenate the results into one ``SampleResult``. Masks are
            drawn once for all ``n_worlds`` first. ``None``: one pass.
        :param reseed: Reset pyro's RNG to ``self.seed`` first, if set, so this
            call draws the same worlds whatever ran before. A loop that wants
            new worlds each call passes ``False`` and seeds once before it.
        :param enable_grad: Keep the graph so the result carries gradient to
            ``cand_sampler.logits``, even inside ``torch.no_grad()``. Not with
            ``world_batch_size`` below ``n_worlds``.
        :param trace: Return the pyro trace. Not with ``world_batch_size``.

        :raises ValueError:
            - ``pair_indices`` with ``batch_size``;
            - ``trace`` with ``world_batch_size``;
            - ``enable_grad`` with ``world_batch_size`` below ``n_worlds``;
            - ``witness_force_exclude`` with ``witness_masks``;
            - ``drop_last`` or ``pair_permutation`` while not sweeping, or a
              ``pair_permutation`` that is not a permutation of ``range(n_pairs)``;
            - while sweeping, a number of pairs not divisible by ``batch_size``
              and ``drop_last=False``;
            - masks that do not cover exactly their pool, or whose last
              dimension is not ``n_worlds``.
        """
        if pair_indices is not None and batch_size is not None:
            raise ValueError("pass at most one of pair_indices (exact pairs) / batch_size (draw pairs randomly)")
        _check_supplied_masks("candidate_masks", candidate_masks, self.candidates, n_worlds)
        _check_supplied_masks("witness_masks", witness_masks, self.query.witnesses, n_worlds)
        _check_supplied_masks("witness_force_exclude", witness_force_exclude, self.candidates, n_worlds)
        if witness_force_exclude is not None and witness_masks is not None:
            raise ValueError("witness_force_exclude has nothing to apply to when witness_masks is supplied directly")
        sweep_active = sweep_pairs and world_batch_size is not None and batch_size is not None
        if drop_last and not sweep_active:
            raise ValueError(
                "drop_last only applies when sweeping is active (sweep_pairs=True together with "
                "both world_batch_size and batch_size set)"
            )
        if pair_permutation is not None and not sweep_active:
            raise ValueError(
                "pair_permutation only applies when sweeping is active (sweep_pairs=True together with "
                "both world_batch_size and batch_size set)"
            )
        if pair_permutation is not None and sorted(pair_permutation) != list(range(self.llm_sampler.n_pairs)):
            raise ValueError(
                f"pair_permutation must be a permutation of range(n_pairs) ({self.llm_sampler.n_pairs}), "
                f"got {len(pair_permutation)} entries"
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
                # candidates from cand_sampler, then witnesses downstream of each world's candidates, unless given
                cand_masks, wit_masks = self._resolve_masks(
                    n_worlds, candidate_masks, witness_masks, witness_force_exclude
                )
                result = self.llm_sampler.sample(
                    cand_masks,
                    witness_masks=wit_masks,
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
                full_perm = (
                    list(pair_permutation)
                    if pair_permutation is not None
                    else torch.randperm(self.llm_sampler.n_pairs).tolist()
                )
                perm = full_perm[:n_pairs]
                pair_slices = [perm[i : i + batch_size] for i in range(0, n_pairs, batch_size)]

            both = base == "both"
            # One chunk list per SampleResult "slot": two (factual,
            # alternative) for base="both", one otherwise. The accumulation
            # loop below zips against however many slots this call produces,
            # with no branch on `both`.
            chunks: tuple[list[SampleResult], ...] = tuple([] for _ in range(2 if both else 1))

            # Drawn once, for the full n_worlds, at a cost negligible next to a
            # forward pass. Chunking below is then pure tensor slicing. Each
            # world's witness draw depends only on that world's own
            # candidate_masks row (WitnessSampler.sample() has no cross-world
            # interaction), so slicing both together afterward matches drawing
            # witness_masks per chunk, in one Gumbel draw.
            candidate_masks_full, witness_masks_full = self._resolve_masks(
                n_worlds, candidate_masks, witness_masks, witness_force_exclude
            )

            worlds_drawn = 0
            chunk_index = 0
            while worlds_drawn < n_worlds:
                this_batch = min(world_batch_size, n_worlds - worlds_drawn)
                cand_chunk = {s: t[worlds_drawn : worlds_drawn + this_batch] for s, t in candidate_masks_full.items()}
                wit_chunk = {s: t[worlds_drawn : worlds_drawn + this_batch] for s, t in witness_masks_full.items()}

                call_kwargs: dict = {"witness_masks": wit_chunk, "base": base}
                if pair_indices is not None:
                    call_kwargs["pair_indices"] = pair_indices  # the same pairs in every chunk
                elif batch_size is None:
                    pass  # every chunk uses the whole pool, same as an unchunked call would
                elif sweep_pairs:
                    assert pair_slices is not None  # set above whenever sweep_pairs and batch_size is not None
                    call_kwargs["pair_indices"] = pair_slices[chunk_index % len(pair_slices)]
                else:
                    call_kwargs["batch_size"] = batch_size

                result = self.llm_sampler.sample(cand_chunk, **call_kwargs)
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

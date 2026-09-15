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
    mismatch surfaces deep in the forward pass rather than here.
    """
    if masks is None:
        return
    check_mask_coverage(argname, masks, pool)
    bad = {name: tuple(m.shape) for name, m in masks.items() if m.shape[-1] != n_worlds}
    if bad:
        name, shape = next(iter(sorted(bad.items())))
        raise ValueError(f"{argname}[{name!r}] has shape {shape}; last dimension must be n_worlds ({n_worlds})")


class PCI(pyro.nn.PyroModule):
    """Orchestrates the full PCI pipeline: graph, harvest, sample.

    A :class:`~pyro.nn.PyroModule` so that learnable state from the
    :class:`~hydra.samplers.candidates.CausalCandidateSampler` and
    :class:`~hydra.samplers.witnesses.WitnessSampler` is reachable through
    ``.parameters()``.

    The base site, whose value swaps the entire input context, serves as a
    reference measurement, so it is never a candidate or a witness and nothing
    here handles it. :class:`~hydra.samplers.llm.LLMSampler` resolves and
    harvests it on its own, from ``model``'s registry entry.

    :param model: An already-loaded model. Patched in place with its
        registered rank-agnostic variant (see
        :func:`~hydra.utils.heads.resolve_rank_agnostic`) so it tolerates the
        leading world dimension chirho's counterfactual handlers prepend.
    :param tokenizer: Tokenizer matching ``model``.
    :param i_s: Factual prompt strings, pre-stripped of the answer token.
        This exact pool is harvested, with no subsampling here. Cutting a
        smaller working pool out of a larger source collection (e.g.
        ``make_ioi_dataset(N=...)``) is the caller's business, and
        :meth:`sample`'s ``batch_size`` subsamples the harvested pool per
        call.
    :param i_n: Alternative prompt strings, same length as ``i_s``.
    :param candidates: Site names that are causal suspects. Fixes both the
        learnable candidate pool
        (:class:`~hydra.samplers.candidates.CausalCandidateSampler`) and,
        via graph reachability, the witness pool
        (:class:`~hydra.samplers.witnesses.WitnessSampler`).
    :param target_tokens: Token strings whose logits are tracked, one row
        per ``i_s``/``i_n`` pair (e.g. a dataset's IO/S names differ per row).
    :param candidate_k: Number of candidates selected per world.
    :param witness_k: Witness pool size to select per world; meaning depends
        on ``witness_mode``. Required (together with ``witness_mode``)
        whenever ``witnesses`` is not ``[]``; must be ``None`` (together
        with ``witness_mode``) when ``witnesses=[]``, since there is no
        ``WitnessSampler`` to configure in that case. See
        :class:`~hydra.samplers.witnesses.WitnessSampler`'s ``k``/``mode``
        for the full semantics.
    :param witness_mode: ``"drop"`` or ``"keep"``, paired with ``witness_k``.
        See :class:`~hydra.samplers.witnesses.WitnessSampler`.
    :param witness_fractions: Forwarded to
        :class:`~hydra.samplers.witnesses.WitnessSampler`'s ``fractions``.
        ``None`` (the default) leaves ``witness_k`` as an absolute count;
        given, it takes over from ``witness_k`` (still required and still
        validated, but otherwise unused) and each world pins a share of
        *its own* reachable pool instead of a fixed count against the
        static one -- the fix for an absolute count pinning nearly
        everything reachable from a shallow candidate and nearly nothing
        from a deep one.
    :param logits_site: Site from which next-token logits are read
        (e.g. ``"lm_head:out:posEND"``).
    :param witnesses: Restrict the witness pool to this subset. ``None``
        (the default) uses the full graph-computed pool: every node
        downstream of some candidate (see
        :func:`~hydra.graph.candidate_witnesses`). An explicit sequence is
        intersected with that pool via
        :class:`~hydra.samplers.witnesses.WitnessSampler`'s own ``block``
        mechanism, so a name outside it (unreachable from any candidate)
        cannot be manufactured into a witness and is dropped silently. An
        empty sequence (``[]``) means no witnesses at all and skips
        constructing a :class:`~hydra.samplers.witnesses.WitnessSampler`
        altogether. For every other value, a pool that resolves empty is a
        likely misconfiguration, which ``WitnessSampler`` rejects. ``[]``
        requires ``witness_k=None`` and ``witness_mode=None``, since there is
        nothing to configure.
        ``witness_block`` records what this argument excluded, so a caller
        replacing ``witness_sampler`` can build the replacement over the pool
        ``harvest()`` actually recorded.
    :param seed: Optional Pyro RNG seed for reproducibility.
    :param device: Where the model, the encodings and the harvested pools
        live. ``None`` (the default) keeps ``model`` where it already is.
        ``"cuda"`` was worth 10x to 40x on a step here: the workload is dense
        matmuls over ``(n_worlds + 1) * n_pairs`` rows.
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
        super().__init__()
        start = time.perf_counter()
        self.seed = seed
        self.candidates = list(candidates)

        resolve_rank_agnostic(model)(model)
        # A parameterless model (some toys) has no device of its own to read.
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
        """Witness sites downstream of any site in ``candidates``, keyed by site.

        The eligibility rule :class:`~hydra.samplers.witnesses.WitnessSampler`
        applies per world, asked once and up front: which sites *could* be held
        while ``candidates`` move. A caller going to
        :func:`~hydra.graph.downstream_of` instead has to intersect the reach
        with this pool and translate graph nodes to sites itself.

        :param candidates: One site or several. Sites outside
            :attr:`candidates` are allowed; reach is a graph property.
        :return: A subset of ``self.query.witnesses``, empty when this ``PCI``
            was built with ``witnesses=[]``.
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
        """Draw witness masks for caller-supplied candidate masks, keyed by site.

        :meth:`sample` draws both axes from the learnable samplers. This draws
        the witness axis alone, for candidate masks built some other way (an
        exhaustive enumeration, a named set, :func:`~hydra.samplers.llm.
        exhaustive_masks`), and hands back what :meth:`~hydra.samplers.llm.
        LLMSampler.sample` takes as ``witness_masks``. Two translations happen
        here that a caller reaching for
        :class:`~hydra.samplers.witnesses.WitnessSampler` has to do itself:
        that class keys its result by graph node, and it accepts only its own
        ``candidate_names``.

        :param candidate_masks: ``{candidate_site: (..., N) 0/1 tensor}``,
            covering exactly ``self.candidates``. Moved to :attr:`device` first,
            so a hand-built mask on the cpu still lines up with a model on the
            card. Chirho blends mask and activation in one multiply and fails
            outright when the two disagree.
        :param k: Witness cardinality for this call only, restored afterwards.
            ``None`` uses the sampler's current ``k``. A cardinality sweep is
            the reason this exists: the sampler is stateful, and a caller
            assigning ``witness_sampler.k`` around each call leaks the last
            value on an exception.
        :param force_exclude: Forwarded straight to
            :meth:`~hydra.samplers.witnesses.WitnessSampler.sample`, same
            keying convention as ``candidate_masks`` (``self.candidates``, not
            a node name -- no translation needed, unlike the return value).
        :return: ``{witness_site: (..., N) 0/1 tensor}`` over
            ``self.query.witnesses``, empty when this ``PCI`` was built with
            ``witnesses=[]``.
        :raises ValueError: if ``k`` is out of range for the witness pool.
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

    def _sweep_candidate_masks(self, n_worlds: int) -> dict[str, torch.Tensor]:
        """Deterministic round-robin candidate assignment, the candidate-axis
        counterpart to ``sweep_pairs``.

        One candidate is active per world, cycling through ``self.candidates``
        in order and wrapping around once exhausted, so
        ``n_worlds == len(self.candidates)`` covers every candidate exactly
        once. Any other value still wraps deterministically, with some
        candidates visited one extra time. Requires ``k=1``, since "one
        candidate active per world" means nothing once several can be active
        at once. The returned 0/1 tensors carry no gradient back to
        ``cand_sampler.logits``, which makes this a measurement tool.
        """
        if self.cand_sampler.k != 1:
            raise ValueError(f"sweep_candidates requires cand_sampler.k == 1, got k={self.cand_sampler.k}")
        n_candidates = len(self.candidates)
        idx = torch.arange(n_worlds, device=self._device) % n_candidates
        return {name: (idx == i).float() for i, name in enumerate(self.candidates)}

    def _draw_candidate_masks(self, n_worlds: int, sweep_candidates: bool) -> dict[str, torch.Tensor]:
        return self._sweep_candidate_masks(n_worlds) if sweep_candidates else self.cand_sampler.sample(n_worlds)

    def _resolve_masks(
        self,
        n_worlds: int,
        sweep_candidates: bool,
        candidate_masks: Mapping[str, torch.Tensor] | None,
        witness_masks: Mapping[str, torch.Tensor] | None,
        witness_force_exclude: Mapping[str, torch.Tensor] | None = None,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """Supplied masks win on each axis; the rest come from the samplers.

        A supplied candidate axis still feeds :meth:`witness_masks` when the
        witness axis is drawn, so eligibility is computed against the set the
        caller actually named. ``witness_force_exclude`` only applies when the
        witness axis is actually drawn here (``witness_masks is None``); a
        caller supplying its own witness axis has already made whatever
        exclusion decision it needed.
        """
        if candidate_masks is None:
            candidates = self._draw_candidate_masks(n_worlds, sweep_candidates)
        else:
            candidates = {site: mask.to(self._device) for site, mask in candidate_masks.items()}
        if witness_masks is None:
            witnesses = self.witness_masks(candidates, force_exclude=witness_force_exclude)
        else:
            witnesses = {site: mask.to(self._device) for site, mask in witness_masks.items()}
        return candidates, witnesses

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
        pair_permutation: Sequence[int] | None = None,
        candidate_masks: Mapping[str, torch.Tensor] | None = None,
        witness_masks: Mapping[str, torch.Tensor] | None = None,
        witness_force_exclude: Mapping[str, torch.Tensor] | None = None,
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
        pair_permutation: Sequence[int] | None = None,
        candidate_masks: Mapping[str, torch.Tensor] | None = None,
        witness_masks: Mapping[str, torch.Tensor] | None = None,
        witness_force_exclude: Mapping[str, torch.Tensor] | None = None,
    ) -> tuple[SampleResult, SampleResult]: ...

    # A caller that only knows `base` as the full three-way Literal (received
    # from its own caller rather than written as a literal in its own source,
    # e.g. NieWitnessExperiment._sample_block) matches neither overload above,
    # since Literal["factual", "alternative", "both"] is not a subtype of
    # either narrower Literal. This overload is that caller's match, mirroring
    # the implementation signature so the union return type flows through.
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
        sweep_candidates: bool = False,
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
        sweep_candidates: bool = False,
        enable_grad: bool = False,
        pair_indices: Sequence[int] | None = None,
        pair_permutation: Sequence[int] | None = None,
        candidate_masks: Mapping[str, torch.Tensor] | None = None,
        witness_masks: Mapping[str, torch.Tensor] | None = None,
        witness_force_exclude: Mapping[str, torch.Tensor] | None = None,
    ) -> SampleResult | tuple[SampleResult, SampleResult]:
        """Draw ``n_worlds`` counterfactual worlds and return a
        :class:`~hydra.utils.io.SampleResult`, or a ``(factual, alternative)``
        pair of them for ``base="both"`` (see below).

        :param n_worlds: Number of worlds to draw from the learnable
            candidate/witness samplers.
        :param batch_size: Forwarded to :meth:`~hydra.samplers.llm.LLMSampler.sample`:
            number of harvested ``(i_s, i_n)`` pairs to use this call. ``None``
            uses every harvested pair.
        :param world_batch_size: If given, draws ``n_worlds`` across several
            internal calls of at most this many worlds each (bounding peak
            memory the same way ``batch_size`` bounds the pair axis), then
            concatenates every chunk's result into ONE
            :class:`~hydra.utils.io.SampleResult` covering all ``n_worlds``.
            The chunking is invisible to the caller, who uses the returned
            result exactly like a single unchunked call's, e.g. to compute NIE
            and PIE separately with no extra bookkeeping.
            ``candidate_masks``/``witness_masks`` are drawn once, for the full
            ``n_worlds``, before any chunk runs, and each chunk slices its own
            share of that one draw. ``None`` (the default) makes one call.
        :param trace: Forwarded to :meth:`~hydra.samplers.llm.LLMSampler.sample`.
            Refused together with ``world_batch_size``, since concatenating
            traces across chunks means nothing.
        :param base: Forwarded to :meth:`~hydra.samplers.llm.LLMSampler.sample`:
            which encoding drives the forward pass, and which harvested value
            a candidate/witness mask of 1 resolves to. See that method's
            docstring for the full flip semantics. ``"both"`` draws
            ``candidate_masks``/``witness_masks`` once (shared between the
            two bases) and scores both in a single forward pass, returning
            ``(factual: SampleResult, alternative: SampleResult)``.
        :param reseed: If ``True`` (the default) and ``self.seed`` is set,
            reseeds pyro's ambient RNG to ``self.seed`` at the start of this
            call, which makes one call reproducible on its own whatever ran
            before it. Nothing else in this method touches ``self.seed``. Set
            ``False`` to let the RNG carry on from where it already is, which
            is what a loop of ``sample()`` calls on one seeded ``pci`` needs
            for each call to draw its own worlds. Such a caller seeds the RNG
            itself before the loop (``pyro.set_rng_seed(pci.seed)``) to make
            the accumulated sequence reproducible.
        :param sweep_pairs: Default ``True``. It takes effect only with both
            ``world_batch_size`` and ``batch_size`` set, since anything else
            leaves no chunk loop to sweep across (one unchunked call, or a
            chunked call using the whole pool every chunk). When active, this
            shuffles the whole pool *once*, partitions it into
            ``batch_size``-sized slices and cycles through them one per chunk,
            wrapping back to the first once exhausted, so every pair is seen
            exactly once per full pass and chunk position alone decides which
            pairs a world gets. Set ``False`` to have each chunk redraw its
            own random ``batch_size``-sized subset, which gives up the
            coverage guarantee and drops the divisibility requirement on the
            pool size.
        :param drop_last: Only valid when sweeping is actually active
            (``sweep_pairs=True`` together with both ``world_batch_size`` and
            ``batch_size`` set). If the pool size isn't evenly divisible by
            ``batch_size``, truncate it to the largest multiple of
            ``batch_size`` instead of raising.
        :param sweep_candidates: Default ``False``. The deterministic
            candidate-axis counterpart to ``sweep_pairs``: cycle through
            ``self.candidates`` in order, one active per world, wrapping
            around once exhausted, so ``n_worlds == len(self.candidates)``
            covers every candidate exactly once. The learnable
            ``cand_sampler`` draws a stochastic subset with no such coverage.
            Use this for exhaustive enumeration, matching a per-candidate
            sweep done some other way (via nnsight, say). The masks carry no
            gradient back to ``cand_sampler.logits``, so training needs the
            sampler. Requires ``cand_sampler.k == 1``.
        :param enable_grad: Build a graph through the patched forward pass, so
            the result carries gradient back to ``cand_sampler.logits``.
            Overrides an enclosing ``torch.no_grad()``: the explicit argument
            wins. Chunking is refused in this mode, see below.
        :param pair_indices: The exact ``(i_s, i_n)`` pairs to score, forwarded
            to :meth:`~hydra.samplers.llm.LLMSampler.sample`. Mutually
            exclusive with ``batch_size``, which draws its pairs at random,
            and it makes ``sweep_pairs`` inert. Under ``world_batch_size``
            chunking every chunk scores these same pairs, which is what a
            caller splitting one training step across several calls needs to
            compare its subsets on identical prompts.
        :param pair_permutation: The shuffled pool order sweeping partitions
            into ``batch_size``-sized slices, in place of ``sweep_pairs``'s own
            fresh ``torch.randperm`` draw. Must be a permutation of the whole
            ``range(self.llm_sampler.n_pairs)``, even under ``drop_last``,
            which truncates it here rather than expecting a short one. Only
            valid when sweeping is active (``sweep_pairs=True`` together with
            both ``world_batch_size`` and ``batch_size``); passing one
            otherwise raises rather than being ignored the way ``sweep_pairs``
            itself is.
            Without this, two separate ``sample()`` calls each draw their own
            permutation and so sweep the pool in different orders -- a caller
            scoring a candidate against a partner in two calls (
            :func:`~hydra.learning.wise.score_paired`'s included/excluded
            halves, say) and relying on both landing on the same prompts each
            chunk needs to draw one permutation itself and pass it to both
            calls.
        :param candidate_masks: Score these exact candidate masks instead of
            drawing them from ``cand_sampler``, keyed by site and covering
            exactly ``self.candidates``, each of last dimension ``n_worlds``.
            This is how a named set gets scored ("the three name movers",
            "every head in layer 9") while still going through
            ``world_batch_size`` chunking. Moved to :attr:`device` first, as
            :meth:`witness_masks` does. These masks carry no gradient back to
            ``cand_sampler.logits``, the same caveat ``sweep_candidates``
            documents.
        :param witness_masks: Hold these exact witness masks instead of
            drawing them from ``witness_sampler``, keyed by site over
            ``self.query.witnesses``. Combines with either candidate axis: pass
            both to fix the whole world, or ``witness_masks`` alone to hold a
            named set while the candidate axis is still drawn.
        :param witness_force_exclude: Forwarded to :meth:`witness_masks`,
            same keying convention as ``candidate_masks``. Excludes a
            candidate from a world's eligible witnesses regardless of
            whether that world's own ``candidate_masks`` has it active --
            unlike the sampler's own ``self_active`` rule, which only
            excludes whichever candidate a world actually drew. Needed by a
            paired comparison's excluded half, where the candidate under
            test is (mostly) inactive by construction and so wouldn't
            otherwise be excluded from its own witness set at all. Rejected
            together with ``witness_masks``: that axis wouldn't get drawn
            here, so there'd be nothing left to apply the exclusion to.
        :raises ValueError:
            - ``enable_grad`` is set with ``world_batch_size`` below
              ``n_worlds``.
            - ``pair_indices`` and ``batch_size`` are both set.
            - ``drop_last`` is set without sweeping actually active.
            - ``pair_permutation`` is set without sweeping actually active,
              or isn't a permutation of ``range(n_pairs)``.
            - ``witness_force_exclude`` is passed together with
              ``witness_masks``.
            - ``trace`` is set together with ``world_batch_size``.
            - Sweeping is active and the pool size isn't evenly divisible by
              ``batch_size``, with ``drop_last=False``.
            - ``sweep_candidates=True`` and ``cand_sampler.k != 1``.
            - ``candidate_masks`` is passed together with ``sweep_candidates``.
            - ``candidate_masks``/``witness_masks`` do not cover exactly the
              candidate/witness pool, or their last dimension is not ``n_worlds``.
        """
        if pair_indices is not None and batch_size is not None:
            raise ValueError("pass at most one of pair_indices (exact pairs) / batch_size (draw pairs randomly)")
        if candidate_masks is not None and sweep_candidates:
            raise ValueError("sweep_candidates builds its own candidate masks; pass one or the other")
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
                cand_masks, wit_masks = self._resolve_masks(
                    n_worlds, sweep_candidates, candidate_masks, witness_masks, witness_force_exclude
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
                n_worlds, sweep_candidates, candidate_masks, witness_masks, witness_force_exclude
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

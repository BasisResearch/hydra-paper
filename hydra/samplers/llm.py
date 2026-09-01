"""Harvest a model's clean and alternative activations, then sample
counterfactual worlds by patching them."""

import time
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Literal, cast, overload

import pyro
import pyro.distributions as dist
import pyro.poutine as poutine
import torch
from chirho.counterfactual.handlers.counterfactual import (
    BatchedAction,
    BatchedWorldCounterfactual,
)
from chirho.indexed.ops import IndexSet, gather
from chirho.interventional.handlers import do
from loguru import logger

from hydra.utils.heads import HeadSpec, resolve_base_site
from hydra.utils.io import Query, SampleResult
from hydra.utils.validation import check_mask_coverage
from hydra.utils.wrapper import as_pyro_model


def _parse_site_name(site_name: str) -> tuple[str, str, str | None]:
    """Parse ``"module.path:in|out[:head{h}][:pos{LABEL}]"``."""
    parts = site_name.split(":")
    module_path, hook_type = parts[0], parts[1]
    pos_label = next((p[3:] for p in parts[2:] if p.startswith("pos")), None)
    return module_path, hook_type, pos_label


def _select_rows(pool: Mapping[str, Any], indices: Sequence[int]) -> dict[str, Any]:
    """Row-index every entry of a harvested pool (:meth:`LLMSampler.clean`/``alternative``).

    The pool's own keys drive the loop, since which traced sites are present
    varies (``harvest()`` omits ``logits_site`` unless it doubles as a
    candidate or witness) and the pool carries non-site entries too
    (``input_ids``, ``winner_token``, and so on). Tensors take ``indices``
    directly. ``winner_token`` is a plain list of decoded strings, which
    accepts neither tensor nor list indexing, so it goes element-wise.
    """
    return {
        key: value[indices] if isinstance(value, torch.Tensor) else [value[i] for i in indices]
        for key, value in pool.items()
    }


def independent_bernoulli_masks(
    sites: Iterable[str], n: int, device: str | torch.device | None = None
) -> dict[str, torch.Tensor]:
    """Independent ``Bernoulli(0.5)`` mask per site, ``{site: (n,)}``.

    For a hand-built query where each site toggles on its own, with no fixed
    selection count and nothing learnable;
    :class:`~hydra.samplers.candidates.CausalCandidateSampler`'s exact-k
    soft-top-k is the learnable option. Feed the result straight into
    :meth:`LLMSampler.sample` as ``candidate_masks`` (or ``witness_masks``).

    ``device`` must match the sampler these go to, which blends them against
    activations held there.
    """
    return {site: dist.Bernoulli(0.5).sample((n,)).to(device) for site in sites}


def exhaustive_masks(sites: Sequence[str], device: str | torch.device | None = None) -> dict[str, torch.Tensor]:
    """Every on/off combination over ``sites``, ``{site: (2**len(sites),)}``.

    Grows exponentially in ``len(sites)``, which is fine for the handful of
    sites a hand-built query names. Use
    :class:`~hydra.samplers.candidates.CausalCandidateSampler` for a large
    candidate pool. ``device`` must match the sampler, as in
    :func:`independent_bernoulli_masks`.
    """
    sites = list(sites)
    n_worlds = 2 ** len(sites)
    # torch.cartesian_prod collapses to a flat (2,) with a single site;
    # reshape restores the (2, 1) column shape the indexing below expects.
    values = torch.tensor([0.0, 1.0], device=device)
    patterns = torch.cartesian_prod(*[values] * len(sites)).reshape(n_worlds, len(sites))
    return {site: patterns[:, i] for i, site in enumerate(sites)}


def sample_pair_indices(n_pool: int, n_batch: int) -> list[int]:
    """``n_batch`` distinct indices out of ``range(n_pool)``, without replacement.

    For drawing a fresh mini-batch of ``(i_s, i_n)`` pairs out of a larger
    harvested pool each call. Feed the result straight into
    :meth:`LLMSampler.sample` as ``pair_indices``. To use the whole pool in
    its own order, pass ``range(n_pool)`` there directly; this shuffles.

    :raises ValueError: if ``n_batch`` is not in ``[0, n_pool]``.
    """
    if not 0 <= n_batch <= n_pool:
        raise ValueError(f"n_batch must satisfy 0 <= n_batch <= n_pool ({n_pool}), got {n_batch}")
    return torch.randperm(n_pool)[:n_batch].tolist()


class LLMSampler(pyro.nn.PyroModule):
    """Harvest clean/alternative activations and sample counterfactual worlds.

    Chirhoizes ``model`` at construction: each traced site name is parsed into the
    ``input_sites``/``output_sites``/``split_positions``
    :func:`~hydra.utils.wrapper.as_pyro_model` needs.

    A ``PyroModule``, so that learnable state attached to it (a
    :class:`~hydra.samplers.candidates.CausalCandidateSampler`'s logits, say)
    registers and reaches an optimizer through ``.parameters()``.

    ``self.pm`` holds a :class:`~hydra.utils.wrapper.HookedModel`, a plain
    wrapper that ``nn.Module.__setattr__`` ignores, so the language model
    itself stays out of the module tree. It is frozen here, and sweeping its
    parameters into ``.parameters()``/``.state_dict()`` would hand an
    optimizer millions of tensors nothing in this class trains.

    .. warning::
        :meth:`sample`'s ``expanded_model`` nests three layers, in this
        order: ``BatchedWorldCounterfactual`` (outermost) around ``do()``
        (candidates, then witnesses) around ``poutine.trace()`` (innermost,
        wrapping only the ``self.pm(...)`` call). The order is load-bearing.

        Pyro's ``apply_stack`` runs every messenger's ``_postprocess_message``
        outer-to-inner, and ``TraceMessenger`` snapshots a message via
        ``.copy()`` the instant its own hook fires. Put ``poutine.trace()``
        outside a ``do()`` block and the trace permanently records that site's
        *pre*-intervention value, silently: the model consumes the return value
        of ``pyro.sample()``, which resolves only after every postprocess hook
        including ``do()``'s, so its output stays correct while the trace is
        wrong.

        This ordering is what makes reading a directly-do()'d site's own value
        back safe at all (see ``sample``'s ``trace=`` parameter and
        ``tests/samplers/_support.py``'s ``site_value`` helper). ``self.
        logits_site`` is read back unconditionally and is safe under any
        nesting, since nothing ever ``do()``s it.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        query: Query,
        logits_site: str,
        enc_s: dict[str, torch.Tensor],
        enc_n: dict[str, torch.Tensor],
        target_ids: torch.Tensor,
        tokenizer,
        split_heads: Mapping[str, list[int] | HeadSpec | tuple[HeadSpec, list[int]] | None] | None = None,
        base_site: str | None = None,
    ) -> None:
        """
        :param model: Raw (not-yet-wrapped) model.
        :param query: What to sample: the paired factual/alternative prompts,
            and which sites are candidates vs. witnesses. Its
            ``candidates + witnesses`` are the sites harvested and intervened
            on; ``i_s[k]`` pairs with ``i_n[k]``, and that pairing is the batch
            axis of everything :meth:`sample` returns.
        :param logits_site: Site that logits are read from. Appended to the
            harvested sites if the query does not already name it.
        :param enc_s: Pre-tokenized factual inputs (dict with ``input_ids``,
            ``attention_mask``), answer token already stripped. One row per
            ``query.i_s`` entry, in the same order.
        :param enc_n: Pre-tokenized alternative inputs, answer stripped, one
            row per ``query.i_n`` entry.
        :param target_ids: Token IDs whose logits are tracked, ``(n_pairs,
            n_targets)``, row ``k`` aligned with ``query.target_tokens[k]``.
            Passed explicitly because round-tripping the display-label strings
            through the tokenizer is lossy for byte-level BPE, where a leading
            space belongs to the token.
        :param tokenizer: Tokenizer, used only for decoding winner tokens.
        :param split_heads: Head-split control, keyed by full site name. Per site:
            absent = registry geometry, all heads; ``None`` = whole site only; a list
            of indices = keep those heads; a :class:`~hydra.utils.heads.HeadSpec` =
            explicit geometry for an unregistered architecture; ``(HeadSpec, [i, ...])``
            = both. Forwarded to :func:`~hydra.utils.wrapper.as_pyro_model`.
        :param base_site: Site whose value is equivalent to swapping the
            entire input context (see
            :func:`~hydra.utils.heads.resolve_base_site`). It serves as a
            reference measurement, so it is chirhoized and harvested like any
            other site while staying out of ``.sites`` and out of every
            :meth:`sample` mask. ``None`` (the default) resolves it from
            ``model``'s registered base site
            (:data:`~hydra.utils.heads.BASE_SITE_REGISTRY`) and falls back to
            no base site for an unregistered architecture, where sampling
            still works.
        :raises ValueError: if ``enc_s``/``enc_n`` row counts disagree with the
            query's pairing, if their sequence lengths differ, or if
            ``target_ids``'s shape does not align with ``query.i_s``'s
            pairing and ``query.target_tokens``'s per-row width.
        """
        # Before any attribute assignment: nn.Module.__setattr__ needs the
        # bookkeeping dicts in place, and raises on a submodule or Parameter
        # assigned ahead of it.
        super().__init__()

        self.query = query
        self._clean: dict[str, Any] | None = None
        self._alternative: dict[str, Any] | None = None
        self._logits_event_dim: int | None = None
        self.logits_site = logits_site
        if base_site is None:
            try:
                base_site = resolve_base_site(model)
            except ValueError:
                base_site = None
        self.base_site = base_site
        self.target_ids = target_ids
        self.tokenizer = tokenizer

        n_pairs = len(query.i_s)
        n_targets = len(query.target_tokens[0])
        if target_ids.shape != (n_pairs, n_targets):
            raise ValueError(
                f"target_ids must have shape ({n_pairs}, {n_targets}) to match query.i_s's pairing "
                f"and query.target_tokens's per-row width, got {tuple(target_ids.shape)}"
            )
        for label, enc in (("enc_s", enc_s), ("enc_n", enc_n)):
            if enc["input_ids"].shape[0] != n_pairs:
                raise ValueError(
                    f"{label} has {enc['input_ids'].shape[0]} rows but the query pairs {n_pairs} "
                    f"prompts; each row must correspond to one (i_s, i_n) pair"
                )

        self._enc_s = enc_s
        self._enc_n = enc_n
        n_tokens = self._enc_s["input_ids"].shape[1]
        if self._enc_n["input_ids"].shape[1] != n_tokens:
            raise ValueError(
                f"enc_s and enc_n must have the same sequence length, got {n_tokens} and "
                f"{self._enc_n['input_ids'].shape[1]}"
            )
        end = n_tokens - 1

        # ChiRhoize model
        input_sites: set[str] = set()
        output_sites: set[str] = set()
        split_positions: dict[str, dict[str, int]] = {}
        for name in self._traced_sites:
            module_path, hook_type, pos_label = _parse_site_name(name)
            (input_sites if hook_type == "in" else output_sites).add(module_path)
            if pos_label is not None:
                split_positions.setdefault(f"{module_path}:{hook_type}", {})[pos_label] = end

        self.pm = as_pyro_model(
            model,
            input_sites=sorted(input_sites),
            output_sites=sorted(output_sites),
            split_heads=split_heads,
            split_positions=split_positions,
        )
        logger.debug(
            "LLMSampler: {} pairs, {} traced sites (logits_site={})",
            n_pairs,
            len(self._traced_sites),
            logits_site,
        )
        logger.debug(
            "Chirhoized: {} input sites, {} output sites, {} position-split",
            len(input_sites),
            len(output_sites),
            len(split_positions),
        )

    # ------------------------------------------------------------------
    # Harvest
    # ------------------------------------------------------------------

    def harvest(self) -> None:
        """Run the model once on concatenated ``enc_s``/``enc_n``, cache the trace.

        Stateful: a repeat call is a no-op.
        """
        if self._clean is not None:
            return
        n_s = self._enc_s["input_ids"].shape[0]
        batch = {k: torch.cat([self._enc_s[k], self._enc_n[k]], dim=0) for k in self._enc_s}

        logger.debug("harvest(): running model on {} concatenated rows...", 2 * n_s)
        start = time.perf_counter()
        with torch.no_grad(), poutine.trace() as tr:
            self.pm(**batch)
        # logits_site's full-vocab value is needed only transiently, to
        # derive target/winner logits and its rank. keep_logits_site below
        # stores it whole in clean()/alternative() only when it also plays a
        # candidate or witness role, where sample() needs the harvested value
        # itself for do().
        logits_value = cast(torch.Tensor, tr.trace.nodes[self.logits_site]["value"])
        self._logits_event_dim = logits_value.ndim
        keep_logits_site = self.logits_site in self.query.candidates or self.logits_site in self.query.witnesses
        values: dict[str, Any] = {
            name: cast(torch.Tensor, tr.trace.nodes[name]["value"]).clone()
            for name in self._traced_sites
            if name != self.logits_site or keep_logits_site
        }
        logger.debug("harvest() complete in {:.3f}s", time.perf_counter() - start)

        logits: torch.Tensor = logits_value.squeeze(1)  # (batch, vocab)
        winner_ids = logits.argmax(dim=-1)
        # i_s and i_n share a pair's target tokens, and this trace
        # concatenates both, so target_ids doubles to align before gathering.
        target_ids_batch = torch.cat([self.target_ids, self.target_ids], dim=0)
        extra: dict[str, Any] = {
            "winner_token": [self.tokenizer.decode([i]) for i in winner_ids.tolist()],
            "winner_logit": logits.gather(1, winner_ids.unsqueeze(1)),
            "target_logits": logits.gather(1, target_ids_batch),
        }

        clean: dict[str, Any] = {name: v[:n_s] for name, v in values.items()}
        clean["input_ids"] = self._enc_s["input_ids"]
        for k, v in extra.items():
            clean[k] = v[:n_s]
        self._clean = clean

        alternative: dict[str, Any] = {name: v[n_s:] for name, v in values.items()}
        alternative["input_ids"] = self._enc_n["input_ids"]
        for k, v in extra.items():
            alternative[k] = v[n_s:]
        self._alternative = alternative

    def clean(self) -> dict[str, Any]:
        """Harvested activations under the factual prompt ``enc_s``."""
        if self._clean is None:
            raise RuntimeError("call harvest() first")
        return self._clean

    def alternative(self) -> dict[str, Any]:
        """Harvested activations under the alternative prompts ``enc_n``.

        Row ``k`` is the alternative paired with factual row ``k``. The query
        fixes that pairing, so no sampling happens here.
        """
        if self._alternative is None:
            raise RuntimeError("call harvest() first")
        return self._alternative

    @property
    def sites(self) -> list[str]:
        """Every site the query names, deduplicated, ready to hand to
        :func:`independent_bernoulli_masks` or :func:`exhaustive_masks` for a
        hand-built :meth:`sample` call.

        ``query.candidates`` and ``query.witnesses`` may overlap, since a node
        downstream of another candidate belongs in the witness pool too, and a
        caller building masks over "every site" needs each one once.
        """
        seen: dict[str, None] = {}
        for site in (*self.query.candidates, *self.query.witnesses):
            seen.setdefault(site, None)
        return list(seen)

    @property
    def _traced_sites(self) -> list[str]:
        """``sites`` plus ``logits_site`` and ``base_site``: every site
        chirhoized and harvested, which is wider than the maskable ones a
        caller builds masks over. Nothing masks the logits site or the base
        site, and both still have to be traced."""
        sites = self.sites
        extra = [s for s in (self.logits_site, self.base_site) if s and s not in sites]
        return [*sites, *extra]

    @property
    def n_pairs(self) -> int:
        """Number of ``(i_s, i_n)`` prompt pairs; the batch axis of results."""
        return len(self.query.i_s)

    # ------------------------------------------------------------------
    # Sample counterfactual worlds
    # ------------------------------------------------------------------

    @overload
    def sample(
        self,
        candidate_masks: Mapping[str, torch.Tensor],
        witness_masks: Mapping[str, torch.Tensor] | None = None,
        batch_size: int | None = None,
        pair_indices: Sequence[int] | None = None,
        trace: bool = False,
        base: Literal["factual", "alternative"] = "factual",
    ) -> SampleResult: ...

    @overload
    def sample(
        self,
        candidate_masks: Mapping[str, torch.Tensor],
        witness_masks: Mapping[str, torch.Tensor] | None = None,
        batch_size: int | None = None,
        pair_indices: Sequence[int] | None = None,
        trace: bool = False,
        *,
        base: Literal["both"],
    ) -> tuple[SampleResult, SampleResult]: ...

    def sample(
        self,
        candidate_masks: Mapping[str, torch.Tensor],
        witness_masks: Mapping[str, torch.Tensor] | None = None,
        batch_size: int | None = None,
        pair_indices: Sequence[int] | None = None,
        trace: bool = False,
        base: Literal["factual", "alternative", "both"] = "factual",
    ) -> SampleResult | tuple[SampleResult, SampleResult]:
        """Draw counterfactual worlds from caller-supplied per-world masks.

        The caller supplies every mask, learned
        (:class:`~hydra.samplers.candidates.CausalCandidateSampler`,
        :class:`~hydra.samplers.witnesses.WitnessSampler`) or hand-built
        (:func:`independent_bernoulli_masks`, :func:`exhaustive_masks`), and
        this method only applies them. A learnable sampler's ``logits`` is a
        ``torch.nn.Parameter`` that has to persist across calls and belong to
        an optimizer's ``.parameters()``, so it stays external and flows
        through the same path a hand-built mask takes, with no "no mask
        supplied" case to handle.

        A selected (mask=1) candidate site takes its alternative activation
        (``alternative[site]``), while a selected witness site reverts to its
        clean one (``clean[site]``), which tests whether the active
        candidates' effect on the target logits has to flow through that site.
        An unselected site of either kind floats free, following whatever the
        model produced upstream.

        ``query.candidates`` and ``query.witnesses`` may overlap, since a site
        downstream of one candidate is often a candidate in its own right.
        Such a site needs two independent masks, candidate-active on some rows
        and witness-active on others (``WitnessSampler``'s self-exclusion
        zeroes its witness mask on rows where it is the active candidate), so
        :meth:`sample` takes two separate mappings, each keyed by site name.

        Candidate and witness actions run through two nested ``do()`` blocks,
        candidates outer and witnesses inner. Each layer blends against
        whatever the inner layer already produced, so a layer's own mask of 0
        passes through transparently, which one merged ``BatchedAction`` per
        shared site could not express. The nesting also fixes the gradient: a
        mask of 1 at the candidate layer zeroes the witness layer's gradient
        contribution outright, so a witness self-excluded on a row (its site is
        that row's active candidate) takes zero gradient credit from it, and
        no per-site blend formula does that.

        :param candidate_masks: ``{site: (n,)}``, one entry per site in
            ``query.candidates``.
        :param witness_masks: ``{site: (n,)}``, one entry per site in
            ``query.witnesses``. Defaults to ``None``, equivalent to ``{}``:
            a trivial run with no witnesses, valid whenever ``query.witnesses``
            is empty.

            Float masks reach ``BatchedAction`` **uncast**, whether they came
            from ``CausalCandidateSampler.sample(n)``,
            ``WitnessSampler.sample(...)``,
            :func:`independent_bernoulli_masks` or :func:`exhaustive_masks`.
            Chirho blends them as ``mask * act + (1 - mask) * obs``, a hard
            swap at the straight-through mask's exact ``{0., 1.}`` values that
            keeps the mask on the autograd graph, so a loss on the returned
            logits backpropagates to a learnable sampler's logits. Casting to
            ``bool`` severs that, and pins an unselected site to its harvested
            clean value on top of it, overriding whatever happened upstream.
        :param batch_size: Number of ``(i_s, i_n)`` pairs to sample this call,
            drawn without replacement from the full harvested pool via
            :func:`sample_pair_indices`. ``None`` (the default) uses every
            harvested pair. No learnable state rides on which pairs a call
            looks at, only on which sites it patches, so this method draws
            them itself where the masks have to come from the caller. The
            drawn indices come back on the
            :class:`~hydra.utils.io.SampleResult` as ``.pair_indices``, which
            maps a row of ``logits`` back to ``query.i_s``/``query.i_n``.
        :param pair_indices: Exact pairs to use this call, where
            ``batch_size`` would draw a fresh random subset. For a caller that
            reuses specific pairs across calls, or sweeps through them
            systematically, as ``PCI.sample()``'s ``world_batch_size``
            chunking does. Pass at most one of ``batch_size`` and
            ``pair_indices``.
        :param trace: If ``True``, attach the raw trace and its
            ``BatchedWorldCounterfactual`` to the returned
            :class:`~hydra.utils.io.SampleResult` as ``.trace``/``.bwc``
            (both ``None`` otherwise). The full trace holds every site's
            value for every world in chirho's indexed representation, which is
            heavy and serves debugging (proving a site took the value its mask
            claims) over scoring, hence opt-in. A site's value only
            ``gather()``es correctly from it while that same ``bwc`` object is
            active in a ``with bwc:`` block; reading it outside one silently
            returns a differently shaped, wrong result.
        :param base: Which encoding drives the forward pass. ``"factual"``
            (the default) runs on ``enc_s``, where a candidate mask of 1
            forces ``D[site]`` (alternative) and a witness mask of 1 pins to
            ``d[site]`` (clean). ``"alternative"`` runs on ``enc_n``, where
            the same masks mirror: candidate mask=1 forces ``d[site]``
            (clean), witness mask=1 pins to ``D[site]`` (alternative). A mask
            always reads relative to ``base``, as "the other encoding's value"
            and "this encoding's own value", and never as a fixed
            ``i_s``/``i_n`` association. ``"both"`` runs the two directions in
            one forward pass, concatenating the ``"factual"`` and
            ``"alternative"`` selections along the ordinary pair axis, the
            same axis :meth:`harvest` concatenates ``enc_s``/``enc_n`` along
            and not ``BatchedWorldCounterfactual``'s world axis. It returns
            ``(factual: SampleResult, alternative: SampleResult)``, which
            share ``candidate_indicators``, ``witness_indicators`` and
            ``pair_indices`` (one draw scored twice) and carry their own
            ``logits``/``target_logits``.
        :raises RuntimeError: if :meth:`harvest` has not been called.
        :raises ValueError: if ``candidate_masks``/``witness_masks`` do not
            cover exactly ``query.candidates``/``query.witnesses``, or any
            mask is not shaped ``(n,)`` for a shared world count ``n``.
        """
        if self._clean is None or self._alternative is None:
            raise RuntimeError("call harvest() first")
        if base not in ("factual", "alternative", "both"):
            raise ValueError(f"base must be 'factual', 'alternative', or 'both', got {base!r}")
        witness_masks = witness_masks or {}
        start = time.perf_counter()
        logger.trace(
            "sample(): candidate_masks={}, witness_masks={}, batch_size={}, trace={}, base={}",
            list(candidate_masks),
            list(witness_masks),
            batch_size,
            trace,
            base,
        )

        clean, alternative, enc_s, enc_n, target_ids, n_pairs, pair_indices = self._select_pairs(
            batch_size, pair_indices
        )
        base_enc, own, other, result_n_pairs = self._resolve_base(
            base, enc_s, enc_n, clean, alternative, candidate_masks, witness_masks, n_pairs
        )
        n = self._validate_masks(candidate_masks, witness_masks)

        def expanded_model() -> Any:
            candidate_actions, witness_actions = self._build_actions(n, candidate_masks, witness_masks, own, other)
            # Candidates nested outer, witnesses inner, so a witness action
            # composes against whatever the candidate layer already produced
            # this world. poutine.trace() wraps only this call, nested inside
            # both do() blocks. The class docstring's warning says why the
            # order matters.
            with do(actions=candidate_actions):
                with do(actions=witness_actions):
                    with poutine.trace() as tr:
                        self.pm(**base_enc)
            return tr

        logits_event_dim = self._logits_event_dim
        with BatchedWorldCounterfactual() as bwc:
            tr = expanded_model()

        traced_logits = tr.trace.nodes[self.logits_site]["value"]
        with bwc:
            logits = torch.stack(
                [
                    gather(
                        traced_logits,
                        IndexSet(batched_interventions={k}),
                        event_dim=logits_event_dim,
                    ).reshape(result_n_pairs, -1)
                    for k in range(1, n + 1)
                ]
            )

        logger.trace(
            "sample() complete in {:.3f}s: logits shape={}",
            time.perf_counter() - start,
            tuple(logits.shape),
        )

        def _make_result(logits_slice: torch.Tensor, target_logits_slice: torch.Tensor) -> SampleResult:
            # target_logits goes to float32: the estimands, the junta learner's
            # mask arithmetic and the evaluation's metrics all work there, and a
            # bf16 checkpoint (Qwen3's, where GPT-2's is fp32) would otherwise
            # fail on the first mixed-dtype matmul or score a logit difference
            # at eight mantissa bits. It is a few columns per prompt, so the
            # copy is cheap.
            #
            # logits keeps the model's own dtype. It is the whole vocabulary
            # (151,936 columns for Qwen3), and casting it would double a tensor
            # that only ever feeds argmax, topk and a pairwise comparison, none
            # of which bf16 changes the outcome of.
            return SampleResult(
                query=self.query,
                candidate_indicators=dict(candidate_masks),
                witness_indicators=dict(witness_masks),
                pair_indices=pair_indices,
                logits=logits_slice,
                target_logits=target_logits_slice.float(),
                trace=tr.trace if trace else None,
                bwc=bwc if trace else None,
            )

        # logits carries an extra leading world axis, so target_ids expands
        # across it before gathering each row's own target columns.
        if base == "both":
            target_ids_doubled = torch.cat([target_ids, target_ids], dim=0)
            target_logits = logits.gather(2, target_ids_doubled.unsqueeze(0).expand(n, -1, -1))
            # First n_pairs rows are the factual-base half, last n_pairs the
            # alternative-base half (see the base="both" branch above). A
            # requested trace/bwc covers both halves in one object, so a
            # caller reading a site's value back accounts for the doubled row
            # layout itself.
            return (
                _make_result(logits[:, :n_pairs], target_logits[:, :n_pairs]),
                _make_result(logits[:, n_pairs:], target_logits[:, n_pairs:]),
            )

        target_logits = logits.gather(2, target_ids.unsqueeze(0).expand(n, -1, -1))
        return _make_result(logits, target_logits)

    def _select_pairs(
        self, batch_size: int | None, pair_indices: Sequence[int] | None
    ) -> tuple[
        dict[str, Any],
        dict[str, Any],
        dict[str, torch.Tensor],
        dict[str, torch.Tensor],
        torch.Tensor,
        int,
        Sequence[int] | None,
    ]:
        """Resolve which harvested ``(i_s, i_n)`` pairs a :meth:`sample` call scores.

        :meth:`sample` has three ways to pick pairs: an exact caller-given
        list, a fresh random draw of ``batch_size`` of them, or the whole
        harvested pool when neither is given. Whichever ``pair_indices`` this
        returns is what :meth:`sample` forwards onto the
        :class:`~hydra.utils.io.SampleResult` it builds, so a caller can map a
        result row back to ``query.i_s``/``query.i_n`` regardless of which
        branch ran.

        :raises ValueError: if both ``batch_size`` and ``pair_indices`` are given.
        :returns: ``(clean, alternative, enc_s, enc_n, target_ids, n_pairs,
            pair_indices)``, row-selected to the chosen pairs.
            ``pair_indices`` comes back ``None`` only from the whole-pool
            branch, where nothing narrowed it.
        """
        # sample() has already checked these against None before calling here.
        clean_pool, alt_pool = self._clean, self._alternative
        assert clean_pool is not None and alt_pool is not None

        if pair_indices is not None and batch_size is not None:
            raise ValueError("pass at most one of pair_indices (exact pairs) / batch_size (draw pairs randomly)")

        if pair_indices is not None:
            # Exact pairs supplied by the caller. PCI.sample()'s
            # world_batch_size chunking picks its slice, randomly or by a
            # systematic sweep, and only wants it applied here.
            logger.trace("sample(): using {} caller-supplied pairs", len(pair_indices))
        elif batch_size is None:
            return clean_pool, alt_pool, self._enc_s, self._enc_n, self.target_ids, self.n_pairs, None
        else:
            pair_indices = sample_pair_indices(self.n_pairs, batch_size)
            logger.trace("sample(): drawing {} of {} harvested pairs", batch_size, self.n_pairs)

        clean = _select_rows(clean_pool, pair_indices)
        alternative = _select_rows(alt_pool, pair_indices)
        enc_s = {k: v[pair_indices] for k, v in self._enc_s.items()}
        enc_n = {k: v[pair_indices] for k, v in self._enc_n.items()}
        target_ids = self.target_ids[pair_indices]
        return clean, alternative, enc_s, enc_n, target_ids, len(pair_indices), pair_indices

    def _resolve_base(
        self,
        base: Literal["factual", "alternative", "both"],
        enc_s: Mapping[str, torch.Tensor],
        enc_n: Mapping[str, torch.Tensor],
        clean: Mapping[str, Any],
        alternative: Mapping[str, Any],
        candidate_masks: Mapping[str, torch.Tensor],
        witness_masks: Mapping[str, torch.Tensor],
        n_pairs: int,
    ) -> tuple[Mapping[str, torch.Tensor], Mapping[str, Any], Mapping[str, Any], int]:
        """Pick the forward-pass encoding and which harvested value each mask
        direction resolves to, per :meth:`sample`'s ``base`` semantics.

        :returns: ``(base_enc, own, other, result_n_pairs)``. ``own`` is what
            a witness mask of 1 reverts a site to; ``other`` is what a
            candidate mask of 1 forces a site to.
        """
        if base == "both":
            # Concatenate the factual-base selection (base_enc=enc_s,
            # candidate->other=alternative, witness->own=clean) with the
            # alternative-base selection (base_enc=enc_n, candidate->other=
            # clean, witness->own=alternative) along the ordinary pair axis.
            # event_dim below is unaffected: concatenating along an existing
            # leading axis adds no dimension.
            both_enc: Mapping[str, torch.Tensor] = {k: torch.cat([enc_s[k], enc_n[k]], dim=0) for k in enc_s}
            both_other: Mapping[str, Any] = {
                site: torch.cat([alternative[site], clean[site]], dim=0) for site in candidate_masks
            }
            both_own: Mapping[str, Any] = {
                site: torch.cat([clean[site], alternative[site]], dim=0) for site in witness_masks
            }
            return both_enc, both_own, both_other, 2 * n_pairs

        base_enc = enc_s if base == "factual" else enc_n
        own, other = (clean, alternative) if base == "factual" else (alternative, clean)
        return base_enc, own, other, n_pairs

    def _validate_masks(
        self, candidate_masks: Mapping[str, torch.Tensor], witness_masks: Mapping[str, torch.Tensor]
    ) -> int:
        """Check pool coverage and shape agreement, return the shared world count.

        :raises ValueError: if either mapping doesn't cover exactly its pool
            (see :func:`~hydra.utils.validation.check_mask_coverage`), if the
            masks disagree on their leading dimension, or if any mask isn't
            shaped ``(n,)``.
        """
        check_mask_coverage("candidate_masks", candidate_masks, self.query.candidates)
        check_mask_coverage("witness_masks", witness_masks, self.query.witnesses)

        all_masks = {**candidate_masks, **witness_masks}
        n_values = {mask.shape[0] for mask in all_masks.values()}
        if len(n_values) > 1:
            raise ValueError(f"every mask must share the same leading dimension (world count), got {n_values}")
        n = next(iter(n_values))
        for site, mask in all_masks.items():
            if mask.shape != (n,):
                raise ValueError(f"mask for site {site!r} must have shape ({n},), got {tuple(mask.shape)}")
        return n

    def _build_actions(
        self,
        n: int,
        candidate_masks: Mapping[str, torch.Tensor],
        witness_masks: Mapping[str, torch.Tensor],
        own: Mapping[str, Any],
        other: Mapping[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Build the ``do()`` action dicts for the candidate and witness layers.

        Candidate sites: selected rows take the OTHER encoding's value
        (alternative under base="factual", clean under base="alternative").
        Witness sites: selected rows revert to THIS encoding's own value
        (clean under base="factual", alternative under base="alternative").
        See :meth:`sample`'s docstring for why the two layers nest candidates
        outer, witnesses inner.

        :param n: World count, shared by every mask (see :meth:`_validate_masks`).
        :param own: Harvested values witness actions blend against, keyed by
            (at least) ``witness_masks``'s sites.
        :param other: Harvested values candidate actions blend against, keyed
            by (at least) ``candidate_masks``'s sites.
        :returns: ``(candidate_actions, witness_actions)``, ready for the two
            nested ``do()`` blocks.
        """
        candidate_actions: dict[str, Any] = {
            site: BatchedAction(act=other[site].expand(n, *other[site].shape), mask=mask, event_dim=other[site].ndim)
            for site, mask in candidate_masks.items()
        }
        witness_actions: dict[str, Any] = {
            site: BatchedAction(act=own[site].expand(n, *own[site].shape), mask=mask, event_dim=own[site].ndim)
            for site, mask in witness_masks.items()
        }
        return candidate_actions, witness_actions

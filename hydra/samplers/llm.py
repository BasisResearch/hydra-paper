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
from hydra.utils.wrapper import as_pyro_model


def _parse_site_name(site_name: str) -> tuple[str, str, str | None]:
    """Parse ``"module.path:in|out[:head{h}][:pos{LABEL}]"``."""
    parts = site_name.split(":")
    module_path, hook_type = parts[0], parts[1]
    pos_label = next((p[3:] for p in parts[2:] if p.startswith("pos")), None)
    return module_path, hook_type, pos_label


def _select_rows(pool: Mapping[str, Any], indices: Sequence[int]) -> dict[str, Any]:
    """Row-index every entry of a harvested pool (:meth:`LLMSampler.clean`/``alternative``).

    Iterates over the pool's own keys rather than assuming a fixed set: not
    every traced site is necessarily present (``harvest()`` omits
    ``logits_site`` unless it doubles as a candidate/witness), and the pool
    also carries non-site entries (``input_ids``, ``winner_token``, etc.).
    Almost every entry is a tensor, indexable by ``indices`` directly, except
    ``winner_token`` -- a plain list of decoded strings, which does not
    accept tensor/list indexing -- selected element-wise instead.
    """
    return {
        key: value[indices] if isinstance(value, torch.Tensor) else [value[i] for i in indices]
        for key, value in pool.items()
    }


def independent_bernoulli_masks(
    sites: Iterable[str], n: int, device: str | torch.device | None = None
) -> dict[str, torch.Tensor]:
    """Independent ``Bernoulli(0.5)`` mask per site, ``{site: (n,)}``.

    For hand-built queries where each site should toggle on its own -- the
    non-learnable alternative to
    :class:`~hydra.samplers.candidates.CausalCandidateSampler`'s exact-k
    soft-top-k, which enforces a fixed selection count instead. Feed the
    result straight into :meth:`LLMSampler.sample` as ``candidate_masks``
    (or ``witness_masks``).

    ``device`` must match the sampler these are handed to, which blends them
    against activations that live there.
    """
    return {site: dist.Bernoulli(0.5).sample((n,)).to(device) for site in sites}


def exhaustive_masks(sites: Sequence[str], device: str | torch.device | None = None) -> dict[str, torch.Tensor]:
    """Every on/off combination over ``sites``, ``{site: (2**len(sites),)}``.

    Grows exponentially in ``len(sites)``: fine for the handful of sites a
    hand-built query names; use
    :class:`~hydra.samplers.candidates.CausalCandidateSampler` for a large
    candidate pool.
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

    For drawing a fresh mini-batch of ``(i_s, i_n)`` pairs from a larger
    harvested pool each call -- feed the result straight into
    :meth:`LLMSampler.sample` as ``pair_indices``. Pass ``range(n_pool)``
    directly instead of calling this for the exhaustive case (every pair in
    the pool); this function only ever draws a subset.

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

    A ``PyroModule`` so that learnable state attached to it -- a
    :class:`~hydra.samplers.candidates.CausalCandidateSampler`'s logits, say --
    is registered and reachable through ``.parameters()`` for an optimizer.

    The wrapped language model is deliberately *not* registered: ``self.pm``
    holds a :class:`~hydra.utils.wrapper.HookedModel`, a plain wrapper (not
    an ``nn.Module``), so ``nn.Module.__setattr__`` does not pick it up. This
    is intentional -- the LM stays frozen here, and sweeping its parameters
    into ``.parameters()``/``.state_dict()`` would hand an optimizer millions
    of tensors nothing in this class trains.

    .. warning::
        :meth:`sample`'s ``expanded_model`` nests three layers, in this
        order: ``BatchedWorldCounterfactual`` (outermost) around ``do()``
        (candidates, then witnesses) around ``poutine.trace()`` (innermost,
        wrapping only the actual ``self.pm(...)`` call). This order is
        load-bearing, not stylistic.

        Pyro's ``apply_stack`` runs every messenger's ``_postprocess_message``
        outer-to-inner, and ``TraceMessenger`` snapshots a message via
        ``.copy()`` the instant its own hook fires. Put ``poutine.trace()``
        outside a ``do()`` block instead, and the trace permanently records
        that site's *pre*-intervention value -- silently, because the model's
        real forward computation is unaffected: it consumes the return value
        of ``pyro.sample()``, which only resolves after every postprocess
        hook, including ``do()``'s, has already run. So the *model's output*
        stays correct even while the *trace* is quietly wrong.

        This ordering is what makes it safe to read back a directly-do()'d
        site's own value at all -- see ``sample``'s ``trace=`` parameter and
        ``tests/samplers/_support.py``'s ``site_value`` helper. ``self.
        logits_site`` is read back unconditionally and is safe regardless of
        nesting, since it is never itself a ``do()`` target.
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
            n_targets)`` -- row ``k`` aligned with ``query.target_tokens[k]``.
            Passed explicitly because round-tripping the display-label
            strings through the tokenizer is lossy for byte-level BPE, where
            a leading space is part of the token.
        :param tokenizer: Tokenizer, used only for decoding winner tokens.
        :param split_heads: Head-split control, keyed by full site name. Per site:
            absent = registry geometry, all heads; ``None`` = whole site only; a list
            of indices = keep those heads; a :class:`~hydra.utils.heads.HeadSpec` =
            explicit geometry for an unregistered architecture; ``(HeadSpec, [i, ...])``
            = both. Forwarded to :func:`~hydra.utils.wrapper.as_pyro_model`.
        :param base_site: Site whose value is equivalent to swapping the
            entire input context (see
            :func:`~hydra.utils.heads.resolve_base_site`) -- a reference
            measurement, not a causal suspect, so it is chirhoized/harvested
            like any other site but never a member of ``.sites`` and never
            required in a :meth:`sample` mask. ``None`` (the default)
            auto-resolves it from ``model``'s registered base site
            (:data:`~hydra.utils.heads.BASE_SITE_REGISTRY`), silently
            falling back to no base site for an unregistered architecture --
            having one is a pure bonus, never required for sampling to work.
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
        # logits_site's full-vocab value is only needed transiently, to derive
        # target/winner logits and its rank -- never stored whole in
        # clean()/alternative() (see keep_logits_site below) unless it also
        # plays a candidate/witness role, where sample() needs the harvested
        # value itself for do().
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
        # i_s and i_n share a pair's target tokens, but this trace concatenates
        # both -- double target_ids to align with that before gathering.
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

        Row ``k`` is the alternative paired with factual row ``k``. There is no
        sampling here: the query fixes the pairing, so which alternative a row
        gets is not a choice this class makes.
        """
        if self._alternative is None:
            raise RuntimeError("call harvest() first")
        return self._alternative

    @property
    def sites(self) -> list[str]:
        """Every site the query names, deduplicated -- a natural input to
        :func:`independent_bernoulli_masks`/:func:`exhaustive_masks` for a
        hand-built, non-learnable :meth:`sample` call.

        ``query.candidates`` and ``query.witnesses`` may overlap (a node can
        be downstream of another candidate and so a legitimate witness pool
        member too); a caller building masks over "every site" needs each
        exactly once.
        """
        seen: dict[str, None] = {}
        for site in (*self.query.candidates, *self.query.witnesses):
            seen.setdefault(site, None)
        return list(seen)

    @property
    def _traced_sites(self) -> list[str]:
        """``sites`` plus ``logits_site`` and ``base_site`` -- every site
        actually chirhoized/harvested, not just the maskable ones a caller
        builds masks over: nothing masks the logits site or the base site,
        but their values still have to be traced."""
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

        Every mask -- whether learned (:class:`~hydra.samplers.candidates.
        CausalCandidateSampler` / :class:`~hydra.samplers.witnesses.
        WitnessSampler`) or hand-built (:func:`independent_bernoulli_masks`,
        :func:`exhaustive_masks`) -- is supplied by the caller; this method
        only ever applies masks, never decides them. A learnable sampler's
        ``logits`` -- a ``torch.nn.Parameter`` that has to persist across
        many calls and sit in an optimizer's ``.parameters()`` -- is the one
        thing that *must* stay external, and this design lets it flow
        through the same path as a hand-built mask, with no separate
        "no mask supplied" case.

        A selected (mask=1) candidate site takes its alternative activation
        (``alternative[site]``); a selected witness site instead reverts to
        its clean activation (``clean[site]``) -- a necessity test for
        whether the active candidates' effect on the target logits has to
        flow through that site. Either kind floats free (follows whatever
        the model produced upstream) when unselected.

        ``query.candidates`` and ``query.witnesses`` may overlap: a site
        downstream of one candidate is often a candidate in its own right.
        Such a site needs two independent masks -- candidate-active on some
        rows, witness-active on others (e.g. via ``WitnessSampler``'s
        self-exclusion, which zeroes its witness mask on rows where it is
        itself the active candidate) -- so :meth:`sample` takes them as two
        separate mappings, each keyed by site name.

        Candidate and witness actions run through two separately nested
        ``do()`` blocks (candidates outer, witnesses inner). Each layer
        blends against whatever the more-inner layer already produced, so a
        layer's own mask of 0 passes through transparently -- a single
        merged ``BatchedAction`` per shared site cannot express that
        layering. The nesting also gets the gradient right in a way no
        per-site blend formula can: a mask of 1 at the outer (candidate)
        layer zeroes the inner (witness) layer's gradient contribution
        entirely, so a witness structurally excluded from a row
        (self-excluded because its site is the active candidate there) gets
        zero gradient credit from that row -- not merely zero effect on the
        forward output.

        :param candidate_masks: ``{site: (n,)}``, one entry per site in
            ``query.candidates``.
        :param witness_masks: ``{site: (n,)}``, one entry per site in
            ``query.witnesses``. Defaults to ``None``, equivalent to ``{}``:
            a trivial run with no witnesses, valid whenever ``query.witnesses``
            is empty.

            Float masks -- from ``CausalCandidateSampler.sample(n)`` /
            ``WitnessSampler.sample(...)`` or :func:`independent_bernoulli_masks`
            / :func:`exhaustive_masks` alike -- are passed to ``BatchedAction``
            **uncast**: chirho blends them as ``mask * act + (1 - mask) *
            obs``, a hard swap at the straight-through mask's exact ``{0.,
            1.}`` values that still keeps the mask on the autograd graph, so
            a loss on the returned logits backpropagates to a learnable
            sampler's logits. Casting to ``bool`` here would sever that, and
            would additionally pin an unselected site to its harvested clean
            value, overriding whatever happened upstream of it.
        :param batch_size: Number of ``(i_s, i_n)`` pairs to sample this call,
            drawn without replacement from the full harvested pool via
            :func:`sample_pair_indices`. ``None`` (the default) uses every
            harvested pair. Unlike ``candidate_masks``/``witness_masks``,
            whose choice a caller must always supply, deciding *which pairs*
            has no learnable state riding on it -- nothing needs to
            backpropagate through which prompts got looked at, only through
            which sites got patched -- so this method draws them itself
            rather than making every caller do it by hand first. The drawn
            indices are attached to the returned
            :class:`~hydra.utils.io.SampleResult` as ``.pair_indices``, so a
            caller can still map a row of ``logits`` back to
            ``query.i_s``/``query.i_n``.
        :param pair_indices: Exact pairs to use this call, instead of
            ``batch_size`` drawing a fresh random subset. For a caller that
            needs to reuse (or systematically sweep through) specific pairs
            across several calls -- e.g. ``PCI.sample()``'s
            ``world_batch_size`` chunking. At most one of ``batch_size``/
            ``pair_indices`` may be given.
        :param trace: If ``True``, attach the raw trace and its
            ``BatchedWorldCounterfactual`` to the returned
            :class:`~hydra.utils.io.SampleResult` as ``.trace``/``.bwc``
            (both ``None`` otherwise). The full trace holds every site's
            value for every world, batched into chirho's indexed
            representation -- heavy, and only useful for debugging/
            verification (e.g. proving a site actually took the value its
            mask claims), never for downstream causal scoring, hence opt-in.
            A site's value is only correctly ``gather()``-able from it while
            the *same* ``bwc`` object is active in a ``with bwc:`` block --
            reading it with no ``bwc`` context active silently returns a
            differently-shaped, wrong result; it does not raise.
        :param base: Which encoding drives the forward pass. ``"factual"``
            (the default, unchanged from before this parameter existed) runs
            on ``enc_s`` with a candidate mask of 1 forcing ``D[site]``
            (alternative) and a witness mask of 1 pinning to ``d[site]``
            (clean) -- exactly today's behavior. ``"alternative"`` runs on
            ``enc_n`` instead, with the same masks now meaning the mirror
            image: candidate mask=1 forces ``d[site]`` (clean), witness
            mask=1 pins to ``D[site]`` (alternative). Candidate/witness mask
            meaning is always relative to ``base`` -- "the other encoding's
            value" / "this encoding's own value" -- never fixed to a literal
            ``i_s``/``i_n`` association. ``"both"`` runs *both* directions at
            once, in a single forward pass: it concatenates the ``"factual"``
            selection and the ``"alternative"`` selection along the ordinary
            pair/batch axis (the same axis :meth:`harvest` already
            concatenates ``enc_s``/``enc_n`` along, not
            ``BatchedWorldCounterfactual``'s world axis), so one call
            produces the two worlds a caller would otherwise need two
            separate calls to draw. Returns ``(factual: SampleResult,
            alternative: SampleResult)`` in that case, sharing
            ``candidate_indicators``/``witness_indicators``/``pair_indices``
            (one shared draw scored twice) but each with its own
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

        if pair_indices is not None and batch_size is not None:
            raise ValueError("pass at most one of pair_indices (exact pairs) / batch_size (draw pairs randomly)")

        if pair_indices is not None:
            # Exact pairs supplied by the caller -- e.g. PCI.sample()'s
            # world_batch_size chunking already picked the slice (a fresh
            # random draw or a systematic sweep slice) and just wants it
            # applied here.
            logger.trace("sample(): using {} caller-supplied pairs", len(pair_indices))
            clean = _select_rows(self._clean, pair_indices)
            alternative = _select_rows(self._alternative, pair_indices)
            enc_s = {k: v[pair_indices] for k, v in self._enc_s.items()}
            enc_n = {k: v[pair_indices] for k, v in self._enc_n.items()}
            target_ids = self.target_ids[pair_indices]
            n_pairs = len(pair_indices)
        elif batch_size is None:
            clean, alternative, enc_s, enc_n, n_pairs = (
                self._clean,
                self._alternative,
                self._enc_s,
                self._enc_n,
                self.n_pairs,
            )
            target_ids = self.target_ids
        else:
            pair_indices = sample_pair_indices(self.n_pairs, batch_size)
            logger.trace("sample(): drawing {} of {} harvested pairs", batch_size, self.n_pairs)
            clean = _select_rows(self._clean, pair_indices)
            alternative = _select_rows(self._alternative, pair_indices)
            enc_s = {k: v[pair_indices] for k, v in self._enc_s.items()}
            enc_n = {k: v[pair_indices] for k, v in self._enc_n.items()}
            target_ids = self.target_ids[pair_indices]
            n_pairs = batch_size

        if base == "both":
            # Concatenate the factual-base selection (base_enc=enc_s,
            # candidate->other=alternative, witness->own=clean) with the
            # alternative-base selection (base_enc=enc_n, candidate->other=
            # clean, witness->own=alternative) along the ordinary pair axis.
            # event_dim below is unaffected -- concatenating along an
            # already-existing leading axis doesn't add a dimension.
            base_enc = {k: torch.cat([enc_s[k], enc_n[k]], dim=0) for k in enc_s}
            other = {site: torch.cat([alternative[site], clean[site]], dim=0) for site in candidate_masks}
            own = {site: torch.cat([clean[site], alternative[site]], dim=0) for site in witness_masks}
            result_n_pairs = 2 * n_pairs
        else:
            base_enc = enc_s if base == "factual" else enc_n
            own, other = (clean, alternative) if base == "factual" else (alternative, clean)
            result_n_pairs = n_pairs

        for label, masks, pool_name, pool in (
            ("candidate_masks", candidate_masks, "query.candidates", self.query.candidates),
            ("witness_masks", witness_masks, "query.witnesses", self.query.witnesses),
        ):
            if set(masks) != set(pool):
                missing = sorted(set(pool) - set(masks))
                extra = sorted(set(masks) - set(pool))
                raise ValueError(f"{label} must cover exactly {pool_name}; missing {missing}, unexpected {extra}")

        all_masks = {**candidate_masks, **witness_masks}
        n_values = {mask.shape[0] for mask in all_masks.values()}
        if len(n_values) > 1:
            raise ValueError(f"every mask must share the same leading dimension (world count), got {n_values}")
        n = next(iter(n_values))
        for site, mask in all_masks.items():
            if mask.shape != (n,):
                raise ValueError(f"mask for site {site!r} must have shape ({n},), got {tuple(mask.shape)}")

        def expanded_model() -> Any:
            # Candidate sites: selected rows take the OTHER encoding's value
            # (alternative under base="factual", clean under
            # base="alternative"). Nested outer so a witness action further
            # below composes against whatever a candidate layer already
            # produced this world.
            candidate_actions: dict[str, Any] = {
                site: BatchedAction(
                    act=other[site].expand(n, *other[site].shape), mask=mask, event_dim=other[site].ndim
                )
                for site, mask in candidate_masks.items()
            }
            # Witness sites: selected rows revert to THIS encoding's own
            # value (clean under base="factual", alternative under
            # base="alternative"). Nested inner so its own mask of 0 passes
            # the candidate layer's result through transparently, without
            # re-blending against the pre-candidate observation.
            witness_actions: dict[str, Any] = {
                site: BatchedAction(act=own[site].expand(n, *own[site].shape), mask=mask, event_dim=own[site].ndim)
                for site, mask in witness_masks.items()
            }
            # poutine.trace() wraps only this call, nested inside both do()
            # blocks -- see the class docstring's warning on why the nesting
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
            return SampleResult(
                query=self.query,
                candidate_indicators=dict(candidate_masks),
                witness_indicators=dict(witness_masks),
                pair_indices=pair_indices,
                logits=logits_slice,
                target_logits=target_logits_slice,
                trace=tr.trace if trace else None,
                bwc=bwc if trace else None,
            )

        # logits carries an extra leading world axis -- expand target_ids
        # across it before gathering each row's own target columns.
        if base == "both":
            target_ids_doubled = torch.cat([target_ids, target_ids], dim=0)
            target_logits = logits.gather(2, target_ids_doubled.unsqueeze(0).expand(n, -1, -1))
            # First n_pairs rows are the factual-base half, last n_pairs the
            # alternative-base half -- see the base="both" branch above.
            # trace/bwc (when requested) cover both halves in one object;
            # a caller reading a site's own value back has to account for
            # the doubled row layout itself.
            return (
                _make_result(logits[:, :n_pairs], target_logits[:, :n_pairs]),
                _make_result(logits[:, n_pairs:], target_logits[:, n_pairs:]),
            )

        target_logits = logits.gather(2, target_ids.unsqueeze(0).expand(n, -1, -1))
        return _make_result(logits, target_logits)

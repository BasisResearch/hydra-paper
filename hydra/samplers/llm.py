# HUMAN-REFACTORED-AND-APPROVED rfl-urbaniak 8c3e4cad: future changes need to be made in small steps, and each needs to be approved by a human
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
    """Parse ``"module.path:in|out[:head{h}][:pos{LABEL}]"`` into module path, hook type and position label.

    >>> _parse_site_name("transformer.h.3.attn.c_proj:in:head5:posEND")
    ('transformer.h.3.attn.c_proj', 'in', 'END')
    >>> _parse_site_name("transformer.h.3.mlp.c_proj:out")
    ('transformer.h.3.mlp.c_proj', 'out', None)
    """
    parts = site_name.split(":")
    module_path, hook_type = parts[0], parts[1]
    pos_label = next((p[3:] for p in parts[2:] if p.startswith("pos")), None)
    return module_path, hook_type, pos_label


def _select_rows(pool: Mapping[str, Any], indices: Sequence[int]) -> dict[str, Any]:
    """Row-index every entry of a harvested pool (:meth:`LLMSampler.clean`/``alternative``).

    Pool is the cache of one forward pass over every prompt pair. Its keys,
    each with one row per pair:

    - each traced site name (e.g. ``"transformer.h.3.attn.c_proj:in"``): that
      site's activation tensor;
    - ``input_ids``: the tokenized prompts;
    - ``target_logits``: the logits of the pair's target tokens;
    - ``winner_logit``: the logit of the top token;
    - ``winner_token``: the top token decoded, a list of strings.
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

    """
    return {site: dist.Bernoulli(0.5).sample((n,)).to(device) for site in sites}


def exhaustive_masks(sites: Sequence[str], device: str | torch.device | None = None) -> dict[str, torch.Tensor]:
    """Every on/off combination over ``sites``, ``{site: (2**len(sites),)}``.

    Grows exponentially in ``len(sites)``, which is fine for the handful of
    sites. Use :class:`~hydra.samplers.candidates.CausalCandidateSampler` for a large
    candidate pool.
    """
    sites = list(sites)
    n_worlds = 2 ** len(sites)
    values = torch.tensor([0.0, 1.0], device=device)
    patterns = torch.cartesian_prod(*[values] * len(sites)).reshape(n_worlds, len(sites))
    return {site: patterns[:, i] for i, site in enumerate(sites)}


def sample_pair_indices(n_pool: int, n_batch: int) -> list[int]:
    """``n_batch`` distinct random pair numbers out of ``range(n_pool)``, without replacement.

    :meth:`LLMSampler.harvest` runs the model once over all ``n_pool`` prompt
    pairs. A later :meth:`LLMSampler.sample` call can patch worlds on a random
    mini-batch of those pairs, as SGD uses a mini-batch
    of a dataset; ``sample(batch_size=b)`` draws that mini-batch with this
    function. To choose the pairs yourself, pass them as ``pair_indices``; to
    use all pairs in order, pass neither.

    """
    if not 0 <= n_batch <= n_pool:
        raise ValueError(f"n_batch must satisfy 0 <= n_batch <= n_pool ({n_pool}), got {n_batch}")
    return torch.randperm(n_pool)[:n_batch].tolist()


class LLMSampler(pyro.nn.PyroModule):
    """Runs the language model with heads patched, many counterfactual worlds per forward pass.

    This is a part of :class:`~hydra.pci.PCI`. It has two jobs:

    - :meth:`harvest`, once: run the model on every factual prompt and every
      alternative prompt, and cache the activation at every site (each
      attention head, for instance). On IOI, a factual prompt ends "...Amber
      decided to give a snack to", and its alternative swaps the second Amber
      for Rose.
    - :meth:`sample`, every step: given ``n`` worlds, run the factual prompts
      once with each world's patches applied. In each world, the candidates its
      mask selects take their cached alternative values, and the witnesses its
      mask selects are held at their cached factual values. It returns the
      target logits per world, from which an objective reads the NIE.

    In one :class:`~hydra.learning.junta.JuntaLearner` step,
    :class:`~hydra.samplers.candidates.CausalCandidateSampler` picks which
    candidates each world patches, :class:`~hydra.samplers.witnesses.WitnessSampler`
    picks which witnesses it holds, and this class runs them.

    Under the hood, ``self.pm`` is the model wrapped as a
    :class:`~hydra.utils.wrapper.HookedModel`, where every traced site is a pyro
    sample site. :meth:`sample` patches those sites with chirho's ``do()`` inside
    ``BatchedWorldCounterfactual``, which adds the world axis.

    The class is a ``PyroModule`` so learnable state attached to it reaches an
    optimizer through ``.parameters()``. ``self.pm`` stays out of the module tree,
    so the frozen model's weights never do.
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
        :param query: The paired factual/alternative prompt strings, and which
            sites are candidates vs. witnesses.
        :param logits_site: Site the logits are read from, e.g. ``"lm_head:out:posEND"``.
        :param enc_s: Pre-tokenized factual inputs (dict with ``input_ids``,
            ``attention_mask``), answer token already stripped. The attention
            mask is the tokenizer's standard companion to ``input_ids``, with
            the same shape ``(n_pairs, seq_len)``: 1 for a real token, 0 for
            padding. It must be all ones, since logits are read at the last
            position.
        :param enc_n: Pre-tokenized alternative inputs, answer stripped, one
            row per ``query.i_n`` entry.
        :param target_ids: Token IDs whose logits are tracked, ``(n_pairs,
            n_targets)``, row ``k`` aligned with ``query.target_tokens[k]``.
        :param tokenizer: Used to decode winner tokens.
        :param split_heads: Which attention sites become one site per head, keyed
            by site name. Splitting turns e.g. ``"transformer.h.3.attn.c_proj:in"``
            into ``...:in:head0`` to ``...:in:head11``, so each head can be patched
            on its own. Per site:

            - no entry: split into every head, with the head count and width
              taken from the architecture registry (:mod:`hydra.utils.heads`);
            - ``None``: do not split;
            - a list of head indices: split, keeping only those heads;
            - a :class:`~hydra.utils.heads.HeadSpec`: for a model whose attention
              class the registry has no entry for, say how to cut the site
              yourself. ``HeadSpec(n_heads=12, head_dim=64)`` cuts the site's
              last dimension, 768 wide, into 12 consecutive blocks of 64, one
              per head;
            - ``(HeadSpec, [i, ...])``: cut as the ``HeadSpec`` says, keeping
              only heads ``i, ...``.

            Passed on to :func:`~hydra.utils.wrapper.as_pyro_model`.
        :param base_site: Site whose value is equivalent to swapping the
            entire input context (see :func:`~hydra.utils.heads.resolve_base_site`).
            It is chirhoized and harvested like any other site, for callers who
            want the all-swapped control, while staying out of ``.sites`` and
            out of every :meth:`sample` mask. hydra itself does not read its
            harvested value.
        :raises ValueError: if ``enc_s``/``enc_n`` row counts disagree with the
            query's pairing, if their sequence lengths differ, if either is
            padded, or if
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
        for label, enc in (("enc_s", enc_s), ("enc_n", enc_n)):
            mask = enc.get("attention_mask")
            if mask is not None and not bool(mask.all()):
                raise ValueError(f"{label}: prompts must have equal token length; padding is not supported")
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
        fixes that pairing, so no sampling.
        """
        if self._alternative is None:
            raise RuntimeError("call harvest() first")
        return self._alternative

    @property
    def sites(self) -> list[str]:
        """Every site used in the query, deduplicated, ready to hand to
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
        chirhoized and harvested, which is wider than the maskable ones.

        The base site is the input of the model's first block (e.g.
        ``"transformer.h.0:in"`` for GPT-2), after the token and position
        embeddings merge and before any block runs. Patching it to its
        alternative value is the same as running the alternative prompt. It is
        traced for callers who want that all-swapped control; hydra itself
        does not read its harvested value.
        """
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
        An unselected site of either kind floats free.

        ``query.candidates`` and ``query.witnesses`` may overlap, since a site
        downstream of one candidate is often a candidate in its own right.
        Such a site needs two independent masks, candidate-active on some rows
        and witness-active on others (``WitnessSampler``'s self-exclusion
        zeroes its witness mask on rows where it is the active candidate), so
        :meth:`sample` takes two separate mappings, each keyed by site name.


        :param candidate_masks: ``{site: (n,)}``, one entry per site in
            ``query.candidates``.
        :param witness_masks: ``{site: (n,)}``, one entry per site in
            ``query.witnesses``. Defaults to ``None``, equivalent to ``{}``.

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
        base_enc, hold_values, patch_values, result_n_pairs = self._resolve_base(
            base, enc_s, enc_n, clean, alternative, candidate_masks, witness_masks, n_pairs
        )
        n = self._validate_masks(candidate_masks, witness_masks)

        def expanded_model() -> Any:
            """Run the model once on ``base_enc`` with every world's patches applied, and return its trace.

            Called under :class:`BatchedWorldCounterfactual`, which expands each
            patched activation along a new world axis: world 0 is the unpatched
            run, and worlds ``1..n`` are one per mask row. All ``n`` worlds go
            through one batched forward pass.
            """
            candidate_actions, witness_actions = self._build_actions(
                n, candidate_masks, witness_masks, hold_values, patch_values
            )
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

        # logits has a leading world axis; target_ids repeats across it before each row gathers its targets
        row_target_ids = torch.cat([target_ids, target_ids], dim=0) if base == "both" else target_ids
        target_logits = logits.gather(2, row_target_ids.unsqueeze(0).expand(n, -1, -1))
        # base="both": the first n_pairs rows are the factual-base worlds, the rest the alternative-base ones.
        # A requested trace/bwc covers both halves in one object.
        halves = [slice(0, n_pairs), slice(n_pairs, None)] if base == "both" else [slice(None)]
        results = [
            SampleResult(
                query=self.query,
                candidate_indicators=dict(candidate_masks),
                witness_indicators=dict(witness_masks),
                pair_indices=pair_indices,
                # the whole vocabulary, kept in the model's dtype: it only feeds argmax and topk
                logits=logits[:, rows],
                # float32 for the estimands and metrics; a few columns per prompt
                target_logits=target_logits[:, rows].float(),
                trace=tr.trace if trace else None,
                bwc=bwc if trace else None,
            )
            for rows in halves
        ]
        return (results[0], results[1]) if base == "both" else results[0]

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
        """For one ``base``, which prompts the model runs on and which harvested values the masks apply.

        ``"factual"`` runs the clean prompts and patches candidates to their
        alternative values, the direction NIE reads. ``"alternative"`` runs the
        alternative prompts and patches candidates back to their clean values,
        the direction PIE reads. ``"both"`` stacks the two, factual rows first.

        =================  ===================  ======================  ==================  ===============
        ``base``           model runs on        candidates patched to   witnesses held at   result rows
        =================  ===================  ======================  ==================  ===============
        ``"factual"``      ``enc_s``            alternative values      clean values        ``n_pairs``
        ``"alternative"``  ``enc_n``            clean values            alternative values  ``n_pairs``
        ``"both"``         both, stacked        both, stacked           both, stacked       ``2 * n_pairs``
        =================  ===================  ======================  ==================  ===============

        :returns: ``(base_enc, hold_values, patch_values, result_n_pairs)``, the
            table's columns in order: prompts, witness values, candidate values, rows.
        """
        if base == "both":
            # the factual-base rows stacked on the alternative-base rows, along the pair axis
            # event_dim below is unaffected: concatenating along an existing
            # leading axis adds no dimension.
            both_enc: Mapping[str, torch.Tensor] = {k: torch.cat([enc_s[k], enc_n[k]], dim=0) for k in enc_s}
            both_patch: Mapping[str, Any] = {
                site: torch.cat([alternative[site], clean[site]], dim=0) for site in candidate_masks
            }
            both_hold: Mapping[str, Any] = {
                site: torch.cat([clean[site], alternative[site]], dim=0) for site in witness_masks
            }
            return both_enc, both_hold, both_patch, 2 * n_pairs

        base_enc = enc_s if base == "factual" else enc_n
        hold_values, patch_values = (clean, alternative) if base == "factual" else (alternative, clean)
        return base_enc, hold_values, patch_values, n_pairs

    def _validate_masks(
        self, candidate_masks: Mapping[str, torch.Tensor], witness_masks: Mapping[str, torch.Tensor]
    ) -> int:
        """Check the masks and return ``n``, the number of worlds.

        A mask is a 1-D tensor per site, one entry per world: entry ``k`` says
        whether world ``k`` patches that candidate, or holds that witness.

        :raises ValueError: if ``candidate_masks`` does not have exactly one
            mask per query candidate, or ``witness_masks`` exactly one per
            query witness (no site missing, none extra); or if the masks are
            not all of shape ``(n,)`` for the same ``n``.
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
        hold_values: Mapping[str, Any],
        patch_values: Mapping[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """The ``do()`` actions for the candidates and the witnesses.

        In each world its mask selects, a candidate is patched to
        ``patch_values[site]`` and a witness is held at ``hold_values[site]``
        (see :meth:`_resolve_base`). :meth:`sample` applies the candidate
        actions outside the witness actions.

        :param n: Number of worlds; every mask has this many rows.
        :returns: ``(candidate_actions, witness_actions)``.
        """
        candidate_actions: dict[str, Any] = {
            site: BatchedAction(
                act=patch_values[site].expand(n, *patch_values[site].shape),
                mask=mask,
                event_dim=patch_values[site].ndim,
            )
            for site, mask in candidate_masks.items()
        }
        witness_actions: dict[str, Any] = {
            site: BatchedAction(
                act=hold_values[site].expand(n, *hold_values[site].shape), mask=mask, event_dim=hold_values[site].ndim
            )
            for site, mask in witness_masks.items()
        }
        return candidate_actions, witness_actions

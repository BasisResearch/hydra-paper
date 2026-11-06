"""Score candidates through the real model, and train the candidate sampler
that scores them from.

Two separate jobs, deliberately not the same code path:

:func:`score_paired` draws a :class:`~hydra.samplers.pairing.PairedCandidateSampler`
pair per candidate (WISE's forced-bias construction) and scores both halves
through an actual forward pass. Verified correct: at 2000 draws its
"included" half matches an independently-computed single-candidate NIE to
four decimals. This is a Monte Carlo *scoring* pass, meant for ranking and
reporting, run under ``torch.no_grad()``.

:func:`junta_step` trains ``pci.cand_sampler.logits`` on an *unforced*
:meth:`~hydra.samplers.candidates.CausalCandidateSampler.sample` draw --
the same mechanism the original ``JuntaLearner`` already proves works.
Forcing a candidate's inclusion via a large additive bias, as
:class:`~hydra.samplers.pairing.PairedCandidateSampler` does, saturates the
top-k relaxation: the realized *value* still matches ground truth exactly,
but the *gradient* of that value with respect to the forced candidate's own
logit collapses to noise (measured directly: a +/-0.5 logit perturbation
changed a forced-in candidate's own NIE by exactly 0.0, while the autograd
gradient at that point was ~1e-5 -- indistinguishable from zero, and stable
across a 20x sweep of ``tau``, ruling out a temperature fix). So the forced
construction that makes :func:`score_paired` a correct *estimator* is
exactly what makes it useless as a *training signal* for the candidate it
forces. Training and scoring therefore read two different draws: an
unforced one for the gradient, a forced pair for the report.

An unexplored idea in the same neighborhood: :class:`~hydra.samplers.pairing.SharedNoisePartner`
was built for :func:`score_paired`'s variance (a *reporting* concern, and
measured not to help there -- see the ``var_*_2`` experiments), but nothing
about correlating two draws requires forcing anyone's inclusion. A pair of
*unforced* ``junta_step`` draws correlated the same way (replayed Gumbel
noise, no additive bias) would sidestep the saturation problem above
entirely, since neither draw forces a candidate in or out, and could still
shrink gradient variance the way antithetic sampling does elsewhere. Nobody
has tried this; it would need its own construction (``junta_step`` takes a
single draw today, not a pair), not a reuse of the existing partner
machinery as-is.
"""

from __future__ import annotations

import dataclasses
import random
from collections.abc import Callable, Sequence
from typing import Literal

import torch
import torch.nn.functional as F

from hydra.estimands.mediation import natural_indirect_effect, nie_pie_bottleneck, nie_plus_pie, pure_indirect_effect
from hydra.learning.junta import jaccard_overlap, separation_margin
from hydra.pci import PCI
from hydra.samplers.pairing import PairedCandidateSampler
from hydra.utils.io import SampleResult

__all__ = [
    "score_paired",
    "junta_step",
    "RungResult",
    "junta_anneal",
    "junta_anneal_adaptive",
    "Objective",
    "PairSchedule",
]

Objective = Literal["nie", "pie", "nie_plus_pie", "nie_pie_bottleneck"]
_OBJECTIVES = ("nie", "pie", "nie_plus_pie", "nie_pie_bottleneck")
_BASE_FOR_OBJECTIVE: dict[Objective, Literal["factual", "alternative", "both"]] = {
    "nie": "factual",
    "pie": "alternative",
    "nie_plus_pie": "both",
    "nie_pie_bottleneck": "both",
}


def _validate_objective(objective: str) -> None:
    if objective not in _OBJECTIVES:
        raise ValueError(f"objective must be one of {_OBJECTIVES}, got {objective!r}")


def _mean_over_pairs(
    objective: Objective,
    pci: PCI,
    metric: Callable[[torch.Tensor], torch.Tensor],
    result: SampleResult | tuple[SampleResult, SampleResult],
) -> torch.Tensor:
    """``(n_worlds,)``: the chosen objective's effect, averaged over the pairs
    ``pci.sample()`` scored that call.

    Mirrors ``NieWitnessExperiment._train_arm``'s objective switch
    (``hydra/evaluation/nie_witness.py``), the same NIE/PIE/NIE+PIE/bottleneck
    choice ``JuntaLearner`` takes through its own ``objective``/``base``
    constructor arguments -- this is that same switch, expressed over
    :mod:`hydra.estimands.mediation`'s pure functions instead. NIE and PIE
    read a single :class:`~hydra.utils.io.SampleResult` (``result.values`` is
    ``(n_worlds, n_pairs)``, reduced here); NIE+PIE and the bottleneck read
    the ``(factual, alternative)`` pair a ``base="both"`` call returns --
    :func:`~hydra.estimands.mediation.nie_plus_pie`/
    :func:`~hydra.estimands.mediation.nie_pie_bottleneck` already average over
    pairs internally, so their return is ``(n_worlds,)`` already and passes
    through unchanged.
    """
    if objective == "nie":
        assert isinstance(result, SampleResult)
        return natural_indirect_effect(result, pci.clean_targets, metric).values.mean(dim=-1)
    if objective == "pie":
        assert isinstance(result, SampleResult)
        return pure_indirect_effect(result, pci.alternative_targets, metric).values.mean(dim=-1)
    assert not isinstance(result, SampleResult)
    factual, alternative = result
    if objective == "nie_pie_bottleneck":
        return nie_pie_bottleneck(factual, alternative, pci.clean_targets, pci.alternative_targets, metric)
    return nie_plus_pie(factual, alternative, pci.clean_targets, pci.alternative_targets, metric)


def score_paired(
    pci: PCI,
    paired_sampler: PairedCandidateSampler,
    draws: int,
    candidates: Sequence[str],
    metric: Callable[[torch.Tensor], torch.Tensor],
    *,
    objective: Objective = "nie",
    enable_grad: bool = False,
    world_batch_size: int | None = None,
    batch_size: int | None = None,
    drop_last: bool = False,
    pair_permutation: Sequence[int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    r"""Draw one :math:`\Gamma_k(\cdot \mid i \in C)` / :math:`\Pi` pair per
    candidate and score both halves' natural indirect effect through
    ``pci``'s actual model.

    A scoring pass, not a training signal -- see the module docstring.
    ``enable_grad=True`` exists for completeness and for probing the
    saturation issue directly (as the tests do); it is not how
    ``pci.cand_sampler.logits`` should be trained.

    :param pci: Supplies the forward pass. ``paired_sampler.cand_sampler``
        should be ``pci.cand_sampler`` (not checked here, but a different
        sampler's masks would train a parameter ``pci`` never reads).
    :param paired_sampler: Drives the pair; its own ``partner`` and ``bias``
        apply unchanged.
    :param draws: Pairs per candidate.
    :param candidates: The sites to score, one row each.
    :param metric: Reduces a ``(..., n_targets)`` logits tensor to ``(...)``,
        e.g. a logit-difference. Passed straight to
        :func:`~hydra.estimands.mediation.natural_indirect_effect`.
    :param enable_grad: Forwarded to both ``pci.sample()`` calls. Chunking via
        ``world_batch_size`` is refused by ``pci.sample`` under
        ``enable_grad=True`` (its own constraint, not this function's); bound
        memory with ``batch_size`` instead when scoring under grad.
    :param world_batch_size: Bounds peak memory along the world axis
        (``rows * draws`` worlds get chunked into pieces of at most this
        size), the same way it does for an ordinary ``pci.sample()`` call.
        Only usable with ``enable_grad=False``. ``None`` runs every world in
        one unchunked call.
    :param batch_size: Bounds the prompt-pair axis: how many of the harvested
        pairs each call scores, drawn at random per call rather than the
        whole pool. Meaningful memory lever regardless of ``enable_grad``,
        since the world axis can't be chunked under grad.
    :param objective: Which effect to score -- ``"nie"`` (default, matching
        this function's original and only behavior), ``"pie"``,
        ``"nie_plus_pie"``, or ``"nie_pie_bottleneck"``. Selects both the
        estimand and ``pci.sample()``'s
        ``base`` (``"factual"``/``"alternative"``/``"both"`` respectively).
    :param drop_last: Forwarded to ``pci.sample()``. ``batch_size`` sweeps the
        harvested pool in even slices by default, which raises if it doesn't
        divide the pool evenly (``pci.sample``'s own guard); pass ``True`` to
        truncate the remainder instead of raising, for a pool size this
        caller doesn't control (e.g. a harvest that came up short of the
        requested ``n_pairs``).
    :param pair_permutation: Use this pool order instead of drawing a fresh
        one. Only meaningful when sweeping is active (both ``world_batch_size``
        and ``batch_size`` set); passing one otherwise raises, same as
        ``pci.sample``'s own guard. Exists for a caller making several
        ``score_paired`` calls over disjoint candidate slices in one ranking
        pass (e.g. chunked over memory) that wants every slice scored on the
        same prompts, not just the two halves of each call agreeing with each
        other -- draw one permutation before the loop and pass it to every
        call.
    :return: ``(included_scores, excluded_scores)``, each ``(len(candidates),)``:
        the chosen objective's effect for each half, averaged over ``draws``
        and over the scored prompt pairs.
    """
    _validate_objective(objective)
    included_masks, excluded_masks = paired_sampler.sample(draws, candidates)
    rows = len(candidates)
    base = _BASE_FOR_OBJECTIVE[objective]

    # Drawn once and reused for both halves below: pci.sample()'s own
    # sweep_pairs draws a fresh permutation *every call* it's given none, so
    # two separate calls -- the included half and the excluded half, exactly
    # what happens here -- would otherwise sweep the harvested pool in two
    # different random orders. That breaks the pair's shared background
    # (estimand.tex eq. 102: both halves read the same x'/u_b), quietly,
    # only when both world_batch_size and batch_size bound this call (which
    # every production score_paired call does). One shared permutation
    # closes it: both halves score chunk c on the same pairs.
    sweep_active = world_batch_size is not None and batch_size is not None
    if pair_permutation is None:
        pair_permutation = torch.randperm(pci.llm_sampler.n_pairs).tolist() if sweep_active else None

    # Row r's own candidate, candidates[r], must never be pinned as a witness
    # in either half -- estimand.tex eq. 111-112 draws the excluded half from
    # Gamma_k(. | i not in C u T), not merely i not in C, "since a pinned i
    # would be under an intervention on that side too". The witness sampler's
    # own self_active rule only excludes whichever candidate a world actually
    # drew active, which for the excluded half is essentially never
    # candidates[r] itself (that's the whole point of the excluded half) --
    # so without this, nothing stops candidates[r] from getting pinned
    # whenever it's downstream of whichever candidate did end up active.
    # Built once, shape (rows, C) then broadcast: constant across draws,
    # since it's about the row's identity, not its realized draw.
    pool_indices = torch.tensor([pci.candidates.index(c) for c in candidates])
    row_is_own_candidate = F.one_hot(pool_indices, num_classes=len(pci.candidates)).float()  # (rows, C)

    def _draw_major(x: torch.Tensor) -> torch.Tensor:
        # (rows, draws) -> (draws, rows) -> (n_worlds,): consecutive worlds
        # are consecutive DRAWS of every row in turn, not one row's draws
        # bunched together. sweep_pairs chunks consecutive worlds into one
        # pool slice per chunk, so bunching a row's draws together (the old
        # `.reshape(-1)`, row-major) locked each candidate onto whichever 1-2
        # slices its own chunk(s) happened to land on -- unbiased per
        # candidate, but the cross-candidate ranking then carried the noise
        # of a 4-12-pair subset instead of the full harvested pool. Spreading
        # a row's draws across the world axis puts them in many different
        # chunks instead, so they sweep many different slices the way a
        # single un-rowed sample() call already does.
        return x.transpose(0, 1).reshape(-1)

    force_exclude = {
        site: _draw_major(row_is_own_candidate[:, j].unsqueeze(1).expand(rows, draws))
        for j, site in enumerate(pci.candidates)
    }

    def _score(masks: dict[str, torch.Tensor]) -> torch.Tensor:
        flat = {site: _draw_major(mask) for site, mask in masks.items()}
        # reseed=False: pci.seed would otherwise reset pyro's RNG to the same
        # state on every call, so repeated calls (a training loop, or several
        # score_paired calls in one script) would draw the identical worlds
        # every time instead of progressing through fresh ones. Documented at
        # hydra.learning.junta.JuntaLearner.step, the same gotcha.
        result = pci.sample(
            n_worlds=rows * draws,
            candidate_masks=flat,
            base=base,
            enable_grad=enable_grad,
            reseed=False,
            world_batch_size=world_batch_size,
            batch_size=batch_size,
            drop_last=drop_last,
            pair_permutation=pair_permutation,
            witness_force_exclude=force_exclude,
        )
        per_world = _mean_over_pairs(objective, pci, metric, result)  # (rows * draws,)
        return per_world.reshape(draws, rows).mean(dim=0)  # (rows,): averaged over draws

    return _score(included_masks), _score(excluded_masks)


def junta_step(
    pci: PCI,
    optimizer: torch.optim.Optimizer,
    num_worlds: int,
    metric: Callable[[torch.Tensor], torch.Tensor],
    *,
    objective: Objective = "nie",
    batch_size: int | None = None,
    pair_indices: Sequence[int] | None = None,
    chunk_size: int | None = None,
    clip_norm: float | None = None,
) -> torch.Tensor:
    r"""One gradient step maximizing the mean of the chosen objective on
    ``pci.cand_sampler``'s own unforced draw -- the original junta mechanism,
    expressed through this refactor's estimand path
    (:mod:`hydra.estimands.mediation`) rather than a fresh implementation.

    :param pci: Supplies the forward pass and the trained parameter
        (``pci.cand_sampler.logits``).
    :param optimizer: Already constructed over ``pci.cand_sampler.logits``
        (or a superset including it); this function only calls
        ``zero_grad``/``step`` on it.
    :param num_worlds: Worlds drawn this step in total, straight from
        ``pci.cand_sampler`` (no forcing, no ``PairedCandidateSampler``
        involved) -- possibly split across several chunks, see
        ``chunk_size``.
    :param metric: Reduces a ``(..., n_targets)`` logits tensor to ``(...)``.
    :param objective: Which effect to train toward -- ``"nie"`` (default,
        matching this function's original and only behavior), ``"pie"``,
        ``"nie_plus_pie"``, or ``"nie_pie_bottleneck"``. Selects both the
        estimand and ``pci.sample()``'s
        ``base``, the same three-way switch
        ``NieWitnessExperiment._train_arm`` builds for ``JuntaLearner``.
    :param batch_size: How many of the harvested prompt pairs this step
        scores, drawn at random rather than the whole pool. Ignored when
        ``pair_indices`` is given. ``None`` (with ``pair_indices`` also
        ``None``) uses every harvested pair every step, matching this
        function's original behavior.
    :param pair_indices: Explicit prompt-pair indices this step scores,
        shared by every chunk (``JuntaLearner.step``'s own
        "every chunk scores the same pairs" invariant) -- forwarded straight
        to ``pci.sample(pair_indices=...)``, taking precedence over
        ``batch_size``. A caller wanting ``JuntaLearner``'s coverage-guaranteed
        prompt schedule (successive slices of one shuffled pass through the
        pool, rather than i.i.d. draws that leave some pairs unseen and
        repeat others) passes one slice here per step; :func:`junta_anneal`/
        :func:`junta_anneal_adaptive` build that schedule when given their own
        ``prompts_per_step``.
    :param chunk_size: Splits ``num_worlds`` into chunks of at most this many
        worlds, running one forward/backward per chunk and accumulating their
        gradients (scaled by ``chunk_worlds / num_worlds`` each, so chunks of
        any size sum to the same mean-over-``num_worlds`` gradient the same
        set of per-world values would give backward()'d in one shot --
        verified directly as a tensor-autograd identity, not through
        ``pci``/pyro, since chunking changes how many ``pci.sample`` calls
        consume pyro's RNG stream and so which worlds actually get drawn;
        the accumulation arithmetic is what this guarantees, not bitwise
        reproducibility against an unchunked call on the same seed) before a
        single ``optimizer.step()``. ``pci.sample`` refuses
        ``world_batch_size`` chunking under ``enable_grad=True`` (a step's
        whole world batch must fit in one forward/backward pass) -- this is
        ``JuntaLearner.step``'s own ``subset_chunk_size`` mechanism instead,
        trading wall clock for peak memory: a step can now be wider than one
        forward pass holds. ``None`` (the default) runs every world in one
        unchunked call, matching this function's original behavior. Every
        chunk still shares one ``optimizer.zero_grad()``/``optimizer.step()``
        pair.
    :param clip_norm: Bounds each parameter's gradient element-wise to
        ``[-clip_norm, clip_norm]`` before ``optimizer.step()``, mirroring
        ``pyro.optim.clipped_adam.ClippedAdam`` (the name is pyro's; the
        operation is a clamp, not a norm bound). ``None`` (the default)
        clips nothing, matching this function's original behavior.
    :return: The mean effect this step optimized, detached, scalar -- for a
        caller that wants to log progress without a second forward pass.
    """
    _validate_objective(objective)
    base = _BASE_FOR_OBJECTIVE[objective]
    chunk = chunk_size if chunk_size is not None else num_worlds
    if not 1 <= chunk <= num_worlds:
        raise ValueError(f"chunk_size ({chunk_size}) must be between 1 and num_worlds ({num_worlds})")
    optimizer.zero_grad()
    total = torch.zeros(())
    drawn = 0
    while drawn < num_worlds:
        n = min(chunk, num_worlds - drawn)
        # reseed=False: see score_paired's identical comment. A caller running
        # this in a loop must seed pyro itself once beforehand, then let
        # successive calls progress through that one stream.
        result = pci.sample(
            n_worlds=n,
            base=base,
            enable_grad=True,
            reseed=False,
            batch_size=batch_size if pair_indices is None else None,
            pair_indices=pair_indices,
        )
        per_world = _mean_over_pairs(objective, pci, metric, result)  # (n,)
        (-per_world.sum() / num_worlds).backward()
        total = total + per_world.sum().detach()
        drawn += n
    if clip_norm is not None:
        for group in optimizer.param_groups:
            for p in group["params"]:
                if p.grad is not None:
                    p.grad.clamp_(-clip_norm, clip_norm)
    optimizer.step()
    return total / num_worlds


@dataclasses.dataclass(frozen=True)
class RungResult:
    """One rung's outcome: the cardinality it ran at, and its last step's
    mean objective value (detached, NIE unless ``junta_anneal``/
    ``junta_anneal_adaptive`` was called with a different ``objective``),
    for a caller that wants to log progress across a ladder without
    instrumenting :func:`junta_step` itself.

    :param steps_used: How many steps the rung actually ran. ``None`` for
        :func:`junta_anneal`'s fixed budget, where it always equals
        ``steps_per_rung`` and isn't worth carrying; set by
        :func:`junta_anneal_adaptive`, where it's the point.
    """

    k: int
    mean_nie: torch.Tensor
    steps_used: int | None = None


class PairSchedule:
    """Successive slices of one shuffled pass through the harvested pool, so
    a training run sees every pair equally often instead of some pairs going
    unseen for long stretches while others repeat -- ``JuntaLearner``'s own
    ``_next_pairs``/``_pair_schedule`` mechanism, ported so
    :func:`junta_anneal`/:func:`junta_anneal_adaptive` can offer it too.

    Its own :class:`torch.Generator`, seeded independently of whatever the
    caller's ambient RNG is doing (mirroring ``JuntaLearner``'s
    ``_pair_rng``), so the prompt schedule is reproducible from ``seed`` alone
    and unaffected by how many worlds a step or a chunk happens to draw.
    """

    def __init__(self, n_pairs: int, seed: int | None = None) -> None:
        self._n_pairs = n_pairs
        self._rng = torch.Generator()
        self._rng.manual_seed(seed if seed is not None else random.getrandbits(63))
        self._pending: list[int] = []

    def next(self, count: int) -> list[int]:
        """``count`` distinct pair indices, drawn without repeats until the
        current shuffled pass runs out, then a fresh shuffle continues it.

        :raises ValueError: if ``count`` exceeds the pool ``n_pairs`` this
            schedule was built with, since a single call cannot return
            distinct indices past the pool's own size.
        """
        if count > self._n_pairs:
            raise ValueError(f"count ({count}) exceeds the pool ({self._n_pairs})")
        taken: list[int] = []
        while len(taken) < count:
            if not self._pending:
                self._pending.extend(torch.randperm(self._n_pairs, generator=self._rng).tolist())
            position = next((i for i, pair in enumerate(self._pending) if pair not in taken), None)
            if position is None:  # every pair left in this pass is already in `taken`
                self._pending.extend(torch.randperm(self._n_pairs, generator=self._rng).tolist())
                continue
            taken.append(self._pending.pop(position))
        return taken


def junta_anneal(
    pci: PCI,
    optimizer: torch.optim.Optimizer,
    k_ladder: Sequence[int],
    steps_per_rung: int,
    num_worlds: int,
    metric: Callable[[torch.Tensor], torch.Tensor],
    *,
    objective: Objective = "nie",
    batch_size: int | None = None,
    prompts_per_step: int | None = None,
    chunk_size: int | None = None,
    clip_norm: float | None = None,
    seed: int | None = None,
) -> list[RungResult]:
    r"""Run :func:`junta_step` for ``steps_per_rung`` steps at each
    cardinality in ``k_ladder``, in order, narrowing ``pci.cand_sampler.k``
    between rungs.

    Deliberately the simplest possible ladder: a fixed step budget per rung,
    no stability-based early transition (``JuntaLearner``'s own ladder has
    one; this is a smaller building block, not a replacement for it).

    :param pci: Supplies the forward pass and the trained parameter
        (``pci.cand_sampler.logits``). ``pci.cand_sampler.k`` is mutated in
        place, rung to rung, and left at ``k_ladder[-1]`` when this returns.
    :param optimizer: As :func:`junta_step`'s.
    :param k_ladder: Cardinalities to run through, in order. Non-empty; each
        entry must satisfy ``1 <= k <= len(pci.candidates)``.
    :param steps_per_rung: Gradient steps per cardinality, ``>= 1``.
    :param num_worlds: As :func:`junta_step`'s, held fixed across rungs.
    :param metric: As :func:`junta_step`'s.
    :param objective: As :func:`junta_step`'s, held fixed across rungs.
    :param batch_size: As :func:`junta_step`'s, held fixed across rungs.
        Ignored once ``prompts_per_step`` is given.
    :param prompts_per_step: Builds one :class:`PairSchedule` over
        ``pci.llm_sampler.n_pairs`` (seeded from ``seed``) and feeds each
        step ``schedule.next(prompts_per_step)`` as ``junta_step``'s
        ``pair_indices``, in place of ``batch_size``'s random draws --
        ``JuntaLearner``'s coverage-guaranteed prompt schedule. ``None`` (the
        default) leaves ``batch_size`` in charge, matching this function's
        original behavior.
    :param chunk_size: As :func:`junta_step`'s, held fixed across rungs.
    :param clip_norm: As :func:`junta_step`'s, held fixed across rungs.
    :param seed: Seeds the :class:`PairSchedule` this builds when
        ``prompts_per_step`` is given; ignored otherwise. Independent of
        pyro's own ambient stream, which a caller seeds separately (see
        :func:`junta_step`'s ``reseed=False`` note).
    :raises ValueError: if ``k_ladder`` is empty, any entry is out of range,
        or ``steps_per_rung < 1``.
    :return: One :class:`RungResult` per rung, in ``k_ladder`` order.
    """
    _validate_objective(objective)
    if not k_ladder:
        raise ValueError("k_ladder must be non-empty")
    pool_size = len(pci.candidates)
    out_of_range = [k for k in k_ladder if not 1 <= k <= pool_size]
    if out_of_range:
        raise ValueError(f"every k must satisfy 1 <= k <= {pool_size}, got {out_of_range}")
    if steps_per_rung < 1:
        raise ValueError(f"steps_per_rung must be at least 1, got {steps_per_rung}")

    if prompts_per_step is not None and prompts_per_step > pci.llm_sampler.n_pairs:
        import warnings

        warnings.warn(
            f"prompts_per_step ({prompts_per_step}) exceeds the prompt pool "
            f"({pci.llm_sampler.n_pairs}); clamping to pool size",
            stacklevel=2,
        )
        prompts_per_step = pci.llm_sampler.n_pairs
    schedule = PairSchedule(pci.llm_sampler.n_pairs, seed=seed) if prompts_per_step is not None else None
    results = []
    for k in k_ladder:
        pci.cand_sampler.k = k
        mean_nie = torch.tensor(float("nan"))
        for _ in range(steps_per_rung):
            pair_indices = (
                schedule.next(prompts_per_step) if schedule is not None and prompts_per_step is not None else None
            )
            mean_nie = junta_step(
                pci,
                optimizer,
                num_worlds,
                metric,
                objective=objective,
                batch_size=batch_size,
                pair_indices=pair_indices,
                chunk_size=chunk_size,
                clip_norm=clip_norm,
            )
        results.append(RungResult(k=k, mean_nie=mean_nie))
    return results


def _settled(
    overlaps: list[float],
    margins: list[float],
    ceiling: int,
    overlap_threshold: float,
    oscillation_tolerance: float,
) -> bool:
    """Same three conditions as :func:`~hydra.learning.junta.stage_should_end`
    (EMA of the overlap history clears ``overlap_threshold``, no recent dip
    below it by more than ``oscillation_tolerance``, and the separation
    margin hasn't shrunk over the same window), ported to work on plain
    per-step lists rather than ``JuntaLearner``'s own ``StepRecord`` history,
    since :func:`junta_anneal_adaptive` doesn't track the rest of what a
    ``StepRecord`` carries (subset-level scores, per-candidate draw counts)
    and building those just to drive this check would be a bigger rewrite
    than this trigger is worth on its own.
    """
    alpha = min(1.0, 3 / max(1, ceiling))
    span = max(2, round(1 / alpha))
    finite = [o for o in overlaps if o == o]  # drop the first step's nan
    if len(finite) < span:
        return False

    ema = finite[0]
    for value in finite[1:]:
        ema = alpha * value + (1 - alpha) * ema
    if ema < overlap_threshold or min(finite[-span:]) < overlap_threshold - oscillation_tolerance:
        return False

    window = margins[-span:]
    return not any(m != m for m in window) and window[-1] >= window[0]


def junta_anneal_adaptive(
    pci: PCI,
    optimizer: torch.optim.Optimizer,
    k_ladder: Sequence[int],
    num_worlds: int,
    metric: Callable[[torch.Tensor], torch.Tensor],
    *,
    objective: Objective = "nie",
    ceiling: int = 60,
    overlap_threshold: float = 0.9,
    oscillation_tolerance: float = 0.1,
    batch_size: int | None = None,
    prompts_per_step: int | None = None,
    chunk_size: int | None = None,
    clip_norm: float | None = None,
    seed: int | None = None,
) -> list[RungResult]:
    r"""Like :func:`junta_anneal`, but each rung ends as soon as its top-k set
    has settled, rather than after a fixed step count -- ``JuntaLearner``'s
    own stage-transition criterion (:func:`~hydra.learning.junta.stage_should_end`),
    reusing its pure building blocks (:func:`~hydra.learning.junta.jaccard_overlap`,
    :func:`~hydra.learning.junta.separation_margin`) directly rather than
    recomputing them a different way.

    A rung is settled when the Jaccard overlap of consecutive top-k sets has
    an EMA at or above ``overlap_threshold``, no recent step dipped more than
    ``oscillation_tolerance`` below that (so an oscillating set can't pass by
    averaging out), and the separation margin hasn't shrunk over the same
    window (so a set that went dormant rather than resolved doesn't read as
    settled). Never runs a rung past ``ceiling`` steps regardless.

    :param pci: As :func:`junta_anneal`'s.
    :param optimizer: As :func:`junta_step`'s.
    :param k_ladder: As :func:`junta_anneal`'s.
    :param num_worlds: As :func:`junta_step`'s, held fixed across rungs.
    :param metric: As :func:`junta_step`'s.
    :param objective: As :func:`junta_step`'s, held fixed across rungs.
    :param ceiling: Maximum steps any one rung runs, whether or not it settles.
    :param overlap_threshold: Minimum EMA overlap to count as settled.
    :param oscillation_tolerance: How far below ``overlap_threshold`` a single
        recent step may dip without disqualifying the EMA's reading.
    :param batch_size: As :func:`junta_step`'s, held fixed across rungs.
        Ignored once ``prompts_per_step`` is given.
    :param prompts_per_step: As :func:`junta_anneal`'s -- one
        :class:`PairSchedule` built over the whole ladder (not reset rung to
        rung), seeded from ``seed``.
    :param chunk_size: As :func:`junta_step`'s, held fixed across rungs.
    :param clip_norm: As :func:`junta_step`'s, held fixed across rungs.
    :param seed: As :func:`junta_anneal`'s.
    :raises ValueError: if ``k_ladder`` is empty, any entry is out of range,
        or ``ceiling < 1``.
    :return: One :class:`RungResult` per rung, in ``k_ladder`` order, each
        with ``steps_used`` set.
    """
    _validate_objective(objective)
    if not k_ladder:
        raise ValueError("k_ladder must be non-empty")
    pool_size = len(pci.candidates)
    out_of_range = [k for k in k_ladder if not 1 <= k <= pool_size]
    if out_of_range:
        raise ValueError(f"every k must satisfy 1 <= k <= {pool_size}, got {out_of_range}")
    if ceiling < 1:
        raise ValueError(f"ceiling must be at least 1, got {ceiling}")

    if prompts_per_step is not None and prompts_per_step > pci.llm_sampler.n_pairs:
        import warnings

        warnings.warn(
            f"prompts_per_step ({prompts_per_step}) exceeds the prompt pool "
            f"({pci.llm_sampler.n_pairs}); clamping to pool size",
            stacklevel=2,
        )
        prompts_per_step = pci.llm_sampler.n_pairs
    schedule = PairSchedule(pci.llm_sampler.n_pairs, seed=seed) if prompts_per_step is not None else None
    results = []
    for k in k_ladder:
        pci.cand_sampler.k = k
        window = max(k, min(10, pool_size))
        overlaps: list[float] = []
        margins: list[float] = []
        previous_top: list[int] | None = None
        mean_nie = torch.tensor(float("nan"))
        steps_used = 0
        for step in range(ceiling):
            pair_indices = (
                schedule.next(prompts_per_step) if schedule is not None and prompts_per_step is not None else None
            )
            mean_nie = junta_step(
                pci,
                optimizer,
                num_worlds,
                metric,
                objective=objective,
                batch_size=batch_size,
                pair_indices=pair_indices,
                chunk_size=chunk_size,
                clip_norm=clip_norm,
            )
            steps_used = step + 1
            current_top = pci.cand_sampler.logits.detach().argsort(descending=True)[:window].tolist()
            overlaps.append(jaccard_overlap(current_top, previous_top))
            margins.append(separation_margin(pci.cand_sampler.logits.detach(), k))
            previous_top = current_top
            if _settled(overlaps, margins, ceiling, overlap_threshold, oscillation_tolerance):
                break
        results.append(RungResult(k=k, mean_nie=mean_nie, steps_used=steps_used))
    return results

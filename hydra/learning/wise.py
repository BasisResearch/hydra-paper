"""Score candidates through the model, and train the candidate sampler.

:func:`score_paired` draws a :class:`~hydra.samplers.pairing.PairedCandidateSampler`
pair per candidate and scores both halves with a forward pass, by default under
``torch.no_grad()``. Use it for ranking and reporting.

:func:`junta_step` trains ``pci.cand_sampler.logits`` on an unforced
:meth:`~hydra.samplers.candidates.CausalCandidateSampler.sample` draw. A paired
draw forces a candidate in with a large additive bias, and the bias saturates
the top-k relaxation. The scores stay correct, but the gradient with respect to
the logit of the forced candidate is close to zero for every ``tau`` in a
20-fold range. Paired draws give no training signal for the candidates they
force.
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
    """Return the effect named by ``objective``, shape ``(n_worlds,)``, averaged over prompt pairs.

    ``"nie"`` and ``"pie"`` take one :class:`~hydra.utils.io.SampleResult`.
    ``"nie_plus_pie"`` and ``"nie_pie_bottleneck"`` take the
    ``(factual, alternative)`` pair from a ``base="both"`` call.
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
    r"""Draw one :math:`\Gamma_k(\cdot \mid i \in C)` / :math:`\Pi` pair per candidate and score both halves.

    Train ``pci.cand_sampler.logits`` with :func:`junta_step` (see the module
    docstring). ``enable_grad=True`` is for inspecting the gradient of the scores.

    :param pci: Runs the forward pass. ``paired_sampler.cand_sampler`` should be
        ``pci.cand_sampler``; this function does not check it.
    :param paired_sampler: Draws the pairs, with its own ``partner`` and ``bias``.
    :param draws: Pairs per candidate.
    :param candidates: The sites to score, one row each.
    :param metric: Reduces a ``(..., n_targets)`` logits tensor to ``(...)``,
        e.g. a logit difference. Passed to the estimand in
        :mod:`hydra.estimands.mediation`.
    :param enable_grad: Forwarded to both ``pci.sample()`` calls. ``pci.sample``
        refuses ``world_batch_size`` with ``enable_grad=True``; bound memory with
        ``batch_size`` in that case.
    :param world_batch_size: Maximum worlds per chunk, out of
        ``len(candidates) * draws``, as in ``pci.sample()``. Requires
        ``enable_grad=False``. ``None`` runs every world in one call.
    :param batch_size: Number of harvested prompt pairs each call scores, drawn
        at random per call. It bounds memory with or without ``enable_grad``.
    :param objective: ``"nie"`` (default), ``"pie"``, ``"nie_plus_pie"`` or
        ``"nie_pie_bottleneck"``. Sets the estimand and the ``base`` of
        ``pci.sample()``: ``"factual"``, ``"alternative"``, ``"both"`` and
        ``"both"``.
    :param drop_last: Forwarded to ``pci.sample()``. If ``batch_size`` does not
        divide the harvested pool, ``pci.sample`` raises; ``True`` drops the
        remainder, e.g. for a harvest that came up short of ``n_pairs``.
    :param pair_permutation: Pool order for the sweep. ``None`` draws a fresh
        one. Valid only if both ``world_batch_size`` and ``batch_size`` are set;
        ``pci.sample`` raises otherwise. Pass one permutation to several calls
        over disjoint candidate slices to score every slice on the same prompts.
    :raises ValueError: if ``objective`` is unknown.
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
    """Take one gradient step that maximizes the mean objective on an unforced draw from ``pci.cand_sampler``.

    The step calls ``pci.sample`` with ``reseed=False``. A caller running steps
    in a loop seeds pyro once beforehand.

    :param pci: Supplies the forward pass and the trained parameter
        (``pci.cand_sampler.logits``).
    :param optimizer: Constructed over ``pci.cand_sampler.logits`` or a superset.
        This function calls only ``zero_grad`` and ``step`` on it.
    :param num_worlds: Worlds drawn from ``pci.cand_sampler`` this step, over all
        chunks (see ``chunk_size``).
    :param metric: Reduces a ``(..., n_targets)`` logits tensor to ``(...)``.
    :param objective: ``"nie"`` (default), ``"pie"``, ``"nie_plus_pie"`` or
        ``"nie_pie_bottleneck"``. Sets the estimand and the ``base`` of
        ``pci.sample()``, as in :func:`score_paired`.
    :param batch_size: Number of harvested prompt pairs this step scores, drawn
        at random. Ignored if ``pair_indices`` is given. If both are ``None``,
        every step scores every pair.
    :param pair_indices: Prompt-pair indices that every chunk of this step
        scores, forwarded to ``pci.sample(pair_indices=...)``. Overrides
        ``batch_size``. :class:`PairSchedule` gives successive slices of shuffled
        passes through the pool; :func:`junta_anneal` and
        :func:`junta_anneal_adaptive` use it when given ``prompts_per_step``.
    :param chunk_size: Maximum worlds per forward/backward pass, between 1 and
        ``num_worlds``. The function scales the gradient of each chunk by
        ``chunk_worlds / num_worlds`` and sums them, giving the gradient of the
        mean over ``num_worlds``, then calls ``optimizer.step()`` once. Chunking
        changes which worlds pyro draws for a given seed. ``None`` runs every
        world in one pass.
    :param clip_norm: Clamps each gradient element to
        ``[-clip_norm, clip_norm]`` before ``optimizer.step()``, as
        ``pyro.optim.clipped_adam.ClippedAdam`` does. The name follows pyro; the
        operation is an element-wise clamp. ``None`` clips nothing.
    :raises ValueError: if ``objective`` is unknown or ``chunk_size`` is out of
        range.
    :return: The mean effect over the worlds of this step, detached, scalar.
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
    """Outcome of one rung of :func:`junta_anneal` or :func:`junta_anneal_adaptive`.

    :param k: Cardinality of the rung.
    :param mean_nie: Mean objective value at the last step of the rung,
        detached. NIE unless the ladder ran with another ``objective``.
    :param steps_used: Steps the rung ran. Set by :func:`junta_anneal_adaptive`;
        ``None`` from :func:`junta_anneal`, whose rungs all run
        ``steps_per_rung`` steps.
    """

    k: int
    mean_nie: torch.Tensor
    steps_used: int | None = None


class PairSchedule:
    """Successive slices of shuffled passes through the pool of prompt pairs.

    Each pass visits every pair once. The schedule draws from its own
    :class:`torch.Generator`, seeded by ``seed`` and independent of the global RNG.

    :param n_pairs: Pool size.
    :param seed: Seed of the generator. ``None`` draws one at random.
    """

    def __init__(self, n_pairs: int, seed: int | None = None) -> None:
        self._n_pairs = n_pairs
        self._rng = torch.Generator()
        self._rng.manual_seed(seed if seed is not None else random.getrandbits(63))
        self._pending: list[int] = []

    def next(self, count: int) -> list[int]:
        """Return ``count`` distinct pair indices, starting a fresh shuffle when the current pass runs out.

        :raises ValueError: if ``count`` exceeds ``n_pairs``.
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
    """Run :func:`junta_step` for ``steps_per_rung`` steps at each cardinality in ``k_ladder``, in order.

    Every rung runs the same number of steps. :func:`junta_anneal_adaptive` ends
    a rung once its top-k set settles.

    :param pci: Supplies the forward pass and the trained parameter
        (``pci.cand_sampler.logits``). The function sets ``pci.cand_sampler.k``
        in place for each rung and leaves it at ``k_ladder[-1]``.
    :param optimizer: As for :func:`junta_step`.
    :param k_ladder: Cardinalities to run through, in order. Non-empty; each
        entry must satisfy ``1 <= k <= len(pci.candidates)``.
    :param steps_per_rung: Gradient steps per cardinality, ``>= 1``.
    :param num_worlds: As for :func:`junta_step`, the same for every rung.
    :param metric: As for :func:`junta_step`.
    :param objective: As for :func:`junta_step`, the same for every rung.
    :param batch_size: As for :func:`junta_step`, the same for every rung.
        Ignored if ``prompts_per_step`` is given.
    :param prompts_per_step: Prompt pairs per step, taken from one
        :class:`PairSchedule` over ``pci.llm_sampler.n_pairs`` and passed to
        :func:`junta_step` as ``pair_indices``. Clamped to the pool size with a
        warning. ``None`` leaves the choice to ``batch_size``.
    :param chunk_size: As for :func:`junta_step`, the same for every rung.
    :param clip_norm: As for :func:`junta_step`, the same for every rung.
    :param seed: Seed of the :class:`PairSchedule`; ignored without
        ``prompts_per_step``. Pyro's global RNG needs its own seed (see
        :func:`junta_step`).
    :raises ValueError: if ``k_ladder`` is empty, any entry is out of range,
        ``steps_per_rung < 1``, or ``objective`` is unknown.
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
    """Apply the three tests of :func:`~hydra.learning.junta.stage_should_end` to per-step overlaps and margins.

    The EMA of ``overlaps`` must reach ``overlap_threshold``, no recent overlap
    may fall more than ``oscillation_tolerance`` below it, and the margin must not
    shrink over the same window.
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
    """Run the ladder of :func:`junta_anneal`, ending each rung once its top-k set settles.

    The criterion is that of :func:`~hydra.learning.junta.stage_should_end`. A
    rung settles when the EMA of the Jaccard overlap
    (:func:`~hydra.learning.junta.jaccard_overlap`) between consecutive top-k sets
    reaches ``overlap_threshold``, no recent step falls more than
    ``oscillation_tolerance`` below it, and the separation margin
    (:func:`~hydra.learning.junta.separation_margin`) has not shrunk over the same
    window. No rung runs more than ``ceiling`` steps.

    :param pci: As for :func:`junta_anneal`.
    :param optimizer: As for :func:`junta_step`.
    :param k_ladder: As for :func:`junta_anneal`.
    :param num_worlds: As for :func:`junta_step`, the same for every rung.
    :param metric: As for :func:`junta_step`.
    :param objective: As for :func:`junta_step`, the same for every rung.
    :param ceiling: Maximum steps per rung.
    :param overlap_threshold: Minimum EMA of the overlap for a settled rung.
    :param oscillation_tolerance: Largest drop of a recent step below
        ``overlap_threshold`` that a settled rung allows.
    :param batch_size: As for :func:`junta_step`, the same for every rung.
        Ignored if ``prompts_per_step`` is given.
    :param prompts_per_step: As for :func:`junta_anneal`. One
        :class:`PairSchedule` serves the whole ladder.
    :param chunk_size: As for :func:`junta_step`, the same for every rung.
    :param clip_norm: As for :func:`junta_step`, the same for every rung.
    :param seed: As for :func:`junta_anneal`.
    :raises ValueError: if ``k_ladder`` is empty, any entry is out of range,
        ``ceiling < 1``, or ``objective`` is unknown.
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

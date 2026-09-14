"""Natural and pure indirect effects for a candidate pool, at any cardinality.

Whatever was pinned when the ``SampleResult`` was drawn is already in its
target logits, so these effects are conditioned on it. ``EffectSample`` records
which witnesses those were.

Each world's value is the effect of intervening on its whole active set at
once, the multivariate-mediator NIE. A world holding one candidate gives the
familiar per-candidate effect.

Both functions are pure over an already-sampled
:class:`~hydra.utils.io.SampleResult` and a cached baseline:
``metric(patched) - metric(baseline)``. Draw the ``SampleResult`` yourself,
e.g. ``pci.sample(n_worlds=..., world_batch_size=..., base="both")``, then
pass its factual half to :func:`natural_indirect_effect` and its alternative
half to :func:`pure_indirect_effect`. One draw feeding both is what makes the
two estimands comparable on the same worlds.
"""

import dataclasses
from collections.abc import Callable, Mapping

import torch

from hydra.utils.io import SampleResult

__all__ = [
    "natural_indirect_effect",
    "pure_indirect_effect",
    "nie_plus_pie",
    "soft_min",
    "nie_pie_bottleneck",
    "EffectSample",
    "CausalImpact",
    "absolute_difference_impact",
    "pci_causal_impact",
]


@dataclasses.dataclass(frozen=True, eq=False)
class EffectSample:
    """The full, un-grouped result of :func:`natural_indirect_effect`/
    :func:`pure_indirect_effect`: one row per world drawn, no gaps.

    :param candidate_names: The pool, in order. The column key for ``active``.
    :param active: ``(n_worlds, n_candidates)`` bool, true where that candidate
        was intervened on in that world. Rows sum to ``k`` when the draw came
        from a fixed-``k`` sampler. Bool because this is a label: the
        indicators it comes from carry a straight-through gradient, and
        keeping that here would pin the graph to the record.
    :param pair_indices: ``(n_worlds, batch_size)``. Which of the underlying
        ``SampleResult``'s pairs produced each entry of ``values``, one row per
        world whether the ``SampleResult`` used one shared subsample (broadcast
        out to every world here) or a per-world one.
    :param values: ``(n_worlds, batch_size)``. ``metric(patched) -
        metric(baseline)``, signed per estimand (see
        :func:`natural_indirect_effect` and :func:`pure_indirect_effect`).
    :param witness_names: The witness pool, in order. The column key for
        ``witness_active``. Empty for a query configured without witnesses.
    :param witness_active: ``(n_worlds, n_witnesses)`` bool, true where that
        witness was pinned to its own value in that world. Same shape and same
        reading as ``active``, since it answers the same question about a
        different pool.

    A world's value is the effect of intervening on its whole active set with
    that world's witnesses pinned, the multivariate-mediator NIE conditioned
    on them. Pin nothing and it is the plain one.

    At ``k=1`` the active set is a singleton and the value is the familiar
    per-candidate effect. Above ``k=1`` the number belongs to the set, and
    nothing in it says which member earned it, so a caller wanting
    per-candidate figures attributes across each set's members itself.
    """

    candidate_names: list[str]
    active: torch.Tensor
    pair_indices: torch.Tensor
    values: torch.Tensor
    witness_names: list[str] = dataclasses.field(default_factory=list)
    witness_active: torch.Tensor = dataclasses.field(default_factory=lambda: torch.zeros(0, 0, dtype=torch.bool))


def _active_matrix(indicators: Mapping[str, torch.Tensor], n_worlds: int) -> tuple[list[str], torch.Tensor]:
    """Membership per world, straight off an indicator mapping.

    Dict insertion order matches the sampler that built the masks, so for
    candidates it is ``pci.candidates``. The indicators are already one 0/1
    column per site at any ``k``, and this only stacks them. An empty pool
    gives an ``(n_worlds, 0)`` matrix, which indexes and sums like any other.
    """
    names = list(indicators)
    if not names:
        return names, torch.zeros(n_worlds, 0, dtype=torch.bool)
    stacked = torch.stack([indicators[name] for name in names], dim=-1)
    return names, stacked.detach().bool()


def _pair_indices_for(pair_indices: object, n_worlds: int, n_pairs: int, device: torch.device) -> torch.Tensor:
    """Resolve a ``SampleResult.pair_indices`` field to ``(n_worlds, n_pairs)``.

    It arrives in three shapes: ``None`` (the whole pool), 1D (one shared
    subsample, what an unchunked ``sample()`` gives) or 2D (one subsample per
    world, what ``concat()`` gives). Selecting a candidate's rows means
    masking with a length-``n_worlds`` column, so all three have to end up
    with ``n_worlds`` on the leading axis. Built on the caller's own tensor's
    device: one field's mask has to apply to another field's rows.
    """
    if pair_indices is None:
        return torch.arange(n_pairs, device=device).unsqueeze(0).expand(n_worlds, -1)
    arr = (pair_indices if isinstance(pair_indices, torch.Tensor) else torch.tensor(pair_indices)).to(device)
    return arr.unsqueeze(0).expand(n_worlds, -1) if arr.ndim == 1 else arr


def _sampled_effect(
    result: SampleResult,
    baseline_target_logits: torch.Tensor,
    metric: Callable[[torch.Tensor], torch.Tensor],
    sign: float,
) -> EffectSample:
    """Shared body of :func:`natural_indirect_effect` and
    :func:`pure_indirect_effect`, both ``sign * (metric(patched) -
    metric(baseline))``. The caller picks the baseline, ``sign`` picks which
    term comes first."""
    patched = metric(result.target_logits)
    n_worlds, n_pairs = patched.shape
    pair_indices = _pair_indices_for(result.pair_indices, n_worlds, n_pairs, patched.device)
    baseline = metric(baseline_target_logits)[pair_indices]
    names, active = _active_matrix(result.candidate_indicators, n_worlds)
    witness_names, witness_active = _active_matrix(result.witness_indicators, n_worlds)
    return EffectSample(
        candidate_names=names,
        active=active,
        pair_indices=pair_indices,
        values=sign * (patched - baseline),
        witness_names=witness_names,
        witness_active=witness_active,
    )


def natural_indirect_effect(
    result: SampleResult, clean_baseline_target_logits: torch.Tensor, metric: Callable[[torch.Tensor], torch.Tensor]
) -> EffectSample:
    """``NIE_c = metric(Y(i_s)) - metric(Y(i_s, M_c <- alternative))``.

    Pearl's natural indirect effect, the ``NIE`` half of the decomposition
    ``TE = NDE + NIE``. It holds every direct pathway at the treatment level
    throughout, and moves candidate ``c`` alone from its control-level (clean)
    value to its treatment-level (alternative) value.

    :param result: A ``base="factual"`` (or ``base="both"``'s factual half)
        sampling result. The active set is forced to its alternative value and
        run on ``i_s``. Any ``k`` is fine.
    :param clean_baseline_target_logits: The whole pool's unpatched ``i_s``
        target-token logits, ``(n_pairs, n_targets)``, e.g.
        ``pci.llm_sampler.clean()["target_logits"]``, which ``harvest()``
        already cached.
    :param metric: Reduces a ``(..., n_targets)`` tensor to ``(...)``, e.g.
        ``lambda t: t[..., 0] - t[..., 1]`` for a two-target logit-diff.
        Applied identically to ``result.target_logits`` and to
        ``clean_baseline_target_logits``.
    """
    return _sampled_effect(result, clean_baseline_target_logits, metric, sign=-1.0)


def pure_indirect_effect(
    result: SampleResult,
    alternative_baseline_target_logits: torch.Tensor,
    metric: Callable[[torch.Tensor], torch.Tensor],
) -> EffectSample:
    """``PIE_c = metric(Y(i_n, M_c <- clean)) - metric(Y(i_n))``: Robins &
    Greenland's pure indirect effect (direct pathways held at the control
    level, mediator switched from its control-level to its treatment-level
    value).

    :param result: A ``base="alternative"`` (or ``base="both"``'s
        alternative half) sampling result. The active set is forced to its
        clean value and run on ``i_n``. Any ``k`` is fine.
    :param alternative_baseline_target_logits: The whole pool's unpatched
        ``i_n`` target-token logits, ``(n_pairs, n_targets)``, e.g.
        ``pci.llm_sampler.alternative()["target_logits"]``, cached the same way
        as the NIE baseline above.
    :param metric: Reduces a ``(..., n_targets)`` tensor to ``(...)``.
    """
    return _sampled_effect(result, alternative_baseline_target_logits, metric, sign=1.0)


def nie_plus_pie(
    factual: SampleResult,
    alternative: SampleResult,
    clean_baseline_target_logits: torch.Tensor,
    alternative_baseline_target_logits: torch.Tensor,
    metric: Callable[[torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    """``NIE_c + PIE_c``, per world, on a shared ``base="both"`` draw.

    ``factual``/``alternative`` must come from one ``pci.sample(..., base="both")``
    call so both terms are read on the same worlds (same active sets, same
    pairs). See :func:`natural_indirect_effect` and :func:`pure_indirect_effect`.
    """
    nie = natural_indirect_effect(factual, clean_baseline_target_logits, metric).values.mean(dim=-1)
    pie = pure_indirect_effect(alternative, alternative_baseline_target_logits, metric).values.mean(dim=-1)
    return nie + pie


def soft_min(a: torch.Tensor, b: torch.Tensor, tau: float) -> torch.Tensor:
    r"""Differentiable approximation to elementwise ``min(a, b)``:

        :math:`-\tau \log(e^{-a/\tau} + e^{-b/\tau})`

    computed via ``logsumexp`` for numerical stability rather than the naive
    formula (which overflows for small ``tau`` or large ``|a|``/``|b|``).

    As ``tau -> 0`` this converges to the hard minimum: whichever of ``a``,
    ``b`` is smaller dominates completely, and gradient flows only through
    that one (a hard `min`'s usual behavior -- the other input sees zero
    gradient at that point, not because it doesn't matter, but because an
    infinitesimal change to it doesn't change which one is smaller). As
    ``tau -> infinity``, ``soft_min(a, b, tau) -> (a + b) / 2 - tau * log(2)``:
    the ``(a + b) / 2`` term is ``nie_plus_pie`` rescaled, and the ``-tau *
    log(2)`` term is the same additive constant for every ``(a, b)`` pair, so
    it never changes the ranking across candidates -- only the two limits'
    behavior in between actually differs from an additive combination. A
    finite ``tau`` interpolates between "both must be large" (small ``tau``)
    and "the two trade off, matching a sum" (large ``tau``).

    :param a: Same shape as ``b``.
    :param b: Same shape as ``a``.
    :param tau: Temperature, must be positive. Small values approach a hard
        AND; large values approach an average.
    :raises ValueError: if ``tau`` is not positive.
    """
    if tau <= 0:
        raise ValueError(f"tau must be positive, got {tau}")
    return -tau * torch.logsumexp(torch.stack([-a / tau, -b / tau], dim=0), dim=0)


def nie_pie_bottleneck(
    factual: SampleResult,
    alternative: SampleResult,
    clean_baseline_target_logits: torch.Tensor,
    alternative_baseline_target_logits: torch.Tensor,
    metric: Callable[[torch.Tensor], torch.Tensor],
    tau: float = 1.0,
) -> torch.Tensor:
    """``soft_min(NIE_c, PIE_c, tau)``, per world, on a shared ``base="both"``
    draw -- same inputs as :func:`nie_plus_pie`, a different combination.

    ``nie_plus_pie`` trades the two terms off (a large NIE compensates for a
    small PIE); this instead scores a candidate by whichever of "removing it
    hurts" (NIE) and "restoring it elsewhere helps" (PIE) is *weaker*, closer
    to actual causality's requirement that a genuine explanation be both
    necessary and sufficient rather than good on average. Both terms are
    signed effects already, not distances from an observed outcome (unlike
    :func:`absolute_difference_impact`), so a candidate with no true effect
    scores near zero regardless of how noisy its draws are -- there is no
    ``abs()``/``**2`` fold to turn per-draw noise into apparent signal.

    ``soft_min`` is applied per world *before* averaging over pairs, not
    after: it is nonlinear, so the two orders disagree in general (the same
    reasoning as :func:`pci_causal_impact`'s own docstring). This requires
    ``factual``/``alternative``'s NIE and PIE values to share a pair axis,
    which one shared ``base="both"`` draw already guarantees (see
    :func:`nie_plus_pie`).

    :param tau: Forwarded to :func:`soft_min`.
    """
    nie = natural_indirect_effect(factual, clean_baseline_target_logits, metric).values
    pie = pure_indirect_effect(alternative, alternative_baseline_target_logits, metric).values
    return soft_min(nie, pie, tau).mean(dim=-1)


CausalImpact = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]
r"""``ci(y^s, y^n, y*) -> score``, elementwise over identically-shaped tensors.

Urbaniak et al. (2026), Definition 19: an arbitrary
measurable function of the sufficiency world's outcome :math:`Y^s`, the
necessity world's :math:`Y^n`, and the factual outcome :math:`y^\star`, whose
expectation :math:`\mathbb{E}[\mathrm{ci}(Y^s, Y^n, y^\star)]` is that
paper's attribution score. Definition 18 builds :math:`Y^s`/:math:`Y^n` off one drawn
suspect/witness configuration :math:`(\mathbf C, \mathbf T)` and one
background draw :math:`u_b`:

    :math:`Y^s = Y(\mathrm{do}(\mathbf C = \mathbf s^\star, \mathbf T = \mathbf w^\star); u_b)`
    (restore the candidates to their factual values, witnesses held factual);

    :math:`Y^n = Y(\mathrm{do}(\mathbf C = \mathbf c', \mathbf T = \mathbf w^\star); u_b)`
    (candidates moved to an alternative value, witnesses still held).
"""


def absolute_difference_impact(y_s: torch.Tensor, y_n: torch.Tensor, y_star: torch.Tensor) -> torch.Tensor:
    r"""Urbaniak et al. (2026), Example 21 (Absolute Difference Impact Score):

        :math:`\mathrm{ci}(y^s, y^n, y^\star) = |y^n - y^\star| - |y^s - y^\star|`

    Impact grows with the necessity world's distance from the factual
    outcome and shrinks with the sufficiency world's.
    """
    return (y_n - y_star).abs() - (y_s - y_star).abs()


def pci_causal_impact(
    factual: SampleResult,
    alternative: SampleResult,
    clean_baseline_target_logits: torch.Tensor,
    metric: Callable[[torch.Tensor], torch.Tensor],
    ci: CausalImpact = absolute_difference_impact,
) -> torch.Tensor:
    r"""Urbaniak et al. (2026)'s expected causal impact (Definition 19),
    evaluated per world on a
    shared ``base="both"`` draw, for one candidate set at one background.

    That paper's Definition 18 picks a *single* background :math:`u_b`,
    either the factual draw :math:`u` or the alternative draw :math:`u'`; on a
    deterministic forward pass (Section 2 of the ICLR draft: "the weights are
    frozen ... so the prompt is the only thing varying"), restoring the
    candidates to their own factual values under :math:`\mathrm{do}(\cdot)`
    changes nothing, so whichever half of :math:`(Y^s, Y^n)` shares its
    background with the factual world collapses to a constant (:math:`y^\star`
    under :math:`u_b = u`, or the alternative outcome :math:`y'` under
    :math:`u_b = u'`). A single-background evaluation on this codebase's
    models is therefore degenerate in one argument.

    This function instead pairs the two *non-degenerate* halves, one from
    each background, matching :func:`nie_plus_pie`'s existing "which world"
    plumbing rather than the paper's single-:math:`u_b` construction:

        :math:`Y^n = Y(a, \mathbf M \leftarrow a')`, the candidate patched away
        from its factual value (``factual``, as in
        :func:`natural_indirect_effect`);

        :math:`Y^s = Y(a', \mathbf M \leftarrow a)`, the candidate restored to
        its factual value under the alternative prompt (``alternative``, as
        in :func:`pure_indirect_effect`).

    Both are then read against the *single* factual outcome :math:`y^\star`
    (unlike :func:`nie_plus_pie`, which scores its NIE half against
    :math:`y^\star` and its PIE half against the alternative outcome
    :math:`y'`, then adds the two). ``ci`` is applied on every ``(world,
    pair)`` cell before the pair axis is averaged out, since a nonlinear
    ``ci`` (e.g. :func:`absolute_difference_impact`) does not commute with
    that average, and Definition 19's expectation is over draws, not over an
    already-averaged summary of them.

    :param factual: A ``base="both"`` (or plain ``base="factual"``) sampling
        result: the necessity world :math:`Y^n`. Read the same way as
        :func:`natural_indirect_effect`'s ``result``.
    :param alternative: The matching ``base="both"`` alternative half (or a
        plain ``base="alternative"`` result): the sufficiency world
        :math:`Y^s`. Read the same way as :func:`pure_indirect_effect`'s
        ``result``.
    :param clean_baseline_target_logits: The whole pool's unpatched ``i_s``
        target-token logits: :math:`y^\star`, shared by both worlds.
    :param metric: Reduces a ``(..., n_targets)`` tensor to ``(...)``.
    :param ci: The impact kernel; :func:`absolute_difference_impact` by
        default.
    :return: ``(n_worlds,)``, one score per world.
    """
    y_n = metric(factual.target_logits)
    y_s = metric(alternative.target_logits)
    n_worlds, n_pairs = y_n.shape
    pair_indices = _pair_indices_for(factual.pair_indices, n_worlds, n_pairs, y_n.device)
    y_star = metric(clean_baseline_target_logits)[pair_indices]
    return ci(y_s, y_n, y_star).mean(dim=-1)

# HUMAN-REFACTORED-AND-APPROVED rfl-urbaniak 20335b03: future changes need to be made in small steps, and each needs to be approved by a human
"""Natural and pure indirect effects of candidate sets, and scores built from them.

These functions do not run the model. They take a
:class:`~hydra.utils.io.SampleResult` that ``pci.sample`` already produced, and
compare each world's output with the unpatched model's output on the same
prompt pair.

A world patches its candidates together, so its effect belongs to the whole
set. If a world patches a single candidate, the effect is that candidate's
alone. Witnesses the world held stay held, so the effect is measured with them
fixed.

Draw once with ``pci.sample(..., base="both")`` and pass the factual half to
:func:`natural_indirect_effect` and the alternative half to
:func:`pure_indirect_effect`, so both are read on the same worlds.
"""

import dataclasses
from collections.abc import Callable, Mapping

import torch

from hydra.utils.io import SampleResult

__all__ = [
    "logit_difference",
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


def logit_difference(target_logits: torch.Tensor) -> torch.Tensor:
    """The correct answer's logit minus the wrong answer's: target 0 minus target 1.

    The default ``metric`` of every estimand here. On IOI, target 0 is the
    indirect object ("Lauren") and target 1 the subject ("Amber").
    """
    return target_logits[..., 0] - target_logits[..., 1]


@dataclasses.dataclass(frozen=True, eq=False)
class EffectSample:
    """The effects that :func:`natural_indirect_effect` or :func:`pure_indirect_effect` measured,
    with their sources.

    ``values[i, j]`` is the effect in world ``i`` on prompt pair ``j``. The other
    fields record what world ``i`` patched (``active``), what it held
    (``witness_active``) and which prompt pair each column is (``pair_indices``).
    With them a caller can, for example, average the effect over every world that
    patched a given head.

    :param candidate_names: The candidate sites. Column ``c`` of ``active`` is
        ``candidate_names[c]``.
    :param active: A bool tensor of shape ``(n_worlds, n_candidates)``. Entry
        ``[i, c]`` is true if world ``i`` patched candidate ``c``. It carries no
        gradient.
    :param pair_indices: An int tensor of shape ``(n_worlds, batch_size)``. Entry
        ``[i, j]`` is the prompt pair behind ``values[i, j]``.
    :param values: A tensor of shape ``(n_worlds, batch_size)``. Entry ``[i, j]``
        is the effect in world ``i`` on that pair, signed as NIE or PIE defines it.
    :param witness_names: The witness sites. Column ``w`` of ``witness_active`` is
        ``witness_names[w]``. Empty if there are no witnesses.
    :param witness_active: A bool tensor of shape ``(n_worlds, n_witnesses)``.
        Entry ``[i, w]`` is true if world ``i`` held witness ``w`` at its own value.

    When a world patches several candidates, its value belongs to the whole set.
    Nothing here splits it among the members.
    """

    candidate_names: list[str]
    active: torch.Tensor
    pair_indices: torch.Tensor
    values: torch.Tensor
    witness_names: list[str] = dataclasses.field(default_factory=list)
    witness_active: torch.Tensor = dataclasses.field(default_factory=lambda: torch.zeros(0, 0, dtype=torch.bool))


def _active_matrix(indicators: Mapping[str, torch.Tensor], n_worlds: int) -> tuple[list[str], torch.Tensor]:
    """Turn per-site masks into one table of which sites each world used.

    ``indicators`` maps each site to a 0/1 tensor with one entry per world, as
    in ``SampleResult.candidate_indicators``. The result is the list of sites and
    a bool tensor of shape ``(n_worlds, n_sites)``, where entry ``[i, s]`` is
    true if world ``i`` used site ``s``. Columns follow the mapping's order. With
    no sites, the tensor has shape ``(n_worlds, 0)``.

    Three worlds: world 0 patches heads h1 and h2, world 1 patches h2, world 2
    patches h3.

    >>> masks = {"h1": torch.tensor([1.0, 0, 0]), "h2": torch.tensor([1.0, 1, 0]), "h3": torch.tensor([0.0, 0, 1])}
    >>> names, active = _active_matrix(masks, 3)
    >>> names
    ['h1', 'h2', 'h3']
    >>> active.tolist()
    [[True, True, False], [False, True, False], [False, False, True]]
    """
    names = list(indicators)
    if not names:
        return names, torch.zeros(n_worlds, 0, dtype=torch.bool)
    stacked = torch.stack([indicators[name] for name in names], dim=-1)
    return names, stacked.detach().bool()


def _pair_indices_for(pair_indices: object, n_worlds: int, n_pairs: int, device: torch.device) -> torch.Tensor:
    """Return which prompt pair each world scored, one row per world.

    A :class:`~hydra.utils.io.SampleResult` records its prompt pairs in one of
    three forms. ``None`` means every world scored all pairs. A 1-D list or
    tensor means every world scored the same subset. A 2-D tensor gives each world its own subset,
    as chunked sampling does. This returns all three as a tensor of shape
    ``(n_worlds, n_pairs)`` on ``device``, so that row ``i`` lists world ``i``'s
    pairs.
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
    """Compute the effect in every world on every prompt pair; the shared code of NIE and PIE.

    For world ``i`` and pair ``j`` it takes the metric of the patched run, subtracts
    the metric of the unpatched run on the same pair (``baseline_target_logits``),
    and multiplies by ``sign``. NIE passes ``sign=-1``, so a drop counts as
    positive; PIE passes ``sign=1``. The result also records what each world
    patched and held; see :class:`EffectSample`.
    """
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
    result: SampleResult,
    clean_baseline_target_logits: torch.Tensor,
    metric: Callable[[torch.Tensor], torch.Tensor] = logit_difference,
) -> EffectSample:
    """Measure how much patching each world's candidates lowers the metric on the clean prompt.

    For each world and prompt pair, this compares two runs of the clean prompt:
    one unpatched, and one where the world's candidates take the values they had
    on the alternative prompt. It returns the unpatched metric minus the patched
    metric. A large positive value means the candidates carry information the
    model needs on the clean prompt. Pearl calls this the natural indirect effect
    (NIE), the second term of ``total effect = NDE + NIE``.

    Example: on IOI the metric is the logit of "Lauren" minus the logit of
    "Amber". If the clean run scores 6.1 and the patched run 1.4, the NIE is 4.7.

    :param result: The patched runs. Pass a ``base="factual"`` result, or the
        factual half of a ``base="both"`` result.
    :param clean_baseline_target_logits: The target logits of the unpatched clean
        run on every pair, with shape ``(n_pairs, n_targets)``.
        ``pci.llm_sampler.clean()["target_logits"]`` holds them.
    :param metric: A function that maps target logits of shape
        ``(..., n_targets)`` to one number each. The default,
        :func:`logit_difference`, is correct minus wrong.
    :returns: An :class:`EffectSample` whose ``values`` hold the NIE for each
        world and pair.
    """
    return _sampled_effect(result, clean_baseline_target_logits, metric, sign=-1.0)


def pure_indirect_effect(
    result: SampleResult,
    alternative_baseline_target_logits: torch.Tensor,
    metric: Callable[[torch.Tensor], torch.Tensor] = logit_difference,
) -> EffectSample:
    """Pure indirect effect: ``metric(Y(i_n, M_c <- clean)) - metric(Y(i_n))``.

    How much the alternative run's metric rises when the candidates in ``M_c``
    take their values from the clean prompt (Robins and Greenland's PIE).

    :param result: A ``base="alternative"`` result, or the alternative half of
        ``base="both"``.
    :param alternative_baseline_target_logits: ``(n_pairs, n_targets)``, the
        unpatched alternative run's target logits, e.g.
        ``pci.llm_sampler.alternative()["target_logits"]``.
    :param metric: As in :func:`natural_indirect_effect`.
    """
    return _sampled_effect(result, alternative_baseline_target_logits, metric, sign=1.0)


def nie_plus_pie(
    factual: SampleResult,
    alternative: SampleResult,
    clean_baseline_target_logits: torch.Tensor,
    alternative_baseline_target_logits: torch.Tensor,
    metric: Callable[[torch.Tensor], torch.Tensor] = logit_difference,
) -> torch.Tensor:
    """``NIE + PIE`` per world, each averaged over prompt pairs.

    ``factual`` and ``alternative`` must be the two halves of one
    ``pci.sample(..., base="both")`` call, so both terms use the same worlds and pairs.
    """
    nie = natural_indirect_effect(factual, clean_baseline_target_logits, metric).values.mean(dim=-1)
    pie = pure_indirect_effect(alternative, alternative_baseline_target_logits, metric).values.mean(dim=-1)
    return nie + pie


def soft_min(a: torch.Tensor, b: torch.Tensor, tau: float) -> torch.Tensor:
    r"""Smooth elementwise ``min(a, b)``: :math:`-\tau \log(e^{-a/\tau} + e^{-b/\tau})`, via ``logsumexp``.

    As ``tau`` goes to 0 it approaches ``min(a, b)``. As ``tau`` grows it
    approaches ``(a + b) / 2 - tau * log(2)``, which ranks like the sum.

    :param a: Same shape as ``b``.
    :param b: Same shape as ``a``.
    :param tau: Temperature, positive.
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
    metric: Callable[[torch.Tensor], torch.Tensor] = logit_difference,
    tau: float = 1.0,
) -> torch.Tensor:
    """``soft_min(NIE, PIE, tau)`` per world, averaged over prompt pairs: the AND objective.

    A candidate set scores high only if both its NIE (patching it breaks the clean
    run) and its PIE (restoring it fixes the alternative run) are high. In
    :func:`nie_plus_pie` a large term can make up for a small one. The soft
    minimum is taken per pair before averaging. Inputs as in :func:`nie_plus_pie`.

    :param tau: Passed to :func:`soft_min`.
    """
    nie = natural_indirect_effect(factual, clean_baseline_target_logits, metric).values
    pie = pure_indirect_effect(alternative, alternative_baseline_target_logits, metric).values
    return soft_min(nie, pie, tau).mean(dim=-1)


CausalImpact = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]
r"""A causal-impact kernel ``ci(y_s, y_n, y_star)``, elementwise over tensors of one shape.

Urbaniak et al. (2026), Definition 19: the score is
:math:`\mathbb{E}[\mathrm{ci}(Y^s, Y^n, y^\star)]`, where :math:`Y^s` restores the
candidates to their factual values, :math:`Y^n` moves them to alternative values
(both with witnesses held factual), and :math:`y^\star` is the factual outcome
(Definition 18).
"""


def absolute_difference_impact(y_s: torch.Tensor, y_n: torch.Tensor, y_star: torch.Tensor) -> torch.Tensor:
    r"""Urbaniak et al. (2026), Example 21: :math:`|y^n - y^\star| - |y^s - y^\star|`.

    High when moving the candidates changes the outcome and restoring them keeps it.
    """
    return (y_n - y_star).abs() - (y_s - y_star).abs()


def pci_causal_impact(
    factual: SampleResult,
    alternative: SampleResult,
    clean_baseline_target_logits: torch.Tensor,
    metric: Callable[[torch.Tensor], torch.Tensor] = logit_difference,
    ci: CausalImpact = absolute_difference_impact,
) -> torch.Tensor:
    r"""Urbaniak et al. (2026)'s expected causal impact (Definition 19), per world, on a ``base="both"`` draw.

    The paper builds :math:`Y^s` and :math:`Y^n` on one background. With frozen
    weights, one of them then equals a baseline outcome and carries no
    information. This takes one from each background instead:

    - :math:`Y^n`: the clean prompt with the candidates patched to alternative
      values (``factual``, as in :func:`natural_indirect_effect`);
    - :math:`Y^s`: the alternative prompt with the candidates restored to clean
      values (``alternative``, as in :func:`pure_indirect_effect`).

    Both are read against the clean outcome :math:`y^\star`. ``ci`` is applied per
    prompt pair before averaging, since it is nonlinear.

    :param factual: The factual half of a ``base="both"`` draw: :math:`Y^n`.
    :param alternative: The alternative half: :math:`Y^s`.
    :param clean_baseline_target_logits: ``(n_pairs, n_targets)``, the unpatched
        clean run's target logits: :math:`y^\star`.
    :param metric: As in :func:`natural_indirect_effect`.
    :param ci: The impact kernel.
    :returns: ``(n_worlds,)``, one score per world.
    """
    y_n = metric(factual.target_logits)
    y_s = metric(alternative.target_logits)
    n_worlds, n_pairs = y_n.shape
    pair_indices = _pair_indices_for(factual.pair_indices, n_worlds, n_pairs, y_n.device)
    y_star = metric(clean_baseline_target_logits)[pair_indices]
    return ci(y_s, y_n, y_star).mean(dim=-1)

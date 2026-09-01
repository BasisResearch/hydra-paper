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

__all__ = ["natural_indirect_effect", "pure_indirect_effect", "nie_plus_pie", "EffectSample"]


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

    # pair_indices arrives in three shapes: None (the whole pool), 1D (one
    # shared subsample, what an unchunked sample() gives) or 2D (one subsample
    # per world, what concat() gives). Selecting a candidate's rows means
    # masking with a length-n_worlds column, so all three have to end up with
    # n_worlds on the leading axis. Everything is built on patched's device:
    # one field's mask has to apply to another field's rows.
    device = patched.device
    if result.pair_indices is None:
        pair_indices = torch.arange(n_pairs, device=device).unsqueeze(0).expand(n_worlds, -1)
    else:
        arr = (
            result.pair_indices if isinstance(result.pair_indices, torch.Tensor) else torch.tensor(result.pair_indices)
        ).to(device)
        pair_indices = arr.unsqueeze(0).expand(n_worlds, -1) if arr.ndim == 1 else arr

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

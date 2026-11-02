"""Tests for :func:`hydra.evaluation.nie_witness_scorer.gradient_readout_scores` and ``training_readout_scores``.

The final Adam-trained logit hides a candidate whose effect shows on only a few
steps: Adam's RMS normalization treats a steady small gradient like a large,
mostly-zero one. The raw per-step gradient sum lets one spike outrank steady
support. The fixtures reproduce both at hand-checkable scale, after two cells
in real training data (Qwen sva L0.h14, GPT-2 ioi L10.h7).
"""

import torch

from hydra.evaluation.nie_witness_scorer import GRADIENT_READOUT_CAP, gradient_readout_scores, training_readout_scores
from hydra.learning.junta import JuntaTrace


def _trace(
    logit_grad: torch.Tensor,
    *,
    stage_index: torch.Tensor | None = None,
    k: torch.Tensor | None = None,
    objective: torch.Tensor | None = None,
) -> JuntaTrace:
    n_steps, n_candidates = logit_grad.shape
    return JuntaTrace(
        step_index=torch.arange(n_steps),
        stage_index=torch.zeros(n_steps, dtype=torch.long) if stage_index is None else stage_index,
        k=torch.full((n_steps,), n_candidates, dtype=torch.long) if k is None else k,
        loss=torch.zeros(n_steps),
        objective_mean=torch.zeros(n_steps),
        logit_grad_norm=logit_grad.norm(dim=1),
        set_overlap=torch.zeros(n_steps),
        separation_margin=torch.zeros(n_steps),
        selection_mask=torch.ones(n_steps, 1, n_candidates),
        subset_score=torch.zeros(n_steps, 1),
        objective=torch.zeros(n_steps, n_candidates) if objective is None else objective,
        selection_log_prob=torch.zeros(n_steps, n_candidates),
        logit_grad=logit_grad,
        stage_end_reason=(None,) * n_steps,
        witness_mask=torch.zeros(n_steps, 1, 1),
        witness_names=(),
    )


def test_a_single_step_spike_does_not_outrank_steady_support() -> None:
    """The Qwen sva L0.h14-vs-L25.h1 pattern.

    Candidate 0 is near zero on every step but one large spike. Candidate 1 is
    smaller per step and steady. The raw sum favors the spike.
    """
    n_steps = 20
    steady = torch.full((n_steps,), 0.01)
    spiky = torch.full((n_steps,), 0.0002)
    spiky[3] = 0.5  # far above its own scale, one step only
    logit_grad = -torch.stack([spiky, steady], dim=1)  # sign flip: -logit_grad is (spiky, steady)

    raw_sum = (-logit_grad).sum(dim=0)
    assert raw_sum[0] > raw_sum[1], "the raw sum should indeed favor the spike (sanity check on the fixture)"

    scores = gradient_readout_scores(_trace(logit_grad))
    assert scores[1] > scores[0], "capped readout should favor the steady candidate over the one-step spike"


def test_sustained_but_intermittent_signal_still_beats_a_quiet_candidate() -> None:
    """Guards against a cap so tight it reintroduces Adam's blind spot.

    Candidate 0 is elevated on 12 of 20 steps and near zero on the rest.
    Candidate 1 is uniformly tiny.
    """
    n_steps = 20
    concentrated = torch.full((n_steps,), 0.0005)
    concentrated[:12] = 0.05  # elevated on a majority of steps
    quiet = torch.full((n_steps,), 0.0004)
    logit_grad = -torch.stack([concentrated, quiet], dim=1)

    scores = gradient_readout_scores(_trace(logit_grad))
    assert scores[0] > scores[1]


def test_matches_a_hand_computed_value_on_a_tiny_trace() -> None:
    cap = 2.0
    g = torch.tensor(
        [
            [1.0, 0.1],
            [1.0, 0.1],
            [1.0, 10.0],  # candidate 1's outlier step
            [1.0, 0.1],
        ]
    )
    logit_grad = -g

    step_norm = g.norm(dim=1, keepdim=True)
    normalized = g / step_norm.clamp_min(0.25 * step_norm.median()).clamp_min(1e-12)
    scale = normalized.abs().median(dim=0, keepdim=True).values.clamp_min(1e-12)
    expected = normalized.clamp(-cap * scale, cap * scale).sum(dim=0)

    scores = gradient_readout_scores(_trace(logit_grad), cap=cap)
    torch.testing.assert_close(scores, expected)


def test_default_cap_matches_the_module_constant() -> None:
    logit_grad = -torch.randn(6, 3)
    torch.testing.assert_close(
        gradient_readout_scores(_trace(logit_grad)),
        gradient_readout_scores(_trace(logit_grad), cap=GRADIENT_READOUT_CAP),
    )


def test_all_zero_gradient_scores_every_candidate_zero() -> None:
    logit_grad = torch.zeros(5, 3)
    scores = gradient_readout_scores(_trace(logit_grad))
    torch.testing.assert_close(scores, torch.zeros(3))


def test_training_readout_falls_back_to_gradient_readout_when_final_rung_is_not_one() -> None:
    """A ladder ending above k=1 has no single-candidate measurement, so the two readouts are equal.

    The real GPT-2 runs end at k=4.
    """
    n_steps = 6
    logit_grad = -torch.randn(n_steps, 4)
    stage_index = torch.tensor([0, 0, 0, 1, 1, 1])
    k = torch.tensor([8, 8, 8, 4, 4, 4])
    trace = _trace(logit_grad, stage_index=stage_index, k=k)
    torch.testing.assert_close(training_readout_scores(trace), gradient_readout_scores(trace))


def test_training_readout_prefers_the_direct_measurement_at_a_final_rung_of_one() -> None:
    """The Qwen pattern: at a final rung of k=1, trace.objective is each candidate's measured effect.

    That measurement overrides the gradient-based ranking.
    """
    n_steps = 4
    # Two candidates; gradient favors column 0 every step (bigger, steady).
    logit_grad = -torch.tensor([[1.0, 0.1], [1.0, 0.1], [1.0, 0.1], [1.0, 0.1]])
    stage_index = torch.tensor([0, 0, 1, 1])
    k = torch.tensor([2, 2, 1, 1])
    objective = torch.zeros(n_steps, 2)
    # Final stage (steps 2-3): column 1's measured effect (5.0) exceeds column 0's (0.1).
    objective[2:, 0] = 0.1
    objective[2:, 1] = 5.0
    trace = _trace(logit_grad, stage_index=stage_index, k=k, objective=objective)

    fallback = gradient_readout_scores(trace)
    assert fallback[0] > fallback[1], "sanity check on the fixture: gradient alone favors column 0"

    scores = training_readout_scores(trace)
    assert scores[1] > scores[0], "the measured effect must override the gradient-based guess"


def test_training_readout_keeps_undrawn_candidates_in_fallback_order_below_measured_ones() -> None:
    """A candidate pruned before k=1 has nan in the final stage's objective.

    It keeps its fallback score and ranks below every measured candidate.
    """
    n_steps = 4
    logit_grad = -torch.tensor([[1.0, 0.1, 5.0], [1.0, 0.1, 5.0], [1.0, 0.1, 0.0], [1.0, 0.1, 0.0]])
    stage_index = torch.tensor([0, 0, 1, 1])
    k = torch.tensor([3, 3, 1, 1])
    objective = torch.zeros(n_steps, 3)
    objective[2:, 0] = 0.1
    objective[2:, 1] = 0.2
    objective[2:, 2] = float("nan")  # candidate 2 was pruned before the final stage
    trace = _trace(logit_grad, stage_index=stage_index, k=k, objective=objective)

    scores = training_readout_scores(trace)
    fallback = gradient_readout_scores(trace)
    assert scores[2] == fallback[2], "an unmeasured candidate keeps exactly its fallback score"
    assert scores[2] < scores[0] and scores[2] < scores[1], (
        "an unmeasured candidate ranks below every measured one, however large its fallback score is"
    )
    assert scores[1] > scores[0], "between the two measured candidates, the larger measured effect wins"


def test_training_readout_discounts_a_thin_measurement_more_than_a_well_drawn_one() -> None:
    """Two candidates share a measured mean: one from six close draws, one from two wide ones.

    The one-standard-error discount (pooled over candidates with >= 2 draws,
    divided by sqrt of the candidate's draw count) ranks the six-draw one
    higher. Without it a real Qwen head reached the top 5 on one lucky draw.
    """
    n_steps = 6
    logit_grad = -torch.full((n_steps, 2), 0.1)
    stage_index = torch.zeros(n_steps, dtype=torch.long)
    k = torch.ones(n_steps, dtype=torch.long)
    objective = torch.full((n_steps, 2), float("nan"))
    objective[:, 0] = torch.tensor([0.9, 1.1, 1.0, 1.0, 0.9, 1.1])  # 6 draws, mean 1.0
    objective[:2, 1] = torch.tensor([0.8, 1.2])  # 2 draws, mean 1.0, wider spread
    trace = _trace(logit_grad, stage_index=stage_index, k=k, objective=objective)

    measured = objective.nanmean(dim=0)
    torch.testing.assert_close(measured, torch.tensor([1.0, 1.0]), atol=1e-6, rtol=0)

    scores = training_readout_scores(trace)
    assert scores[0] > scores[1], "the six-draw candidate must outrank the two-draw one despite the tied mean"

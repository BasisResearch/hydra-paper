"""Coverage for :func:`hydra.evaluation.nie_witness_scorer.gradient_readout_scores`.

The two failure modes it sits between: reading the final Adam-trained logit
hides a candidate whose real effect only shows up on a few training steps
(Adam's per-parameter RMS normalization treats a steady small gradient the
same as a large one that is mostly zero); summing the raw per-step gradient
instead lets a single one-off spike -- ordinary optimization noise, not
sustained evidence -- dominate the sum and outrank a candidate with real,
steady support. Both scenarios are reproduced here at a scale a human can
check by hand, mirroring the two concrete cells (Qwen sva L0.h14, GPT-2 ioi
L10.h7) found in the real training data.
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
    """The Qwen sva L0.h14-vs-L25.h1 pattern: one spike vs. steady support.

    Candidate 0 is near-zero on every step but one, where it spikes far above
    its own typical scale. Candidate 1 is smaller per step but steady
    throughout. The raw sum favors the spike; the capped readout should not.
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
    """The failure mode the fix must NOT reintroduce: Adam's own blind spot.

    Candidate 0 is elevated on most (not all) steps and near-zero on the
    rest -- concentrated, real support, the kind a dense per-step gradient
    (every candidate is nonzero almost every step in practice, see the
    module docstring) actually looks like. Candidate 1 is uniformly tiny
    every step. The capped readout should still rank the genuinely-active
    candidate above the uniformly-quiet one; this is the failure mode Adam's
    RMS normalization introduces and the fix must not reintroduce it via an
    overly aggressive cap.
    """
    n_steps = 20
    concentrated = torch.full((n_steps,), 0.0005)
    concentrated[:12] = 0.05  # elevated on a majority of steps, not an outlier minority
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
    """No ladder ending above k=1 has a single-candidate measurement to prefer,
    so training_readout_scores must be gradient_readout_scores exactly -- the
    real GPT-2 cells checked in the module docstring all end at k=4."""
    n_steps = 6
    logit_grad = -torch.randn(n_steps, 4)
    stage_index = torch.tensor([0, 0, 0, 1, 1, 1])
    k = torch.tensor([8, 8, 8, 4, 4, 4])
    trace = _trace(logit_grad, stage_index=stage_index, k=k)
    torch.testing.assert_close(training_readout_scores(trace), gradient_readout_scores(trace))


def test_training_readout_prefers_the_direct_measurement_at_a_final_rung_of_one() -> None:
    """The Qwen pattern: the ladder's last stage ablates one candidate at a
    time, so trace.objective there is that candidate's own measured effect,
    not a gradient-based guess. A candidate the gradient-based fallback ranks
    LOWER must still come out on top once its final-stage measurement says
    its own effect is larger.
    """
    n_steps = 4
    # Two candidates; gradient favors column 0 every step (bigger, steady).
    logit_grad = -torch.tensor([[1.0, 0.1], [1.0, 0.1], [1.0, 0.1], [1.0, 0.1]])
    stage_index = torch.tensor([0, 0, 1, 1])
    k = torch.tensor([2, 2, 1, 1])
    objective = torch.zeros(n_steps, 2)
    # Final stage (steps 2-3): column 1's measured single-head effect (5.0)
    # far exceeds column 0's (0.1) -- the opposite of the gradient's own call.
    objective[2:, 0] = 0.1
    objective[2:, 1] = 5.0
    trace = _trace(logit_grad, stage_index=stage_index, k=k, objective=objective)

    fallback = gradient_readout_scores(trace)
    assert fallback[0] > fallback[1], "sanity check on the fixture: gradient alone favors column 0"

    scores = training_readout_scores(trace)
    assert scores[1] > scores[0], "the measured effect must override the gradient-based guess"


def test_training_readout_keeps_undrawn_candidates_in_fallback_order_below_measured_ones() -> None:
    """A candidate pruned before the ladder narrowed to k=1 has no row in the
    final stage's objective (nan, per _attribute's "0/0 left as nan on
    purpose"). It must still be ranked -- by its fallback score -- but
    strictly below every candidate that WAS measured at the end.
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
    """Two candidates with the IDENTICAL raw measured mean must not tie: one
    drawn six times with some spread around that mean carries a real
    measurement, the other drawn only twice on a wide swing either side of
    the same mean is one lucky draw away from a different mean entirely. The
    one-standard-error discount (pooled across every >=2-draw candidate,
    divided by sqrt of the candidate's own draw count) must rank the
    well-drawn one above the thin one despite the tied raw mean -- exactly
    the failure the undiscounted version had (a real Qwen head reached the
    top-5 on one lucky draw, see the module docstring)."""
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

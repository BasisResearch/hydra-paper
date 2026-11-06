"""The measurement stage: a last rung at k=1 that measures instead of training.

``_weighted`` scores a world by a fixed weight per active candidate, so a
single-candidate world measures that weight exactly. ``_noisy`` adds fresh noise
to a constant, so the stage measures nothing and the guard should revert it.
Both read the candidate indicators, which carry the training rungs'
straight-through gradient.
"""

import dataclasses
import math
import statistics

import pytest
import torch

from hydra.evaluation.nie_witness_scorer import training_readout_scores
from hydra.learning.junta import (
    JuntaLearner,
    JuntaTrace,
    MeasurementStage,
    StepRecord,
    derive_k_ladder,
    derive_n_stages,
    jaccard_overlap,
    separation_margin,
)
from hydra.utils.io import SampleResult

STEPS = 8
SUBSETS = 4
LADDER = [4, 1]
MIN_DRAWS = 4  # the last of 2 rungs over 8 steps is guaranteed 4 steps


def _indicators(result: SampleResult | tuple[SampleResult, SampleResult], names: list[str]) -> torch.Tensor:
    assert isinstance(result, SampleResult)
    return torch.stack([result.candidate_indicators[name] for name in names], dim=-1)


def _weighted(weights: torch.Tensor, names: list[str]):
    """Every world scores the sum of its active candidates' weights."""

    def objective(result):
        active = _indicators(result, names)
        return active @ weights.to(active)

    return objective


def _noisy(names: list[str], seed: int = 0):
    """A constant plus iid noise: the same for every candidate, so the stage has nothing to find."""
    rng = torch.Generator().manual_seed(seed)

    def objective(result):
        active = _indicators(result, names).sum(dim=-1)
        return active * 0.0 + 1.0 + 0.1 * torch.randn(active.shape[0], generator=rng).to(active)

    return objective


def _learner(pci, objective, *, measurement: MeasurementStage | None, seed: int = 0, **kwargs) -> JuntaLearner:
    settings = dict(
        total_steps=STEPS,
        k_ladder=LADDER,
        candidate_subsets_per_step=SUBSETS,
        prompts_per_step=2,
        seed=seed,
        measurement=measurement,
    )
    return JuntaLearner(pci, objective, **{**settings, **kwargs})


def _weights(pci) -> torch.Tensor:
    return torch.linspace(-1.0, 1.0, len(pci.candidates))


def _same(a: StepRecord, b: StepRecord) -> bool:
    """Field-wise equality, with nan equal to nan: ``objective`` is nan where a candidate went undrawn."""
    for field in dataclasses.fields(StepRecord):
        x, y = getattr(a, field.name), getattr(b, field.name)
        if isinstance(x, torch.Tensor):
            if not (torch.equal(x.isnan(), y.isnan()) and torch.equal(x.nan_to_num(), y.nan_to_num())):
                return False
        elif isinstance(x, float) and math.isnan(x):
            if not (isinstance(y, float) and math.isnan(y)):
                return False
        elif x != y:
            return False
    return True


def _stage_rows(trace: JuntaTrace) -> torch.Tensor:
    return (trace.stage_index == trace.stage_index.max()) & (trace.k == 1)


def test_a_ladder_ending_above_one_runs_as_if_nothing_was_asked(make_pci):
    """The run must match the ordinary run draw for draw."""
    pcis = make_pci(k=4), make_pci(k=4)
    off = _learner(pcis[0], _weighted(_weights(pcis[0]), pcis[0].candidates), measurement=None, k_ladder=[4, 2])
    on = _learner(
        pcis[1], _weighted(_weights(pcis[1]), pcis[1].candidates), measurement=MeasurementStage(), k_ladder=[4, 2]
    )
    off_records, on_records = off.fit(), on.fit()
    assert not on.measuring
    assert on.measurement_report is None
    assert len(off_records) == len(on_records) == STEPS
    assert all(_same(a, b) for a, b in zip(off_records, on_records))
    assert torch.equal(off.logits.detach(), on.logits.detach())


def test_the_rungs_before_the_stage_are_the_ordinary_rungs(make_pci):
    """Up to the last rung the two runs share every record."""
    pcis = make_pci(k=4), make_pci(k=4)
    off = _learner(pcis[0], _weighted(_weights(pcis[0]), pcis[0].candidates), measurement=None)
    on = _learner(pcis[1], _weighted(_weights(pcis[1]), pcis[1].candidates), measurement=MeasurementStage())
    off_records, on_records = off.fit(), on.fit()
    first_measured = next(i for i, r in enumerate(on_records) if r.k == 1)
    assert first_measured > 0
    assert all(_same(a, b) for a, b in zip(off_records[:first_measured], on_records[:first_measured]))
    assert not any(_same(a, b) for a, b in zip(off_records[first_measured:], on_records[first_measured:]))


def test_the_stage_measures_and_the_logit_is_the_running_mean(make_pci):
    pci = make_pci(k=4)
    weights = _weights(pci)
    learner = _learner(pci, _weighted(weights, pci.candidates), measurement=MeasurementStage(min_draws=MIN_DRAWS))
    trace = JuntaTrace.from_records(learner.fit())
    report = learner.measurement_report
    assert report is not None and not report.reverted
    rows = _stage_rows(trace)
    remaining = int(rows.sum())
    pool = len(pci.candidates)
    assert report.covered.numel() == min(pool, SUBSETS * remaining // MIN_DRAWS) < pool

    # nothing backpropagated, and the optimizer never stepped in the stage
    assert trace.logit_grad[rows].eq(0).all()
    assert trace.logit_grad_norm[rows].eq(0).all()
    assert learner.optimizer.state[learner.logits]["step"] == STEPS - remaining

    # every covered candidate got min_draws or min_draws + 1 distinct steps, balanced
    covered = report.covered
    draws = report.draws[covered]
    assert draws.min() >= MIN_DRAWS
    assert draws.max() - draws.min() <= 1
    assert torch.equal(report.draws, trace.draws[rows].gt(0).sum(dim=0).to(report.draws))
    uncovered = torch.tensor([i for i in range(pool) if i not in set(covered.tolist())])
    assert report.draws[uncovered].eq(0).all()

    # the logit is the mean of the stage's measurements, in objective units
    logits = learner.logits.detach().cpu()
    means = trace.objective[rows].nanmean(dim=0)
    assert torch.allclose(logits[covered], means[covered], atol=1e-6)
    assert torch.allclose(logits[covered], weights[covered], atol=1e-6)
    # uncovered candidates rank below every covered one and keep their order
    entry = report.logits_at_entry
    assert logits[uncovered].max() < logits[covered].min()
    assert torch.allclose(logits[uncovered] - logits[uncovered][0], entry[uncovered] - entry[uncovered][0], atol=1e-6)
    assert torch.allclose(trace.selection_log_prob[-1], torch.log_softmax(logits, dim=-1), atol=1e-6)
    assert learner.signal_to_noise() > MeasurementStage().min_signal_to_noise


def test_measured_candidates_rank_above_unmeasured_ones_when_every_score_is_negative(make_pci):
    """Measured logits are objective scores, here near -10. Trained logits move at
    most about 3 from 0, so without the shift every unmeasured candidate would
    outrank every measured one."""
    pci = make_pci(k=4)
    weights = -10.0 - torch.linspace(0.0, 1.0, len(pci.candidates))
    learner = _learner(pci, _weighted(weights, pci.candidates), measurement=MeasurementStage(min_draws=MIN_DRAWS))
    learner.fit()
    report = learner.measurement_report
    assert report is not None and not report.reverted
    covered = report.covered.tolist()
    uncovered = [i for i in range(len(pci.candidates)) if i not in set(covered)]
    assert report.logits_at_entry[uncovered].max() > weights[covered].max()  # the case the shift fixes
    expected = sorted(covered, key=lambda i: -float(weights[i]))
    assert learner.support(len(covered)) == [pci.candidates[i] for i in expected]


def test_the_shift_leaves_the_training_readout_unchanged(make_pci):
    """``training_readout_scores``, the readout experiments report, must give the same
    scores for traces written before and after the shift. The shift changes only the
    last record's ``selection_log_prob``, ``set_overlap`` and ``separation_margin``,
    so replacing those must not change the readout."""
    pci = make_pci(k=4)
    learner = _learner(pci, _weighted(_weights(pci), pci.candidates), measurement=MeasurementStage(min_draws=MIN_DRAWS))
    trace = JuntaTrace.from_records(learner.fit())
    assert learner.measurement_report is not None and not learner.measurement_report.reverted
    unshifted = dataclasses.replace(
        trace,
        selection_log_prob=torch.randn_like(trace.selection_log_prob),
        set_overlap=torch.rand_like(trace.set_overlap),
        separation_margin=torch.randn_like(trace.separation_margin),
    )
    assert torch.equal(training_readout_scores(trace), training_readout_scores(unshifted))


def test_the_stage_covers_the_top_of_the_logits_at_entry(make_pci):
    """The entry logits are the ordinary run's logits after the same steps, read off that run's own trace."""
    pcis = make_pci(k=4), make_pci(k=4)
    off = _learner(pcis[0], _weighted(_weights(pcis[0]), pcis[0].candidates), measurement=None)
    on = _learner(
        pcis[1], _weighted(_weights(pcis[1]), pcis[1].candidates), measurement=MeasurementStage(min_draws=MIN_DRAWS)
    )
    off_records, on_records = off.fit(), on.fit()
    first_measured = next(i for i, r in enumerate(on_records) if r.k == 1)
    report = on.measurement_report
    assert report is not None
    assert torch.allclose(
        torch.log_softmax(report.logits_at_entry, dim=-1), off_records[first_measured - 1].selection_log_prob, atol=1e-6
    )
    expected = report.logits_at_entry.topk(report.covered.numel()).indices
    assert set(report.covered.tolist()) == set(expected.tolist())


def test_the_guard_reverts_a_stage_that_measured_noise(make_pci):
    pci = make_pci(k=4)
    learner = _learner(
        pci, _noisy(pci.candidates), measurement=MeasurementStage(min_draws=MIN_DRAWS, min_signal_to_noise=3.0)
    )
    trace = JuntaTrace.from_records(learner.fit())
    report = learner.measurement_report
    assert report is not None
    assert report.reverted
    assert report.snr < 3.0
    logits = learner.logits.detach().cpu()
    assert torch.equal(logits, report.logits_at_entry)
    # every field of the last row that reads the logits reads them after the guard
    assert torch.allclose(trace.selection_log_prob[-1], torch.log_softmax(logits, dim=-1), atol=1e-6)
    assert not torch.allclose(trace.selection_log_prob[-2], trace.selection_log_prob[-1])
    window = min(10, len(pci.candidates))
    previous = trace.selection_log_prob[-2].topk(window).indices.tolist()
    assert trace.set_overlap[-1] == jaccard_overlap(logits.topk(window).indices.tolist(), previous)
    margin = separation_margin(logits, 1)
    assert math.isnan(margin) or trace.separation_margin[-1] == pytest.approx(margin)


def test_the_guard_fails_closed_when_the_ratio_is_undefined(make_pci):
    """One subset per step covers one candidate, so the spread is undefined.

    nan compares false against every threshold, so the guard must treat it as a failure.
    """
    pci = make_pci(k=4)
    learner = _learner(
        pci,
        _weighted(_weights(pci), pci.candidates),
        measurement=MeasurementStage(min_draws=MIN_DRAWS),
        candidate_subsets_per_step=1,
    )
    learner.fit()
    report = learner.measurement_report
    assert report is not None
    assert report.covered.numel() == 1
    assert math.isnan(report.snr)
    assert report.reverted
    assert torch.equal(learner.logits.detach().cpu(), report.logits_at_entry)


def test_signal_to_noise_matches_a_hand_computation(make_pci):
    nan = float("nan")
    rows = [
        [1.0, 2.0, nan, 0.5, nan],
        [1.2, 1.8, nan, nan, 4.0],
        [0.8, nan, 3.0, nan, nan],
    ]
    learner = _learner(make_pci(k=4), lambda r: None, measurement=MeasurementStage(min_draws=MIN_DRAWS))
    learner._measured = [torch.tensor(row) for row in rows]
    # candidates 0 and 1 are measured twice or more: their squared deviations pool over 3 degrees of freedom
    pooled_var = (0.0**2 + 0.2**2 + 0.2**2 + 0.1**2 + 0.1**2) / (2 + 1)
    median_draws = 1  # draw counts 3, 2, 1, 1, 1
    standard_error = math.sqrt(pooled_var / median_draws)
    spread = statistics.stdev([1.0, 1.9, 3.0, 0.5, 4.0])
    assert learner.signal_to_noise() == pytest.approx(spread / standard_error, rel=1e-6)


def _weighted_both(weights: torch.Tensor, names: list[str]):
    """``base="both"`` hands the objective the (factual, alternative) pair; both halves share one draw's masks."""

    def objective(results):
        factual, alternative = results
        assert isinstance(factual, SampleResult) and isinstance(alternative, SampleResult)
        active_f, active_a = _indicators(factual, names), _indicators(alternative, names)
        return active_f @ weights.to(active_f) + 0.5 * (active_a @ weights.to(active_a))

    return objective


def test_the_stage_runs_on_base_both(make_pci):
    pci = make_pci(k=4)
    weights = _weights(pci)
    learner = _learner(
        pci, _weighted_both(weights, pci.candidates), measurement=MeasurementStage(min_draws=MIN_DRAWS), base="both"
    )
    trace = JuntaTrace.from_records(learner.fit())
    report = learner.measurement_report
    assert report is not None and not report.reverted
    rows = _stage_rows(trace)
    assert rows.any()
    logits = learner.logits.detach().cpu()
    assert torch.allclose(logits[report.covered], 1.5 * weights[report.covered], atol=1e-6)
    assert torch.allclose(logits[report.covered], trace.objective[rows].nanmean(dim=0)[report.covered], atol=1e-6)


def test_the_stage_records_the_witnesses_it_pinned(make_pci):
    witness_k = 1
    pci = make_pci(k=4, witnesses=None, witness_k=witness_k, witness_mode="keep")
    learner = _learner(
        pci,
        _weighted(_weights(pci), pci.candidates),
        measurement=MeasurementStage(min_draws=MIN_DRAWS),
        witness_k=witness_k,
        witness_mode="keep",
    )
    trace = JuntaTrace.from_records(learner.fit())
    report = learner.measurement_report
    assert report is not None and not report.reverted
    rows = _stage_rows(trace)
    pool = pci.witness_sampler.witness_names
    assert len(pool) > 0
    assert trace.witness_names == tuple(pci.query.witnesses)
    assert trace.witness_mask[rows].shape[1:] == (SUBSETS, len(pool))
    assert set(trace.witness_mask[rows].unique().tolist()) <= {0.0, 1.0}
    assert trace.witness_mask.sum(-1)[rows].le(witness_k).all()
    logits = learner.logits.detach().cpu()
    assert torch.allclose(logits[report.covered], _weights(pci)[report.covered], atol=1e-6)


def test_the_guard_can_be_switched_off(make_pci):
    pci = make_pci(k=4)
    learner = _learner(
        pci, _noisy(pci.candidates), measurement=MeasurementStage(min_draws=MIN_DRAWS, min_signal_to_noise=0.0)
    )
    learner.fit()
    report = learner.measurement_report
    assert report is not None and not report.reverted
    assert not torch.equal(learner.logits.detach().cpu(), report.logits_at_entry)


def test_the_stage_draws_follow_the_seed(make_pci):
    pcis = make_pci(k=4), make_pci(k=4), make_pci(k=4)
    traces = [
        JuntaTrace.from_records(
            _learner(
                pci,
                _weighted(_weights(pci), pci.candidates),
                measurement=MeasurementStage(min_draws=MIN_DRAWS),
                seed=seed,
            ).fit()
        )
        for pci, seed in zip(pcis, (0, 0, 1))
    ]
    rows = _stage_rows(traces[0])
    assert torch.equal(traces[0].selection_mask[rows], traces[1].selection_mask[rows])
    assert not torch.equal(traces[0].selection_mask, traces[2].selection_mask)


def test_one_step_scores_a_candidate_at_most_once_when_the_pool_allows(make_pci):
    """Balanced cycles: a step never repeats a candidate while the covered set can fill it."""
    pci = make_pci(k=4)
    learner = _learner(pci, _weighted(_weights(pci), pci.candidates), measurement=MeasurementStage(min_draws=MIN_DRAWS))
    trace = JuntaTrace.from_records(learner.fit())
    rows = _stage_rows(trace)
    assert trace.draws[rows].le(1).all()
    assert trace.selection_mask[rows].sum(dim=-1).eq(1).all()


def test_rejects_a_stage_the_budget_cannot_draw(make_pci):
    with pytest.raises(ValueError, match="guaranteed"):
        _learner(make_pci(k=4), lambda r: None, measurement=MeasurementStage(min_draws=STEPS))


def test_rejects_a_one_rung_ladder(make_pci):
    with pytest.raises(ValueError, match="one-rung"):
        _learner(make_pci(k=1), lambda r: None, measurement=MeasurementStage(), k_ladder=[1])


@pytest.mark.parametrize("kwargs", [{"min_draws": 1}, {"min_signal_to_noise": -1.0}])
def test_rejects_settings_the_guard_cannot_read(kwargs):
    with pytest.raises(ValueError):
        MeasurementStage(**kwargs)


def test_a_derived_ladder_keeps_the_stage(make_pci):
    pci = make_pci(k=4)
    learner = JuntaLearner(
        pci,
        _weighted(_weights(pci), pci.candidates),
        total_steps=STEPS,
        k_ladder=derive_k_ladder(4, 1, derive_n_stages(STEPS)),
        candidate_subsets_per_step=SUBSETS,
        prompts_per_step=2,
        measurement=MeasurementStage(min_draws=MIN_DRAWS),
    )
    assert learner.measurement == MeasurementStage(min_draws=MIN_DRAWS)
    assert learner.k_ladder[-1] == 1

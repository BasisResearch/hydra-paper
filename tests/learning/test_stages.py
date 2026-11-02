"""Stage transitions: the trigger, advance_stage, and the fit loop.

The trigger is a pure function, so most tests use synthetic records and no model.
"""

import dataclasses

import pytest
import torch

from hydra.learning.junta import MIN_STAGE_STEPS, JuntaLearner, StepRecord, stage_should_end

CEILING = 30


def _record(step_index: int, *, overlap: float, margin: float, stage_index: int = 0) -> StepRecord:
    empty = torch.zeros(4)
    return StepRecord(
        step_index=step_index,
        stage_index=stage_index,
        k=2,
        loss=0.0,
        objective_mean=0.0,
        logit_grad_norm=0.0,
        set_overlap=overlap,
        separation_margin=margin,
        selection_mask=torch.zeros(2, 4),
        subset_score=torch.zeros(2),
        objective=empty,
        selection_log_prob=empty,
        logit_grad=empty,
    )


def _run(overlaps, margins, stage_index=0):
    return [_record(i, overlap=o, margin=m, stage_index=stage_index) for i, (o, m) in enumerate(zip(overlaps, margins))]


def test_no_verdict_before_there_is_enough_history():
    assert stage_should_end(_run([1.0] * 3, [2.0] * 3), ceiling=CEILING) is None


def test_earned_when_the_set_settles_and_the_margin_holds():
    n = 15
    assert stage_should_end(_run([1.0] * n, [float(i) for i in range(n)]), ceiling=CEILING) == "earned"


def test_not_earned_while_the_set_still_moves():
    n = 15
    assert stage_should_end(_run([0.5] * n, [2.0] * n), ceiling=CEILING) is None


def test_oscillation_cannot_pass_by_averaging_out():
    """[1.0, 0.6, ...] has the mean of a flat 0.8 and must still fail the dip guard."""
    n = 20
    oscillating = [1.0 if i % 2 else 0.6 for i in range(n)]
    assert stage_should_end(_run(oscillating, [2.0] * n), ceiling=CEILING) is None


def test_shrinking_margin_blocks_a_settled_set():
    """A closing margin means the set may flip, however stable the overlap."""
    n = 15
    assert stage_should_end(_run([1.0] * n, [float(n - i) for i in range(n)]), ceiling=CEILING) is None


def test_ceiling_fires_regardless_of_the_signals():
    n = CEILING
    assert stage_should_end(_run([0.0] * n, [0.0] * n), ceiling=CEILING) == "ceiling"


def test_empty_history_has_no_verdict():
    assert stage_should_end([], ceiling=CEILING) is None


def test_a_stage_that_settles_on_its_last_step_reads_as_earned():
    """Both verdicts hold on that step; "earned" wins."""
    n = CEILING
    assert stage_should_end(_run([1.0] * n, [float(i) for i in range(n)]), ceiling=CEILING) == "earned"


def test_a_short_stage_can_still_earn_its_transition():
    """The trigger's window scales with the stage.

    Guards against an EMA longer than the ceiling, which made every short stage time out.
    """
    records = _run([float("nan"), 1.0, 1.0], [0.0, 1.0, 2.0])
    assert stage_should_end(records, ceiling=MIN_STAGE_STEPS) == "earned"


def test_a_short_stage_still_refuses_an_unsettled_set():
    records = _run([float("nan"), 0.2, 0.3], [0.0, 1.0, 2.0])
    assert stage_should_end(records, ceiling=MIN_STAGE_STEPS) == "ceiling"


def test_an_over_long_ladder_is_thinned_to_what_the_budget_affords(make_pci):
    """Guards against four rungs over seven steps, where each rung's one-step ceiling trained no k."""
    learner = JuntaLearner(make_pci(k=8), lambda r: None, total_steps=7, k_ladder=[8, 4, 2, 1], prompts_per_step=2)
    assert learner.k_ladder == (8, 1)
    assert learner.stage_ceiling >= MIN_STAGE_STEPS


def test_advance_moves_the_rung_and_the_samplers_k(make_pci):
    pci = make_pci(k=4)
    learner = JuntaLearner(pci, lambda r: None, total_steps=100, k_ladder=[4, 2, 1], prompts_per_step=2)
    assert learner.advance_stage() == 2
    assert pci.cand_sampler.k == 2
    assert learner.stage == 1


def test_advance_returns_none_at_the_end_of_the_ladder(make_pci):
    learner = JuntaLearner(make_pci(k=4), lambda r: None, total_steps=100, k_ladder=[4, 2], prompts_per_step=2)
    assert learner.advance_stage() == 2
    assert learner.advance_stage() is None
    assert learner.stage == 1


def test_advance_clears_the_overlap_reference(make_pci):
    """Top-k sets of different size are not comparable, so a new stage's first overlap is nan."""
    learner = JuntaLearner(make_pci(k=4), lambda r: None, total_steps=100, k_ladder=[4, 2], prompts_per_step=2)
    learner._previous_support = [0, 1, 2, 3]
    learner.advance_stage()
    assert learner._previous_support is None


def test_a_rising_ladder_runs(make_pci):
    """The reverted-schedule control in :mod:`hydra.evaluation.nie_witness`
    trains on a rising ladder."""
    pci = make_pci(k=2)
    learner = JuntaLearner(pci, lambda r: None, total_steps=100, k_ladder=[2, 4, 8], prompts_per_step=2)
    assert learner.k_ladder == (2, 4, 8)
    assert learner.advance_stage() == 4
    assert pci.cand_sampler.k == 4


def test_a_one_rung_ladder_never_advances(make_pci):
    """The no-annealing control: one rung takes the whole budget."""
    learner = JuntaLearner(make_pci(k=1), lambda r: None, total_steps=100, k_ladder=[1], prompts_per_step=2)
    assert learner.k_ladder == (1,)
    assert learner.advance_stage() is None


def test_rungs_must_fit_the_pool(make_pci):
    with pytest.raises(ValueError, match="1 <= k <="):
        JuntaLearner(make_pci(k=8), lambda r: None, total_steps=100, k_ladder=[8, 99], prompts_per_step=2)


def test_stage_ceiling_divides_the_budget(make_pci):
    learner = JuntaLearner(make_pci(k=4), lambda r: None, total_steps=100, k_ladder=[4, 2, 1], prompts_per_step=2)
    assert learner.stage_ceiling == 33


def test_reason_survives_onto_the_record():
    record = _record(1, overlap=1.0, margin=1.0)
    assert record.stage_end_reason is None
    assert dataclasses.replace(record, stage_end_reason="earned").stage_end_reason == "earned"

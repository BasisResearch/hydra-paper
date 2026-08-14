"""Schedule arithmetic: derive_n_stages and derive_k_ladder. No model, no PCI."""

import pytest

from hydra.learning.junta import (
    MAX_STAGES,
    MIN_STAGE_STEPS,
    MIN_STAGES,
    derive_k_ladder,
    derive_n_stages,
    fit_ladder_to_budget,
)


def test_matches_the_documented_quadratic_rungs():
    assert derive_k_ladder(32, 3, 5) == (32, 19, 10, 5, 3)
    assert derive_k_ladder(32, 3, 6) == (32, 22, 13, 8, 4, 3)


def test_cubic_flattens_its_tail():
    """Exponent 3 repeats the last rung, which is why 2 is the default."""
    assert derive_k_ladder(32, 3, 5, exponent=3) == (32, 15, 7, 3)


def test_ladder_can_come_back_shorter_than_requested():
    ladder = derive_k_ladder(4, 3, 6)
    assert len(ladder) < 6
    assert len(set(ladder)) == len(ladder)


def test_runs_from_k_init_down_to_k_final():
    ladder = derive_k_ladder(32, 3, 5)
    assert ladder[0] == 32
    assert ladder[-1] == 3
    assert all(earlier >= later for earlier, later in zip(ladder, ladder[1:]))


@pytest.mark.parametrize("k_init,k_final", [(3, 5), (3, 0), (0, 0)])
def test_rejects_endpoints_that_do_not_descend_to_a_positive_k(k_init, k_final):
    with pytest.raises(ValueError):
        derive_k_ladder(k_init, k_final, 5)


def test_rejects_a_single_stage():
    with pytest.raises(ValueError):
        derive_k_ladder(32, 3, 1)


@pytest.mark.parametrize(
    "total_steps,expected",
    [(20, MIN_STAGES), (100, 5), (200, MAX_STAGES), (10_000, MAX_STAGES)],
)
def test_stage_count_is_clamped_at_both_ends(total_steps, expected):
    assert derive_n_stages(total_steps) == expected


@pytest.mark.parametrize("total_steps", [6, 7, 8, 11])
def test_a_small_budget_buys_fewer_stages_than_the_floor_asks_for(total_steps):
    """``MIN_STAGES`` is a floor on what is worth doing, not on what fits. Below
    ``MIN_STAGES * MIN_STAGE_STEPS`` steps the budget is what binds."""
    assert derive_n_stages(total_steps) == total_steps // MIN_STAGE_STEPS


def test_every_derived_stage_can_run_long_enough_to_read_a_transition():
    for total_steps in range(2 * MIN_STAGE_STEPS, 400):
        assert total_steps // derive_n_stages(total_steps) >= MIN_STAGE_STEPS


def test_two_stages_is_the_hard_floor_however_small_the_budget():
    """``derive_k_ladder`` cannot interpolate between fewer than two endpoints,
    so this is where the budget stops being what binds. A ladder that short is
    then :func:`fit_ladder_to_budget`'s problem, not the stage count's."""
    assert derive_n_stages(1) == 2
    assert fit_ladder_to_budget(derive_k_ladder(8, 1, derive_n_stages(1)), 1) == (8,)


def test_a_ladder_the_budget_affords_is_left_alone():
    assert fit_ladder_to_budget((32, 16, 8, 3), 40) == (32, 16, 8, 3)


def test_a_ladder_longer_than_the_budget_is_thinned_to_fit():
    """Four rungs need 12 steps to be a curriculum. At 7 they are a schedule."""
    assert fit_ladder_to_budget((32, 16, 8, 3), 7) == (32, 3)


def test_thinning_keeps_both_endpoints():
    """Whatever survives, the run still starts as broad and ends as narrow as
    the caller asked for."""
    fitted = fit_ladder_to_budget((72, 48, 32, 16, 8, 4), 9)
    assert (fitted[0], fitted[-1]) == (72, 4)


def test_a_budget_for_one_stage_keeps_the_first_rung():
    """``k`` is fixed when ``PCI`` is built, so the surviving rung has to be the
    one it was built with, not the one the ladder was aiming at."""
    assert fit_ladder_to_budget((32, 16, 8, 3), 4) == (32,)

"""Unit coverage for :mod:`hydra.metrics.faithfulness`."""

import pytest
import torch

from hydra.metrics import K_PROPORTIONS, circuit_model_distance, circuit_performance_ratio

WIDTH = K_PROPORTIONS[-1] - K_PROPORTIONS[0]


def test_a_curve_pinned_at_one_scores_the_ladder_width_and_no_distance():
    perfect = torch.ones(len(K_PROPORTIONS))
    assert circuit_performance_ratio(perfect) == pytest.approx(WIDTH)
    assert circuit_model_distance(perfect) == pytest.approx(0.0)


def test_a_curve_pinned_at_zero_scores_no_area_and_the_full_distance():
    empty = torch.zeros(len(K_PROPORTIONS))
    assert circuit_performance_ratio(empty) == pytest.approx(0.0)
    assert circuit_model_distance(empty) == pytest.approx(WIDTH)


def test_overshoot_and_shortfall_cost_the_same_distance():
    over = torch.full((len(K_PROPORTIONS),), 1.4)
    under = torch.full((len(K_PROPORTIONS),), 0.6)
    assert circuit_model_distance(over) == pytest.approx(circuit_model_distance(under))
    # only CPR tells the two apart, which is what the split is for
    assert circuit_performance_ratio(over) > circuit_performance_ratio(under)


def test_front_loading_the_effect_buys_area():
    ladder = (0.0, 0.5, 1.0)
    early = torch.tensor([0.0, 0.9, 1.0])
    late = torch.tensor([0.0, 0.1, 1.0])
    assert circuit_performance_ratio(early, ladder) > circuit_performance_ratio(late, ladder)
    assert circuit_model_distance(early, ladder) < circuit_model_distance(late, ladder)


def test_a_curve_of_the_wrong_length_is_rejected():
    with pytest.raises(ValueError, match="one entry per proportion"):
        circuit_performance_ratio(torch.ones(3))

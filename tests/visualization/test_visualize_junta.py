"""plot_run builds one figure from a JuntaTrace, with or without a truth."""

from typing import Literal

import matplotlib
import pytest
import torch

matplotlib.use("Agg")  # no display in CI

from hydra.learning.junta import JuntaTrace, StepRecord  # noqa: E402
from hydra.visualization.visualize_junta import (  # noqa: E402
    BOUNDARY_STYLE,
    cumulative_deconfounded,
    cumulative_objective,
    deconfounded_effect,
    measured_effect,
    measured_support,
    overlap_curve,
    pearson,
    plot_overlap_curves,
    plot_run,
    recovery_metrics,
    spearman,
    top_n_overlap,
    weighted_kendall_tau,
)

N_CANDIDATES, N_STEPS, N_SUBSETS = 6, 12, 3


def _trace(*, ends: dict[int, Literal["earned", "ceiling", "budget", "manual"]] | None = None) -> JuntaTrace:
    ends = ends or {}
    torch.manual_seed(0)
    records = []
    for t in range(N_STEPS):
        mask = torch.zeros(N_SUBSETS, N_CANDIDATES)
        mask[torch.arange(N_SUBSETS), torch.randint(N_CANDIDATES, (N_SUBSETS,))] = 1.0
        records.append(
            StepRecord(
                step_index=t + 1,
                stage_index=0,
                k=1,
                loss=1.0 / (t + 1),
                objective_mean=0.1 * t,
                logit_grad_norm=0.5,
                set_overlap=float("nan") if t == 0 else min(1.0, 0.5 + 0.05 * t),
                separation_margin=0.1 * t,
                selection_mask=mask,
                subset_score=torch.randn(N_SUBSETS),
                objective=torch.randn(N_CANDIDATES),
                selection_log_prob=torch.randn(N_CANDIDATES),
                logit_grad=torch.randn(N_CANDIDATES),
                stage_end_reason=ends.get(t + 1),
            )
        )
    return JuntaTrace.from_records(records)


def _additive_trace(effect: torch.Tensor, *, k: int, n_steps: int, n_subsets: int) -> JuntaTrace:
    """A run whose subsets score exactly the sum of their members' effects."""
    torch.manual_seed(0)
    records = []
    for t in range(n_steps):
        mask = torch.zeros(n_subsets, effect.numel())
        for row in range(n_subsets):
            mask[row, torch.randperm(effect.numel())[:k]] = 1.0
        records.append(
            StepRecord(
                step_index=t + 1,
                stage_index=0,
                k=k,
                loss=0.0,
                objective_mean=0.0,
                logit_grad_norm=0.0,
                set_overlap=float("nan"),
                separation_margin=0.0,
                selection_mask=mask,
                subset_score=mask @ effect,
                objective=(mask.T @ (mask @ effect)) / mask.sum(dim=0),  # JuntaLearner._attribute
                selection_log_prob=torch.zeros(effect.numel()),
                logit_grad=torch.zeros(effect.numel()),
            )
        )
    return JuntaTrace.from_records(records)


def _visible(fig):
    """An odd panel count leaves one hidden filler in the grid."""
    return [ax for ax in fig.axes if ax.get_visible()]


def test_builds_without_a_ground_truth():
    fig = plot_run(_trace())
    assert len(_visible(fig)) == 4  # trajectories plus three summaries


def test_ground_truth_adds_one_recovery_panel_per_source():
    """Belief and measurement answer different questions, so they do not share
    an axis."""
    fig = plot_run(_trace(), ground_truth=torch.randn(N_CANDIDATES), top_k=(2, 3))
    assert len(_visible(fig)) == 8  # four above, drawn effect, two recovery, colorbar


def test_every_panel_marks_the_stage_boundaries():
    """A boundary the eye has to track across panels is a boundary that gets
    misread, so each panel draws its own."""
    fig = plot_run(_trace(ends={4: "earned", 9: "ceiling"}))
    for ax in _visible(fig):
        marked = {line.get_xdata()[0] for line in ax.lines if len(set(line.get_xdata())) == 1}
        assert {4, 9} <= marked


def test_boundary_linestyle_encodes_the_reason():
    fig = plot_run(_trace(ends={4: "earned", 9: "ceiling"}))
    styles = {
        line.get_xdata()[0]: line.get_linestyle() for line in fig.axes[0].lines if len(set(line.get_xdata())) == 1
    }
    assert styles[4] == BOUNDARY_STYLE["earned"]
    assert styles[9] == BOUNDARY_STYLE["ceiling"]


def test_every_boundary_says_why_it_ended_in_words():
    """Linestyle alone makes the reader hold a key in their head."""
    labels = [t.get_text() for t in plot_run(_trace(ends={4: "earned", 9: "ceiling"})).axes[0].texts]
    assert any("earned" in text for text in labels)
    assert any("ceiling" in text for text in labels)
    assert all(text.startswith("k=") for text in labels)


def test_small_panels_pair_up_two_to_a_row():
    """A full-width strip reads at about 6:1 and flattens its own variation."""
    fig = plot_run(_trace())
    width, height = fig.get_size_inches()
    trajectories, first_pair = fig.axes[0], fig.axes[1]
    assert trajectories.get_position().width > 0.6  # full width
    assert first_pair.get_position().width < 0.5  # half of it
    box = first_pair.get_position()
    assert box.width * width / (box.height * height) < 4


def test_panels_are_despined():
    for ax in _visible(plot_run(_trace())):
        assert not ax.spines["right"].get_visible()


def test_a_hairline_divides_each_panel_from_the_one_above():
    """The top panel has nothing above it, so it gets no rule."""
    axes = plot_run(_trace()).axes
    assert not axes[0].spines["top"].get_visible()
    assert all(ax.spines["top"].get_visible() for ax in axes[1:-1])


def test_only_the_bottom_panel_keeps_its_x_axis():
    """Panels share the axis, so repeating it draws four rules under one set of
    numbers."""
    axes = plot_run(_trace()).axes
    assert not axes[0].spines["bottom"].get_visible()
    assert axes[-1].spines["bottom"].get_visible()


def test_summary_fields_choose_the_panels():
    fig = plot_run(_trace(), summary_fields=("loss",))
    visible = _visible(fig)
    assert len(visible) == 2
    assert visible[0].get_ylabel() == "selection log prob"  # trajectories lead
    assert visible[-1].get_ylabel() == "loss"


def test_recovery_metrics_name_both_sides_of_every_comparison():
    """A curve labelled "Pearson" leaves the reader guessing what was compared
    with what, and whether the reference is signed or magnitude."""
    metrics = recovery_metrics(_trace(), torch.randn(N_CANDIDATES), top_k=(2,))
    assert set(metrics) == {"selection logit", "measured effect"}
    assert set(metrics["selection logit"]) == {
        "Pearson(selection log prob, |NIE|)",
        "Spearman(selection log prob, |NIE|)",
        "weighted tau'(selection log prob, top-20)",
        "top-2 overlap(selection log prob)",
    }
    for series in metrics["selection logit"].values():
        assert series.shape == (N_STEPS,)


def test_cumulative_objective_stays_undefined_until_a_candidate_is_drawn():
    """A candidate nothing has measured has no estimate, and a zero there would
    read as a measured absence of effect."""
    trace = _trace()
    accumulated = cumulative_objective(trace)
    assert torch.equal(accumulated.isnan(), trace.draws.cumsum(0) == 0)


def test_cumulative_objective_weights_by_how_often_a_candidate_was_drawn():
    trace = _trace()
    accumulated = cumulative_objective(trace)
    weighted = (torch.nan_to_num(trace.objective) * trace.draws).sum(0) / trace.draws.sum(0)
    drawn = trace.draws.sum(0) > 0
    assert torch.allclose(accumulated[-1][drawn], weighted[drawn], equal_nan=True)


def test_deconfounded_effect_recovers_an_additive_design():
    """Subsets score the sum of their members, so the fit has an exact answer up
    to the ridge shrinkage."""
    effect = torch.tensor([3.0, 2.0, 1.0, 0.0, 0.0, 0.0])
    solved = deconfounded_effect(_additive_trace(effect, k=3, n_steps=40, n_subsets=8), ridge=1e-6)
    assert torch.allclose(solved, effect - effect.mean(), atol=1e-3)


def test_deconfounded_effect_ranks_a_wide_rung_that_averaging_cannot():
    """The reason it exists: at k close to half the pool every candidate's own
    average is mostly the others, and the ranking washes out."""
    effect = torch.tensor([5.0, 4.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    trace = _additive_trace(effect, k=4, n_steps=60, n_subsets=8)
    top_three = set(deconfounded_effect(trace).topk(3).indices.tolist())
    assert top_three == {0, 1, 2}
    assert spearman(deconfounded_effect(trace), effect) > spearman(cumulative_objective(trace)[-1], effect)


def test_perfect_and_inverted_rankings_bracket_the_metrics():
    truth = torch.tensor([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
    assert pearson(truth, truth) == pytest.approx(1.0)
    assert spearman(truth, truth.flip(0)) == pytest.approx(-1.0)
    assert weighted_kendall_tau(truth, truth, depth=4) == pytest.approx(1.0)
    assert weighted_kendall_tau(-truth, truth, depth=4) == pytest.approx(0.0)
    assert top_n_overlap(truth, truth, 3) == pytest.approx(1.0)
    assert top_n_overlap(-truth, truth, 3) == pytest.approx(0.0)


def test_weighted_tau_sits_on_the_unit_interval():
    """Rescaled from scipy's [-1, 1] so it reads beside the other agreement
    curves, with 0.5 meaning no better than a coin."""
    torch.manual_seed(0)
    for _ in range(5):
        value = weighted_kendall_tau(torch.randn(30), torch.randn(30))
        assert 0.0 <= value <= 1.0


def test_weighted_tau_punishes_a_swap_at_the_top_more_than_one_deep_down():
    """The whole reason for the additive weighting: a method that misorders its
    top two is worse than one that misorders ranks 15 and 16."""
    truth = torch.arange(20, 0, -1).float()
    near_top, deep = truth.clone(), truth.clone()
    near_top[[0, 1]] = truth[[1, 0]]
    deep[[14, 15]] = truth[[15, 14]]
    assert weighted_kendall_tau(near_top, truth) < weighted_kendall_tau(deep, truth)


def test_coverage_counts_candidates_drawn_at_least_once():
    """The context for every ranking metric: candidates nothing has drawn are
    tied at their starting logit, so their order is whatever the sort does."""
    trace = _trace()
    assert trace.coverage.tolist() == (trace.draws.cumsum(0) > 0).sum(1).tolist()
    assert trace.coverage[0] <= trace.coverage[-1]


def test_metrics_score_the_whole_pool_at_every_step():
    """Scoring only the measured candidates would change the population from
    step to step and read as the estimates degrading."""
    trace = _trace()
    truth = torch.randn(N_CANDIDATES)
    metrics = recovery_metrics(trace, truth, top_k=(2,))
    for source in metrics.values():
        for series in source.values():
            assert not series.isnan().any()


def test_overlap_curve_runs_from_one_to_max_n():
    truth = torch.arange(10, 0, -1).float()
    curve = overlap_curve(truth, truth, max_n=6)
    assert curve.shape == (6,)
    assert (curve == 1.0).all()  # a perfect ranking recovers every prefix


def test_overlap_curve_stops_at_the_pool_size():
    truth = torch.arange(4, 0, -1).float()
    assert overlap_curve(truth, truth, max_n=30).shape == (4,)


def test_overlap_curve_shows_a_good_start_that_stalls():
    """The reason for the curve: one operating point cannot tell a method that
    finds its first few and then stops from one that keeps climbing."""
    truth = torch.arange(10, 0, -1).float()
    stalls = truth.clone()
    stalls[2:] = torch.randperm(8).float()  # top 2 right, rest scrambled
    curve = overlap_curve(stalls, truth, max_n=8)
    assert curve[0] == 1.0
    assert curve[-1] < 1.0


def test_curves_carry_a_band_only_when_seeds_are_given():
    truth = torch.randn(20)
    single = plot_overlap_curves({"one": truth}, truth, max_n=5)
    assert len(single.axes[0].collections) == 0  # no band
    many = plot_overlap_curves({"three": [truth, truth.roll(1), truth.roll(2)]}, truth, max_n=5)
    assert len(many.axes[0].collections) == 1


def test_cumulative_deconfounded_ends_where_the_one_shot_solve_does():
    """The running sums carry the centering exactly, so the last step of the
    incremental solve is the solve over the whole design."""
    effect = torch.randn(N_CANDIDATES)
    trace = _additive_trace(effect, k=4, n_steps=6, n_subsets=40)
    assert torch.allclose(cumulative_deconfounded(trace)[-1], deconfounded_effect(trace), atol=1e-5)


def test_cumulative_deconfounded_reports_one_row_per_step():
    trace = _additive_trace(torch.randn(N_CANDIDATES), k=4, n_steps=6, n_subsets=20)
    assert cumulative_deconfounded(trace).shape == (6, N_CANDIDATES)


def test_measured_effect_averages_at_k_one_and_solves_above_it():
    """Averaging measures a candidate only when a subset is one candidate."""
    effect = torch.randn(N_CANDIDATES)
    flat = _additive_trace(effect, k=1, n_steps=6, n_subsets=40)
    wide = _additive_trace(effect, k=8, n_steps=6, n_subsets=40)
    assert torch.equal(measured_effect(flat), cumulative_objective(flat))
    assert torch.equal(measured_effect(wide), cumulative_deconfounded(wide))


def test_measured_support_ranks_a_suppressor_the_logits_would_bury():
    """The point of reading the support off the measurement: a candidate whose
    effect is large and negative belongs in the junta, and an objective
    maximizing signed effect trains its logit to the bottom."""
    effect = torch.zeros(N_CANDIDATES)
    effect[1], effect[4] = 5.0, -4.0
    trace = _additive_trace(effect, k=2, n_steps=8, n_subsets=40)
    assert set(measured_support(trace, 2)) == {1, 4}

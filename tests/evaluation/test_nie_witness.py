"""Smoke coverage for :mod:`hydra.evaluation.nie_witness`.

The parametrized case runs the whole pipeline on each task in turn, with every
other task as a control, at a size chosen so the shapes are exercised and the
numbers are meaningless.
"""

import pytest
import torch

from hydra.evaluation import (
    TASKS,
    Baseline,
    NieWitnessConfig,
    NieWitnessExperiment,
    NieWitnessResult,
    WalkCurve,
    nie_witness,
)
from hydra.evaluation.nie_witness import (
    CHANCE,
    FLAT_LADDER,
    WANG_IOI_CIRCUIT,
    Gpt2Sites,
    LlamaSites,
    Qwen2Sites,
    Qwen3Sites,
    _slug,
    circuit_necessity_distance,
    circuit_necessity_ratio,
    necessity_curve,
    resolve_sites,
    scaled_ladder,
    sliced_wasserstein,
    top_magnitude,
    top_signed,
    unit_directions,
    wang_ordering,
    within_size_contrast,
)
from hydra.evaluation.nie_witness_evaluator import _EvaluatorMixin
from hydra.evaluation.nie_witness_harvest import _HarvestMixin
from hydra.evaluation.nie_witness_scorer import _ScorerMixin
from hydra.evaluation.nie_witness_worldrunner import _WorldRunnerMixin
from hydra.learning.junta import _dedupe, fit_ladder_to_budget


def test_within_size_contrast_separates_a_member_from_a_bystander():
    # Two sizes, three sites. Site 0 is in every high-scoring set, site 2 in none.
    member = torch.tensor([[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0], [1.0, 1.0, 0], [1.0, 0, 1.0], [0, 1.0, 1.0]])
    value = torch.tensor([2.0, 1.0, 0.0, 3.0, 2.0, 1.0])
    scores = within_size_contrast(member, value)
    assert scores[0] > scores[1] > scores[2]


def test_within_size_contrast_ignores_a_size_with_no_split():
    member = torch.tensor([[1.0, 1.0], [1.0, 1.0]])  # every site in every set
    scores = within_size_contrast(member, torch.tensor([1.0, 2.0]))
    assert torch.equal(scores, torch.zeros(2))


def test_readers_disagree_on_a_suppressive_site():
    sites = ["a", "b", "c"]
    values = torch.tensor([1.0, -4.0, 2.0])
    assert top_signed(values, sites) == ["c", "a", "b"]
    assert top_magnitude(values, sites) == ["b", "c", "a"]


def test_sliced_wasserstein_is_zero_on_a_cloud_against_itself():
    cloud = torch.randn(3, 5, 8)
    directions = unit_directions(8, 32)
    assert torch.allclose(sliced_wasserstein(cloud, cloud, directions), torch.zeros(3), atol=1e-6)


def test_sliced_wasserstein_reads_a_shift_and_ignores_the_order_of_the_positions():
    # A rigid shift by t moves every projection by the same amount, so W1 along a
    # unit direction is |t| times the cosine, and the mean over directions is
    # what the estimate converges to. Shuffling positions leaves the clouds equal.
    cloud = torch.randn(2, 6, 4)
    directions = unit_directions(4, 64, seed=1)
    shift = torch.tensor([0.0, 0.0, 0.0, 3.0])
    moved = sliced_wasserstein(cloud, cloud + shift, directions)
    expected = (shift @ directions).abs().mean()
    assert torch.allclose(moved, expected.expand(2), atol=1e-5)

    shuffled = cloud[:, torch.randperm(6)] + shift
    assert torch.allclose(sliced_wasserstein(cloud, shuffled, directions), moved, atol=1e-5)


def test_control_tasks_default_to_every_other_non_mib_task():
    config = NieWitnessConfig(task="ioi")
    controls = set(config.control_tasks())
    assert controls == {t for t in TASKS if t != "ioi" and not t.startswith("mib_")}
    assert any(t.startswith("mib_") for t in TASKS)


def test_unknown_task_is_rejected():
    with pytest.raises(ValueError, match="unknown task"):
        NieWitnessConfig(task="nonesuch")


def test_objective_defaults_to_nie():
    """Every existing script builds a NieWitnessConfig without naming
    ``objective``, so the default has to keep them scoring plain NIE."""
    assert NieWitnessConfig(task="ioi").objective == "nie"


def test_to_smoke_keeps_what_is_measured_and_shrinks_the_sizes():
    config = NieWitnessConfig(
        task="sva",
        model_name="Qwen/Qwen3-1.7B",
        objective="nie_pie_bottleneck",
        witness_pool="heads_and_mlp",
        other_tasks=("ioi",),
        kill_criterion="margin_removed",
        junta_arms=(("free", 0.0, (72, 40, 20, 10, 4, 1)), ("held", 1.0, FLAT_LADDER)),
        junta_k_ladder=(20, 10, 6, 3, 1),
        junta_measurement_min_draws=4,
        n_pairs=150,
        junta_steps=90,
    )
    smoke = config.to_smoke()
    assert smoke.smoke
    assert (smoke.task, smoke.model_name, smoke.objective) == ("sva", "Qwen/Qwen3-1.7B", "nie_pie_bottleneck")
    assert (smoke.witness_pool, smoke.other_tasks, smoke.kill_criterion) == (
        "heads_and_mlp",
        ("ioi",),
        "margin_removed",
    )
    assert smoke.junta_arms == (("free", 0.0, (4, 2, 1)), ("held", 1.0, FLAT_LADDER))
    assert smoke.junta_k_ladder == (4, 1)
    assert smoke.junta_measurement_min_draws == 2
    assert (smoke.n_pairs, smoke.junta_steps) == (8, 6)
    assert smoke.root != config.root


def test_to_smoke_of_a_default_config_matches_smoke_test():
    smoke = NieWitnessConfig(task="ioi").to_smoke()
    reference = NieWitnessConfig.smoke_test("ioi")
    assert smoke.junta_arms == reference.junta_arms
    assert smoke.junta_k_ladder == reference.junta_k_ladder == (4, 2)
    assert smoke.junta_measurement_min_draws is None


@pytest.mark.gpt2
def test_the_sweep_skips_a_rung_the_contrast_cannot_read(monkeypatch):
    # Every set at the pool size holds every candidate, so the within-size
    # contrast finds no split there and drops the whole block it scored.
    config = NieWitnessConfig.smoke_test("ioi", draws_per_k=((144, 3), (4, 3)))
    experiment = NieWitnessExperiment(config)
    scored = []
    monkeypatch.setattr(
        NieWitnessExperiment,
        "_sweep_block",
        lambda self, pci, regime, k, draws: scored.append(k) or [],
    )
    experiment._sweep(pci=None)
    assert set(scored) == {4}


@pytest.mark.gpt2
@pytest.mark.slow
@pytest.mark.parametrize("task", sorted(TASKS))
def test_smoke_run_ranks_and_transfers(task, tmp_path):
    config = NieWitnessConfig.smoke_test(task, root=tmp_path)
    experiment = NieWitnessExperiment(config)
    result = experiment.run()

    controls = set(TASKS) - {task}
    assert set(result.control_curves) == controls
    assert task not in result.control_curves
    assert set(result.control_baselines) == controls

    pool = sorted(experiment.candidates)
    for ranking in result.rankings.values():
        assert sorted(ranking.ordering) == pool

    # The distances are non-negative and the scaled variant divides by a
    # per-candidate constant, so the two orderings agree only by accident.
    for label in ("sliced W1", "sliced W1 (scaled)"):
        assert result.rankings[label].family == "baselines"
        assert (result.rankings[label].scores >= 0).all()

    for curves in [result.curves, *result.control_curves.values()]:
        assert set(curves) == set(result.rankings)
        for curve in curves.values():
            assert curve.k == list(config.k_walk)
            assert len(curve.top1) == len(curve.k) == len(curve.top5) == len(curve.margin_removed)
            assert len(curve.answer_over_foil) == len(curve.k)

    # k=0 patches nothing, so every ordering departs from the unpatched model. The
    # walk re-runs that world in its own chunk, so float32 leaves a little slack.
    for label in result.rankings:
        assert result.curves[label].margin_removed[0] == pytest.approx(0.0, abs=1e-3)
        assert result.curves[label].top1[0] == pytest.approx(result.baseline_test.top1)
        assert result.curves[label].top5[0] == pytest.approx(result.baseline_test.top5)
        for control, curves in result.control_curves.items():
            assert curves[label].top5[0] == pytest.approx(result.control_baselines[control].top5)

    # Faithfulness keeps the top k and patches the rest, so the last rung of the
    # ladder covers the pool, patches nothing and has to land on the full model.
    assert set(result.control_faithfulness) == controls
    for curves in [result.faithfulness, *result.control_faithfulness.values()]:
        assert set(curves) == set(result.rankings)
        for curve in curves.values():
            assert curve.proportion == list(config.faithfulness_proportions)
            assert len(curve.f) == len(curve.k) == len(curve.proportion)
            assert curve.k[-1] == len(experiment.candidates)
            assert curve.f[-1] == pytest.approx(1.0, abs=1e-3)
    assert experiment._proportion_grid()[0][1] >= 1  # a share below one candidate still asks for one

    # Naming no proportions walks every circuit size, which is what a real run does.
    every = NieWitnessExperiment(NieWitnessConfig.smoke_test(task, root=tmp_path, faithfulness_proportions=None))
    assert [k for _, k in every._proportion_grid()] == list(range(1, len(experiment.candidates) + 1))

    for name in [
        "main_walk_" + task,
        "main_faith_" + task,
        "transfer_summary",
        "kill_k",
        "triptych",
        "ranking_agreement",
    ]:
        assert result.figures[name].exists()
        assert tmp_path in result.figures[name].parents
    for name in ("cpr_summary", "cmd_summary"):
        assert result.figures[name].exists()
    for control in controls:
        assert result.figures["walk_" + control].exists()
        assert result.figures["faith_" + control].exists()
    assert set(result.junta_traces) == {(arm, seed) for arm, _, _ in config.junta_arms for seed in config.junta_seeds}
    # the k=1 and reverted arms have to walk their own ladders, or they are the
    # annealed arm under another name
    pool = len(result.rankings["random order"].ordering)
    for arm, _, rungs in config.junta_arms:
        assert result.figures[f"junta_{_slug(arm)}_s{config.junta_seeds[0]}"].exists()
        visited = _dedupe(result.junta_traces[arm, config.junta_seeds[0]].k.tolist())
        # FLAT_LADDER and RISING_LADDER are tags resolved against the pool, not
        # rungs, so the test asks the experiment to resolve them, staying in
        # sync with the real logic.
        asked = experiment._ladder(rungs)
        assert all(1 <= k <= pool for k in asked), f"{arm} asked for {asked} out of a pool of {pool}"
        assert visited == fit_ladder_to_budget(asked, config.junta_steps), f"{arm} walked {visited}"

    result.save()
    reloaded = NieWitnessResult.load(result.run_dir)
    assert set(reloaded.rankings) == set(result.rankings)
    assert reloaded.curves[list(result.rankings)[0]].k == list(config.k_walk)
    assert (result.run_dir / "summary.json").exists()


@pytest.mark.gpt2
@pytest.mark.slow
def test_smoke_run_trains_and_ranks_on_nie_plus_pie(tmp_path):
    """objective="nie_plus_pie" runs the same pipeline as the "nie" smoke test
    (sweep/grid scoring and junta training both switch to the combined
    objective, drawing base="both") and produces the same shapes."""
    config = NieWitnessConfig.smoke_test("ioi", root=tmp_path, objective="nie_plus_pie")
    experiment = NieWitnessExperiment(config)
    result = experiment.run()

    pool = sorted(experiment.candidates)
    for ranking in result.rankings.values():
        assert sorted(ranking.ordering) == pool
    assert set(result.junta_traces) == {(arm, seed) for arm, _, _ in config.junta_arms for seed in config.junta_seeds}
    for curves in [result.curves, *result.control_curves.values()]:
        for curve in curves.values():
            assert curve.k == list(config.k_walk)


@pytest.mark.gpt2
@pytest.mark.slow
def test_smoke_run_trains_and_ranks_on_pie(tmp_path):
    """objective="pie" runs the same pipeline as the "nie" smoke test, scoring
    the pure indirect effect alone (sweep/grid scoring and junta training both
    switch to drawing base="alternative") and produces the same shapes."""
    config = NieWitnessConfig.smoke_test("ioi", root=tmp_path, objective="pie")
    experiment = NieWitnessExperiment(config)
    result = experiment.run()

    pool = sorted(experiment.candidates)
    for ranking in result.rankings.values():
        assert sorted(ranking.ordering) == pool
    assert set(result.junta_traces) == {(arm, seed) for arm, _, _ in config.junta_arms for seed in config.junta_seeds}
    for curves in [result.curves, *result.control_curves.values()]:
        for curve in curves.values():
            assert curve.k == list(config.k_walk)


@pytest.mark.gpt2
@pytest.mark.slow
def test_cache_resumes_a_run_and_redraw_needs_no_forward_pass(tmp_path):
    # smoke mode deliberately reads and writes no cache, so the cache path needs
    # a run with smoke off at the same size.
    config = NieWitnessConfig.smoke_test("ioi", root=tmp_path, other_tasks=("induction",), smoke=False)
    first = NieWitnessExperiment(config).run()
    cache = first.run_dir / "cache"
    assert (cache / "grid.pt").exists()
    assert (cache / "wasserstein.pt").exists()
    assert (cache / "walk_ioi.pt").exists()
    assert (cache / "faithful_ioi.pt").exists()
    assert sorted(path.name for path in (cache / "sweep").iterdir())

    stamps = {path: path.stat().st_mtime_ns for path in cache.rglob("*.pt")}
    second = NieWitnessExperiment(config).run()
    assert {path: path.stat().st_mtime_ns for path in cache.rglob("*.pt")} == stamps
    assert second.curves["random order"].top5 == first.curves["random order"].top5

    refreshed = NieWitnessExperiment(
        NieWitnessConfig.smoke_test("ioi", root=tmp_path, other_tasks=("induction",), smoke=False, refresh=("walk",))
    ).run()
    assert (cache / "walk_ioi.pt").stat().st_mtime_ns > stamps[cache / "walk_ioi.pt"]
    assert (cache / "grid.pt").stat().st_mtime_ns == stamps[cache / "grid.pt"]
    # the complements live in their own file, so refreshing the walk leaves them alone
    assert (cache / "faithful_ioi.pt").stat().st_mtime_ns == stamps[cache / "faithful_ioi.pt"]
    assert refreshed.curves["random order"].k == list(config.k_walk)

    NieWitnessExperiment(
        NieWitnessConfig.smoke_test(
            "ioi", root=tmp_path, other_tasks=("induction",), smoke=False, refresh=("faithful",)
        )
    ).run()
    assert (cache / "faithful_ioi.pt").stat().st_mtime_ns > stamps[cache / "faithful_ioi.pt"]

    for path in first.figures.values():
        path.unlink()
    redrawn = NieWitnessExperiment(config).redraw()
    assert all(path.exists() for path in redrawn.figures.values())

    # Editing the script after a run must not relabel its figures with a pool the
    # numbers never used, so a redraw falls back to the configuration it saved.
    # The per-task scripts name their run, which is what holds the directory
    # still while the rest of the configuration moves.
    moved = NieWitnessConfig.smoke_test(
        "ioi",
        root=tmp_path,
        name=config.slug,
        other_tasks=("induction",),
        smoke=False,
        candidate_pool="heads_and_mlp",
    )
    again = NieWitnessExperiment(moved).redraw()
    assert again.config.candidate_pool == "heads"
    assert all(path.exists() for path in again.figures.values())


def _walk(k, margin=None, top1=None, top5=None, over=None):
    n = len(k)
    return WalkCurve(
        k=list(k),
        margin_removed=list(margin if margin is not None else [0.0] * n),
        margin_removed_clean=[0.0] * n,
        top1=list(top1 if top1 is not None else [0.0] * n),
        top5=list(top5 if top5 is not None else [0.0] * n),
        answer_over_foil=list(over if over is not None else [0.5] * n),
    )


def _baseline(top1=1.0, top5=1.0, over=1.0):
    return Baseline(margin=3.0, full_patch_margin=0.0, top1=top1, top5=top5, correct_over_incorrect=over, n_prompts=10)


def test_a_walk_that_removes_everything_at_once_scores_one_and_no_distance():
    curve = _walk((0, 1, 2), margin=[0.0, 1.0, 1.0])
    assert circuit_necessity_ratio(curve, _baseline()) == pytest.approx(1.0)
    assert circuit_necessity_distance(curve, _baseline()) == pytest.approx(0.0)


def test_a_walk_that_removes_nothing_scores_zero_and_the_full_distance():
    curve = _walk((0, 1, 2), margin=[0.0, 0.0, 0.0])
    assert circuit_necessity_ratio(curve, _baseline()) == pytest.approx(0.0)
    assert circuit_necessity_distance(curve, _baseline()) == pytest.approx(1.0)


def test_the_unpatched_rung_is_left_out_of_both_scores():
    # k=0 removes nothing whoever ordered the pool, so including it would drag
    # every ordering down by the same amount and shrink the spread.
    curve = _walk((0, 1), margin=[0.0, 1.0])
    assert circuit_necessity_ratio(curve, _baseline()) == pytest.approx(1.0)


def test_overshoot_lifts_the_ratio_and_the_distance_together():
    curve = _walk((0, 1), margin=[0.0, 1.5])
    assert circuit_necessity_ratio(curve, _baseline()) == pytest.approx(1.5)
    assert circuit_necessity_distance(curve, _baseline()) == pytest.approx(0.5)


def test_the_two_way_contrast_measures_its_headroom_from_chance():
    # Falling to chance is a complete kill, so it scores exactly one.
    curve = _walk((0, 1), over=[1.0, CHANCE])
    assert circuit_necessity_ratio(curve, _baseline(), "answer_over_foil") == pytest.approx(1.0)
    # The foil winning every prompt is twice that, which the distance penalises.
    below = _walk((0, 1), over=[1.0, 0.0])
    assert circuit_necessity_ratio(below, _baseline(), "answer_over_foil") == pytest.approx(2.0)
    assert circuit_necessity_distance(below, _baseline(), "answer_over_foil") == pytest.approx(1.0)


def test_a_score_that_starts_on_its_floor_has_nothing_to_remove():
    curve = _walk((0, 1), top1=[0.0, 0.0])
    assert necessity_curve(curve, _baseline(top1=0.0), "top1") is None
    assert circuit_necessity_ratio(curve, _baseline(top1=0.0), "top1") != circuit_necessity_ratio(
        curve, _baseline(top1=0.0), "top1"
    )  # nan


def test_an_unknown_walk_row_is_rejected():
    with pytest.raises(ValueError, match="unknown walk row"):
        necessity_curve(_walk((0, 1)), _baseline(), "perplexity")


# ---------------------------------------------------------------------------
# MLP writes in the pools
#
# The published circuits for arithmetic and greater-than run through the MLPs,
# so those runs need an MLP write that is both patchable as a candidate and
# holdable as a witness. Its graph node is the bare module path while the site
# that patches it carries a ``:out`` hook, and reconciling the two is what
# ``hydra.graph.site_to_node`` does; these pin the result at the pool level.
# ---------------------------------------------------------------------------


def _sites_for(model_name):
    return Gpt2Sites() if model_name == "gpt2" else Qwen3Sites(layers=28, heads_per_layer=16)


@pytest.mark.parametrize("model_name, layers", [("gpt2", 12), ("Qwen/Qwen3-1.7B-Base", 28)])
def test_heads_and_mlp_puts_one_mlp_write_per_layer_in_the_candidates(model_name, layers, tmp_path):
    sites = _sites_for(model_name)
    heads, mlps = sites.all_heads(), sites.all_mlps()
    assert len(mlps) == layers
    assert set(mlps).isdisjoint(heads)
    # what NieWitnessExperiment assembles for each pool setting
    assert len(heads) + len(mlps) == len(heads + mlps)


@pytest.mark.parametrize("model_name", ["gpt2", "Qwen/Qwen3-1.7B-Base"])
@pytest.mark.parametrize("pool", ["heads", "heads_and_mlp"])
def test_the_witness_pool_follows_the_candidate_pool_by_default(model_name, pool, tmp_path):
    """Patching an MLP write turned out to be too coarse to read as a circuit
    component, so a heads-only run holds heads only. The two pools moving
    together is the default; ``witness_pool`` is what separates them again.
    """
    config = NieWitnessConfig(
        task="arithmetic", model_name=model_name, candidate_pool=pool, root=tmp_path, name=f"probe_{pool}"
    )
    experiment = NieWitnessExperiment(config)
    assert set(experiment.candidates) == set(experiment.witness_pool)
    has_mlp = any(".mlp." in site for site in experiment.candidates)
    assert has_mlp == (pool == "heads_and_mlp")
    assert any(".mlp." in site for site in experiment.witness_pool) == has_mlp


@pytest.mark.parametrize("model_name", ["gpt2", "Qwen/Qwen3-1.7B-Base"])
def test_witness_pool_can_hold_mlps_without_making_them_candidates(model_name, tmp_path):
    """The arrangement every earlier run used, kept reachable: an MLP write can
    mediate a candidate's effect and be held for it without being patched as a
    candidate itself."""
    config = NieWitnessConfig(
        task="arithmetic",
        model_name=model_name,
        candidate_pool="heads",
        witness_pool="heads_and_mlp",
        root=tmp_path,
        name="probe_split",
    )
    experiment = NieWitnessExperiment(config)
    assert not any(".mlp." in site for site in experiment.candidates)
    assert any(".mlp." in site for site in experiment.witness_pool)
    assert set(experiment.candidates) < set(experiment.witness_pool)


@pytest.mark.parametrize("model_name", ["gpt2", "Qwen/Qwen3-1.7B-Base"])
def test_adding_the_mlps_widens_the_annealing_ladder(model_name, tmp_path):
    """The rungs are shares of the pool, so a pool that grows takes them with it.

    Without this the MLP writes would join the pool while each candidate's
    evidence thinned, since draws per candidate is steps x subsets x mean(rung)
    over the pool.
    """
    ladders = {}
    for pool in ("heads", "heads_and_mlp"):
        config = NieWitnessConfig(
            task="arithmetic", model_name=model_name, candidate_pool=pool, root=tmp_path, name=f"probe_{pool}"
        )
        experiment = NieWitnessExperiment(config)
        ladders[pool] = experiment._ladder(None)
        assert ladders[pool] == scaled_ladder(len(experiment.candidates))

    wider = ladders["heads_and_mlp"]
    narrower = ladders["heads"]
    assert wider != narrower
    assert all(a >= b for a, b in zip(wider, narrower)), f"{wider} should not sit under {narrower}"


def test_the_derived_ladder_reproduces_the_one_gpt2_ran_with():
    """144 candidates must give (72, 32, 16, 4), or deriving the ladder would
    silently restate every heads-only GPT-2 result."""
    assert scaled_ladder(144) == (72, 32, 16, 4)


@pytest.mark.gpt2
@pytest.mark.slow
def test_a_run_over_a_mixed_pool_harvests_and_ranks_the_mlp_writes(tmp_path):
    """End to end: an MLP write survives into the candidate pool, gets harvested
    for patching, and comes back with a rank like any other candidate."""
    config = NieWitnessConfig.smoke_test(
        "arithmetic", root=tmp_path, candidate_pool="heads_and_mlp", other_tasks=("ioi",)
    )
    experiment = NieWitnessExperiment(config)
    mlp_candidates = [c for c in experiment.candidates if ".mlp." in c]
    assert mlp_candidates

    result = experiment.run()
    for ranking in result.rankings.values():
        assert set(mlp_candidates) <= set(ranking.ordering), "an MLP candidate must be ranked, not dropped"


# ---------------------------------------------------------------------------
# Site layouts for every registered architecture.
#
# Llama and Qwen2 were wired into resolve_sites/TransformerSites alongside
# GPT-2 and Qwen3, but every test above (and the fixtures the rest of this
# module shares) only ever builds a Gpt2Sites or a Qwen3Sites. These exercise
# LlamaSites/Qwen2Sites and resolve_sites's dispatch for both, so these tests
# catch a mistake in _BLOCK_LAYOUT or _sites_for for either architecture, the
# coverage hydra.utils.heads's own tests cannot give since they never go
# through nie_witness.py at all.
# ---------------------------------------------------------------------------


def test_llama_sites_layout_matches_the_registered_llama_geometry():
    sites = LlamaSites(layers=2, heads_per_layer=4)
    assert sites.top_level_class == "LlamaForCausalLM"
    assert sites.head(0, 0) == "model.layers.0.self_attn.o_proj:in:head0"
    assert sites.head(1, 3) == "model.layers.1.self_attn.o_proj:in:head3"
    assert sites.mlp(1) == "model.layers.1.mlp.down_proj:out"
    assert len(sites.all_heads()) == 2 * 4
    assert len(sites.all_mlps()) == 2
    assert set(sites.all_heads()).isdisjoint(sites.all_mlps())


def test_qwen2_sites_layout_matches_the_registered_qwen2_geometry():
    sites = Qwen2Sites(layers=2, heads_per_layer=4)
    assert sites.top_level_class == "Qwen2ForCausalLM"
    assert sites.head(0, 0) == "model.layers.0.self_attn.o_proj:in:head0"
    assert sites.mlp(1) == "model.layers.1.mlp.down_proj:out"
    assert len(sites.all_heads()) == 2 * 4
    assert len(sites.all_mlps()) == 2


@pytest.mark.parametrize(
    "sites_factory,model_cls_name,config_cls_name",
    [
        (lambda: LlamaSites(layers=2, heads_per_layer=4), "LlamaForCausalLM", "LlamaConfig"),
        (lambda: Qwen2Sites(layers=2, heads_per_layer=4), "Qwen2ForCausalLM", "Qwen2Config"),
    ],
    ids=["llama", "qwen2"],
)
def test_llama_and_qwen2_sites_navigate_a_real_small_model(sites_factory, model_cls_name, config_cls_name):
    """``attention_projections``/``mlp_projections``/``token_embedding`` are
    what a NieWitnessExperiment run actually calls; a site *string* can be
    right while the navigation helpers that dereference it are wrong (a stale
    ``block_prefix``, an ``attn_attr``/``mlp_attr`` typo). Only exercised
    through ``hydra.utils.heads`` before this, never through these methods.
    """
    import transformers

    config_cls = getattr(transformers, config_cls_name)
    model_cls = getattr(transformers, model_cls_name)
    config = config_cls(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=4,
        vocab_size=50,
    )
    model = model_cls(config)
    sites = sites_factory()

    attn_projs = sites.attention_projections(model)
    mlp_projs = sites.mlp_projections(model)
    assert len(attn_projs) == 2
    assert len(mlp_projs) == 2
    assert all(isinstance(p, torch.nn.Linear) for p in attn_projs)
    assert all(isinstance(p, torch.nn.Linear) for p in mlp_projs)
    assert attn_projs[0] is model.model.layers[0].self_attn.o_proj
    assert mlp_projs[1] is model.model.layers[1].mlp.down_proj
    assert sites.token_embedding(model) is model.model.embed_tokens


def test_resolve_sites_dispatches_the_llama_architecture(monkeypatch):
    """Llama has no small cached checkpoint the way gpt2/Qwen3 do here, so this
    drives ``resolve_sites`` against a stand-in config: the point is to
    exercise the registry-lookup and ``_BLOCK_LAYOUT``/``_sites_for`` plumbing
    inside ``resolve_sites`` itself.
    """

    class _FakeLlamaConfig:
        architectures = ["LlamaForCausalLM"]
        num_hidden_layers = 4
        num_attention_heads = 8
        num_key_value_heads = 2
        head_dim = 16

    monkeypatch.setattr(nie_witness.AutoConfig, "from_pretrained", lambda name: _FakeLlamaConfig())
    sites = resolve_sites("stand-in/llama")

    assert sites.top_level_class == "LlamaForCausalLM"
    assert sites.layers == 4
    assert sites.heads_per_layer == 8
    assert sites.head(0, 0) == "model.layers.0.self_attn.o_proj:in:head0"
    assert sites.mlp(3) == "model.layers.3.mlp.down_proj:out"
    assert sites.logits_site == "lm_head:out:posEND"


def test_resolve_sites_for_a_real_qwen2_checkpoint():
    """A real ``AutoConfig.from_pretrained`` round trip for the architecture
    ``test_resolve_sites_dispatches_the_llama_architecture`` above has to fake:
    proof the dispatch also works off a checkpoint's real config, beyond the
    hand-built stand-in above.
    """
    sites = resolve_sites("Qwen/Qwen2.5-1.5B")
    assert sites.top_level_class == "Qwen2ForCausalLM"
    assert sites.layers == 28
    assert sites.heads_per_layer == 12
    assert sites.head(0, 0) == "model.layers.0.self_attn.o_proj:in:head0"
    assert len(sites.all_heads()) == 28 * 12


def test_resolve_sites_rejects_an_unregistered_architecture(monkeypatch):
    class _FakeUnknownConfig:
        architectures = ["SomeFutureModelForCausalLM"]
        num_hidden_layers = 4

    monkeypatch.setattr(nie_witness.AutoConfig, "from_pretrained", lambda name: _FakeUnknownConfig())
    with pytest.raises(ValueError, match="no attention class registered"):
        resolve_sites("stand-in/unknown")


# ---------------------------------------------------------------------------
# Mixin composition: NieWitnessExperiment(_HarvestMixin, _ScorerMixin, _EvaluatorMixin)
# is a diamond, since both _ScorerMixin and _EvaluatorMixin inherit
# _WorldRunnerMixin. The MRO already linearizes cleanly today (no method is
# defined in more than one of these classes, and the only __init__ in the
# whole hierarchy lives on NieWitnessExperiment itself), but a future mixin
# reshuffle could break that silently, so this guards it as a regression test.
# ---------------------------------------------------------------------------


def test_mixin_diamond_linearizes_to_one_world_runner_mixin():
    mro = NieWitnessExperiment.__mro__
    assert mro.count(_WorldRunnerMixin) == 1
    assert (
        mro.index(_HarvestMixin) < mro.index(_ScorerMixin) < mro.index(_EvaluatorMixin) < mro.index(_WorldRunnerMixin)
    )


def test_no_method_is_defined_in_more_than_one_mixin():
    """A name present on two of these classes would have one silently shadow
    the other through the MRO. Cheap to check for directly, since the fix
    otherwise depends on noticing a specific behavior go missing."""
    mixins = (_HarvestMixin, _ScorerMixin, _EvaluatorMixin, _WorldRunnerMixin)
    own_names: dict[type, set[str]] = {cls: {name for name in vars(cls) if not name.startswith("__")} for cls in mixins}
    for i, a in enumerate(mixins):
        for b in mixins[i + 1 :]:
            overlap = own_names[a] & own_names[b]
            assert not overlap, f"{a.__name__} and {b.__name__} both define {overlap}"


# ---------------------------------------------------------------------------
# The published circuit as a baseline
# ---------------------------------------------------------------------------


def test_the_wang_circuit_is_twenty_six_heads_in_seven_classes():
    """Wang et al. (2022) report 26 heads for IOI in GPT-2 small. A head that
    drifted in or out of this table would move the baseline silently."""
    assert len(WANG_IOI_CIRCUIT) == 7
    heads = [head for _, class_heads in WANG_IOI_CIRCUIT for head in class_heads]
    assert len(heads) == 26
    assert len(set(heads)) == 26, "a head must not appear in two classes"
    assert all(0 <= layer < 12 and 0 <= head < 12 for layer, head in heads)


def test_wang_ordering_puts_the_circuit_first_and_covers_the_pool():
    sites = Gpt2Sites()
    pool = sites.all_heads() + sites.all_mlps()
    ordering = wang_ordering(sites, pool, seed=0)

    assert sorted(ordering) == sorted(pool), "the ordering must be a permutation of the pool"
    circuit = {sites.head(layer, head) for _, heads in WANG_IOI_CIRCUIT for layer, head in heads}
    assert set(ordering[:26]) == circuit
    # k=26 is the one circuit size where the walk patches exactly what the paper
    # names; the ordering within and beyond it is a construction of ours.
    assert not any(".mlp." in site for site in ordering[:26])


def test_wang_ordering_leads_with_the_name_movers():
    """The primary path first: name movers write the IO token, so a small
    circuit needs them before anything that merely feeds them."""
    sites = Gpt2Sites()
    ordering = wang_ordering(sites, sites.all_heads(), seed=0)
    assert set(ordering[:3]) == {sites.head(9, 6), sites.head(9, 9), sites.head(10, 0)}
    # The authors' released code annotates this list "# by importance".
    assert ordering[0] == sites.head(9, 9)
    # Backup name movers only fire once the name movers are ablated, and the
    # negative name movers rank last: patching them raises the margin, and
    # top_signed puts a site that helps outside any circuit meant to be removed.
    by_class = dict(WANG_IOI_CIRCUIT)
    backups = {sites.head(layer, head) for layer, head in by_class["backup name mover"]}
    negatives = {sites.head(layer, head) for layer, head in by_class["negative name mover"]}
    assert set(ordering[16:24]) == backups
    assert set(ordering[24:26]) == negatives


def test_wang_ordering_shuffles_what_the_paper_does_not_name():
    """Left in pool order the tail would sort by layer, lending the curve past
    the circuit a shape the paper never claimed."""
    sites = Gpt2Sites()
    pool = sites.all_heads() + sites.all_mlps()
    tail = wang_ordering(sites, pool, seed=0)[26:]
    assert tail != [site for site in pool if site not in set(wang_ordering(sites, pool)[:26])]
    assert wang_ordering(sites, pool, seed=0) == wang_ordering(sites, pool, seed=0), "must be deterministic"
    assert wang_ordering(sites, pool, seed=1) != wang_ordering(sites, pool, seed=0)


def test_wang_ranking_is_only_built_for_gpt2_on_ioi(tmp_path):
    """The circuit is a claim about one model on one task."""
    for model_name, task, expected in [
        ("gpt2", "ioi", True),
        ("gpt2", "arithmetic", False),
        ("Qwen/Qwen3-1.7B-Base", "ioi", False),
    ]:
        config = NieWitnessConfig(
            task=task,
            model_name=model_name,
            candidate_pool="heads_and_mlp",
            root=tmp_path,
            name=f"w_{model_name}_{task}",
        )
        ranking = NieWitnessExperiment(config)._wang_ranking()
        assert (ranking is not None) == expected, f"{model_name}/{task}"
        if ranking is not None:
            assert ranking.family == "baselines"
            assert (ranking.scores >= 0).all()
            assert top_signed(ranking.scores, NieWitnessExperiment(config).candidates) == ranking.ordering


@pytest.mark.gpt2
def test_eap_batching_changes_no_score(tmp_path):
    """``_eap`` holds an autograd graph over every layer, so it runs the prompts
    in chunks of ``score_chunk``. The objective sums over prompts and the hooks
    accumulate gradients additively, so the chunking must be exact rather than
    approximate: one undivided pass and several must agree.
    """
    scores = {}
    for chunk in (2, 64):  # 64 exceeds the smoke pool, so that pass is undivided
        config = NieWitnessConfig.smoke_test("ioi", root=tmp_path / f"c{chunk}", score_chunk=chunk)
        experiment = NieWitnessExperiment(config)
        prompts, _ = experiment._split(experiment._prompts("ioi"))
        scores[chunk] = experiment._eap(prompts, ig_steps=2)

    torch.testing.assert_close(scores[2], scores[64], atol=1e-4, rtol=1e-4)
    assert torch.isfinite(scores[2]).all()


@pytest.mark.gpt2
def test_score_prompt_batch_matches_an_unchunked_call(tmp_path):
    """world_batch only bounds _run_sets' memory along the world axis; the
    pair axis is score_prompt_batch's job, which objective="nie_plus_pie"
    needs once base="both" (scoring both directions in one forward pass)
    roughly doubles memory per pair. Chunking it must be exact, the same
    guarantee world_batch already carries."""
    scores = {}
    for pair_batch in (3, None):  # None leaves the pool (8 train pairs) whole, undivided
        config = NieWitnessConfig.smoke_test(
            "ioi",
            root=tmp_path / f"p{pair_batch}",
            n_pairs=16,
            train_split=0.5,
            objective="nie_plus_pie",
            score_prompt_batch=pair_batch,
        )
        experiment = NieWitnessExperiment(config)
        prompts, _ = experiment._split(experiment._prompts("ioi"))
        pci = experiment._build_pci(prompts)
        sets = [[site] for site in experiment.candidates[:5]]
        scores[pair_batch] = experiment._score(pci, sets, "free")

    torch.testing.assert_close(scores[3], scores[None], atol=1e-4, rtol=1e-4)
    assert torch.isfinite(scores[3]).all()


# ---------------------------------------------------------------------------
# The scored target has to be the token the readout position actually predicts
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("model_name", ["gpt2", "Qwen/Qwen3-1.7B-Base"])
@pytest.mark.parametrize("task", ["arithmetic", "sva"])
def test_the_scored_target_is_the_answers_first_token_in_context(model_name, task):
    """The walk reads one position, ``lm_head:out:posEND``, so ``correct_tokenIDs``
    has to hold the token the model emits *there*.

    Qwen spells ``" 94"`` as ``[" ", "9", "4"]``. Leaving the separator on the
    answer scored ``" "``; moving to the first content token scored ``"9"`` one
    position too late, whose rank there was 108, so top-1 was structurally 0%
    however much was patched. Only the tasks that expose their raw answer string
    can be checked this way, which is also where multi-token answers arise.
    """
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token
    clean, alternative = TASKS[task](8, tokenizer, 0)

    def answers_of(dataset):
        """Whichever way this dataset exposes its answer strings."""
        if hasattr(dataset, "correct_answers"):
            return list(dataset.correct_answers)
        key = "clean_answer" if dataset.side == "clean" else "patch_answer"
        return [record[key] for record in dataset.records]

    for dataset in (clean, alternative):
        answers = answers_of(dataset)
        for i in range(len(dataset)):
            prompt = dataset.sentences[i]
            answer = answers[i]
            prefix = tokenizer.encode(prompt, add_special_tokens=False)
            joint = tokenizer.encode(prompt + answer, add_special_tokens=False)
            assert joint[: len(prefix)] == prefix, f"{answer!r} retokenised the prompt"
            assert joint[len(prefix)] == dataset.correct_tokenIDs[i], (
                f"{model_name}/{task}: scored {tokenizer.decode([dataset.correct_tokenIDs[i]])!r} "
                f"but the readout position emits {tokenizer.decode([joint[len(prefix)]])!r}"
            )


@pytest.mark.parametrize("model_name, fuses", [("gpt2", True), ("Qwen/Qwen3-1.7B-Base", False)])
def test_the_separator_side_follows_the_tokenizer(model_name, fuses):
    """GPT-2 fuses the space into the answer token, so the separator stays on the
    answer; a trailing-space prompt is off-distribution for byte-level BPE and
    costs it 2.6 to 4.4 nats. Qwen does not fuse, so the separator moves."""
    from transformers import AutoTokenizer

    from hydra.evaluation.nie_witness import _separator_fuses

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token
    assert _separator_fuses(tokenizer) is fuses

    clean, _ = TASKS["arithmetic"](4, tokenizer, 0)
    assert clean.space_in_prompt is not fuses
    assert clean.sentences[0].endswith(" ") is not fuses

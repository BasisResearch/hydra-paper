import inspect

import pyro
import pyro.poutine as poutine
import pytest
import torch
from chirho.interventional.handlers import do

from hydra.estimands import mediation
from hydra.estimands.mediation import (
    natural_indirect_effect,
    nie_pie_bottleneck,
    nie_plus_pie,
    pci_causal_impact,
    pure_indirect_effect,
    soft_min,
)
from hydra.pci import PCI
from hydra.utils.io import Query, SampleResult
from tests.estimands.conftest import HEADS, build_toy_pci

# Enough draws to keep the convergence checks off the flaky edge: a few
# thousand over a 2-candidate, 6-pair pool leaves each candidate several
# hundred observations.
_MC_KWARGS = {"n_worlds": 2000, "world_batch_size": 50, "data_batch_size": 3}


def _logit_diff(target_logits: torch.Tensor) -> torch.Tensor:
    return target_logits[..., 0] - target_logits[..., 1]


def _forced_target_logits(llm_sampler, actions: dict, encoding: dict) -> torch.Tensor:
    """Ground truth for every check below: force ``actions`` with a plain
    chirho do(), run ``encoding`` through the model, and read the target logits
    off the trace. Independent of LLMSampler's base=/world-batching machinery,
    which is what makes it worth comparing against."""
    with torch.no_grad(), do(actions=actions):
        with poutine.trace() as tr:
            llm_sampler.pm(**encoding)
    logits = tr.trace.nodes[llm_sampler.logits_site]["value"]
    assert logits is not None, f"{llm_sampler.logits_site} carried no value in the trace"
    return logits.squeeze(1).gather(1, llm_sampler.target_ids)


def _select(result, candidate: str) -> torch.Tensor:
    """This candidate's rows out of an EffectSample's full (n_worlds,
    data_batch_size) values, the grouping every test here does by hand,
    exactly as a real caller would. ``active`` is (n_worlds, n_candidates), so
    a column of it selects the worlds that candidate was in."""
    return result.values[result.active[:, result.candidate_names.index(candidate)]]


def _nie(pci: PCI, metric, *, n_worlds: int, world_batch_size: int, data_batch_size: int, **sample_kwargs):
    """Two-step helper mirroring the intended real usage: draw a factual
    SampleResult via pci.sample(), then reduce it with natural_indirect_effect,
    which never samples anything itself."""
    result = pci.sample(
        n_worlds=n_worlds,
        world_batch_size=world_batch_size,
        batch_size=data_batch_size,
        base="factual",
        **sample_kwargs,
    )
    return natural_indirect_effect(result, pci.llm_sampler.clean()["target_logits"], metric)


def _pie(pci: PCI, metric, *, n_worlds: int, world_batch_size: int, data_batch_size: int, **sample_kwargs):
    result = pci.sample(
        n_worlds=n_worlds,
        world_batch_size=world_batch_size,
        batch_size=data_batch_size,
        base="alternative",
        **sample_kwargs,
    )
    return pure_indirect_effect(result, pci.llm_sampler.alternative()["target_logits"], metric)


def test_mediation_module_has_no_dependency_on_pci() -> None:
    """The SampleResult-in, EffectSample-out design means the estimands never
    call pci.sample(), touch a model, or draw a random number. Checked at the
    source level: a behavioral check cannot tell "does not need PCI" from
    "happens not to use it this call"."""
    source = inspect.getsource(mediation)
    assert "hydra.pci" not in source
    assert "PCI" not in source


def test_works_on_a_hand_built_sample_result_with_no_pci_involved() -> None:
    """Any SampleResult works, including one nothing in this codebase
    produced. This one is built by hand: no PCI, no LLMSampler, no model."""
    query = Query(
        i_s=["a", "b"],
        i_n=["c", "d"],
        candidates=["site.a", "site.b"],
        witnesses=[],
        target_tokens=[["t0", "t1"], ["t0", "t1"]],
    )
    n_worlds = 4
    result = SampleResult(
        query=query,
        candidate_indicators={
            "site.a": torch.tensor([1.0, 0.0, 1.0, 0.0]),
            "site.b": torch.tensor([0.0, 1.0, 0.0, 1.0]),
        },
        witness_indicators={},
        logits=torch.zeros(n_worlds, 2, 5),
        target_logits=torch.tensor(
            [[[1.0, 0.0], [1.0, 0.0]], [[2.0, 0.0], [2.0, 0.0]], [[3.0, 0.0], [3.0, 0.0]], [[4.0, 0.0], [4.0, 0.0]]]
        ),
    )
    baseline_target_logits = torch.zeros(2, 2)  # both pairs' unpatched (io, s) logits
    result_effect = natural_indirect_effect(result, baseline_target_logits, _logit_diff)
    assert result_effect.candidate_names == ["site.a", "site.b"]
    assert result_effect.active.tolist() == [[True, False], [False, True], [True, False], [False, True]]
    torch.testing.assert_close(
        result_effect.values, torch.tensor([[-1.0, -1.0], [-2.0, -2.0], [-3.0, -3.0], [-4.0, -4.0]])
    )


def test_natural_indirect_effect_matches_hand_rolled_do(toy_pci):
    """NIE for one candidate must match forcing that site to its own
    alternative activation on the factual encoding. The do() names no witness
    action, so agreement also proves no witness is silently active in the
    sampled result, even though toy_pci carries a real pool (witness_k=2, default
    witnesses=None). NIE is baseline minus patched, Pearl's TE=NDE+NIE
    convention, so the sign is opposite the raw do() difference."""
    assert toy_pci.witness_sampler is not None
    candidate = toy_pci.candidates[0]
    llm_sampler = toy_pci.llm_sampler
    clean_vals, alternative_vals = llm_sampler.clean(), llm_sampler.alternative()

    forced = _forced_target_logits(llm_sampler, {candidate: alternative_vals[candidate]}, llm_sampler._enc_s)
    expected = _logit_diff(clean_vals["target_logits"]) - _logit_diff(forced)
    result = _nie(toy_pci, _logit_diff, **_MC_KWARGS)
    actual = _select(result, candidate)
    torch.testing.assert_close(actual.mean(), expected.mean(), atol=0.01, rtol=0.1)


def test_pure_indirect_effect_matches_hand_rolled_do(toy_pci):
    """The mirror image of the NIE check above: force the site to its CLEAN
    activation on the ALTERNATIVE encoding. PIE is patched minus baseline
    (Robins & Greenland's pure indirect effect), so it matches the raw do()
    difference directly."""
    candidate = toy_pci.candidates[0]
    llm_sampler = toy_pci.llm_sampler
    clean_vals, alternative_vals = llm_sampler.clean(), llm_sampler.alternative()

    forced = _forced_target_logits(llm_sampler, {candidate: clean_vals[candidate]}, llm_sampler._enc_n)
    expected = _logit_diff(forced) - _logit_diff(alternative_vals["target_logits"])
    result = _pie(toy_pci, _logit_diff, **_MC_KWARGS)
    actual = _select(result, candidate)
    torch.testing.assert_close(actual.mean(), expected.mean(), atol=0.01, rtol=0.1)


def test_result_is_one_full_row_per_world_no_gaps(toy_pci):
    """EffectSample groups and filters nothing internally. One complete
    (n_worlds, data_batch_size) grid, every requested world present, candidate
    identity carried as a label."""
    n_worlds, data_batch_size = 200, 3
    result = _nie(toy_pci, _logit_diff, n_worlds=n_worlds, world_batch_size=50, data_batch_size=data_batch_size)
    assert result.active.shape[0] == n_worlds
    assert result.values.shape == (n_worlds, data_batch_size)
    assert result.pair_indices.shape == (n_worlds, data_batch_size)
    assert set(result.candidate_names) <= set(toy_pci.candidates)


def test_pair_indices_are_broadcast_to_one_row_per_world_even_when_shared(toy_pci):
    """An unchunked sample (no world_batch_size) draws one shared pair
    subsample for the whole call, so the SampleResult's pair_indices is 1D.
    EffectSample still owes its caller (n_worlds, batch_size), so the shared
    row broadcasts out."""
    n_worlds, data_batch_size = 10, 3
    result_sr = toy_pci.sample(n_worlds=n_worlds, batch_size=data_batch_size, base="factual")
    assert result_sr.pair_indices is not None
    assert not isinstance(result_sr.pair_indices, torch.Tensor) or result_sr.pair_indices.ndim == 1

    effect = natural_indirect_effect(result_sr, toy_pci.llm_sampler.clean()["target_logits"], _logit_diff)
    assert effect.pair_indices.shape == (n_worlds, data_batch_size)
    # One shared subsample, so every row of the broadcast pair_indices matches.
    assert (effect.pair_indices == effect.pair_indices[0]).all()


def test_base_both_measures_nie_and_pie_on_the_same_worlds(toy_pci):
    """base="both" draws candidates, witnesses and pairs once and scores both
    directions in one forward pass. That is what makes NIE and PIE comparable
    by construction."""
    factual, alternative = toy_pci.sample(n_worlds=100, world_batch_size=20, batch_size=3, base="both")
    nie_result = natural_indirect_effect(factual, toy_pci.llm_sampler.clean()["target_logits"], _logit_diff)
    pie_result = pure_indirect_effect(alternative, toy_pci.llm_sampler.alternative()["target_logits"], _logit_diff)
    assert nie_result.candidate_names == pie_result.candidate_names
    assert torch.equal(nie_result.active, pie_result.active)
    torch.testing.assert_close(nie_result.pair_indices, pie_result.pair_indices)


def test_nie_plus_pie_is_the_signed_sum_of_both_estimands(toy_pci):
    """nie_plus_pie composes the two existing estimands rather than
    reimplementing them, so it must agree with computing each by hand on the
    same base="both" draw and adding the results."""
    factual, alternative = toy_pci.sample(n_worlds=100, world_batch_size=20, batch_size=3, base="both")
    clean_baseline = toy_pci.llm_sampler.clean()["target_logits"]
    alternative_baseline = toy_pci.llm_sampler.alternative()["target_logits"]

    combined = nie_plus_pie(factual, alternative, clean_baseline, alternative_baseline, _logit_diff)

    nie_result = natural_indirect_effect(factual, clean_baseline, _logit_diff)
    pie_result = pure_indirect_effect(alternative, alternative_baseline, _logit_diff)
    expected = nie_result.values.mean(dim=-1) + pie_result.values.mean(dim=-1)
    torch.testing.assert_close(combined, expected)


def test_soft_min_rejects_a_non_positive_tau() -> None:
    a, b = torch.tensor([1.0]), torch.tensor([2.0])
    with pytest.raises(ValueError, match="tau must be positive"):
        soft_min(a, b, 0.0)
    with pytest.raises(ValueError, match="tau must be positive"):
        soft_min(a, b, -1.0)


def test_soft_min_approaches_the_hard_minimum_at_low_temperature() -> None:
    a = torch.tensor([1.0, -2.0, 0.5])
    b = torch.tensor([2.0, -3.0, 0.5])
    torch.testing.assert_close(soft_min(a, b, tau=1e-4), torch.minimum(a, b), atol=1e-3, rtol=0)


def test_soft_min_ranks_like_the_sum_at_high_temperature() -> None:
    """The -tau*log(2) offset at large tau is the same for every (a, b) pair,
    so it cannot change which of several candidates ranks highest -- only the
    values themselves shift, not their order."""
    a = torch.tensor([1.0, 0.2, -0.5, 3.0])
    b = torch.tensor([0.5, 0.8, 0.1, 2.5])
    soft_min_ranking = soft_min(a, b, tau=1e5).argsort(descending=True)
    sum_ranking = (a + b).argsort(descending=True)
    torch.testing.assert_close(soft_min_ranking, sum_ranking)


def test_soft_min_never_exceeds_the_hard_minimum_and_rises_toward_it_as_tau_shrinks() -> None:
    """logsumexp's own lower bound: exp(-a/tau) + exp(-b/tau) >= exp(-min(a,b)/tau)
    (the other term is always positive), so soft_min <= min(a, b) for every
    tau -- it approaches the hard minimum from below, never crosses above it.
    Shrinking tau tightens that bound monotonically."""
    a = torch.tensor([1.0, -2.0, 0.5])
    b = torch.tensor([2.0, -3.0, 0.5])
    hard_min = torch.minimum(a, b)
    taus = (10.0, 1.0, 0.1, 0.01)
    previous = None
    for tau in taus:
        soft = soft_min(a, b, tau)
        assert bool((soft <= hard_min + 1e-6).all())
        if previous is not None:
            assert bool((soft >= previous - 1e-6).all())  # rising toward hard_min as tau shrinks
        previous = soft


def test_nie_pie_bottleneck_matches_soft_min_of_nie_and_pie_by_hand(toy_pci):
    """The default combination this function offers over nie_plus_pie: same
    two estimands, soft_min instead of addition, evaluated per world before
    the pair axis is averaged out (soft_min is nonlinear, so, as with
    pci_causal_impact, the two orders disagree in general)."""
    factual, alternative = toy_pci.sample(n_worlds=100, world_batch_size=20, batch_size=3, base="both")
    clean_baseline = toy_pci.llm_sampler.clean()["target_logits"]
    alternative_baseline = toy_pci.llm_sampler.alternative()["target_logits"]
    tau = 0.7

    actual = nie_pie_bottleneck(factual, alternative, clean_baseline, alternative_baseline, _logit_diff, tau=tau)

    nie_result = natural_indirect_effect(factual, clean_baseline, _logit_diff)
    pie_result = pure_indirect_effect(alternative, alternative_baseline, _logit_diff)
    expected = soft_min(nie_result.values, pie_result.values, tau).mean(dim=-1)
    torch.testing.assert_close(actual, expected)


def test_nie_pie_bottleneck_diverges_from_nie_plus_pie_when_the_two_terms_disagree(toy_pci):
    """The whole point of the bottleneck: a candidate whose NIE and PIE
    disagree a lot in size should rank differently under soft_min than under
    addition. Construct that disagreement directly on EffectSample.values
    rather than hoping a real draw happens to produce it, so the test
    doesn't depend on the toy model's particular weights.

    Candidate 0: strong and balanced (leads either way, a sanity anchor).
    Candidate 1: weak but balanced (nie=pie=1).
    Candidate 2: lopsided (nie=10, pie=0.3) -- its huge NIE wins it a higher
    *sum* than candidate 1's, but its weak PIE loses it the *minimum*.
    """
    nie_values = torch.tensor([[8.0, 8.0], [1.0, 1.0], [10.0, 10.0]])
    pie_values = torch.tensor([[8.0, 8.0], [1.0, 1.0], [0.3, 0.3]])
    tau = 0.5

    additive = (nie_values.mean(dim=-1) + pie_values.mean(dim=-1)).argsort(descending=True)
    bottlenecked = soft_min(nie_values, pie_values, tau).mean(dim=-1).argsort(descending=True)

    assert additive.tolist() == [0, 2, 1]  # sum rewards candidate 2's huge NIE
    assert bottlenecked.tolist() == [0, 1, 2]  # bottleneck punishes its weak PIE instead
    assert not torch.equal(additive, bottlenecked)


def test_nie_pie_bottleneck_carries_no_gradient_when_sampled_under_no_grad(toy_pci):
    with torch.no_grad():
        factual, alternative = toy_pci.sample(n_worlds=50, world_batch_size=20, batch_size=3, base="both")
    clean_baseline = toy_pci.llm_sampler.clean()["target_logits"]
    alternative_baseline = toy_pci.llm_sampler.alternative()["target_logits"]
    result = nie_pie_bottleneck(factual, alternative, clean_baseline, alternative_baseline, _logit_diff)
    assert result.grad_fn is None
    assert not result.requires_grad


def test_soft_min_gradient_flows_through_whichever_side_is_smaller() -> None:
    """soft_min must not be hardcoded to favor one argument: over a batch
    where a is smaller in some entries and b is smaller in others, both
    a.grad and b.grad must come back nonzero (each carrying gradient for the
    entries where it was the (soft) minimum)."""
    a = torch.tensor([1.0, 5.0], requires_grad=True)
    b = torch.tensor([5.0, 1.0], requires_grad=True)
    soft_min(a, b, tau=0.1).sum().backward()
    assert a.grad is not None and bool((a.grad != 0).any())
    assert b.grad is not None and bool((b.grad != 0).any())


def test_nie_pie_bottleneck_reaches_cand_sampler_logits_through_gradient(toy_pci):
    """Mirrors pci_causal_impact's identical check: a real training loop
    (hydra.learning.wise.junta_step, if this ever became an Objective) needs
    gradient to reach cand_sampler.logits through this call shape."""
    factual, alternative = toy_pci.sample(n_worlds=10, batch_size=3, base="both", enable_grad=True)
    clean_baseline = toy_pci.llm_sampler.clean()["target_logits"]
    alternative_baseline = toy_pci.llm_sampler.alternative()["target_logits"]
    result = nie_pie_bottleneck(factual, alternative, clean_baseline, alternative_baseline, _logit_diff)
    assert result.requires_grad
    result.sum().backward()
    assert toy_pci.cand_sampler.logits.grad is not None
    assert bool((toy_pci.cand_sampler.logits.grad != 0).any())
    toy_pci.cand_sampler.logits.grad = None  # leave shared fixture as found


def test_pci_causal_impact_reads_y_n_and_y_s_off_the_shared_draw(toy_pci):
    """ci(y_s, y_n, y_star): a trivial kernel returning y_n (resp. y_s)
    verbatim must recover the raw metric on the factual (resp. alternative)
    half of the shared base="both" draw, un-differenced against any
    baseline. Grounds the wiring independently of absolute_difference_impact."""
    factual, alternative = toy_pci.sample(n_worlds=50, world_batch_size=20, batch_size=3, base="both")
    clean_baseline = toy_pci.llm_sampler.clean()["target_logits"]

    y_n_only = pci_causal_impact(factual, alternative, clean_baseline, _logit_diff, ci=lambda y_s, y_n, y_star: y_n)
    y_s_only = pci_causal_impact(factual, alternative, clean_baseline, _logit_diff, ci=lambda y_s, y_n, y_star: y_s)
    torch.testing.assert_close(y_n_only, _logit_diff(factual.target_logits).mean(dim=-1))
    torch.testing.assert_close(y_s_only, _logit_diff(alternative.target_logits).mean(dim=-1))


def test_pci_causal_impact_both_worlds_compare_against_the_single_factual_outcome(toy_pci):
    """Unlike nie_plus_pie (NIE against y*, PIE against the alternative
    outcome y'), pci_causal_impact reads both worlds against the same y*:
    ci = y_star recovers a constant equal to the factual outcome for every
    world, never the alternative one."""
    factual, alternative = toy_pci.sample(n_worlds=50, world_batch_size=20, batch_size=3, base="both")
    clean_baseline = toy_pci.llm_sampler.clean()["target_logits"]

    y_star_only = pci_causal_impact(
        factual, alternative, clean_baseline, _logit_diff, ci=lambda y_s, y_n, y_star: y_star
    )
    expected = _logit_diff(clean_baseline)[factual.pair_indices].mean(dim=-1)
    torch.testing.assert_close(y_star_only, expected)


def test_pci_causal_impact_matches_absolute_difference_impact_by_hand(toy_pci):
    """The default kernel must match Example 21's formula applied directly to
    the same y_s/y_n/y_star this function reads internally."""
    factual, alternative = toy_pci.sample(n_worlds=50, world_batch_size=20, batch_size=3, base="both")
    clean_baseline = toy_pci.llm_sampler.clean()["target_logits"]

    actual = pci_causal_impact(factual, alternative, clean_baseline, _logit_diff)

    y_n = _logit_diff(factual.target_logits)
    y_s = _logit_diff(alternative.target_logits)
    y_star = _logit_diff(clean_baseline)[factual.pair_indices]
    expected = ((y_n - y_star).abs() - (y_s - y_star).abs()).mean(dim=-1)
    torch.testing.assert_close(actual, expected)


def test_pci_causal_impact_evaluates_ci_before_averaging_over_pairs(toy_pci):
    """absolute_difference_impact is nonlinear, so |mean(y_n - y_star)| would
    differ from mean(|y_n - y_star|) whenever a world's per-pair deviations
    change sign across pairs. pci_causal_impact must match the latter
    (evaluate then average), not the former."""
    factual, alternative = toy_pci.sample(n_worlds=50, world_batch_size=20, batch_size=3, base="both")
    clean_baseline = toy_pci.llm_sampler.clean()["target_logits"]

    actual = pci_causal_impact(factual, alternative, clean_baseline, _logit_diff)

    y_n = _logit_diff(factual.target_logits)
    y_s = _logit_diff(alternative.target_logits)
    y_star = _logit_diff(clean_baseline)[factual.pair_indices]
    averaged_then_scored = (y_n - y_star).mean(dim=-1).abs() - (y_s - y_star).mean(dim=-1).abs()
    evaluated_then_averaged = ((y_n - y_star).abs() - (y_s - y_star).abs()).mean(dim=-1)

    torch.testing.assert_close(actual, evaluated_then_averaged)
    # The two orders must actually differ somewhere in this draw, or the
    # assertion above would pass vacuously regardless of which order this
    # function used.
    assert not torch.allclose(averaged_then_scored, evaluated_then_averaged)


def test_seeded_pci_gives_reproducible_results(toy_pci):
    """seed=0 makes the whole sample()+nie() pipeline reproducible: two calls
    draw identical worlds and pairs in the same order, via pci.sample()'s
    per-call reseeding (reseed=True by default)."""
    assert toy_pci.seed == 0
    first = _nie(toy_pci, _logit_diff, n_worlds=100, world_batch_size=20, data_batch_size=3)
    assert toy_pci.seed == 0
    second = _nie(toy_pci, _logit_diff, n_worlds=100, world_batch_size=20, data_batch_size=3)
    assert first.candidate_names == second.candidate_names
    assert torch.equal(first.active, second.active)
    torch.testing.assert_close(first.pair_indices, second.pair_indices)
    torch.testing.assert_close(first.values, second.values)


def _single_target(target_logits: torch.Tensor) -> torch.Tensor:
    return target_logits[..., 0]


def test_metric_receives_target_logits_generically(toy_pci):
    """metric is a caller-supplied reduction, so a single-target one works the
    same as a logit-diff."""
    result = _nie(toy_pci, _single_target, **_MC_KWARGS)
    assert result.values.numel() > 0


def test_results_carry_no_gradient_when_sampled_under_no_grad(toy_pci):
    """NIE and PIE add nothing beyond a subtraction, so drawing the
    SampleResult under torch.no_grad() is enough to keep the returned tensors
    detached. The caller owns that choice, since pci.sample() stays
    differentiable for training."""
    with torch.no_grad():
        factual, alternative = toy_pci.sample(n_worlds=50, world_batch_size=20, batch_size=3, base="both")
    nie_result = natural_indirect_effect(factual, toy_pci.llm_sampler.clean()["target_logits"], _logit_diff)
    pie_result = pure_indirect_effect(alternative, toy_pci.llm_sampler.alternative()["target_logits"], _logit_diff)
    for result in (nie_result, pie_result):
        assert result.values.grad_fn is None
        assert not result.values.requires_grad


def test_results_carry_gradient_when_sampled_with_enable_grad(toy_pci):
    """The flip side of the check above. Under enable_grad a loss on an NIE
    value reaches the learnable candidate sampler's logits. The estimands are
    tensor arithmetic and pass the gradient straight through."""
    result = toy_pci.sample(n_worlds=10, batch_size=3, base="factual", enable_grad=True)
    nie_result = natural_indirect_effect(result, toy_pci.llm_sampler.clean()["target_logits"], _logit_diff)
    assert nie_result.values.requires_grad
    nie_result.values.sum().backward()
    assert toy_pci.cand_sampler.logits.grad is not None
    assert bool((toy_pci.cand_sampler.logits.grad != 0).any())
    toy_pci.cand_sampler.logits.grad = None  # leave shared fixture as found


def test_pci_causal_impact_carries_no_gradient_when_sampled_under_no_grad(toy_pci):
    """Same guarantee as natural_indirect_effect/pure_indirect_effect above:
    pci_causal_impact adds only .abs() and arithmetic, so it stays detached
    when its inputs are."""
    with torch.no_grad():
        factual, alternative = toy_pci.sample(n_worlds=50, world_batch_size=20, batch_size=3, base="both")
    clean_baseline = toy_pci.llm_sampler.clean()["target_logits"]
    result = pci_causal_impact(factual, alternative, clean_baseline, _logit_diff)
    assert result.grad_fn is None
    assert not result.requires_grad


def test_pci_causal_impact_reaches_cand_sampler_logits_through_gradient(toy_pci):
    """The junta learner (hydra.learning.junta.JuntaLearner) trains
    pci.cand_sampler.logits by backpropagating through exactly this call
    shape: pci.sample(..., base="both", enable_grad=True) feeding an
    objective_fn(factual, alternative). pci_causal_impact has to be a legal
    drop-in for that objective_fn, so a gradient through it must reach the
    same parameter nie_plus_pie's existing "both" arm does
    (nie_witness_scorer._train_arm's objective="nie_plus_pie" branch)."""
    factual, alternative = toy_pci.sample(n_worlds=10, batch_size=3, base="both", enable_grad=True)
    clean_baseline = toy_pci.llm_sampler.clean()["target_logits"]
    result = pci_causal_impact(factual, alternative, clean_baseline, _logit_diff)
    assert result.requires_grad
    result.sum().backward()
    assert toy_pci.cand_sampler.logits.grad is not None
    assert bool((toy_pci.cand_sampler.logits.grad != 0).any())
    toy_pci.cand_sampler.logits.grad = None  # leave shared fixture as found


def test_pci_causal_impact_gradient_flows_through_both_worlds_not_just_one(toy_pci):
    """A ci that only reads y_n (or only y_s) would still pass the check
    above by routing gradient through a single one of the two sampled
    worlds, silently leaving the other's contribution untrained. Confirmed
    directly: the gradient from y_n alone and from y_s alone must each be
    individually nonzero, not just their sum."""
    clean_baseline = toy_pci.llm_sampler.clean()["target_logits"]

    # Independent draws: sharing one pci.sample() call's graph across two
    # .backward() calls would free it after the first (RuntimeError), which
    # is a fixture-reuse artifact, not a property of pci_causal_impact.
    factual_a, alternative_a = toy_pci.sample(n_worlds=10, batch_size=3, base="both", enable_grad=True)
    y_n_only = pci_causal_impact(factual_a, alternative_a, clean_baseline, _logit_diff, ci=lambda y_s, y_n, y_star: y_n)
    y_n_only.sum().backward()
    grad_from_y_n = toy_pci.cand_sampler.logits.grad.clone()
    toy_pci.cand_sampler.logits.grad = None
    assert bool((grad_from_y_n != 0).any())

    factual_b, alternative_b = toy_pci.sample(n_worlds=10, batch_size=3, base="both", enable_grad=True)
    y_s_only = pci_causal_impact(factual_b, alternative_b, clean_baseline, _logit_diff, ci=lambda y_s, y_n, y_star: y_s)
    y_s_only.sum().backward()
    grad_from_y_s = toy_pci.cand_sampler.logits.grad.clone()
    toy_pci.cand_sampler.logits.grad = None
    assert bool((grad_from_y_s != 0).any())


def test_active_is_a_label_and_carries_no_gradient():
    """Indicators are float and differentiable so the mask stays on the graph.
    Copying that into the record would pin the graph to every stored result."""
    query = Query(i_s=["a"], i_n=["c"], candidates=["site.a", "site.b"], witnesses=[], target_tokens=[["t0", "t1"]])
    logits = torch.nn.Parameter(torch.zeros(2))
    result = SampleResult(
        query=query,
        # Both the mask and the outcome hang off the same parameter, the way a
        # grad-enabled sample() produces them.
        candidate_indicators={"site.a": logits[:1] + 1.0, "site.b": logits[1:]},
        witness_indicators={},
        logits=torch.zeros(1, 1, 5),
        target_logits=torch.tensor([[[1.0, 0.0]]]) + logits.sum(),
    )
    effect = natural_indirect_effect(result, torch.zeros(1, 2), _logit_diff)
    assert effect.active.dtype is torch.bool
    assert not effect.active.requires_grad
    assert effect.values.requires_grad  # the values still carry it


def test_a_multi_candidate_world_is_measured_as_a_set():
    """Above k=1 a world's value is the effect of its whole active set. The
    row records which candidates that was, and nothing claims to say which of
    them earned the number."""
    pci = build_toy_pci(n_pairs=2, candidate_k=2, seed=0, witnesses=[])
    result = pci.sample(4, batch_size=1, base="factual")
    effect = natural_indirect_effect(result, pci.llm_sampler.clean()["target_logits"], _logit_diff)

    assert effect.candidate_names == HEADS
    assert effect.active.shape == (4, 2)
    assert effect.active.sum(dim=-1).tolist() == [2, 2, 2, 2]
    assert effect.values.shape[0] == 4


def test_pair_indices_identify_the_exact_row_each_observation_came_from():
    """Every observation must be traceable to the (i_s, i_n) row that produced
    it, checked by recomputing an independent do() for that exact row and
    requiring a bit-for-bit match. That traceability is what returning
    pair_indices buys: a caller can verify one observation against ground
    truth computed another way, e.g. an nnsight patch of that single pair.

    Builds its own unseeded PCI. pci.seed reseeds pyro at the start of every
    sample() call, which would override the seed this test picks to steer
    clear of toy_pci's seed=0. That one is a degenerate draw for a
    2-candidate, k=1 sampler, where every world in a batch lands on the same
    candidate, confirmed directly against CausalCandidateSampler."""
    pci = build_toy_pci(n_pairs=3, witnesses=[])
    candidate = HEADS[0]
    llm_sampler = pci.llm_sampler
    clean_vals, alternative_vals = llm_sampler.clean(), llm_sampler.alternative()

    pyro.set_rng_seed(1)
    # sweep_pairs=False: this pool (3 pairs) doesn't divide evenly by
    # data_batch_size=2, and this test cares about per-observation ground
    # truth, not sweep coverage.
    result = _nie(pci, _logit_diff, n_worlds=50, world_batch_size=10, data_batch_size=2, sweep_pairs=False)
    rows = result.active[:, result.candidate_names.index(candidate)]
    values, pair_indices = result.values[rows], result.pair_indices[rows]
    assert pair_indices.shape == values.shape

    forced = _forced_target_logits(llm_sampler, {candidate: alternative_vals[candidate]}, llm_sampler._enc_s)
    expected_per_row = _logit_diff(clean_vals["target_logits"]) - _logit_diff(forced)

    for value, pair_index in zip(values.reshape(-1), pair_indices.reshape(-1)):
        torch.testing.assert_close(value, expected_per_row[pair_index], atol=1e-5, rtol=1e-4)


def test_sweep_pairs_default_gives_disjoint_batches_covering_every_pair(toy_pci):
    """With sweep_pairs=True (the default) a full pass covers every pair
    exactly once. Checked on pair_indices directly."""
    data_batch_size = 2
    n_pairs = len(toy_pci.query.i_s)
    assert n_pairs % data_batch_size == 0, "test needs the pool to divide evenly by data_batch_size"
    n_chunks = n_pairs // data_batch_size
    result = _nie(toy_pci, _logit_diff, n_worlds=n_chunks, world_batch_size=1, data_batch_size=data_batch_size)
    seen: set[int] = set()
    for row in result.pair_indices:
        seen.update(row.tolist())
    assert seen == set(range(n_pairs))


def test_sweep_pairs_false_still_supports_independent_redraws_per_batch(toy_pci):
    """The pre-chunking default's behavior is still available on request:
    sweep_pairs=False makes each batch independently redraw its own fresh
    data_batch_size-sized sample of prompt pairs."""
    data_batch_size = 2
    assert data_batch_size < len(toy_pci.query.i_s), "test needs n_pairs > data_batch_size to be meaningful"
    result = _nie(
        toy_pci, _logit_diff, n_worlds=200, world_batch_size=10, data_batch_size=data_batch_size, sweep_pairs=False
    )
    distinct_pair_draws = {tuple(row.tolist()) for row in result.pair_indices}
    assert len(distinct_pair_draws) > 1, "every batch drew the exact same prompt pairs"


def _witness_pci(witness_k: int, **kwargs) -> PCI:
    """A one-candidate pool, so candidate_k=1 makes it active in every world
    and its downstream reach is the whole eligible witness set. Nothing is
    stochastic on the candidate axis, which is what lets a pinning count be
    asserted exactly."""
    return build_toy_pci(candidates=HEADS[:1], witness_k=witness_k, seed=0, **kwargs)


def _witness_effect(pci: PCI, n_worlds: int = 6):
    baseline = pci.llm_sampler.clean()["target_logits"]
    return natural_indirect_effect(pci.sample(n_worlds=n_worlds, reseed=True), baseline, _logit_diff)


# Every path out of the candidate head runs through c_proj:out, so pinning it
# alone severs the whole downstream reach. The block-1 sites each sit on one
# branch of it, leaving the residual stream free.
_OUTLET = "transformer.blocks.0.attn.c_proj:out"
_BRANCHES = ["transformer.blocks.1.attn.c_proj:in:head0", "transformer.blocks.1.attn.c_proj:in:head1"]
_MLP = "transformer.blocks.1.mlp.c_proj:out"


def test_pinning_the_candidate_s_only_outlet_zeroes_the_effect():
    """Pinning has to move the number, or `witness_active` records something
    that never mattered. Held at its clean value, c_proj:out leaves the
    candidate's alternative value nowhere to propagate."""
    free = _witness_effect(_witness_pci(0, witnesses=[]))
    severed = _witness_effect(_witness_pci(0, witnesses=[_OUTLET]))

    assert free.values.abs().max() > 1e-3
    torch.testing.assert_close(severed.values, torch.zeros_like(severed.values))


@pytest.mark.parametrize("pool", [[_BRANCHES[0]], _BRANCHES, [_MLP]], ids=["one_head", "two_heads", "mlp"])
def test_pinning_a_witness_pool_moves_the_effect(pool):
    """Same worlds, same candidate, a different part of the reach held at its
    clean value. Each pool measures its own conditioned NIE. All three leave
    the residual stream open, so the effect moves without collapsing."""
    unpinned = _witness_effect(_witness_pci(0, witnesses=[]))
    effect = _witness_effect(_witness_pci(0, witnesses=pool))

    assert effect.witness_active.sum(dim=-1).tolist() == [len(pool)] * effect.witness_active.shape[0]
    assert effect.values.abs().max() > 1e-3
    assert not torch.allclose(effect.values, unpinned.values)


def test_releasing_more_witnesses_lets_more_effect_through():
    """The extremes are severed (every witness pinned, effect zero) and free
    (none pinned). Partway between, each rung of the ladder releases part of
    the candidate's reach and more of its effect survives to the readout. The
    measured size grows with k_drop and lands on the unpinned value.

    Averaged over 200 worlds because which witnesses a world drops is a
    Gumbel draw: the mean is what the trend lives in, and a single world can
    sit anywhere.
    """
    ladder = [0, 5, 13, 20, 25]
    sizes = [_witness_effect(_witness_pci(k_drop), n_worlds=200).values.abs().mean().item() for k_drop in ladder]
    unpinned = _witness_effect(_witness_pci(0, witnesses=[]), n_worlds=200).values.abs().mean().item()

    # Theoretically exactly zero (every reachable site pinned); float32 leaves a residual near 1e-7.
    assert sizes[0] < 1e-6
    # Standard error over the 1200 values per rung is ~8e-4, so a 2e-3 floor
    # floor on each step keeps it clear of sampling noise.
    assert all(later - earlier > 2e-3 for earlier, later in zip(sizes, sizes[1:]))
    assert sizes[-1] == pytest.approx(unpinned, rel=0.1)


@pytest.mark.parametrize("k_drop", [0, 1, 5, 26])
def test_k_drop_releases_exactly_that_many_witnesses(k_drop):
    """`witness_active` marks witnesses held at their own value, so raising
    k_drop lowers the count by the same amount. The floor is 1: WitnessSampler
    rescues the highest-logit eligible witness when k_drop would empty the
    row, so a set is never left with nothing pinned."""
    eligible = int(_witness_effect(_witness_pci(0)).witness_active.sum(dim=-1)[0])
    assert eligible == 26  # every witness of the single candidate, none self-excluded

    effect = _witness_effect(_witness_pci(k_drop))
    pinned = effect.witness_active.sum(dim=-1)
    assert pinned.tolist() == [max(eligible - k_drop, 1)] * len(pinned)


def test_dropping_the_whole_pool_still_leaves_one_pinned():
    """The rescue is the edge case worth naming: at k_drop == pool size the
    row would be emptied, and one witness survives instead."""
    effect = _witness_effect(_witness_pci(26))
    assert effect.witness_active.sum(dim=-1).tolist() == [1] * effect.witness_active.shape[0]


def test_a_witness_free_query_gives_a_zero_column_matrix():
    """`witnesses=[]` skips the sampler entirely. The matrix still has one row
    per world, so a caller masks with it without special-casing the empty
    pool."""
    effect = _witness_effect(_witness_pci(0, witnesses=[]))
    assert effect.witness_names == []
    assert effect.witness_active.shape == (6, 0)
    assert effect.witness_active.sum().item() == 0


def test_witness_columns_match_the_indicators_they_came_from():
    pci = _witness_pci(5)
    baseline = pci.llm_sampler.clean()["target_logits"]
    result = pci.sample(n_worlds=4, reseed=True)
    effect = natural_indirect_effect(result, baseline, _logit_diff)

    assert effect.witness_names == list(result.witness_indicators)
    assert effect.witness_active.dtype is torch.bool
    for column, name in enumerate(effect.witness_names):
        assert torch.equal(effect.witness_active[:, column], result.witness_indicators[name].detach().bool())


def test_witnesses_and_candidates_share_one_encoding():
    """Both pools answer the same question about different sites, so a caller
    selecting a candidate's rows and a caller selecting a witness's rows write
    the same line."""
    effect = _witness_effect(_witness_pci(5))
    assert effect.active.shape[0] == effect.witness_active.shape[0]
    assert effect.active.dtype is effect.witness_active.dtype
    assert effect.candidate_names and effect.witness_names


def test_nie_matches_a_hand_rolled_do_with_every_witness_pinned():
    """The case where pinning changes the answer. Dropping none of them pins
    the candidate's whole downstream reach in every world, and the effect still
    matches a do() that forces the candidate and holds each of its witnesses
    at its own clean value. No separate estimand is needed: the formula
    conditions on whatever the sample already pinned."""
    pci = _witness_pci(0)
    candidate = pci.candidates[0]
    llm_sampler = pci.llm_sampler
    clean_vals, alternative_vals = llm_sampler.clean(), llm_sampler.alternative()

    actions = {candidate: alternative_vals[candidate]}
    actions.update({site: clean_vals[site] for site in pci.query.witnesses})
    forced = _forced_target_logits(llm_sampler, actions, llm_sampler._enc_s)
    expected = _logit_diff(clean_vals["target_logits"]) - _logit_diff(forced)

    effect = _witness_effect(pci, n_worlds=200)
    torch.testing.assert_close(_select(effect, candidate).mean(), expected.mean(), atol=0.01, rtol=0.1)
    assert effect.witness_active.all()

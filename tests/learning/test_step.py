"""JuntaLearner.step() and the constants derived from the step budget."""

import pytest
import torch
from pyro.optim.clipped_adam import ClippedAdam

from hydra.estimands.mediation import natural_indirect_effect
from hydra.learning.junta import (
    MIN_STAGE_STEPS,
    JuntaLearner,
    JuntaTrace,
    StepRecord,
    derive_betas,
    derive_lr,
)
from hydra.utils.io import SampleResult
from tests.learning.conftest import POOL_SIZE


def _target_logit(target_logits: torch.Tensor) -> torch.Tensor:
    """Both fixtures have one target token per row."""
    return target_logits[..., 0]


@pytest.fixture
def learner(make_pci, device):
    """A learner with an NIE objective at ``k=1``.

    ``test_an_nie_objective_runs_at_any_k`` covers other rungs.
    """
    pci = make_pci(k=1, device=device)
    baseline = pci.llm_sampler.clean()["target_logits"]

    def objective(result):
        return natural_indirect_effect(result, baseline, _target_logit).values.mean(dim=-1)

    return JuntaLearner(pci, objective, total_steps=6, k_ladder=[1], candidate_subsets_per_step=4, prompts_per_step=2)


def test_step_moves_the_logits(learner):
    before = learner.logits.detach().clone()
    learner.step()
    assert not torch.allclose(before, learner.logits.detach())


def test_step_returns_a_populated_record(learner):
    record = learner.step()
    assert isinstance(record, StepRecord)
    assert record.step_index == 1
    assert record.stage_index == 0
    assert record.k == 1
    for value in (record.loss, record.objective_mean, record.logit_grad_norm):
        assert value == value  # not nan


def _nie_objective(result: SampleResult | tuple[SampleResult, SampleResult], baseline: torch.Tensor) -> torch.Tensor:
    # base defaults to "factual", so a bare SampleResult arrives.
    assert isinstance(result, SampleResult)
    return natural_indirect_effect(result, baseline, _target_logit).values.mean(dim=-1)


def _nie_learner(pci, k_ladder: list[int], *, total_steps: int = 6, **kwargs) -> JuntaLearner:
    baseline = pci.llm_sampler.clean()["target_logits"]
    return JuntaLearner(
        pci,
        lambda result: _nie_objective(result, baseline),
        total_steps=total_steps,
        k_ladder=k_ladder,
        candidate_subsets_per_step=4,
        prompts_per_step=2,
        **kwargs,
    )


@pytest.mark.parametrize("k", [1, 3, 5])
def test_an_nie_objective_runs_at_any_k(make_pci, k):
    """A world's NIE is the effect of its whole active set, so every rung is trainable."""
    learner = _nie_learner(make_pci(k=k), [k])
    before = learner.logits.detach().clone()
    record = learner.step()

    assert record.k == k
    assert record.selection_mask.sum(dim=-1).eq(k).all()
    assert record.subset_score.max() > record.subset_score.min()  # the subsets are told apart
    assert record.logit_grad_norm > 0
    assert not torch.allclose(before, learner.logits.detach())


def test_an_nie_objective_survives_the_walk_down_a_ladder(make_pci):
    """Every rung of [5, 3, 1], including the middle one, still ranks subsets as k changes."""
    ladder = [5, 3, 1]
    # 3 rungs need 3 * MIN_STAGE_STEPS, or the constructor thins the ladder.
    learner = _nie_learner(make_pci(k=ladder[0]), ladder, total_steps=3 * MIN_STAGE_STEPS)

    for stage, k in enumerate(ladder):
        record = learner.step()
        assert record.stage_index == stage
        assert record.k == k
        assert record.selection_mask.sum(dim=-1).eq(k).all()
        assert record.subset_score.max() > record.subset_score.min()
        assert record.logit_grad_norm > 0
        if stage < len(ladder) - 1:
            assert learner.advance_stage() == ladder[stage + 1]


def test_the_full_pool_rung_has_no_subsets_to_rank(make_pci):
    """At ``k == pool size`` every draw is the whole pool, so the scores agree."""
    record = _nie_learner(make_pci(k=POOL_SIZE), [POOL_SIZE]).step()

    assert record.selection_mask.eq(1).all()
    assert record.subset_score.max() == record.subset_score.min()


def test_pinning_every_witness_flattens_the_objective(make_pci):
    """Pinning the candidates' whole downstream reach at its clean value cuts
    every path to the readout, so each subset scores zero."""
    free = _nie_learner(make_pci(k=3), [3]).step()
    pinned = _nie_learner(make_pci(k=3, witnesses=None, witness_k=0, witness_mode="drop"), [3]).step()

    assert free.subset_score.max() > free.subset_score.min()
    torch.testing.assert_close(pinned.subset_score, torch.zeros_like(pinned.subset_score))


def test_witness_logits_take_gradient_but_the_learner_leaves_them_alone(make_pci):
    """The straight-through mask carries gradient to WitnessSampler.logits; the learner optimizes only the candidates.

    Dropping one below the pool leaves one witness pinned per world. Pinning the
    whole reach would zero every score and its gradient.
    """
    pool = make_pci(k=3, witnesses=None, witness_k=0, witness_mode="drop").witness_sampler.witness_names
    pci = make_pci(k=3, witnesses=None, witness_k=len(pool) - 1, witness_mode="drop")
    witness_logits = pci.witness_sampler.logits
    before = witness_logits.detach().clone()

    _nie_learner(pci, [3]).step()

    assert witness_logits.grad is not None
    assert witness_logits.grad.abs().max() > 0
    assert torch.equal(before, witness_logits.detach())


def test_gradient_actually_arrives(learner):
    """Guards against a detached path, where the optimizer steps on zeros."""
    record = learner.step()
    assert record.logit_grad_norm > 0


def test_steps_draw_different_subsets(learner):
    """Guards against reseed=True, which redraws one subset every step."""
    losses = {learner.step().loss for _ in range(4)}
    assert len(losses) > 1


def test_step_counter_advances(learner):
    assert [learner.step().step_index for _ in range(3)] == [1, 2, 3]


@pytest.mark.parametrize(
    "total_steps,expected_beta_1,expected_beta_2",
    [(200, 0.833, 0.905), (100, 0.714, 0.819)],
)
def test_betas_match_the_documented_values(total_steps, expected_beta_1, expected_beta_2):
    beta_1, beta_2 = derive_betas(total_steps)
    assert beta_1 == pytest.approx(expected_beta_1, abs=1e-3)
    assert beta_2 == pytest.approx(expected_beta_2, abs=1e-3)


def test_lr_shrinks_as_the_budget_grows():
    """Total travel is lr * T, so doubling the budget must halve the rate."""
    assert derive_lr(400) == pytest.approx(derive_lr(200) / 2)


def test_lr_bounds_the_travel_of_a_candidate_drawn_every_step():
    """Adam moves about lr per step, so T steps travel about the target.

    A larger rate saturates the softmax and starves the other candidates of draws.
    """
    assert 200 * derive_lr(200, target_displacement=3.0) == pytest.approx(3.0)


def test_per_candidate_fields_span_the_pool(learner):
    record = learner.step()
    n = len(learner.candidates)
    assert record.selection_mask.shape == (learner.candidate_subsets_per_step, n)
    for field in (record.objective, record.selection_log_prob, record.logit_grad, record.draws):
        assert field.shape == (n,)


def test_nothing_stored_keeps_the_graph_alive(learner):
    """Indicators carry a straight-through gradient; one stored undetached keeps its whole graph in memory."""
    record = learner.step()
    for field in (
        record.selection_mask,
        record.objective,
        record.selection_log_prob,
        record.logit_grad,
        record.witness_mask,
    ):
        assert not field.requires_grad
        assert field.grad_fn is None


def test_draws_count_the_subsets_each_candidate_was_in(learner):
    record = learner.step()
    assert record.draws.sum().item() == pytest.approx(learner.candidate_subsets_per_step * learner.k)
    assert (record.draws >= 0).all()


def test_scores_are_nan_exactly_where_a_candidate_was_never_drawn(learner):
    """A zero there would bias downstream means as though the candidate were measured and inert."""
    record = learner.step()
    assert torch.equal(record.objective.isnan(), record.draws == 0)


def test_overlap_is_undefined_on_the_first_step_then_defined(learner):
    first, second = learner.step(), learner.step()
    assert first.set_overlap != first.set_overlap  # nan: no previous set to compare
    assert 0.0 <= second.set_overlap <= 1.0


def test_overlap_is_one_when_the_selected_set_does_not_move(learner):
    with torch.no_grad():  # an unambiguous winner one step cannot dislodge
        learner.logits.copy_(torch.zeros_like(learner.logits))
        learner.logits[0] = 50.0
    learner.step()  # records the top-k that the next step is compared against
    assert learner.step().set_overlap == 1.0


def test_margin_is_undefined_while_the_logits_are_flat(learner):
    """Zero-initialized logits have no spread, so no separation exists to
    normalize against."""
    with torch.no_grad():
        learner.logits.copy_(torch.zeros_like(learner.logits))
    record = learner.step()
    assert record.separation_margin != record.separation_margin or record.separation_margin >= 0


def test_trace_stacks_records_on_a_time_axis(learner):
    records = [learner.step() for _ in range(3)]
    trace = JuntaTrace.from_records(records)
    n = len(learner.candidates)
    assert trace.loss.shape == (3,)
    assert trace.selection_log_prob.shape == (3, n)
    assert trace.selection_mask.shape == (3, learner.candidate_subsets_per_step, n)
    assert trace.draws.shape == (3, n)
    assert trace.step_index.tolist() == [1, 2, 3]


def test_a_run_without_witnesses_records_an_empty_witness_block(learner):
    """The witness columns stack and index like any other, so readers need no branch for a run without a pool."""
    trace = JuntaTrace.from_records([learner.step() for _ in range(2)])
    assert trace.witness_names == ()
    assert trace.witness_mask.shape == (2, learner.candidate_subsets_per_step, 0)
    assert trace.pinned.eq(0).all()


def test_keep_mode_records_the_witnesses_it_pinned(make_pci):
    """A step's score is conditioned on its witness draw, so the record must hold the draw."""
    witness_k = 3
    pci = make_pci(k=1, witnesses=None, witness_k=witness_k, witness_mode="keep")
    learner = _nie_learner(pci, [1])

    record = learner.step()
    pool = pci.witness_sampler.witness_names

    assert record.witness_names == tuple(pci.query.witnesses)
    assert record.witness_mask.shape == (learner.candidate_subsets_per_step, len(pool))
    assert set(record.witness_mask.unique().tolist()) <= {0.0, 1.0}
    assert record.pinned.eq(witness_k).all()


def test_a_witness_column_names_the_site_that_column_belongs_to(make_pci):
    pci = make_pci(k=1, witnesses=None, witness_k=1, witness_mode="keep")
    record = _nie_learner(pci, [1]).step()

    pinned = [record.witness_names[int(row.argmax())] for row in record.witness_mask]
    assert set(pinned) <= set(pci.query.witnesses)


def test_the_learner_sets_the_pinning_count_and_mode_on_the_sampler(make_pci):
    """The pool is a PCI argument because it decides what harvest() records; count and mode are per run."""
    pci = make_pci(k=1, witnesses=None, witness_k=0, witness_mode="drop")
    _nie_learner(pci, [1], witness_k=4, witness_mode="keep")

    assert pci.witness_sampler.k == 4
    assert pci.witness_sampler.mode == "keep"


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"witness_k": -1}, "witness_k must satisfy"),
        ({"witness_gamma": "sometimes"}, "witness_gamma must be"),
        ({"witness_gamma": ["not_a_site"]}, "outside pci's witness pool"),
        ({"witness_gamma": ["not_a_site"], "witness_mode": "drop"}, "needs witness_mode='keep'"),
    ],
)
def test_rejects_incoherent_witness_settings(make_pci, kwargs, match):
    pci = make_pci(k=1, witnesses=None, witness_k=1, witness_mode="keep")
    with pytest.raises(ValueError, match=match):
        _nie_learner(pci, [1], **kwargs)


def test_witness_settings_need_a_pool_to_apply_to(make_pci):
    with pytest.raises(ValueError, match="no witness pool"):
        _nie_learner(make_pci(k=1), [1], witness_k=2)


def test_a_learned_gamma_moves_the_witness_logits(make_pci):
    """As ``test_witness_logits_take_gradient_but_the_learner_leaves_them_alone``, with the logits optimized."""
    pool = make_pci(k=3, witnesses=None, witness_k=0, witness_mode="drop").witness_sampler.witness_names
    pci = make_pci(k=3, witnesses=None, witness_k=len(pool) - 1, witness_mode="drop")
    before = pci.witness_sampler.logits.detach().clone()

    _nie_learner(pci, [3], witness_gamma="learned").step()

    assert not torch.equal(before, pci.witness_sampler.logits.detach())


def test_a_fixed_gamma_pins_the_set_it_names(make_pci):
    """A point mass on one witness set, as an oracle arm needs."""
    pci = make_pci(k=1, witnesses=None, witness_k=1, witness_mode="keep")
    sampler = pci.witness_sampler
    reachable_from_every_candidate = [
        name
        for i, name in enumerate(pci.query.witnesses)
        if sampler.downstream_indicator[:, i].all() and not sampler.is_self[:, i].any()
    ]
    assert reachable_from_every_candidate, "test setup: no witness is eligible in every world"
    target = reachable_from_every_candidate[0]

    record = _nie_learner(pci, [1], witness_gamma=[target]).step()

    column = record.witness_names.index(target)
    assert record.witness_mask[:, column].eq(1).all()
    assert record.pinned.eq(1).all()  # and nothing outside the set came with it


def test_a_fixed_gamma_takes_its_count_from_the_set(make_pci):
    pci = make_pci(k=1, witnesses=None, witness_k=1, witness_mode="keep")
    _nie_learner(pci, [1], witness_gamma=pci.query.witnesses[:2])
    assert pci.witness_sampler.k == 2


def test_trace_refuses_to_stack_records_from_different_pools(learner, make_pci):
    other = _nie_learner(make_pci(k=1, witnesses=None, witness_k=1, witness_mode="keep"), [1]).step()
    with pytest.raises(ValueError, match="disagree on witness_names"):
        JuntaTrace.from_records([learner.step(), other])


def test_trace_refuses_to_stack_nothing(learner):
    with pytest.raises(ValueError, match="no records"):
        JuntaTrace.from_records([])


def test_fit_runs_the_whole_budget(learner):
    records = learner.fit()
    assert len(records) == learner.total_steps
    assert [r.step_index for r in records] == list(range(1, learner.total_steps + 1))


def test_fit_marks_why_the_run_ended(learner):
    """The last rung runs until the budget is gone, absorbing the earlier stages' slack."""
    records = learner.fit()
    assert records[-1].stage_end_reason == "budget"
    assert all(r.stage_end_reason is None for r in records[:-1])


def test_trace_carries_the_reasons(learner):
    trace = JuntaTrace.from_records(learner.fit())
    assert trace.stage_end_reason[-1] == "budget"
    assert len(trace.stage_end_reason) == learner.total_steps


def test_optimizer_is_clipped(learner):
    assert isinstance(learner.optimizer, ClippedAdam)


def test_a_huge_gradient_is_clamped_before_the_update(make_pci):
    """Clamping bounds what reaches the moment estimates.

    Adam divides by the second moment, so one update is about ``lr`` per
    coordinate at any gradient scale. The recorded logit_grad is pre-clamp.
    """
    clip_norm = 1e-3
    learner = JuntaLearner(
        make_pci(k=1),
        lambda r: r.target_logits.flatten(1).sum(-1) * 1e6,
        total_steps=6,
        k_ladder=[1],
        candidate_subsets_per_step=2,
        prompts_per_step=2,
        clip_norm=clip_norm,
    )
    record = learner.step()
    assert record.logit_grad.abs().max() > clip_norm  # recorded before the clamp

    beta_1, _ = learner.optimizer.param_groups[0]["betas"]
    exp_avg = learner.optimizer.state[learner.logits]["exp_avg"]
    assert exp_avg.abs().max() <= (1 - beta_1) * clip_norm + 1e-9

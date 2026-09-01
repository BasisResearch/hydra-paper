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
    """Both fixtures carry one target token per row, so there is no second
    logit to difference against."""
    return target_logits[..., 0]


@pytest.fixture
def learner(make_pci, device):
    """An NIE objective, wired the way a caller would wire one; what it
    measures is the caller's business.

    ``k=1`` because it is the simplest rung to assert against. Nothing forces
    it: natural_indirect_effect scores a world's whole active set, so step()
    runs on any rung, which ``test_an_nie_objective_runs_at_any_k`` covers.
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
    # base="factual" (the default) is used throughout this module, so a bare
    # SampleResult always arrives here.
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
    """A world's NIE is the effect of its whole active set, so a rung above the
    last one scores a set at a time. Every rung is therefore trainable, which
    is what annealing k down a ladder assumes."""
    learner = _nie_learner(make_pci(k=k), [k])
    before = learner.logits.detach().clone()
    record = learner.step()

    assert record.k == k
    assert record.selection_mask.sum(dim=-1).eq(k).all()
    assert record.subset_score.max() > record.subset_score.min()  # the subsets are told apart
    assert record.logit_grad_norm > 0
    assert not torch.allclose(before, learner.logits.detach())


def test_an_nie_objective_survives_the_walk_down_a_ladder(make_pci):
    """The rungs between the first and the last are where annealing actually
    happens, and each one scores sets of a different size. Stepping through
    [5, 3, 1] checks that a set-valued objective keeps ranking subsets as k
    changes under it, rather than only at the ends of the ladder."""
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
    """``k == pool size`` is the degenerate rung: every draw is the whole pool,
    so the scores agree and the step carries no ranking signal. A ladder that
    starts here spends its first stage learning nothing."""
    record = _nie_learner(make_pci(k=POOL_SIZE), [POOL_SIZE]).step()

    assert record.selection_mask.eq(1).all()
    assert record.subset_score.max() == record.subset_score.min()


def test_pinning_every_witness_flattens_the_objective(make_pci):
    """What the learner optimizes is conditioned on whatever the sample pinned.
    Holding the candidates' whole downstream reach at its clean value severs
    every path to the readout, so each subset scores zero and the ranking the
    learner needs is gone. The same worlds with no witnesses tell them apart."""
    free = _nie_learner(make_pci(k=3), [3]).step()
    pinned = _nie_learner(make_pci(k=3, witnesses=None, witness_k=0, witness_mode="drop"), [3]).step()

    assert free.subset_score.max() > free.subset_score.min()
    torch.testing.assert_close(pinned.subset_score, torch.zeros_like(pinned.subset_score))


def test_witness_logits_take_gradient_but_the_learner_leaves_them_alone(make_pci):
    """Witness selection is differentiable: the straight-through mask carries
    the objective's gradient back to WitnessSampler.logits. The learner still
    optimizes the candidate logits alone, so a run conditions on a witness draw
    it never moves. Training that draw too means putting those logits in the
    optimizer and deciding which way they should push.

    Dropping one below the pool leaves a single witness pinned per world.
    Pinning the whole reach zeroes every score, which leaves no gradient to
    observe (see ``test_pinning_every_witness_flattens_the_objective``)."""
    pool = make_pci(k=3, witnesses=None, witness_k=0, witness_mode="drop").witness_sampler.witness_names
    pci = make_pci(k=3, witnesses=None, witness_k=len(pool) - 1, witness_mode="drop")
    witness_logits = pci.witness_sampler.logits
    before = witness_logits.detach().clone()

    _nie_learner(pci, [3]).step()

    assert witness_logits.grad is not None
    assert witness_logits.grad.abs().max() > 0
    assert torch.equal(before, witness_logits.detach())


def test_gradient_actually_arrives(learner):
    """A detached path would leave the optimizer stepping on zeros, which looks
    like training and changes nothing."""
    record = learner.step()
    assert record.logit_grad_norm > 0


def test_steps_draw_different_subsets(learner):
    """reseed=True would redraw one subset every step, so the run would learn
    from a single draw repeated."""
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
    """Adam moves about lr per step, so T steps travel about the target. Any
    rate that lets the winner go further saturates the softmax and starves
    everything else of draws."""
    assert 200 * derive_lr(200, target_displacement=3.0) == pytest.approx(3.0)


def test_per_candidate_fields_span_the_pool(learner):
    record = learner.step()
    n = len(learner.candidates)
    assert record.selection_mask.shape == (learner.candidate_subsets_per_step, n)
    for field in (record.objective, record.selection_log_prob, record.logit_grad, record.draws):
        assert field.shape == (n,)


def test_nothing_stored_keeps_the_graph_alive(learner):
    """Indicators carry a straight-through gradient. One stored undetached
    would pin its whole graph, and 200 of those is the machine."""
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
    """The 0/0 is deliberate. A zero there would drag any downstream mean
    toward zero as though the candidate had been measured and found inert."""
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
    """The columns stack and index like any other, so a reader never branches
    on whether the run had a pool."""
    trace = JuntaTrace.from_records([learner.step() for _ in range(2)])
    assert trace.witness_names == ()
    assert trace.witness_mask.shape == (2, learner.candidate_subsets_per_step, 0)
    assert trace.pinned.eq(0).all()


def test_keep_mode_records_the_witnesses_it_pinned(make_pci):
    """The score a step measured is conditioned on this draw, so a run that
    kept no record of it could only report an average over witness sets."""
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
    """The pool stays a PCI argument because it decides what harvest() records.
    How many of it a world pins does not, so a run says that for itself."""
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
    """The complement of ``test_witness_logits_take_gradient_but_the_learner
    _leaves_them_alone``: same gradient, now with the parameter in the
    optimizer."""
    pool = make_pci(k=3, witnesses=None, witness_k=0, witness_mode="drop").witness_sampler.witness_names
    pci = make_pci(k=3, witnesses=None, witness_k=len(pool) - 1, witness_mode="drop")
    before = pci.witness_sampler.logits.detach().clone()

    _nie_learner(pci, [3], witness_gamma="learned").step()

    assert not torch.equal(before, pci.witness_sampler.logits.detach())


def test_a_fixed_gamma_pins_the_set_it_names(make_pci):
    """A point mass on one witness set, which is what an oracle arm needs."""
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
    """The last rung is never asked whether it settled: it runs until the
    budget is gone, which is what absorbs the earlier stages' slack."""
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

    It does not bound the step: Adam divides by the second moment, so a single
    update is about ``lr`` per coordinate whatever the gradient's scale. The
    recorded logit_grad is the pre-clamp value, which is what calibrates the
    bound later.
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

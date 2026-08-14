"""The learner's prompt schedule: one shuffled pass through the harvested pool,
handed out a step at a time."""

import pytest
import torch

from hydra.learning.junta import JuntaLearner


def _learner(make_pci, *, prompts_per_step: int = 2, seed: int | None = 0) -> JuntaLearner:
    return JuntaLearner(
        make_pci(k=1),
        lambda result: result.target_logits[..., 0].mean(dim=-1),
        total_steps=6,
        k_ladder=[1],
        candidate_subsets_per_step=2,
        prompts_per_step=prompts_per_step,
        seed=seed,
    )


def test_steps_inside_one_pass_score_distinct_pairs(make_pci) -> None:
    """A step landing on a pass boundary can repeat a pair, since the leftover
    and the fresh permutation are drawn independently. Equal counts per pass are
    worth more than that."""
    learner = _learner(make_pci)
    for _ in range(learner.pci.llm_sampler.n_pairs // learner.prompts_per_step):
        pairs = learner._next_pairs()
        assert len(set(pairs)) == len(pairs)


def test_a_pass_scores_every_pair_exactly_once(make_pci) -> None:
    """The point of the schedule. Independent per-step draws would leave some
    pairs unseen and repeat others."""
    learner = _learner(make_pci)
    n_pairs = learner.pci.llm_sampler.n_pairs
    seen = [i for _ in range(n_pairs // learner.prompts_per_step) for i in learner._next_pairs()]
    assert sorted(seen) == list(range(n_pairs))


def test_a_step_may_straddle_two_passes(make_pci) -> None:
    """A pool that does not divide evenly would otherwise strand its remainder,
    which is the uneven coverage the schedule exists to avoid."""
    learner = _learner(make_pci, prompts_per_step=4)
    n_pairs = learner.pci.llm_sampler.n_pairs
    assert n_pairs % learner.prompts_per_step != 0, "fixture's pool must not divide evenly here"
    drawn = [i for _ in range(n_pairs) for i in learner._next_pairs()]  # exactly prompts_per_step whole passes
    assert torch.bincount(torch.tensor(drawn), minlength=n_pairs).eq(learner.prompts_per_step).all()


def test_consecutive_steps_move_through_the_pool(make_pci) -> None:
    learner = _learner(make_pci)
    assert learner._next_pairs() != learner._next_pairs()


def test_the_seed_fixes_the_prompt_order(make_pci) -> None:
    one, other = _learner(make_pci, seed=3), _learner(make_pci, seed=3)
    assert [one._next_pairs() for _ in range(4)] == [other._next_pairs() for _ in range(4)]


def test_the_prompt_order_ignores_the_ambient_rng(make_pci) -> None:
    """``step()`` runs at ``reseed=False``, so the ambient RNG advances by an
    amount no caller controls. The schedule has its own generator so that a
    seeded run's prompts survive that."""
    reference = _learner(make_pci, seed=3)
    expected = [reference._next_pairs() for _ in range(4)]
    disturbed = _learner(make_pci, seed=3)
    got = []
    for _ in range(4):
        torch.manual_seed(99)
        got.append(disturbed._next_pairs())
    assert got == expected


def test_an_unseeded_learner_does_not_repeat_one_order(make_pci) -> None:
    """A fresh ``torch.Generator``'s default seed is a constant, so an unseeded
    learner would replay one prompt order forever if it were left alone."""
    orders = {tuple(_learner(make_pci, seed=None)._next_pairs()) for _ in range(8)}
    assert len(orders) > 1


def test_step_scores_the_scheduled_pairs(make_pci, monkeypatch) -> None:
    """The schedule is only worth having if the step actually uses it."""
    learner = _learner(make_pci)
    expected = _learner(make_pci, seed=0)._next_pairs()
    seen: dict = {}
    original = learner.pci.sample

    def spy(**kwargs):
        seen.update(kwargs)
        return original(**kwargs)

    monkeypatch.setattr(learner.pci, "sample", spy)
    learner.step()
    assert seen["pair_indices"] == expected
    assert seen.get("batch_size") is None


def test_prompts_per_step_cannot_exceed_the_pool(make_pci) -> None:
    with pytest.raises(ValueError, match="prompts_per_step"):
        _learner(make_pci, prompts_per_step=999)

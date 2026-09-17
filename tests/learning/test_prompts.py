"""The learner's prompt schedule: one shuffled pass through the harvested pool,
handed out a step at a time."""

import pytest
import torch

from hydra.learning.junta import JuntaLearner
from hydra.utils.io import SampleResult


def _objective(result: SampleResult | tuple[SampleResult, SampleResult]) -> torch.Tensor:
    # base="factual" (the default) is used throughout this module, so a bare
    # SampleResult always arrives here.
    assert isinstance(result, SampleResult)
    return result.target_logits[..., 0].mean(dim=-1)


def _learner_over(pci, *, prompts_per_step: int = 2, seed: int | None = 0) -> JuntaLearner:
    return JuntaLearner(
        pci,
        _objective,
        total_steps=6,
        k_ladder=[1],
        candidate_subsets_per_step=2,
        prompts_per_step=prompts_per_step,
        seed=seed,
    )


def _learner(make_pci, *, prompts_per_step: int = 2, seed: int | None = 0) -> JuntaLearner:
    return _learner_over(make_pci(k=1), prompts_per_step=prompts_per_step, seed=seed)


def test_steps_score_distinct_pairs(make_pci) -> None:
    """No step repeats a pair, including one landing on a pass boundary.

    A straddle used to draw the leftover and the fresh permutation
    independently, so the same pair could arrive twice.
    :class:`~hydra.utils.io.SampleResult` rejects a world whose row repeats an
    index, so such a step kills the run.
    """
    learner = _learner(make_pci)
    for _ in range(4 * learner.pci.llm_sampler.n_pairs):  # several passes, so straddles are certain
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
    learner would replay one prompt order forever if it were left alone.

    One real ``PCI`` is built and reused across all 8 learners: this property
    is pure index-permutation logic in ``_next_pairs``, which never touches
    ``pci``, so paying for a fresh harvest on every draw is only overhead."""
    pci = make_pci(k=1)
    orders = {tuple(_learner_over(pci, seed=None)._next_pairs()) for _ in range(8)}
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


@pytest.mark.parametrize("prompts_per_step", [4, 5])
def test_a_straddled_step_never_repeats_a_pair(make_pci, prompts_per_step) -> None:
    """The regression. Only a pool that divides evenly by ``prompts_per_step``
    was safe, which is why this went unseen for so long: IOI, SVA and induction
    all yield 70 train pairs against a step of 10, while arithmetic's
    modal-length filter left 55 and every sixth step straddled.
    """
    learner = _learner(make_pci, prompts_per_step=prompts_per_step)
    n_pairs = learner.pci.llm_sampler.n_pairs
    assert n_pairs % prompts_per_step != 0, "this test needs a pool that straddles"
    for _ in range(6 * n_pairs):
        pairs = learner._next_pairs()
        assert len(set(pairs)) == len(pairs), f"step repeated a pair: {pairs}"


def test_stepping_over_a_repeat_defers_it_rather_than_dropping_it(make_pci) -> None:
    """Skipping a pair already in the step must not cost it its turn, or the
    remainder the straddle exists to rescue would be stranded after all."""
    learner = _learner(make_pci, prompts_per_step=4)
    n_pairs = learner.pci.llm_sampler.n_pairs
    drawn = [i for _ in range(6 * n_pairs) for i in learner._next_pairs()]
    counts = torch.bincount(torch.tensor(drawn), minlength=n_pairs)
    assert counts.min() > 0, "every pair must still be drawn"
    assert int(counts.max() - counts.min()) <= learner.prompts_per_step, f"uneven coverage: {counts.tolist()}"


def test_a_pool_smaller_than_a_step_is_refused(make_pci) -> None:
    """Distinct pairs are impossible there, so say so rather than loop."""
    learner = _learner(make_pci, prompts_per_step=2)
    learner.prompts_per_step = learner.pci.llm_sampler.n_pairs + 1
    with pytest.raises(ValueError, match="exceeds the harvested pool"):
        learner._next_pairs()

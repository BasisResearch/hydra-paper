"""A seed fixes a whole run, and fixes nothing outside it.

Without this the subsets came off pyro's ambient RNG, so two runs of one config
differed and no A/B could be paired: comparing two ladders measured the gap
between them plus the gap between two draws.
"""

import torch

from hydra.learning.junta import JuntaLearner
from hydra.utils.io import SampleResult

STEPS = 4


def _objective(result: SampleResult | tuple[SampleResult, SampleResult]) -> torch.Tensor:
    # base="factual" (the default) is used throughout this module, so a bare
    # SampleResult always arrives here.
    assert isinstance(result, SampleResult)
    return result.target_logits[..., 0].mean(dim=-1)


def _learner(make_pci, *, seed: int | None = 0, device: str = "cpu") -> JuntaLearner:
    return JuntaLearner(
        make_pci(k=2, device=device),
        _objective,
        total_steps=STEPS,
        k_ladder=[2],
        candidate_subsets_per_step=3,
        prompts_per_step=2,
        seed=seed,
    )


def _run(make_pci, *, seed: int | None = 0, device: str = "cpu") -> tuple[torch.Tensor, list[list[int]]]:
    learner = _learner(make_pci, seed=seed, device=device)
    masks, pairs = [], []
    for _ in range(STEPS):
        pairs.append(learner._pair_schedule[:])
        masks.append(learner.step().selection_mask)
    return torch.stack(masks), pairs


def test_one_seed_draws_one_run(make_pci, device) -> None:
    first, _ = _run(make_pci, seed=0, device=device)
    second, _ = _run(make_pci, seed=0, device=device)
    assert torch.equal(first, second)


def test_different_seeds_draw_different_runs(make_pci, device) -> None:
    first, _ = _run(make_pci, seed=0, device=device)
    second, _ = _run(make_pci, seed=1, device=device)
    assert not torch.equal(first, second)


def test_each_step_draws_its_own_subsets(make_pci, device) -> None:
    """The stream carries forward across steps. Rewinding it to the seed every
    step would train the run on one draw repeated."""
    masks, _ = _run(make_pci, seed=0, device=device)
    assert not any(torch.equal(masks[i], masks[i + 1]) for i in range(STEPS - 1))


def test_each_step_scores_its_own_prompts(make_pci, device) -> None:
    """Fixing the subset stream must not pin the prompt schedule with it. Only
    a whole pass is guaranteed disjoint, since a fresh permutation can repeat
    the combination the previous pass ended on."""
    learner = _learner(make_pci, seed=0, device=device)
    a_pass = learner.pci.llm_sampler.n_pairs // learner.prompts_per_step
    seen = [frozenset(learner._next_pairs()) for _ in range(a_pass)]
    assert len(set(seen)) == a_pass


def test_a_run_neither_disturbs_the_ambient_rng_nor_reads_it(make_pci, device) -> None:
    """Two runs with one seed straddling unrelated draws still match, and the
    unrelated draws are unmoved by the run between them."""
    torch.manual_seed(1234)
    before = torch.rand(3)
    first, _ = _run(make_pci, seed=0, device=device)
    between = torch.rand(3)

    torch.manual_seed(1234)
    assert torch.equal(torch.rand(3), before)
    second, _ = _run(make_pci, seed=0, device=device)
    assert torch.equal(torch.rand(3), between)
    assert torch.equal(first, second)


def test_an_unseeded_run_does_not_repeat(make_pci, device) -> None:
    first, _ = _run(make_pci, seed=None, device=device)
    second, _ = _run(make_pci, seed=None, device=device)
    assert not torch.equal(first, second)

"""JuntaLearner construction. Step 1 has no step() and draws nothing."""

import pytest
import torch

from hydra.learning.junta import JuntaLearner, derive_n_stages
from hydra.utils.io import SampleResult


def _objective(result: SampleResult | tuple[SampleResult, SampleResult]) -> torch.Tensor:
    raise AssertionError("the objective ran during construction")


def _learner(pci, **kwargs) -> JuntaLearner:
    defaults = {"total_steps": 200, "k_init": 4, "k_final": 1, "prompts_per_step": 2}
    return JuntaLearner.annealed(pci, _objective, **{**defaults, **kwargs})


def test_construction_draws_nothing(make_pci, monkeypatch):
    """Sampling belongs to step(). Anything that forward-passes here would make
    building a learner cost a forward pass."""
    pci = make_pci(k=4)
    monkeypatch.setattr(pci, "sample", lambda *a, **kw: pytest.fail("construction sampled"))
    _learner(pci)


def test_stage_count_follows_the_realized_ladder(make_pci):
    """Anything derived from S has to use the deduped ladder. Reading S from
    the request instead miscalibrates the stage ceiling and the EMA alpha."""
    learner = _learner(make_pci(k=4), k_final=3)
    assert learner.n_stages == len(learner.k_ladder)
    assert learner.n_stages < derive_n_stages(200)


def test_logits_are_pcis_own_parameter(make_pci):
    """Training a copy would run, converge, and change nothing in the sampler."""
    pci = make_pci(k=4)
    assert _learner(pci).logits is pci.cand_sampler.logits


def test_starts_on_the_first_rung(make_pci):
    learner = _learner(make_pci(k=4))
    assert learner.stage == 0
    assert learner.k == learner.k_ladder[0] == 4
    assert isinstance(learner.k_ladder, tuple)


def test_rejects_a_ladder_that_disagrees_with_pcis_k(make_pci):
    with pytest.raises(ValueError, match="k is fixed at PCI construction"):
        _learner(make_pci(k=2), k_init=4)


def test_an_explicit_ladder_is_deduped_on_the_way_in(make_pci):
    learner = JuntaLearner(make_pci(k=8), _objective, total_steps=200, k_ladder=[8, 8, 5, 2, 2, 1], prompts_per_step=2)
    assert learner.k_ladder == (8, 5, 2, 1)
    assert learner.n_stages == 4


def test_support_ranks_by_logit_without_sampling(make_pci):
    learner = _learner(make_pci(k=4))
    with torch.no_grad():
        learner.logits.copy_(torch.arange(len(learner.candidates), dtype=learner.logits.dtype))
    assert learner.support(3) == learner.candidates[-1:-4:-1]
    assert learner.support() == learner.candidates[-1:-5:-1]  # defaults to the current k


def test_support_rejects_a_size_the_pool_cannot_fill(make_pci):
    learner = _learner(make_pci(k=4))
    with pytest.raises(ValueError):
        learner.support(len(learner.candidates) + 1)


def test_step_hands_base_both_a_factual_alternative_pair(make_pci):
    """base="both" (e.g. an NIE+PIE objective) hands the objective the
    (factual, alternative) pair pci.sample returns for that base, instead of
    the single SampleResult "factual" gives. The step still trains the logits
    either way."""
    pci = make_pci(k=4)

    def objective(results: tuple) -> torch.Tensor:
        factual, alternative = results
        assert isinstance(factual, SampleResult)
        assert isinstance(alternative, SampleResult)
        return factual.target_logits[..., 0].mean(dim=-1) + alternative.target_logits[..., 0].mean(dim=-1)

    learner = JuntaLearner.annealed(
        pci, objective, total_steps=200, k_init=4, k_final=1, prompts_per_step=2, base="both"
    )
    record = learner.step()
    assert record.logit_grad.numel() == len(learner.candidates)
    assert learner.logits.grad is not None

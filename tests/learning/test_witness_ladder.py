"""``witness_k_ladder``: one witness cardinality per candidate rung.

A candidate set excludes itself from its witness pool, so a fixed ``witness_k``
covers a different fraction of the pool at each candidate cardinality.
"""

import pytest
import torch

from hydra.learning.junta import JuntaLearner
from hydra.utils.io import SampleResult


def _objective(result: SampleResult | tuple[SampleResult, SampleResult]) -> torch.Tensor:
    # base is never "both" here; the annotation matches JuntaLearner's objective type.
    assert isinstance(result, SampleResult)
    return result.target_logits[..., 0].mean(dim=-1)


def _learner(pci, **kwargs) -> JuntaLearner:
    defaults = {
        "total_steps": 12,
        "k_ladder": (4, 2, 1),
        "prompts_per_step": 2,
        "candidate_subsets_per_step": 2,
        "witness_mode": "keep",
        "seed": 0,
    }
    return JuntaLearner(pci, _objective, **{**defaults, **kwargs})


def test_first_rung_is_live_before_any_step(make_pci):
    """The ladder overrides witness_k, so stage 0 must already be on rung 0."""
    pci = make_pci(k=4, witnesses=None, witness_mode="keep")
    _learner(pci, witness_k=1, witness_k_ladder=(0, 2, 3))
    assert pci.witness_sampler.k == 0


def test_each_stage_moves_to_its_own_rung(make_pci):
    pci = make_pci(k=4, witnesses=None, witness_mode="keep")
    learner = _learner(pci, witness_k_ladder=(0, 2, 3))
    seen = [pci.witness_sampler.k]
    while learner.advance_stage() is not None:
        seen.append(pci.witness_sampler.k)
    assert seen == [0, 2, 3]


def test_none_holds_one_cardinality_throughout(make_pci):
    pci = make_pci(k=4, witnesses=None, witness_mode="keep")
    learner = _learner(pci, witness_k=2)
    while learner.advance_stage() is not None:
        assert pci.witness_sampler.k == 2


def test_length_must_match_the_candidate_ladder(make_pci):
    pci = make_pci(k=4, witnesses=None, witness_mode="keep")
    with pytest.raises(ValueError, match="one rung per candidate rung"):
        _learner(pci, witness_k_ladder=(0, 2))


def test_negative_rungs_are_rejected(make_pci):
    pci = make_pci(k=4, witnesses=None, witness_mode="keep")
    with pytest.raises(ValueError, match="non-negative"):
        _learner(pci, witness_k_ladder=(0, -1, 3))


def test_rungs_are_clamped_to_the_pool(make_pci):
    """Callers pass an oversized last rung to pin every witness a world reaches."""
    pci = make_pci(k=4, witnesses=None, witness_mode="keep")
    pool = len(pci.witness_sampler.witness_names)
    learner = _learner(pci, witness_k_ladder=(0, 2, 10_000))
    assert learner.witness_k_ladder == (0, 2, pool)
    while learner.advance_stage() is not None:
        pass
    assert pci.witness_sampler.k == pool


def test_a_pci_with_no_witnesses_rejects_a_ladder(make_pci):
    pci = make_pci(k=4, witnesses=())
    with pytest.raises(ValueError, match="no cardinality to anneal"):
        _learner(pci, witness_mode=None, witness_k_ladder=(0, 2, 3))


def test_the_rung_reaches_the_recorded_mask(make_pci):
    pci = make_pci(k=4, witnesses=None, witness_mode="keep")
    learner = _learner(pci, witness_k_ladder=(0, 2, 2))
    first = learner.step()
    assert first.pinned.max().item() == 0

    learner.advance_stage()
    second = learner.step()
    assert second.pinned.max().item() > 0


def test_learned_gamma_trains_a_conditional_samplers_embeddings(make_pci):
    from hydra.samplers.witnesses import ConditionalWitnessSampler

    pci = make_pci(k=4, witnesses=None, witness_mode="keep")
    plain = pci.witness_sampler
    pci.witness_sampler = ConditionalWitnessSampler(
        graph=pci.graph, candidate_names=pci.candidates, k=plain.k, mode="keep", rank=4
    ).to(pci.device)

    learner = _learner(pci, witness_gamma="learned", witness_k=2)
    params = pci.witness_sampler.witness_parameters()
    assert any(p is pci.witness_sampler.candidate_embedding for p in params)

    before = pci.witness_sampler.candidate_embedding.detach().clone()
    learner.step()
    assert pci.witness_sampler.candidate_embedding.grad is not None
    assert not torch.equal(before, pci.witness_sampler.candidate_embedding)


def test_learned_gamma_warns_when_nothing_is_pinned(make_pci):
    """At witness_k=0 the witness parameters get no gradient, so only the candidate logits train."""
    from loguru import logger

    pci = make_pci(k=4, witnesses=None, witness_mode="keep", witness_k=0)
    messages: list[str] = []
    sink = logger.add(messages.append, level="WARNING")
    try:
        _learner(pci, witness_gamma="learned", witness_k=0)
    finally:
        logger.remove(sink)
    assert any("no world pins anything" in m for m in messages)

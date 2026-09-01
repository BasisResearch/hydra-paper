"""``witness_k_ladder``: one witness cardinality per candidate rung.

A fixed ``witness_k`` covers a different fraction of what is eligible at every
candidate cardinality, because a candidate set excludes itself from its own
witness pool. The ladder is how a run holds few witnesses while it screens
broadly and many once the candidates are finalists.
"""

import pytest
import torch

from hydra.learning.junta import JuntaLearner
from hydra.utils.io import SampleResult


def _objective(result: SampleResult | tuple[SampleResult, SampleResult]) -> torch.Tensor:
    # These tests never pass base="both", so a bare SampleResult always
    # arrives; the wider annotation matches JuntaLearner's objective type.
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
    """The default has to leave existing runs untouched."""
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
    """The last rung is often handed the pool size to pin whatever a world
    reaches, and the pool is a property of the graph, not of the caller."""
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
    """What a step pins is what the trace says it pinned."""
    pci = make_pci(k=4, witnesses=None, witness_mode="keep")
    learner = _learner(pci, witness_k_ladder=(0, 2, 2))
    first = learner.step()
    assert first.pinned.max().item() == 0

    learner.advance_stage()
    second = learner.step()
    assert second.pinned.max().item() > 0


def test_learned_gamma_trains_a_conditional_samplers_embeddings(make_pci):
    """Both parameterisations reach the optimizer through one argument."""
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
    """witness_k=0 leaves the witness parameters no path to the objective, so a
    run would train the candidate logits alone and look like it trained both."""
    from loguru import logger

    pci = make_pci(k=4, witnesses=None, witness_mode="keep", witness_k=0)
    messages: list[str] = []
    sink = logger.add(messages.append, level="WARNING")
    try:
        _learner(pci, witness_gamma="learned", witness_k=0)
    finally:
        logger.remove(sink)
    assert any("no world pins anything" in m for m in messages)

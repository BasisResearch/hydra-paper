"""Smoke tests for PCI, LLMSampler and JuntaLearner on the real Llama 3.1 8B, on IOI.

Downloads ~16GB on first run, then reads from the local HuggingFace cache.
Deselect with ``-m "not llama"``.
"""

import pytest
import torch

from hydra.estimands.mediation import natural_indirect_effect
from hydra.learning.junta import JuntaLearner
from hydra.models.llama import RankAgnosticLlamaAttention, make_rank_agnostic
from hydra.utils.heads import ARCH_REGISTRY

pytestmark = [pytest.mark.llama, pytest.mark.xdist_group(name="llama")]

# Varying lengths, so a position-dependent bug in the world-safe position_ids
# patch cannot hide behind one short prompt.
_LOGIT_MATCH_PROMPTS = [
    "The capital of France is",
    "Water boils at a temperature of",
    "Alice gave the ball to Bob, and then Bob gave the ball to",
]


# ---------------------------------------------------------------------------
# Rank-agnostic patch on the real checkpoint
# ---------------------------------------------------------------------------


def test_rank_agnostic_patch_logits_match_stock(stock_llama, llama_tokenizer):
    """``make_rank_agnostic`` leaves logits unchanged on ordinary input, across prompt lengths.

    Keep this the first test in the file. ``llama_pci`` patches the shared
    ``stock_llama`` in place, so a later run would compare a patched model with
    itself. The suite has no ``pytest-randomly``, so definition order holds.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = stock_llama.to(device)

    stock_logits = []
    with torch.no_grad():
        for prompt in _LOGIT_MATCH_PROMPTS:
            enc = llama_tokenizer(prompt, return_tensors="pt").to(device)
            stock_logits.append(model(**enc).logits.clone())

    make_rank_agnostic(model)

    with torch.no_grad():
        for prompt, expected in zip(_LOGIT_MATCH_PROMPTS, stock_logits, strict=True):
            enc = llama_tokenizer(prompt, return_tensors="pt").to(device)
            patched_logits = model(**enc).logits
            # float16 widens the gap between eager and sdpa kernels.
            torch.testing.assert_close(patched_logits, expected, atol=5e-2, rtol=5e-2)

    model.cpu()


def test_rank_agnostic_patch_swaps_every_attention_module(llama_pci):
    """PCI applies make_rank_agnostic on construction."""
    model = llama_pci.llm_sampler.pm._model
    attns = [m for m in model.modules() if isinstance(m, RankAgnosticLlamaAttention)]
    assert len(attns) == model.config.num_hidden_layers


def test_rank_agnostic_patch_preserves_weights(llama_pci, stock_llama):
    ra_sd = llama_pci.llm_sampler.pm._model.state_dict()
    stock_sd = stock_llama.state_dict()
    # PCI may have moved the model to GPU; compare on CPU
    for key in stock_sd:
        torch.testing.assert_close(ra_sd[key].cpu(), stock_sd[key].cpu(), atol=0, rtol=0)


# ---------------------------------------------------------------------------
# PCI: construction, harvest, sample
# ---------------------------------------------------------------------------


def test_pci_constructs_and_patches(llama_pci):
    attention = [m for m in llama_pci.llm_sampler.pm._model.modules() if type(m).__name__ in ARCH_REGISTRY]
    assert all(type(m).__name__.startswith("RankAgnostic") for m in attention)


def test_pci_sample_returns_expected_shapes(llama_pci, llama_ioi_datasets):
    clean, _ = llama_ioi_datasets
    n_worlds = 3
    result = llama_pci.sample(n_worlds)
    assert result.n_worlds == n_worlds
    assert result.batch_size == len(clean.sentences)
    assert torch.isfinite(result.target_logits).all()


def test_pci_seed_reproducibility(llama_pci):
    first = llama_pci.sample(2)
    second = llama_pci.sample(2)
    torch.testing.assert_close(first.logits, second.logits)


def test_pci_gradient_reaches_candidate_logits(llama_pci):
    llama_pci.cand_sampler.logits.grad = None
    result = llama_pci.sample(4, enable_grad=True)
    result.target_logits.sum().backward()
    grad = llama_pci.cand_sampler.logits.grad
    assert grad is not None
    assert torch.isfinite(grad).all()


# ---------------------------------------------------------------------------
# LLMSampler: harvest and sample directly
# ---------------------------------------------------------------------------


def test_llm_sampler_harvest_populates_clean_and_alternative(llama_pci):
    clean_pool = llama_pci.llm_sampler.clean()
    alt_pool = llama_pci.llm_sampler.alternative()
    for site in llama_pci.candidates:
        assert site in clean_pool, f"{site} not in clean pool"
        assert site in alt_pool, f"{site} not in alternative pool"
        assert not torch.equal(clean_pool[site], alt_pool[site]), (
            f"{site}: clean and alternative activations are identical"
        )


def test_llm_sampler_sample_produces_different_logits_per_world(llama_pci):
    n_worlds = 4
    device = llama_pci.device
    masks = {c: torch.zeros(n_worlds, device=device) for c in llama_pci.candidates}
    # Activate a different candidate in each of the first few worlds
    for i, c in enumerate(llama_pci.candidates[:n_worlds]):
        masks[c][i] = 1.0
    witness_masks = {w: torch.zeros(n_worlds, device=device) for w in llama_pci.query.witnesses}
    result = llama_pci.llm_sampler.sample(masks, witness_masks=witness_masks)
    any_differ = any(
        not torch.allclose(result.logits[i], result.logits[j], atol=1e-4)
        for i in range(n_worlds)
        for j in range(i + 1, n_worlds)
    )
    assert any_differ, "all worlds produced identical logits despite different candidates"


def test_llm_sampler_batched_worlds_match_independent_single_world_runs(llama_pci):
    """Each world of a batched forward under do() predicts what that world run alone does.

    Run through ``LLMSampler``, so it also covers the backbone's position_ids and
    causal-mask fixes. Two worlds keep activation memory small.

    In float16 a differently shaped batch moves raw logits by up to ~0.016 over
    32 layers, while argmax and top-5 match. So predictions are compared
    exactly, and raw logits within 3e-2, which a position_ids or causal-mask
    bug would exceed.
    """
    n_worlds = 2
    # check_mask_coverage rejects mask dicts that miss any pool candidate.
    active_candidates = llama_pci.candidates[:n_worlds]
    device = llama_pci.device
    batched_masks = {c: torch.zeros(n_worlds, device=device) for c in llama_pci.candidates}
    for i, c in enumerate(active_candidates):
        batched_masks[c][i] = 1.0
    witness_masks = {w: torch.zeros(n_worlds, device=device) for w in llama_pci.query.witnesses}
    batched = llama_pci.llm_sampler.sample(batched_masks, witness_masks=witness_masks)

    for w, active in enumerate(active_candidates):
        single_masks = {c: torch.tensor([1.0 if c == active else 0.0], device=device) for c in llama_pci.candidates}
        single_witness = {ws: torch.zeros(1, device=device) for ws in llama_pci.query.witnesses}
        single = llama_pci.llm_sampler.sample(single_masks, witness_masks=single_witness)
        b, s = batched.logits[w], single.logits[0]
        torch.testing.assert_close(b.argmax(dim=-1), s.argmax(dim=-1))
        for row in range(b.shape[0]):
            assert set(b[row].topk(5).indices.tolist()) == set(s[row].topk(5).indices.tolist()), (
                f"world {w} row {row}: top-5 predicted tokens differ between batched and single-world runs"
            )
        torch.testing.assert_close(b, s, atol=3e-2, rtol=3e-2)


# ---------------------------------------------------------------------------
# JuntaLearner: one step with NIE objective
# ---------------------------------------------------------------------------


def _target_logit(target_logits: torch.Tensor) -> torch.Tensor:
    return target_logits[..., 0]


def test_junta_learner_step_runs_without_error(llama_pci):
    """Sample, objective, backward and optimizer step complete on the 8B model.

    With N=5 IOI pairs and late-layer heads in float16 the NIE signal may be
    zero, so no nonzero gradient is asserted."""
    baseline = llama_pci.llm_sampler.clean()["target_logits"]
    learner = JuntaLearner(
        llama_pci,
        lambda result: natural_indirect_effect(result, baseline, _target_logit).values.mean(dim=-1),
        total_steps=6,
        k_ladder=[1],
        candidate_subsets_per_step=2,
        prompts_per_step=1,
    )
    record = learner.step()
    assert record.step_index == 1
    assert torch.isfinite(torch.tensor(record.loss))
    assert record.selection_mask.shape == (2, len(llama_pci.candidates))

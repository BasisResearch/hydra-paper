"""Smoke tests for the real Llama 3.1 8B checkpoint.

Exercises PCI construction, LLMSampler harvest/sample, and JuntaLearner
against the pretrained model on IOI. These are the Llama counterparts of the
``@pytest.mark.gpt2``-marked tests elsewhere in the suite: they catch
real-world issues (tokenizer behavior, actual weight shapes, memory) that a
randomly-initialized small model cannot.

Downloads ~16GB on first run, then reads from the local HuggingFace cache.
Deselect with ``-m "not llama"`` in memory- or network-constrained environments.
"""

import pytest
import torch

from hydra.estimands.mediation import natural_indirect_effect
from hydra.learning.junta import JuntaLearner
from hydra.models.llama import RankAgnosticLlamaAttention
from hydra.utils.heads import ARCH_REGISTRY
from tests.llama.conftest import POOL_SIZE

pytestmark = [pytest.mark.llama, pytest.mark.xdist_group(name="llama")]


# ---------------------------------------------------------------------------
# Rank-agnostic patch on the real checkpoint
# ---------------------------------------------------------------------------


def test_rank_agnostic_patch_preserves_weights(stock_llama, rank_agnostic_llama):
    stock_sd = stock_llama.state_dict()
    ra_sd = rank_agnostic_llama.state_dict()
    assert stock_sd.keys() == ra_sd.keys()
    for key in stock_sd:
        torch.testing.assert_close(ra_sd[key], stock_sd[key], atol=0, rtol=0)


def test_rank_agnostic_patch_swaps_every_attention_module(rank_agnostic_llama):
    attns = [m for m in rank_agnostic_llama.modules() if isinstance(m, RankAgnosticLlamaAttention)]
    assert len(attns) == rank_agnostic_llama.config.num_hidden_layers


def test_rank_agnostic_logits_match_stock(stock_llama, rank_agnostic_llama, llama_tokenizer):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    enc = llama_tokenizer("The capital of France is", return_tensors="pt").to(device)
    stock = stock_llama.to(device)
    ra = rank_agnostic_llama.to(device)
    with torch.no_grad():
        stock_logits = stock(**enc).logits
        ra_logits = ra(**enc).logits
    # float16 widens the gap between eager and sdpa kernels
    torch.testing.assert_close(ra_logits, stock_logits, atol=5e-2, rtol=5e-2)
    stock.cpu()
    ra.cpu()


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
    result = llama_pci.sample(4, enable_grad=True, witnesses=[])
    result.target_logits.sum().backward()
    grad = llama_pci.cand_sampler.logits.grad
    assert grad is not None
    assert torch.isfinite(grad).all()
    assert grad.abs().max() > 1e-6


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
    masks = {c: torch.zeros(n_worlds) for c in llama_pci.candidates}
    # Activate a different candidate in each of the first few worlds
    for i, c in enumerate(llama_pci.candidates[:n_worlds]):
        masks[c][i] = 1.0
    witness_masks = {w: torch.zeros(n_worlds) for w in llama_pci.query.witnesses}
    result = llama_pci.llm_sampler.sample(masks, witness_masks=witness_masks)
    any_differ = any(
        not torch.allclose(result.logits[i], result.logits[j], atol=1e-4)
        for i in range(n_worlds)
        for j in range(i + 1, n_worlds)
    )
    assert any_differ, "all worlds produced identical logits despite different candidates"


# ---------------------------------------------------------------------------
# JuntaLearner: one step with NIE objective
# ---------------------------------------------------------------------------


def _target_logit(target_logits: torch.Tensor) -> torch.Tensor:
    return target_logits[..., 0]


def test_junta_learner_step_moves_the_logits(llama_pci):
    baseline = llama_pci.llm_sampler.clean()["target_logits"]
    learner = JuntaLearner(
        llama_pci,
        lambda result: natural_indirect_effect(result, baseline, _target_logit).values.mean(dim=-1),
        total_steps=6,
        k_ladder=[1],
        candidate_subsets_per_step=2,
        prompts_per_step=1,
    )
    before = learner.logits.detach().clone()
    record = learner.step()
    assert not torch.allclose(before, learner.logits.detach())
    assert record.logit_grad_norm > 0
    assert torch.isfinite(torch.tensor(record.loss))

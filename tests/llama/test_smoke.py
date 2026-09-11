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
from hydra.models.llama import RankAgnosticLlamaAttention, make_rank_agnostic
from hydra.utils.heads import ARCH_REGISTRY

pytestmark = [pytest.mark.llama, pytest.mark.xdist_group(name="llama")]

# Varying lengths so a position-dependent bug in the world-safe position_ids
# patch (see hydra/models/llama.py's _install_world_safe_forward) wouldn't
# hide behind a single short prompt.
_LOGIT_MATCH_PROMPTS = [
    "The capital of France is",
    "Water boils at a temperature of",
    "Alice gave the ball to Bob, and then Bob gave the ball to",
]


# ---------------------------------------------------------------------------
# Rank-agnostic patch on the real checkpoint
# ---------------------------------------------------------------------------


def test_rank_agnostic_patch_logits_match_stock(stock_llama, llama_tokenizer):
    """``make_rank_agnostic`` must be a no-op on ordinary (non-counterfactual)
    input: same logits before and after, for several prompts of different
    lengths.

    Must run before any test that builds ``llama_pci`` — that fixture patches
    this same session-scoped ``stock_llama`` in place (no deepcopy: an 8B
    model doesn't fit twice on a 24GB card), so capturing "stock" logits
    afterward would compare a patched model against itself. This file has no
    ``pytest-randomly`` (see ``pyproject.toml``), so definition order is
    deterministic; keep this the first test below.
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
    """PCI applies make_rank_agnostic on construction. Verify every attention
    module in the model is now rank-agnostic."""
    model = llama_pci.llm_sampler.pm._model
    attns = [m for m in model.modules() if isinstance(m, RankAgnosticLlamaAttention)]
    assert len(attns) == model.config.num_hidden_layers


def test_rank_agnostic_patch_preserves_weights(llama_pci, stock_llama):
    """The rank-agnostic patch must not change any weight values."""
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
    """The core rank-agnostic/world-safe claim, on the real 8B checkpoint
    end-to-end: a batched n-world forward under do() interventions must
    produce, for each world, exactly what running that world alone (n=1, no
    world dim) produces. GPT-2's real checkpoint gets an equivalent check
    (``test_cross_attention_broadcasts_leading_world_dims``,
    ``test_world_safe_forward_correctness_unchanged`` in ``test_gpt2.py``);
    this is Llama's, driven through ``LLMSampler`` instead of a hand-built
    attention call, so it also covers the backbone's position_ids/causal-mask
    world-safety fixes, not just attention's.

    Two worlds, one short prompt pool: activation memory scales with
    worlds x batch x seq (weight memory, the ~15GB bulk, does not), so this
    stays far from any OOM risk while still proving the claim.

    Batched-vs-separate execution is a different comparison than "the same
    call twice" (which *is* exactly reproducible --
    ``test_pci_seed_reproducibility`` above already covers that): a diagnostic
    run found raw logits diverge diffusely by up to ~0.016 (float16
    non-associativity across a differently-shaped batch, compounding over 32
    layers), yet argmax and top-5 predictions matched on every one of the 5
    IOI pairs in both worlds. So the meaningful claim -- batching worlds
    together doesn't change what the model predicts -- is checked directly,
    with a generous raw-logit bound as a sanity backstop wide enough to
    absorb that noise but still catch a real regression (e.g. a position_ids
    or causal-mask bug), which would be expected to move predictions, not
    just nudge logit magnitudes.
    """
    n_worlds = 2
    # sample()'s mask dicts must cover the whole candidate pool (POOL_SIZE,
    # see tests/llama/conftest.py), not just the ones this test activates --
    # check_mask_coverage rejects a partial dict.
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
    """Smoke test: the full JuntaLearner pipeline (sample, objective, backward,
    optimizer step) completes on the real 8B model without crashing. With only
    N=5 IOI pairs and late-layer heads in float16, the NIE signal may be zero,
    so we check the pipeline ran rather than asserting a nonzero gradient."""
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

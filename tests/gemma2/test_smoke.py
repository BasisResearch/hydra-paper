"""Smoke tests for the real Gemma-2 2B checkpoint, one of the models MIB evaluates.

The tiny-config contract in ``tests/interventions/test_rank_agnostic_contract.py``
runs Gemma-2's soft-capped, partly sliding-window attention; this checks the
patch on the real weights (8 query heads sharing 4 key/value heads, head_dim 256).

Gated: needs a HuggingFace token with Gemma access on first run (~5GB), then
reads from the cache. Deselect with ``-m "not gemma2"``; excluded from ``make test``.
"""

import pytest
import torch

from hydra.models.gemma2 import RankAgnosticGemma2Attention

pytestmark = [pytest.mark.gemma2, pytest.mark.xdist_group(name="gemma2")]

# Varying lengths, so a position-dependent bug in the world-safe position_ids
# patch cannot hide behind one short prompt.
_LOGIT_MATCH_PROMPTS = [
    "The capital of France is",
    "Water boils at a temperature of",
    "Alice gave the ball to Bob, and then Bob gave the ball to",
]


def test_rank_agnostic_patch_swaps_every_attention_module(rank_agnostic_gemma2):
    attns = [m for m in rank_agnostic_gemma2.modules() if isinstance(m, RankAgnosticGemma2Attention)]
    assert len(attns) == rank_agnostic_gemma2.config.num_hidden_layers


def test_rank_agnostic_patch_preserves_weights(stock_gemma2, rank_agnostic_gemma2):
    stock_sd = stock_gemma2.state_dict()
    ra_sd = rank_agnostic_gemma2.state_dict()
    assert stock_sd.keys() == ra_sd.keys()
    for key in stock_sd:
        torch.testing.assert_close(ra_sd[key], stock_sd[key], atol=0, rtol=0)


def test_rank_agnostic_patch_logits_match_stock(stock_gemma2, rank_agnostic_gemma2, gemma2_tokenizer):
    """The patch changes nothing on ordinary input, across prompts of different lengths.

    Compared in float32 against stock eager attention, which the patch forces.
    In float16 Gemma2.5 0.5B's eager and fused (sdpa) kernels round differently
    on about 1% of logits, which would test the kernels rather than the patch;
    in float32 the patched model matches stock eager to the last bit.
    """
    from transformers import Gemma2ForCausalLM

    from tests.conftest import GEMMA2_MODEL_NAME

    device = "cuda" if torch.cuda.is_available() else "cpu"
    eager = Gemma2ForCausalLM.from_pretrained(GEMMA2_MODEL_NAME, torch_dtype=torch.float32, attn_implementation="eager")
    eager = eager.eval().to(device)
    ra = rank_agnostic_gemma2.float().to(device)
    try:
        with torch.no_grad():
            for prompt in _LOGIT_MATCH_PROMPTS:
                enc = gemma2_tokenizer(prompt, return_tensors="pt").to(device)
                torch.testing.assert_close(ra(**enc).logits, eager(**enc).logits, atol=1e-4, rtol=1e-4)
    finally:
        rank_agnostic_gemma2.cpu().half()
        del eager


def test_rank_agnostic_patch_matches_stock_across_a_world_dim(stock_gemma2, rank_agnostic_gemma2, gemma2_tokenizer):
    """Each slice of a batch stacked along a leading world dimension gets the stock logits."""
    enc = gemma2_tokenizer(_LOGIT_MATCH_PROMPTS[-1], return_tensors="pt")
    try:
        with torch.no_grad():
            stock_logits = stock_gemma2.cpu().float()(**enc).logits
            ra = rank_agnostic_gemma2.cpu().float()
            embeds = ra.get_input_embeddings()(enc["input_ids"]).unsqueeze(0).expand(2, -1, -1, -1)
            ra_logits = ra(inputs_embeds=embeds).logits
        for world in range(2):
            torch.testing.assert_close(ra_logits[world], stock_logits, atol=1e-3, rtol=1e-3)
    finally:
        stock_gemma2.half()
        rank_agnostic_gemma2.half()

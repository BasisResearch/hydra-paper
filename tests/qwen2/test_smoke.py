"""Smoke tests for the real Qwen2.5 0.5B checkpoint, the Qwen2-architecture model MIB evaluates.

The Qwen2 counterpart of ``tests/qwen3/test_smoke.py``: the tiny-config
contract in ``tests/interventions/test_rank_agnostic_contract.py`` already runs
Qwen2, and this checks the patch on the real weights, whose 14 query heads
share 2 key/value heads.

Downloads ~1GB on first run, then reads from the local HuggingFace cache.
Deselect with ``-m "not qwen2"``; excluded from ``make test`` like ``qwen3``.
"""

import pytest
import torch

from hydra.models.qwen2 import RankAgnosticQwen2Attention

pytestmark = [pytest.mark.qwen2, pytest.mark.xdist_group(name="qwen2")]

# Varying lengths, so a position-dependent bug in the world-safe position_ids
# patch cannot hide behind one short prompt.
_LOGIT_MATCH_PROMPTS = [
    "The capital of France is",
    "Water boils at a temperature of",
    "Alice gave the ball to Bob, and then Bob gave the ball to",
]


def test_rank_agnostic_patch_swaps_every_attention_module(rank_agnostic_qwen2):
    attns = [m for m in rank_agnostic_qwen2.modules() if isinstance(m, RankAgnosticQwen2Attention)]
    assert len(attns) == rank_agnostic_qwen2.config.num_hidden_layers


def test_rank_agnostic_patch_preserves_weights(stock_qwen2, rank_agnostic_qwen2):
    stock_sd = stock_qwen2.state_dict()
    ra_sd = rank_agnostic_qwen2.state_dict()
    assert stock_sd.keys() == ra_sd.keys()
    for key in stock_sd:
        torch.testing.assert_close(ra_sd[key], stock_sd[key], atol=0, rtol=0)


def test_rank_agnostic_patch_logits_match_stock(stock_qwen2, rank_agnostic_qwen2, qwen2_tokenizer):
    """The patch changes nothing on ordinary input, across prompts of different lengths.

    Compared in float32 against stock eager attention, which the patch forces.
    In float16 Qwen2.5 0.5B's eager and fused (sdpa) kernels round differently
    on about 1% of logits, which would test the kernels rather than the patch;
    in float32 the patched model matches stock eager to the last bit.
    """
    from transformers import Qwen2ForCausalLM

    from tests.conftest import QWEN2_MODEL_NAME

    device = "cuda" if torch.cuda.is_available() else "cpu"
    eager = Qwen2ForCausalLM.from_pretrained(QWEN2_MODEL_NAME, torch_dtype=torch.float32, attn_implementation="eager")
    eager = eager.eval().to(device)
    ra = rank_agnostic_qwen2.float().to(device)
    try:
        with torch.no_grad():
            for prompt in _LOGIT_MATCH_PROMPTS:
                enc = qwen2_tokenizer(prompt, return_tensors="pt").to(device)
                torch.testing.assert_close(ra(**enc).logits, eager(**enc).logits, atol=1e-4, rtol=1e-4)
    finally:
        rank_agnostic_qwen2.cpu().half()
        del eager


def test_rank_agnostic_patch_matches_stock_across_a_world_dim(stock_qwen2, rank_agnostic_qwen2, qwen2_tokenizer):
    """Each slice of a batch stacked along a leading world dimension gets the stock logits."""
    enc = qwen2_tokenizer(_LOGIT_MATCH_PROMPTS[-1], return_tensors="pt")
    try:
        with torch.no_grad():
            stock_logits = stock_qwen2.cpu().float()(**enc).logits
            ra = rank_agnostic_qwen2.cpu().float()
            embeds = ra.get_input_embeddings()(enc["input_ids"]).unsqueeze(0).expand(2, -1, -1, -1)
            ra_logits = ra(inputs_embeds=embeds).logits
        for world in range(2):
            torch.testing.assert_close(ra_logits[world], stock_logits, atol=1e-3, rtol=1e-3)
    finally:
        stock_qwen2.half()
        rank_agnostic_qwen2.half()

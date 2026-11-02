"""Smoke tests for the real Qwen3 1.7B checkpoint.

``rank_agnostic_qwen3`` is a deepcopy of ``stock_qwen3``, so test order does
not matter here.

Downloads ~3.4GB on first run, then reads from the local HuggingFace cache.
Deselect with ``-m "not qwen3"``; excluded from ``make test`` like ``llama``.
"""

import pytest
import torch

from hydra.models.qwen3 import RankAgnosticQwen3Attention

pytestmark = [pytest.mark.qwen3, pytest.mark.xdist_group(name="qwen3")]

# Varying lengths, so a position-dependent bug in the world-safe position_ids
# patch cannot hide behind one short prompt.
_LOGIT_MATCH_PROMPTS = [
    "The capital of France is",
    "Water boils at a temperature of",
    "Alice gave the ball to Bob, and then Bob gave the ball to",
]


def test_rank_agnostic_patch_swaps_every_attention_module(rank_agnostic_qwen3):
    attns = [m for m in rank_agnostic_qwen3.modules() if isinstance(m, RankAgnosticQwen3Attention)]
    assert len(attns) == rank_agnostic_qwen3.config.num_hidden_layers


def test_rank_agnostic_patch_preserves_weights(stock_qwen3, rank_agnostic_qwen3):
    stock_sd = stock_qwen3.state_dict()
    ra_sd = rank_agnostic_qwen3.state_dict()
    assert stock_sd.keys() == ra_sd.keys()
    for key in stock_sd:
        torch.testing.assert_close(ra_sd[key], stock_sd[key], atol=0, rtol=0)


def test_rank_agnostic_patch_logits_match_stock(stock_qwen3, rank_agnostic_qwen3, qwen3_tokenizer):
    """``make_rank_agnostic`` leaves logits unchanged on ordinary input, across prompt lengths.

    Qwen3's q_norm/k_norm leaves a few near-zero logits with a large relative
    diff in float16: about 0.19% of logits per prompt on an RTX PRO 6000
    Blackwell, one element on older cards. The test allows a small fraction
    of mismatches, because a looser blanket tolerance would hide a bug that
    moves many logits moderately.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    stock = stock_qwen3.to(device)
    ra = rank_agnostic_qwen3.to(device)
    atol, rtol, max_mismatch_frac = 5e-2, 5e-2, 5e-3
    with torch.no_grad():
        for prompt in _LOGIT_MATCH_PROMPTS:
            enc = qwen3_tokenizer(prompt, return_tensors="pt").to(device)
            stock_logits = stock(**enc).logits
            ra_logits = ra(**enc).logits
            close = torch.isclose(ra_logits, stock_logits, atol=atol, rtol=rtol)
            mismatch_frac = 1 - close.float().mean().item()
            assert mismatch_frac <= max_mismatch_frac, (
                f"{prompt!r}: {mismatch_frac:.6%} of logits exceeded "
                f"atol={atol}, rtol={rtol} (max allowed {max_mismatch_frac:.4%})"
            )
    stock.cpu()
    ra.cpu()

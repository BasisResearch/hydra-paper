"""Smoke tests for the real Qwen3 1.7B checkpoint.

The Qwen3 counterpart of ``tests/llama/test_smoke.py``'s real-checkpoint
rank-agnostic coverage. A real Qwen3 checkpoint is much smaller than Llama
3.1 8B (1.7B vs 8B params, ~3.4GB in float16), so unlike ``stock_llama``,
``stock_qwen3`` (``tests/conftest.py``) can afford a deepcopy:
``rank_agnostic_qwen3`` follows GPT-2's pattern instead of Llama's
share-in-place workaround, so there's no fixture-ordering hazard here.

Downloads ~3.4GB on first run, then reads from the local HuggingFace cache.
Deselect with ``-m "not qwen3"`` in memory- or network-constrained
environments -- excluded from CI's ``make test`` the same way ``llama`` is
(see ``scripts/test_modules.sh``).
"""

import pytest
import torch

from hydra.models.qwen3 import RankAgnosticQwen3Attention

pytestmark = [pytest.mark.qwen3, pytest.mark.xdist_group(name="qwen3")]

# Varying lengths so a position-dependent bug in the world-safe position_ids
# patch (shared with Llama, see hydra/models/_world_safe.py) wouldn't hide
# behind a single short prompt.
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
    """``make_rank_agnostic`` must be a no-op on ordinary (non-counterfactual)
    input, for several prompts of different lengths."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    stock = stock_qwen3.to(device)
    ra = rank_agnostic_qwen3.to(device)
    with torch.no_grad():
        for prompt in _LOGIT_MATCH_PROMPTS:
            enc = qwen3_tokenizer(prompt, return_tensors="pt").to(device)
            stock_logits = stock(**enc).logits
            ra_logits = ra(**enc).logits
            # float16 widens the gap between eager and sdpa kernels.
            torch.testing.assert_close(ra_logits, stock_logits, atol=5e-2, rtol=5e-2)
    stock.cpu()
    ra.cpu()

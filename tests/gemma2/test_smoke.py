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


def _float32_pair():
    """Stock eager Gemma-2 and its patched copy, both from one float32 load.

    The session fixtures load float16; Gemma-2's checkpoint is float32, so a
    float16 round trip would perturb the weights of one side only.
    """
    import copy

    from transformers import Gemma2ForCausalLM

    from hydra.models.gemma2 import make_rank_agnostic
    from tests.conftest import GEMMA2_MODEL_NAME

    stock = Gemma2ForCausalLM.from_pretrained(GEMMA2_MODEL_NAME, torch_dtype=torch.float32, attn_implementation="eager")
    stock.eval()
    return stock, make_rank_agnostic(copy.deepcopy(stock))


def test_rank_agnostic_patch_logits_match_stock(gemma2_tokenizer):
    """The patch changes nothing on ordinary input, across prompts of different lengths."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    stock, ra = _float32_pair()
    stock, ra = stock.to(device), ra.to(device)
    with torch.no_grad():
        for prompt in _LOGIT_MATCH_PROMPTS:
            enc = gemma2_tokenizer(prompt, return_tensors="pt").to(device)
            torch.testing.assert_close(ra(**enc).logits, stock(**enc).logits, atol=1e-4, rtol=1e-4)


def test_rank_agnostic_patch_matches_stock_across_a_world_dim(gemma2_tokenizer):
    """Each slice of a batch stacked along a leading world dimension gets the stock logits."""
    stock, ra = _float32_pair()
    enc = gemma2_tokenizer(_LOGIT_MATCH_PROMPTS[-1], return_tensors="pt")
    with torch.no_grad():
        stock_logits = stock(**enc).logits
        embeds = ra.get_input_embeddings()(enc["input_ids"]).unsqueeze(0).expand(2, -1, -1, -1)
        ra_logits = ra(inputs_embeds=embeds).logits
    for world in range(2):
        torch.testing.assert_close(ra_logits[world], stock_logits, atol=1e-3, rtol=1e-3)

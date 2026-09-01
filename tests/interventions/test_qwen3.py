"""Tests for what is Qwen3-specific, beyond the shared rank-agnostic
attention contract in ``test_rank_agnostic_contract.py``.

Everything else that used to live here (weight preservation, idempotency,
forced eager attention, the reshape/transpose fixes, GQA head-count asymmetry,
the world-safe backbone forward, batched interventions at every granularity)
is covered once, generically, by ``test_rank_agnostic_contract.py``,
parametrized over GPT-2, Llama, Qwen2 and Qwen3 on small hand-built configs
(the same kind of config this module always used, so nothing here changed
speed-wise). Qwen3 has exactly one property none of the other three share:
``q_norm``/``k_norm`` on the query and key projections, which is what
distinguishes ``Qwen3Attention`` from ``LlamaAttention``/``Qwen2Attention``.
"""

from __future__ import annotations

import copy
from typing import Any

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from hydra.models.qwen3 import make_rank_agnostic

CONFIG: dict[str, Any] = dict(
    hidden_size=16,
    intermediate_size=32,
    num_hidden_layers=4,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=4,
    vocab_size=50,
)


def test_preserves_the_qk_norm_weights() -> None:
    # q_norm/k_norm are what separate Qwen3 attention from Llama's, and the
    # swap rebuilds the module from config before loading the state dict.
    torch.manual_seed(0)
    model = Qwen3ForCausalLM(Qwen3Config(**CONFIG))
    model.eval()
    rank_agnostic = copy.deepcopy(model)
    make_rank_agnostic(rank_agnostic)

    keys = [k for k in rank_agnostic.state_dict() if "q_norm" in k or "k_norm" in k]
    assert len(keys) == 2 * rank_agnostic.config.num_hidden_layers

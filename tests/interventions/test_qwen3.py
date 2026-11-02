"""Qwen3-specific rank-agnostic attention tests: the ``q_norm``/``k_norm`` weights.

The shared contract for all four models is in ``test_rank_agnostic_contract.py``.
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
    # The swap rebuilds the module from config before loading the state dict.
    torch.manual_seed(0)
    model = Qwen3ForCausalLM(Qwen3Config(**CONFIG))
    model.eval()
    rank_agnostic = copy.deepcopy(model)
    make_rank_agnostic(rank_agnostic)

    keys = [k for k in rank_agnostic.state_dict() if "q_norm" in k or "k_norm" in k]
    assert len(keys) == 2 * rank_agnostic.config.num_hidden_layers

"""Rank-agnostic Qwen2ForCausalLM for inputs with ChiRho world dimensions.

Same three patches as :mod:`hydra.models.llama`. ``Qwen2Model.forward`` also
calls ``create_sliding_window_causal_mask``, and the backbone patch wraps it too.

Usage::

    from transformers import Qwen2ForCausalLM
    from hydra.models.qwen2 import make_rank_agnostic

    model = Qwen2ForCausalLM.from_pretrained("Qwen/Qwen2.5-1.5B")
    make_rank_agnostic(model)
"""

from __future__ import annotations

import torch.nn as nn
import transformers.models.qwen2.modeling_qwen2 as _qwen2
from transformers.models.qwen2.modeling_qwen2 import Qwen2Attention, Qwen2ForCausalLM, Qwen2Model

from hydra.models._world_safe import RankAgnosticAttentionMixin, make_llama_family_rank_agnostic
from hydra.utils.heads import ARCH_REGISTRY, register_arch, register_rank_agnostic

__all__ = ["RankAgnosticQwen2Attention", "make_rank_agnostic"]


class RankAgnosticQwen2Attention(RankAgnosticAttentionMixin, Qwen2Attention):
    """``Qwen2Attention`` whose reshapes tolerate leftmost world/plate dimensions.

    As :class:`~hydra.models.llama.RankAgnosticLlamaAttention`, with Qwen2's
    ``apply_rotary_pos_emb``.
    """

    _apply_rotary_pos_emb = staticmethod(_qwen2.apply_rotary_pos_emb)


register_arch("RankAgnosticQwen2Attention", ARCH_REGISTRY["Qwen2Attention"])


def make_rank_agnostic(model: nn.Module) -> nn.Module:
    """Make every Qwen2 attention, backbone and LM head in ``model`` accept world dims, in place.

    Weight-preserving and idempotent; see
    :func:`~hydra.models._world_safe.make_llama_family_rank_agnostic`.

    :param model: A Qwen2 model, or any module containing one.
    :returns: ``model``.
    """
    return make_llama_family_rank_agnostic(
        model,
        hf_module=_qwen2,
        backbone_cls=Qwen2Model,
        causal_lm_cls=Qwen2ForCausalLM,
        attention_cls=Qwen2Attention,
        rank_agnostic_cls=RankAgnosticQwen2Attention,
        mask_fns=("create_causal_mask", "create_sliding_window_causal_mask"),
    )


register_rank_agnostic("Qwen2ForCausalLM", make_rank_agnostic)

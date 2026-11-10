"""Rank-agnostic Gemma2ForCausalLM for inputs with ChiRho world dimensions.

Same patches as :mod:`hydra.models.qwen2`, including the sliding-window mask.
The mixin passes ``attn_logit_softcapping`` to the shared eager attention.
Sliding-window layers get their window from the mask. The final logit
soft-cap is elementwise and needs no patch.

Usage::

    from transformers import Gemma2ForCausalLM
    from hydra.models.gemma2 import make_rank_agnostic

    model = Gemma2ForCausalLM.from_pretrained("google/gemma-2-2b")
    make_rank_agnostic(model)
"""

from __future__ import annotations

import torch.nn as nn
import transformers.models.gemma2.modeling_gemma2 as _gemma2
from transformers.models.gemma2.modeling_gemma2 import Gemma2Attention, Gemma2ForCausalLM, Gemma2Model

from hydra.models._world_safe import RankAgnosticAttentionMixin, make_llama_family_rank_agnostic
from hydra.utils.heads import ARCH_REGISTRY, register_arch, register_rank_agnostic

__all__ = ["RankAgnosticGemma2Attention", "make_rank_agnostic"]


# transformers annotates Gemma2Attention.forward as a 3-tuple but returns (output, weights).
class RankAgnosticGemma2Attention(RankAgnosticAttentionMixin, Gemma2Attention):  # type: ignore[misc]
    """``Gemma2Attention`` whose reshapes tolerate leftmost world/plate dimensions.

    The mixin's ``forward`` with Gemma-2's ``apply_rotary_pos_emb``. The
    soft-cap is the stock module's ``attn_logit_softcapping``.
    """

    _apply_rotary_pos_emb = staticmethod(_gemma2.apply_rotary_pos_emb)


register_arch("RankAgnosticGemma2Attention", ARCH_REGISTRY["Gemma2Attention"])


def make_rank_agnostic(model: nn.Module) -> nn.Module:
    """Make every Gemma-2 attention, backbone and LM head in ``model`` accept world dims, in place.

    Weight-preserving and idempotent; see
    :func:`~hydra.models._world_safe.make_llama_family_rank_agnostic`.

    :param model: A Gemma-2 model, or any module containing one.
    :returns: ``model``.
    """
    return make_llama_family_rank_agnostic(
        model,
        hf_module=_gemma2,
        backbone_cls=Gemma2Model,
        causal_lm_cls=Gemma2ForCausalLM,
        attention_cls=Gemma2Attention,
        rank_agnostic_cls=RankAgnosticGemma2Attention,
        mask_fns=("create_causal_mask", "create_sliding_window_causal_mask"),
    )


register_rank_agnostic("Gemma2ForCausalLM", make_rank_agnostic)

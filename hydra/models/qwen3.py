"""Rank-agnostic Qwen3ForCausalLM for inputs with ChiRho world dimensions.

Same patches as :mod:`hydra.models.llama`. ``Qwen3Attention`` also normalises
the query and key views before the transpose
(``self.q_norm(self.q_proj(h).view(hidden_shape))``).

``Qwen3Model.forward`` returns the output of ``self.norm`` as
``last_hidden_state`` and needs no counterpart of GPT-2 fix #5
(:mod:`hydra.models.gpt2`).

Usage::

    from transformers import Qwen3ForCausalLM
    from hydra.models.qwen3 import make_rank_agnostic

    model = Qwen3ForCausalLM.from_pretrained("Qwen/Qwen3-1.7B-Base")
    make_rank_agnostic(model)
"""

from __future__ import annotations

import torch.nn as nn
import transformers.models.qwen3.modeling_qwen3 as _qwen3
from transformers.models.qwen3.modeling_qwen3 import Qwen3Attention, Qwen3ForCausalLM, Qwen3Model

from hydra.models._world_safe import RankAgnosticAttentionMixin, make_llama_family_rank_agnostic
from hydra.utils.heads import ARCH_REGISTRY, register_arch, register_rank_agnostic

__all__ = ["RankAgnosticQwen3Attention", "make_rank_agnostic"]


class RankAgnosticQwen3Attention(RankAgnosticAttentionMixin, Qwen3Attention):
    """``Qwen3Attention`` whose reshapes tolerate leftmost world/plate dimensions.

    Same ``state_dict`` as the stock module, ``q_norm``/``k_norm`` included.
    ``forward`` comes from :class:`~hydra.models._world_safe.RankAgnosticAttentionMixin`
    with ``_qk_norm = True`` and applies ``q_norm``/``k_norm`` to the head views
    before the transpose.
    """

    _apply_rotary_pos_emb = staticmethod(_qwen3.apply_rotary_pos_emb)
    _qk_norm = True


register_arch("RankAgnosticQwen3Attention", ARCH_REGISTRY["Qwen3Attention"])


def make_rank_agnostic(model: nn.Module) -> nn.Module:
    """Make every Qwen3 attention, backbone and LM head in ``model`` accept world dims, in place.

    Weight-preserving and idempotent; see
    :func:`~hydra.models._world_safe.make_llama_family_rank_agnostic`.

    :param model: A Qwen3 model, or any module containing one.
    :returns: ``model``.
    """
    return make_llama_family_rank_agnostic(
        model,
        hf_module=_qwen3,
        backbone_cls=Qwen3Model,
        causal_lm_cls=Qwen3ForCausalLM,
        attention_cls=Qwen3Attention,
        rank_agnostic_cls=RankAgnosticQwen3Attention,
        mask_fns=("create_causal_mask", "create_sliding_window_causal_mask"),
    )


register_rank_agnostic("Qwen3ForCausalLM", make_rank_agnostic)

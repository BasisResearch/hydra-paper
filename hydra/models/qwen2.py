"""Rank-agnostic Qwen2ForCausalLM for counterfactual (world-dimensioned) inputs.

Three breakage sites under ChiRho world dims. See :mod:`hydra.models.llama`
for the shared pattern.  Like Gemma2, ``Qwen2Model.forward`` calls both
``create_causal_mask`` and ``create_sliding_window_causal_mask``; both are
wrapped in :func:`_install_world_safe_forward`.  No soft-cap.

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

from hydra.models._world_safe import (
    RankAgnosticAttentionMixin,
    _force_eager_attention,
    _replace_attention_module,
    compute_world_safe_position_ids,
    install_world_safe_lm_head_forward,
    world_safe_causal_mask_wrapper,
)
from hydra.utils.heads import ARCH_REGISTRY, register_arch, register_rank_agnostic

__all__ = ["RankAgnosticQwen2Attention", "make_rank_agnostic"]


class RankAgnosticQwen2Attention(RankAgnosticAttentionMixin, Qwen2Attention):
    """``Qwen2Attention`` whose reshapes tolerate leftmost world/plate dimensions.

    Identical structure to :class:`~hydra.models.llama.RankAgnosticLlamaAttention`;
    ``forward`` is :class:`~hydra.models._world_safe.RankAgnosticAttentionMixin`'s,
    this class supplies only Qwen2's ``apply_rotary_pos_emb``.
    """

    _apply_rotary_pos_emb = staticmethod(_qwen2.apply_rotary_pos_emb)


register_arch("RankAgnosticQwen2Attention", ARCH_REGISTRY["Qwen2Attention"])


def _install_world_safe_forward(qwen2_model: Qwen2Model) -> None:
    """Patch ``Qwen2Model.forward`` to tolerate leading world dims.

    Same position_ids fix as Llama, plus both ``create_causal_mask`` and
    ``create_sliding_window_causal_mask`` are wrapped.  Idempotent.

    :param qwen2_model: A ``Qwen2Model`` instance to patch in place.
    """
    if getattr(qwen2_model, "_hydra_world_safe", False):
        return
    orig_forward = qwen2_model.forward

    def forward(*args: object, **kwargs: object) -> object:
        position_ids = compute_world_safe_position_ids(args, kwargs)
        if position_ids is not None:
            kwargs["position_ids"] = position_ids

        prev_mask = _qwen2.create_causal_mask
        prev_sliding_window_mask = _qwen2.create_sliding_window_causal_mask
        _qwen2.create_causal_mask = world_safe_causal_mask_wrapper(prev_mask)
        _qwen2.create_sliding_window_causal_mask = world_safe_causal_mask_wrapper(prev_sliding_window_mask)
        try:
            return orig_forward(*args, **kwargs)
        finally:
            _qwen2.create_causal_mask = prev_mask
            _qwen2.create_sliding_window_causal_mask = prev_sliding_window_mask

    qwen2_model.forward = forward
    setattr(qwen2_model, "_hydra_world_safe", True)


def make_rank_agnostic(model: nn.Module) -> nn.Module:
    """Swap every ``Qwen2Attention`` for the rank-agnostic variant, in place.

    Weight-preserving and idempotent.  Installs world-safe forwards on every
    ``Qwen2Model`` and ``Qwen2ForCausalLM`` found inside ``model``.

    :param model: A Qwen2 model or any module containing ``Qwen2Attention``.
    :returns: The same ``model``, mutated in place.
    """
    _force_eager_attention(model)
    for module in model.modules():
        if isinstance(module, Qwen2Model):
            _install_world_safe_forward(module)
        if isinstance(module, Qwen2ForCausalLM):
            install_world_safe_lm_head_forward(module)
        for name, child in list(module.named_children()):
            if isinstance(child, Qwen2Attention) and not isinstance(child, RankAgnosticQwen2Attention):
                _replace_attention_module(module, name, child, RankAgnosticQwen2Attention, layer_idx=child.layer_idx)
    return model


register_rank_agnostic("Qwen2ForCausalLM", make_rank_agnostic)

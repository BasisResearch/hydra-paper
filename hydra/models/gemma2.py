"""Rank-agnostic Gemma2ForCausalLM for counterfactual (world-dimensioned) inputs.

Same three breakage sites as :mod:`hydra.models.qwen2`: the attention reshapes,
the causal and sliding-window masks built in ``Gemma2Model.forward``, and the
``lm_head`` slice. Gemma-2's attention adds a tanh soft-cap on the logits
(``attn_logit_softcapping``), which the shared eager attention applies because
the mixin passes it through; its sliding-window layers get their window from
the mask, not from the attention call. The final logit soft-cap is elementwise
and needs nothing.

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

from hydra.models._world_safe import (
    RankAgnosticAttentionMixin,
    _force_eager_attention,
    _replace_attention_module,
    compute_world_safe_position_ids,
    install_world_safe_lm_head_forward,
    world_safe_causal_mask_wrapper,
)
from hydra.utils.heads import ARCH_REGISTRY, register_arch, register_rank_agnostic

__all__ = ["RankAgnosticGemma2Attention", "make_rank_agnostic"]


# transformers annotates Gemma2Attention.forward as a 3-tuple but returns (output, weights).
class RankAgnosticGemma2Attention(RankAgnosticAttentionMixin, Gemma2Attention):  # type: ignore[misc]
    """``Gemma2Attention`` whose reshapes tolerate leftmost world/plate dimensions.

    The mixin's ``forward`` with Gemma-2's rotary function; the soft-cap comes
    off the stock module's ``attn_logit_softcapping``.
    """

    _apply_rotary_pos_emb = staticmethod(_gemma2.apply_rotary_pos_emb)


register_arch("RankAgnosticGemma2Attention", ARCH_REGISTRY["Gemma2Attention"])


def _install_world_safe_forward(gemma2_model: Gemma2Model) -> None:
    """Patch ``Gemma2Model.forward`` to tolerate leading world dims. Idempotent."""
    if getattr(gemma2_model, "_hydra_world_safe", False):
        return
    orig_forward = gemma2_model.forward

    def forward(*args: object, **kwargs: object) -> object:
        position_ids = compute_world_safe_position_ids(args, kwargs)
        if position_ids is not None:
            kwargs["position_ids"] = position_ids

        prev_mask = _gemma2.create_causal_mask
        prev_sliding_window_mask = _gemma2.create_sliding_window_causal_mask
        _gemma2.create_causal_mask = world_safe_causal_mask_wrapper(prev_mask)
        _gemma2.create_sliding_window_causal_mask = world_safe_causal_mask_wrapper(prev_sliding_window_mask)
        try:
            return orig_forward(*args, **kwargs)
        finally:
            _gemma2.create_causal_mask = prev_mask
            _gemma2.create_sliding_window_causal_mask = prev_sliding_window_mask

    gemma2_model.forward = forward
    setattr(gemma2_model, "_hydra_world_safe", True)


def make_rank_agnostic(model: nn.Module) -> nn.Module:
    """Swap every ``Gemma2Attention`` for the rank-agnostic variant, in place.

    Weight-preserving and idempotent. Installs world-safe forwards on every
    ``Gemma2Model`` and ``Gemma2ForCausalLM`` found inside ``model``.

    :param model: A Gemma-2 model or any module containing ``Gemma2Attention``.
    :returns: The same ``model``, mutated in place.
    """
    _force_eager_attention(model)
    for module in model.modules():
        if isinstance(module, Gemma2Model):
            _install_world_safe_forward(module)
        if isinstance(module, Gemma2ForCausalLM):
            install_world_safe_lm_head_forward(module)
        for name, child in list(module.named_children()):
            if isinstance(child, Gemma2Attention) and not isinstance(child, RankAgnosticGemma2Attention):
                _replace_attention_module(module, name, child, RankAgnosticGemma2Attention, layer_idx=child.layer_idx)
    return model


register_rank_agnostic("Gemma2ForCausalLM", make_rank_agnostic)

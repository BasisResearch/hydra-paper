"""Rank-agnostic Qwen3ForCausalLM for inputs with ChiRho world dimensions.

Same patches as :mod:`hydra.models.llama`. ``Qwen3Attention`` also normalises
the query and key views before the transpose
(``self.q_norm(self.q_proj(h).view(hidden_shape))``).

``Qwen3Model.forward`` returns ``last_hidden_state`` straight off ``self.norm``,
so GPT-2's fix #5 (:mod:`hydra.models.gpt2`) is not needed.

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

from hydra.models._world_safe import (
    RankAgnosticAttentionMixin,
    _force_eager_attention,
    _replace_attention_module,
    compute_world_safe_position_ids,
    install_world_safe_lm_head_forward,
    world_safe_causal_mask_wrapper,
)
from hydra.utils.heads import ARCH_REGISTRY, register_arch, register_rank_agnostic

__all__ = ["RankAgnosticQwen3Attention", "make_rank_agnostic"]


class RankAgnosticQwen3Attention(RankAgnosticAttentionMixin, Qwen3Attention):
    """``Qwen3Attention`` whose reshapes tolerate leftmost world/plate dimensions.

    Same ``state_dict`` as the stock module, ``q_norm``/``k_norm`` included.
    ``forward`` is :class:`~hydra.models._world_safe.RankAgnosticAttentionMixin`'s
    with ``_qk_norm`` set, which applies ``q_norm``/``k_norm`` to the head views
    before the transpose.
    """

    _apply_rotary_pos_emb = staticmethod(_qwen3.apply_rotary_pos_emb)
    _qk_norm = True


register_arch("RankAgnosticQwen3Attention", ARCH_REGISTRY["Qwen3Attention"])


def _install_world_safe_forward(qwen3_model: Qwen3Model) -> None:
    """Patch ``Qwen3Model.forward`` to tolerate leading world dims. Idempotent.

    Llama's ``position_ids`` fix, with ``create_causal_mask`` and
    ``create_sliding_window_causal_mask`` (used on configs with sliding layers)
    wrapped for the call.

    :param qwen3_model: A ``Qwen3Model`` instance to patch in place.
    """
    if getattr(qwen3_model, "_hydra_world_safe", False):
        return
    orig_forward = qwen3_model.forward

    def forward(*args: object, **kwargs: object) -> object:
        position_ids = compute_world_safe_position_ids(args, kwargs)
        if position_ids is not None:
            kwargs["position_ids"] = position_ids

        prev_mask = _qwen3.create_causal_mask
        prev_sliding = _qwen3.create_sliding_window_causal_mask
        _qwen3.create_causal_mask = world_safe_causal_mask_wrapper(prev_mask)
        _qwen3.create_sliding_window_causal_mask = world_safe_causal_mask_wrapper(prev_sliding)
        try:
            return orig_forward(*args, **kwargs)
        finally:
            _qwen3.create_causal_mask = prev_mask
            _qwen3.create_sliding_window_causal_mask = prev_sliding

    qwen3_model.forward = forward
    setattr(qwen3_model, "_hydra_world_safe", True)


def make_rank_agnostic(model: nn.Module) -> nn.Module:
    """Swap every ``Qwen3Attention`` for the rank-agnostic variant, in place.

    Weight-preserving and idempotent. Installs world-safe forwards on every
    ``Qwen3Model`` and ``Qwen3ForCausalLM`` inside ``model``. Forces eager
    attention (see :func:`hydra.models.gpt2.make_rank_agnostic`).

    :param model: A Qwen3 model or any module containing ``Qwen3Attention``.
    :returns: The same ``model``, mutated in place.
    """
    _force_eager_attention(model)
    for module in model.modules():
        if isinstance(module, Qwen3Model):
            _install_world_safe_forward(module)
        if isinstance(module, Qwen3ForCausalLM):
            install_world_safe_lm_head_forward(module)
        for name, child in list(module.named_children()):
            if isinstance(child, Qwen3Attention) and not isinstance(child, RankAgnosticQwen3Attention):
                _replace_attention_module(module, name, child, RankAgnosticQwen3Attention, layer_idx=child.layer_idx)
    return model


register_rank_agnostic("Qwen3ForCausalLM", make_rank_agnostic)

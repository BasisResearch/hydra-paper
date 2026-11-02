"""Rank-agnostic LlamaForCausalLM for inputs with ChiRho world dimensions.

ChiRho prepends a world dimension on the left of a site's value, e.g.
``[World, B, S, H]``. Three sites in stock Llama assume rank-3 ``[B, S, H]``:

* **Attention**: q/k/v use ``transpose(-3, -2)``, and
  :func:`~hydra.models._world_safe.eager_attention_forward` transposes keys and
  output from the right.
* **Backbone**: :func:`_install_world_safe_forward` passes ``position_ids``
  from ``input_ids`` or ``inputs_embeds.shape[-2]`` (the stock code reads
  ``shape[1]``) and wraps ``create_causal_mask`` for each call.
* **LM head**: under a world dim, ``hidden_states[:, slice_indices, :]``
  indexes the wrong axis.
  :func:`~hydra.models._world_safe.install_world_safe_lm_head_forward` slices
  ``hidden_states[..., slice_indices, :]``.

The patches are no-ops on rank-3 input, including generation with
``use_cache=True``. The Qwen and Gemma modules follow the same pattern.

Usage::

    from transformers import LlamaForCausalLM
    from hydra.models.llama import make_rank_agnostic

    model = LlamaForCausalLM.from_pretrained("meta-llama/Meta-Llama-3.1-8B")
    make_rank_agnostic(model)  # in place, weights kept
"""

from __future__ import annotations

import torch.nn as nn
import transformers.models.llama.modeling_llama as _llama
from transformers.models.llama.modeling_llama import LlamaAttention, LlamaForCausalLM, LlamaModel

from hydra.models._world_safe import (
    RankAgnosticAttentionMixin,
    _force_eager_attention,
    _replace_attention_module,
    compute_world_safe_position_ids,
    install_world_safe_lm_head_forward,
    world_safe_causal_mask_wrapper,
)
from hydra.utils.heads import ARCH_REGISTRY, register_arch, register_rank_agnostic

__all__ = ["RankAgnosticLlamaAttention", "make_rank_agnostic"]


class RankAgnosticLlamaAttention(RankAgnosticAttentionMixin, LlamaAttention):
    """``LlamaAttention`` whose reshapes tolerate leftmost world/plate dimensions.

    Same ``state_dict`` as ``LlamaAttention``. ``forward`` is
    :class:`~hydra.models._world_safe.RankAgnosticAttentionMixin`'s, which always
    uses :func:`~hydra.models._world_safe.eager_attention_forward` (fused
    SDPA/flash kernels assume rank 4). This class supplies only Llama's
    ``apply_rotary_pos_emb``.

    ``cos``/``sin`` come from world-free ``position_ids``, so they are
    ``(1, S, head_dim)``; ``unsqueeze_dim=1`` makes them ``(1, 1, S, head_dim)``,
    which broadcasts over any leading dims.
    """

    _apply_rotary_pos_emb = staticmethod(_llama.apply_rotary_pos_emb)


# The head registry keys on class name; this keeps expand_heads working after the swap.
register_arch("RankAgnosticLlamaAttention", ARCH_REGISTRY["LlamaAttention"])


def _install_world_safe_forward(llama_model: LlamaModel) -> None:
    """Patch ``LlamaModel.forward`` to tolerate leading world dims. Idempotent.

    Passes ``position_ids`` computed from ``input_ids`` (``[B, S]``) or
    ``inputs_embeds.shape[-2]``, since the stock ``arange`` reads
    ``inputs_embeds.shape[1]``. Wraps ``create_causal_mask``, which reads
    ``shape[0]`` and ``shape[1]``, with
    :func:`~hydra.models._world_safe.world_safe_causal_mask_wrapper` for each call.

    :param llama_model: A ``LlamaModel`` instance to patch in place.
    """
    if getattr(llama_model, "_hydra_world_safe", False):
        return
    orig_forward = llama_model.forward

    def forward(*args: object, **kwargs: object) -> object:
        position_ids = compute_world_safe_position_ids(args, kwargs)
        if position_ids is not None:
            kwargs["position_ids"] = position_ids

        prev_mask = _llama.create_causal_mask
        _llama.create_causal_mask = world_safe_causal_mask_wrapper(prev_mask)
        try:
            return orig_forward(*args, **kwargs)
        finally:
            _llama.create_causal_mask = prev_mask

    llama_model.forward = forward
    setattr(llama_model, "_hydra_world_safe", True)


def make_rank_agnostic(model: nn.Module) -> nn.Module:
    """Swap every ``LlamaAttention`` for the rank-agnostic variant, in place.

    Weight-preserving and idempotent. Installs world-safe forwards on every
    ``LlamaModel`` and ``LlamaForCausalLM`` inside ``model``. Forces eager
    attention (see :func:`hydra.models.gpt2.make_rank_agnostic`).

    :param model: A Llama model or any module containing ``LlamaAttention``.
    :returns: The same ``model``, mutated in place.
    """
    _force_eager_attention(model)
    for module in model.modules():
        if isinstance(module, LlamaModel):
            _install_world_safe_forward(module)
        if isinstance(module, LlamaForCausalLM):
            install_world_safe_lm_head_forward(module)
        for name, child in list(module.named_children()):
            if isinstance(child, LlamaAttention) and not isinstance(child, RankAgnosticLlamaAttention):
                _replace_attention_module(module, name, child, RankAgnosticLlamaAttention, layer_idx=child.layer_idx)
    return model


register_rank_agnostic("LlamaForCausalLM", make_rank_agnostic)

"""Rank-agnostic LlamaForCausalLM for counterfactual (world-dimensioned) inputs.

ChiRho counterfactual handlers prepend a "world" dimension to the LEFT of a
site's value, e.g. ``[World, B, S, H]``.  Three sites in stock Llama code
assume rank-3 ``[B, S, H]`` and require negative-index or ellipsis corrections:

* **Attention**: ``q/k/v`` projection uses ``transpose(-3, -2)`` so the head
  and sequence axes are addressed relative to the right, independent of leading
  world dims.  :func:`~hydra.models._world_safe.eager_attention_forward` applies
  the same principle to key-transpose and output-transpose.
* **Backbone**: ``position_ids`` must be derived from ``input_ids`` (world-free)
  or ``inputs_embeds.shape[-2]``, not ``inputs_embeds.shape[1]``, which shifts
  under world dims.  :func:`_install_world_safe_forward` injects a corrected
  ``position_ids`` and wraps ``create_causal_mask`` for the duration of each call.
* **LM-head**: ``hidden_states[:, slice_indices, :]`` targets the batch axis
  rather than the sequence axis under world dims.
  :func:`~hydra.models._world_safe.install_world_safe_lm_head_forward` installs
  an ellipsis-indexed ``hidden_states[..., slice_indices, :]`` via a hook pair.

All three patches are no-ops on ordinary rank-3 input, so normal inference and
generation with ``use_cache=True`` are unaffected.

Usage::

    from transformers import LlamaForCausalLM
    from hydra.models.llama import make_rank_agnostic

    model = LlamaForCausalLM.from_pretrained("meta-llama/Meta-Llama-3.1-8B")
    make_rank_agnostic(model)   # in-place, weight-preserving
    # now safe under ChiRho BatchedWorldCounterfactual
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

    Weight-compatible: same parameters and ``state_dict`` as ``LlamaAttention``.
    ``forward`` is :class:`~hydra.models._world_safe.RankAgnosticAttentionMixin`'s;
    this class supplies only Llama's ``apply_rotary_pos_emb``.

    * Projects q, k, v using ``transpose(-3, -2)``: negative indices tolerate
      any number of leading world/plate dims.
    * Routes unconditionally to :func:`~hydra.models._world_safe.eager_attention_forward`
      (fused SDPA/flash kernels assume rank 4 and cannot broadcast world dims).

    ``cos``/``sin`` are derived from world-free ``position_ids`` so they are
    always rank-3 ``(1, S, head_dim)``; ``apply_rotary_pos_emb``'s
    ``unsqueeze_dim=1`` gives ``(1, 1, S, head_dim)``, which broadcasts
    correctly over any leading dims.
    """

    _apply_rotary_pos_emb = staticmethod(_llama.apply_rotary_pos_emb)


# The rank-agnostic subclass shares LlamaAttention's head geometry; register it
# under the same ArchSpec so expand_heads produces identical head nodes.
register_arch("RankAgnosticLlamaAttention", ARCH_REGISTRY["LlamaAttention"])


def _install_world_safe_forward(llama_model: LlamaModel) -> None:
    """Patch ``LlamaModel.forward`` to tolerate leading world dims.

    Two model-level computations assume a rank-3 ``[B, S, H]`` layout:

    * ``position_ids = torch.arange(inputs_embeds.shape[1], ...)`` reads the
      seq length off ``shape[1]``, which becomes a world or batch size under
      world dims.  This patch precomputes position_ids from ``input_ids``
      (always world-free, shape ``[B, S]``) or ``inputs_embeds.shape[-2]``
      and injects it as an explicit kwarg, bypassing the broken arange.
    * ``create_causal_mask`` reads ``inputs_embeds.shape[0]`` and ``shape[1]``
      internally.  This patch wraps the module-level function via
      :func:`~hydra.models._world_safe.world_safe_causal_mask_wrapper` for the
      duration of each forward call.

    Idempotent.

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

    Weight-preserving: the replacement shares the same ``state_dict``.  Also
    installs world-safe forwards on every ``LlamaModel`` and every
    ``LlamaForCausalLM`` found inside ``model``.  All patches are no-ops on
    ordinary rank-3 input.  Idempotent.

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

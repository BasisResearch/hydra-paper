"""Rank-agnostic LlamaForCausalLM for inputs with ChiRho world dimensions.

ChiRho prepends a world dimension on the left of a site's value, e.g.
``[World, B, S, H]``. Three sites in stock Llama assume rank-3 ``[B, S, H]``:

* **Attention**: q/k/v use ``transpose(-3, -2)``, and
  :func:`~hydra.models._world_safe.eager_attention_forward` transposes keys and
  output from the right.
* **Backbone**: :func:`~hydra.models._world_safe.install_world_safe_backbone_forward` passes ``position_ids``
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

from hydra.models._world_safe import RankAgnosticAttentionMixin, make_llama_family_rank_agnostic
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


def make_rank_agnostic(model: nn.Module) -> nn.Module:
    """Make every Llama attention, backbone and LM head in ``model`` accept world dims, in place.

    Weight-preserving and idempotent; see
    :func:`~hydra.models._world_safe.make_llama_family_rank_agnostic`.

    :param model: A Llama model, or any module containing one.
    :returns: ``model``.
    """
    return make_llama_family_rank_agnostic(
        model,
        hf_module=_llama,
        backbone_cls=LlamaModel,
        causal_lm_cls=LlamaForCausalLM,
        attention_cls=LlamaAttention,
        rank_agnostic_cls=RankAgnosticLlamaAttention,
        mask_fns=("create_causal_mask",),
    )


register_rank_agnostic("LlamaForCausalLM", make_rank_agnostic)

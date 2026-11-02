"""Rank-agnostic GPT-2 for inputs with ChiRho world dimensions.

ChiRho counterfactual handlers prepend world / index-plate dimensions on the
left of a site's value, e.g. ``[World, 1, 1, B, S, H]``. Stock GPT-2 assumes
rank-3 ``[B, S, H]`` and rank-4 ``[B, heads, S, head_dim]`` and crashes or
silently corrupts such inputs. Only axis arguments change, so the
``state_dict`` matches stock GPT-2 and official weights load unchanged.

Fixes to ``transformers`` ``modeling_gpt2.py``:

* #1 ``c_attn(...).split(self.split_size, dim=2)`` becomes ``dim=-1``.
* #2 q/k/v ``.view(...).transpose(1, 2)`` becomes ``.transpose(-3, -2)``.
* #3 ``attn_output.transpose(1, 2)`` becomes ``.transpose(-3, -2)``.
* #4 (model level) ``position_ids = torch.arange(inputs_embeds.shape[1])`` and
  ``create_causal_mask`` read batch and sequence off fixed axes of
  ``inputs_embeds``, which carries a world dim when an intervention is upstream
  of the blocks (e.g. on the token embeddings). The world-safe
  ``GPT2Model.forward`` derives ``position_ids`` from ``input_ids`` and builds
  the mask from a rank-3 proxy. The proxy needs identical ``attention_mask``
  padding across the batch; mismatched padding raises ``ValueError`` (see
  :func:`~hydra.models._world_safe.world_safe_causal_mask_wrapper`).
* #5 (model level) ``hidden_states.view((-1,) + input_shape[1:] + (hidden.size(-1),))``
  folds the world count into the batch axis, so ``last_hidden_state`` comes
  back wrong-shaped without raising. The world-safe forward
  (:func:`_install_world_safe_forward`) returns ``ln_f``'s output instead.
* #6 (model level) ``GPT2LMHeadModel.forward`` slices
  ``hidden_states[:, slice_indices, :]`` before ``lm_head``. Under a world dim
  this indexes the world and plate axes, and even the default no-op slice drops
  ChiRho's index tracking, which breaks ``gather`` on ``lm_head:out``.
  :func:`~hydra.models._world_safe.install_world_safe_lm_head_forward` slices
  ``hidden_states[..., slice_indices, :]``. With #5 and #6 fixed,
  ``gather``/``indices_of`` work on the returned ``.logits`` without a trace.

The model-level patches are no-ops on rank-3 input.

Usage::

    from transformers import GPT2LMHeadModel
    from hydra.models.gpt2 import make_rank_agnostic

    model = GPT2LMHeadModel.from_pretrained("gpt2")
    make_rank_agnostic(model)  # in place, weights kept
"""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn as nn
import transformers.models.gpt2.modeling_gpt2 as _gpt2
from transformers.cache_utils import Cache, EncoderDecoderCache
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.gpt2.modeling_gpt2 import GPT2Attention, GPT2LMHeadModel, GPT2Model

from hydra.models._world_safe import (
    _force_eager_attention,
    _replace_attention_module,
    compute_world_safe_position_ids,
    install_world_safe_lm_head_forward,
    world_safe_causal_mask_wrapper,
)
from hydra.utils.heads import ARCH_REGISTRY, register_arch, register_rank_agnostic

__all__ = ["RankAgnosticGPT2Attention", "eager_attention_forward", "make_rank_agnostic"]


def eager_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float | None = None,
    dropout: float = 0.0,
    **kwargs: object,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Stock eager attention with the output transpose from the right (fix #3).

    :param module: The calling attention module (for ``training`` / dropout).
    :param query: Query states, ``[..., heads, S, head_dim]``.
    :param key: Key states, ``[..., heads, S_kv, head_dim]``.
    :param value: Value states, ``[..., heads, S_kv, head_dim]``.
    :param attention_mask: Additive mask ``[..., S, S_kv]`` or ``None``.
    :param scaling: Score scaling; defaults to ``head_dim ** -0.5``.
    :param dropout: Attention dropout probability (applied only in training).
    :returns: ``(attn_output, attn_weights)`` with the output already transposed
        back to ``[..., S, heads, head_dim]``.
    """
    if scaling is None:
        scaling = query.size(-1) ** -0.5

    attn_weights = torch.matmul(query, key.transpose(-1, -2)) * scaling

    if attention_mask is not None:
        # [..., S, S_kv] broadcasts against [..., B, H, S, S_kv] from the right.
        attn_weights = attn_weights + attention_mask[..., : key.shape[-2]]

    attn_weights = nn.functional.softmax(attn_weights, dim=-1)
    attn_weights = attn_weights.type(value.dtype)
    attn_weights = nn.functional.dropout(attn_weights, p=dropout, training=module.training)

    attn_output = torch.matmul(attn_weights, value)
    attn_output = attn_output.transpose(-3, -2)  # fix #3 (was .transpose(1, 2))
    return attn_output, attn_weights


class RankAgnosticGPT2Attention(GPT2Attention):
    """``GPT2Attention`` whose reshapes tolerate leftmost world/plate dimensions.

    Same ``state_dict`` as the stock module. ``forward`` is the stock one with
    fixes #1 and #2, and always uses :func:`eager_attention_forward`.
    """

    def forward(
        self,
        hidden_states: tuple[torch.FloatTensor] | None,
        past_key_values: Cache | None = None,
        attention_mask: torch.FloatTensor | None = None,
        encoder_hidden_states: torch.Tensor | None = None,
        encoder_attention_mask: torch.FloatTensor | None = None,
        output_attentions: bool | None = False,
        **kwargs: object,
    ) -> tuple[torch.Tensor | tuple[torch.Tensor], ...]:
        is_cross_attention = encoder_hidden_states is not None

        curr_past_key_values: Cache | None = None
        if past_key_values is not None:
            if isinstance(past_key_values, EncoderDecoderCache):
                is_updated = past_key_values.is_updated.get(self.layer_idx)
                curr_past_key_values = (
                    past_key_values.cross_attention_cache
                    if is_cross_attention
                    else past_key_values.self_attention_cache
                )
            else:
                curr_past_key_values = past_key_values

        if is_cross_attention:
            if not hasattr(self, "q_attn"):
                raise ValueError(
                    "If class is used as cross attention, the weights `q_attn` have to be "
                    "defined. Please instantiate with `GPT2Attention(..., is_cross_attention=True)`."
                )
            query_states = self.q_attn(hidden_states)
            attention_mask = encoder_attention_mask

            if past_key_values is not None and is_updated:
                key_states = curr_past_key_values.layers[self.layer_idx].keys  # type: ignore[union-attr]
                value_states = curr_past_key_values.layers[self.layer_idx].values  # type: ignore[union-attr]
            else:
                # fix #1
                key_states, value_states = self.c_attn(encoder_hidden_states).split(self.split_size, dim=-1)
                shape_kv = (*key_states.shape[:-1], -1, self.head_dim)
                # fix #2
                key_states = key_states.view(shape_kv).transpose(-3, -2)
                value_states = value_states.view(shape_kv).transpose(-3, -2)
        else:
            query_states, key_states, value_states = self.c_attn(hidden_states).split(
                self.split_size,
                dim=-1,  # fix #1
            )
            shape_kv = (*key_states.shape[:-1], -1, self.head_dim)
            key_states = key_states.view(shape_kv).transpose(-3, -2)  # fix #2
            value_states = value_states.view(shape_kv).transpose(-3, -2)

        shape_q = (*query_states.shape[:-1], -1, self.head_dim)
        query_states = query_states.view(shape_q).transpose(-3, -2)  # fix #2

        if (past_key_values is not None and not is_cross_attention) or (
            past_key_values is not None and is_cross_attention and not is_updated
        ):
            key_states, value_states = curr_past_key_values.update(  # type: ignore[union-attr]
                key_states, value_states, self.layer_idx
            )
            if is_cross_attention:
                past_key_values.is_updated[self.layer_idx] = True  # type: ignore[attr-defined]

        using_eager = self.config._attn_implementation == "eager"
        attention_interface: Callable = ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, eager_attention_forward
        )
        # Fused SDPA/flash kernels assume rank 4.
        if not using_eager:
            attention_interface = eager_attention_forward

        if using_eager and self.reorder_and_upcast_attn:
            attn_output, attn_weights = self._upcast_and_reordered_attn(
                query_states, key_states, value_states, attention_mask
            )
        else:
            attn_output, attn_weights = attention_interface(
                self,
                query_states,
                key_states,
                value_states,
                attention_mask,
                dropout=self.attn_dropout.p if self.training else 0.0,
                scaling=self.scaling,
                **kwargs,
            )

        # Already rank-agnostic.
        attn_output = attn_output.reshape(*attn_output.shape[:-2], -1).contiguous()
        attn_output = self.c_proj(attn_output)
        attn_output = self.resid_dropout(attn_output)

        return attn_output, attn_weights


# The head registry keys on ``type(module).__name__``. Registering the subclass
# under GPT-2's ArchSpec keeps ``c_attn:out`` (qkv) and ``c_proj:in``
# (contiguous) head-separable after the swap.
register_arch("RankAgnosticGPT2Attention", ARCH_REGISTRY["GPT2Attention"])


def _install_world_safe_forward(gpt2: GPT2Model) -> None:
    """Make ``gpt2.forward`` tolerate leading world dims (fixes #4 and #5). Idempotent.

    ``position_ids`` come from ``input_ids`` or ``inputs_embeds.shape[-2]``,
    both world-free. ``create_causal_mask`` is wrapped for the call (see
    :func:`~hydra.models._world_safe.world_safe_causal_mask_wrapper`).
    ``last_hidden_state`` is replaced by ``ln_f``'s output when that has a world
    dim. The corrupted ``.view()`` still runs, but nothing later in the call
    reads it.

    The ``ln_f`` hook stays registered for the model's lifetime. Registering one
    per call inside a ``do()``-nested ``BatchedWorldCounterfactual`` call, as
    :meth:`~hydra.samplers.llm.LLMSampler.sample` makes, silently zeroes the
    candidate-mask gradients (reproducible, cause not isolated).
    :func:`~hydra.models._world_safe.install_world_safe_lm_head_forward`
    registers two hooks per call without this problem; leave both as they are.
    ``captured.pop`` drops the tensor after each read.
    """
    if getattr(gpt2, "_hydra_world_safe", False):
        return
    orig_forward = gpt2.forward
    captured: dict[str, object] = {}

    def _capture_ln_f(_module: object, _inputs: object, out: object) -> None:
        captured["ln_f_out"] = out

    gpt2.ln_f.register_forward_hook(_capture_ln_f)

    def forward(*args: object, **kwargs: object) -> object:
        position_ids = compute_world_safe_position_ids(args, kwargs)
        if position_ids is not None:
            kwargs["position_ids"] = position_ids
        # create_causal_mask is a module global resolved at call time.
        prev_mask = _gpt2.create_causal_mask
        _gpt2.create_causal_mask = world_safe_causal_mask_wrapper(prev_mask)
        try:
            result = orig_forward(*args, **kwargs)
        finally:
            _gpt2.create_causal_mask = prev_mask
        ln_f_out = captured.pop("ln_f_out", None)
        if isinstance(ln_f_out, torch.Tensor) and ln_f_out.ndim > 3:
            result.last_hidden_state = ln_f_out
        return result

    gpt2.forward = forward
    gpt2._hydra_world_safe = True  # type: ignore[assignment]


def make_rank_agnostic(model: nn.Module) -> nn.Module:
    """Swap every ``GPT2Attention`` for the rank-agnostic variant, in place.

    Weights are kept. Every ``GPT2Model`` and ``GPT2LMHeadModel`` inside
    ``model`` also gets a world-safe ``forward`` (fixes #4 to #6), a no-op on
    rank-3 input.

    The attention implementation is forced to ``"eager"`` for correctness.
    Under the default SDPA, ``create_causal_mask`` returns no additive mask
    (SDPA uses ``is_causal``), so the eager kernel would attend to future tokens.
    Under eager the output matches stock GPT-2 to kernel noise.

    .. note::
        Under a world dimension, every prompt in the batch must have identical
        ``attention_mask`` padding; a mismatched batch raises ``ValueError``.

    :param model: A GPT-2 model (or any module containing ``GPT2Attention``).
    :returns: The same ``model``, mutated in place.
    """
    _force_eager_attention(model)
    for module in model.modules():
        if isinstance(module, GPT2Model):
            _install_world_safe_forward(module)
        if isinstance(module, GPT2LMHeadModel):
            install_world_safe_lm_head_forward(module, backbone_attr="transformer")
        for name, child in list(module.named_children()):
            if isinstance(child, GPT2Attention) and not isinstance(child, RankAgnosticGPT2Attention):
                _replace_attention_module(
                    module,
                    name,
                    child,
                    RankAgnosticGPT2Attention,
                    is_cross_attention=child.is_cross_attention,
                    layer_idx=child.layer_idx,
                )
    return model


register_rank_agnostic("GPT2LMHeadModel", make_rank_agnostic)

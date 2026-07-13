"""Rank-agnostic GPT-2 attention for counterfactual (world-dimensioned) inputs.

ChiRho counterfactual handlers prepend "world" / index-plate dimensions to the
LEFT of a site's value, e.g. ``[World, 1, 1, B, S, H]``.  Stock GPT-2 attention
hardcodes a rank-3 ``[B, S, H]`` / rank-4 ``[B, heads, S, head_dim]`` layout and
either crashes or silently corrupts such inputs.  Pure ``nn.Linear``/``LayerNorm``
stacks (our :mod:`hydra.models.toy`) broadcast the extra leading dims for free;
GPT-2's attention does not, so a counterfactual world dim needs this variant.

This module changes ONLY reshape/transpose axis arguments — never parameters or
module structure — so the ``state_dict`` is identical to stock GPT-2 and official
weights load unchanged (:func:`make_rank_agnostic` copies them across).

The four axis fixes vs. ``transformers`` ``modeling_gpt2.py``:

* **#1** ``c_attn(...).split(self.split_size, dim=2)`` → ``dim=-1`` — split the
  feature axis, not a hardcoded position.
* **#2** q/k/v ``.view(...).transpose(1, 2)`` → ``.transpose(-3, -2)`` — swap the
  head and sequence axes from the right.
* **#3** ``attn_output.transpose(1, 2)`` → ``.transpose(-3, -2)`` — same, on the
  way back out.
* **#4** (model level) ``position_ids = torch.arange(inputs_embeds.shape[1])`` and
  ``create_causal_mask`` both read the batch/sequence off fixed axes of
  ``inputs_embeds``.  An intervention upstream of the blocks (e.g. on the token
  embeddings) injects a world dim there, so the sequence length and mask come out
  wrong.  :func:`make_rank_agnostic` installs a world-safe ``GPT2Model.forward``
  that derives ``position_ids`` from ``input_ids`` and builds the mask from a
  rank-3 proxy.  Both are no-ops on ordinary rank-3 input.  The mask proxy
  assumes every prompt in the batch has identical ``attention_mask`` padding,
  since it keeps only one representative row and broadcasts it back over the
  whole batch; a batch with mismatched padding raises ``ValueError`` rather
  than silently applying one prompt's mask to the rest (see
  :func:`_world_safe_create_causal_mask`).
* **#5** (model level) ``GPT2Model.forward``'s final ``view`` still collapses the
  world plate into the batch dim; *not* fixed here.  Read counterfactual results
  from traced site activations (which keep an intact plate) rather than the
  returned ``last_hidden_state``, or patch that reshape separately if you need
  world dims on the returned tensor.

Usage::

    from transformers import GPT2LMHeadModel
    from hydra.models.gpt2 import make_rank_agnostic

    model = GPT2LMHeadModel.from_pretrained("gpt2")  # official weights
    make_rank_agnostic(model)                        # in-place, weight-preserving
    # ... now safe under ChiRho BatchedWorldCounterfactual / MultiWorldCounterfactual
"""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn as nn
import transformers.models.gpt2.modeling_gpt2 as _gpt2
from transformers.cache_utils import Cache, EncoderDecoderCache
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.gpt2.modeling_gpt2 import GPT2Attention, GPT2Model

from hydra.utils.heads import ARCH_REGISTRY, register_arch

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
    """Eager attention that broadcasts arbitrary leading (world) dimensions.

    Identical to the stock implementation except the final transpose uses
    negative indices so it is correct for any number of leading dims.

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
        # Mask is [..., S, S_kv]; broadcasts against [..., B, H, S, S_kv] from
        # the right, so leading world dims are handled automatically.
        attn_weights = attn_weights + attention_mask[..., : key.shape[-2]]

    attn_weights = nn.functional.softmax(attn_weights, dim=-1)
    attn_weights = attn_weights.type(value.dtype)
    attn_weights = nn.functional.dropout(attn_weights, p=dropout, training=module.training)

    attn_output = torch.matmul(attn_weights, value)
    attn_output = attn_output.transpose(-3, -2)  # fix #3 (was .transpose(1, 2))
    return attn_output, attn_weights


class RankAgnosticGPT2Attention(GPT2Attention):
    """``GPT2Attention`` whose reshapes tolerate leftmost world/plate dimensions.

    Drop-in, weight-compatible replacement: same parameters, same ``state_dict``.
    The body mirrors the stock ``forward`` (cross-attention, KV-cache, attention
    dispatch, ``output_attentions``); only the split axis and the q/k/v transposes
    are changed to negative indices, and the attention path is forced to the
    rank-agnostic eager kernel (fused SDPA/flash assume rank 4).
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
                # fix #1: split the feature axis (dim=-1), not a hardcoded dim=2.
                key_states, value_states = self.c_attn(encoder_hidden_states).split(self.split_size, dim=-1)
                shape_kv = (*key_states.shape[:-1], -1, self.head_dim)
                # fix #2: negative transpose so leading world dims are preserved.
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
        # Only our rank-agnostic eager path is guaranteed to tolerate leading
        # world dims; fused SDPA/flash kernels assume rank 4, so force eager.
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

        # reshape below is already rank-agnostic (uses shape[:-2]).
        attn_output = attn_output.reshape(*attn_output.shape[:-2], -1).contiguous()
        attn_output = self.c_proj(attn_output)
        attn_output = self.resid_dropout(attn_output)

        return attn_output, attn_weights


# The rank-agnostic subclass shares GPT-2's head geometry (same parameters, same
# projections), but the head-splitting registry keys on ``type(module).__name__``,
# which the subclass changes.  Register the subclass under the identical ArchSpec
# so ``c_attn:out`` (qkv) and ``c_proj:in`` (contiguous) stay head-separable after
# the swap.
register_arch("RankAgnosticGPT2Attention", ARCH_REGISTRY["GPT2Attention"])


def _world_safe_create_causal_mask(orig: Callable) -> Callable:
    """Wrap ``create_causal_mask`` so leading world dims don't corrupt the mask.

    Stock ``create_causal_mask`` reads the batch and sequence sizes off fixed
    axes of ``inputs_embeds`` (``shape[0]``, ``shape[1]``).  Under a ChiRho world
    dim those axes are world/plate dims, so it builds a garbage mask (e.g.
    ``(nworlds, 1, 1, 1)``) whose leading dim then broadcasts the world count into
    the batch axis — folding all worlds together.  When world dims are present we
    build the mask from a batch-1, rank-3 proxy of ``inputs_embeds`` so it comes
    out ``(1, 1, S, S)`` and broadcasts cleanly against any leading dims.  Rank-3
    inputs (no world dims) fall straight through to the original, so ordinary
    padding masks are untouched.

    This proxy trick assumes every prompt in the batch has identical padding,
    since only one representative row's ``attention_mask`` is kept and then
    broadcast back out to the whole batch.  A batch with mismatched padding
    would silently apply one prompt's mask to every other prompt, so this
    checks that assumption and raises rather than doing that quietly.

    :raises ValueError: If ``attention_mask`` has more than one row and the
        rows are not all identical.
    """

    def wrapped(**kwargs: object) -> object:
        ie = kwargs.get("inputs_embeds")
        if isinstance(ie, torch.Tensor) and ie.ndim > 3:
            seq_len, hidden = ie.shape[-2], ie.shape[-1]
            kwargs = dict(kwargs)
            kwargs["inputs_embeds"] = ie.reshape(-1, seq_len, hidden)[:1]
            am = kwargs.get("attention_mask")
            if isinstance(am, torch.Tensor) and am.shape[0] != 1:
                if not torch.all(am == am[:1]):
                    raise ValueError(
                        "attention_mask differs across the batch. Under a ChiRho world "
                        "dimension, create_causal_mask collapses inputs_embeds to a single "
                        "representative row and builds one mask for the whole batch, so "
                        "every prompt must share identical padding. Batch only prompts "
                        "with matching attention masks together."
                    )
                kwargs["attention_mask"] = am[:1]
        return orig(**kwargs)

    return wrapped


def _install_world_safe_forward(gpt2: GPT2Model) -> None:
    """Make a ``GPT2Model`` instance's ``forward`` tolerate leading world dims.

    Two model-level computations assume a rank-3 ``[B, S, H]`` layout and break
    once an intervention upstream of the blocks (e.g. on the token embeddings)
    injects a world dim:

    * ``position_ids = torch.arange(inputs_embeds.shape[1])`` reads the sequence
      length off ``shape[1]``, which becomes a size-1 world axis — so every token
      would get position 0's embedding.  We derive the length from ``input_ids``
      (or ``inputs_embeds``'s ``-2`` axis), both world-free.
    * ``create_causal_mask`` (see :func:`_world_safe_create_causal_mask`).

    Idempotent: a model already wrapped is left alone.
    """
    if getattr(gpt2, "_hydra_world_safe", False):
        return
    orig_forward = gpt2.forward

    def forward(*args: object, **kwargs: object) -> object:
        if kwargs.get("position_ids") is None:
            input_ids = args[0] if args else kwargs.get("input_ids")
            inputs_embeds = kwargs.get("inputs_embeds")
            # ``input_ids`` is [B, S] (world-free); ``inputs_embeds`` is [..., S, H].
            src = input_ids if isinstance(input_ids, torch.Tensor) else inputs_embeds
            if isinstance(src, torch.Tensor):
                seq_len = src.shape[-1] if src is input_ids else src.shape[-2]
                past = kwargs.get("past_key_values")
                offset = past.get_seq_length() if isinstance(past, Cache) else 0
                kwargs["position_ids"] = (torch.arange(seq_len, device=src.device) + offset).unsqueeze(0)
        # Scope the mask patch to this call: create_causal_mask is a module global
        # resolved at call time, so swapping it here reaches GPT2Model.forward.
        prev_mask = _gpt2.create_causal_mask
        _gpt2.create_causal_mask = _world_safe_create_causal_mask(prev_mask)
        try:
            return orig_forward(*args, **kwargs)
        finally:
            _gpt2.create_causal_mask = prev_mask

    gpt2.forward = forward
    gpt2._hydra_world_safe = True  # type: ignore[assignment]


def make_rank_agnostic(model: nn.Module) -> nn.Module:
    """Swap every ``GPT2Attention`` for the rank-agnostic variant, in place.

    Weight-preserving: the replacement's ``state_dict`` is identical, so the
    official pretrained weights carry over untouched.  Works on ``GPT2Model``,
    ``GPT2LMHeadModel``, etc., and returns the same model object.

    The attention implementation is forced to ``"eager"``.  This is required for
    correctness, not just for the leading-dim broadcast: ``from_pretrained``
    defaults GPT-2 to SDPA, whose model-level mask creation emits **no** additive
    causal mask (SDPA applies causality internally via ``is_causal``).  The
    rank-agnostic kernel is an eager one, so without this switch it would receive
    a ``None`` mask and attend across future tokens, silently corrupting the
    output.  Under eager, ``create_causal_mask`` produces the explicit additive
    mask the kernel expects, and the result matches stock GPT-2 to kernel noise.

    Every ``GPT2Model`` inside ``model`` also gets a world-safe ``forward`` (see
    :func:`_install_world_safe_forward`) so that ``position_ids`` and the causal
    mask stay correct when an intervention *upstream of the blocks* (e.g. on the
    token embeddings) injects a world dim.  Both patches are no-ops on ordinary
    rank-3 input, so normal forwards, padding masks, and generation are unchanged.

    .. note::
        ``GPT2Model.forward`` still flattens leading dims in its final ``view``
        (design issue #4), so read counterfactual results from traced site
        activations rather than the returned ``last_hidden_state`` — or patch that
        reshape separately if you need world dims on the returned tensor.

    .. note::
        Under a world dimension, the causal-mask patch assumes every prompt in
        the batch has identical ``attention_mask`` padding (it builds the mask
        from one representative prompt and broadcasts it over the rest). Batch
        only prompts with matching padding together; a mismatched batch raises
        ``ValueError`` instead of silently misapplying one prompt's mask to
        another.

    :param model: A GPT-2 model (or any module containing ``GPT2Attention``).
    :returns: The same ``model``, mutated in place.
    """
    # GPT-2 submodules share one config object; ``model.modules()`` yields the
    # top-level model too, so this reaches every config.  Forcing eager makes
    # GPT2Model.forward build the explicit additive causal mask the kernel needs.
    for module in model.modules():
        cfg = getattr(module, "config", None)
        if cfg is not None:
            cfg._attn_implementation = "eager"
    for module in model.modules():
        if isinstance(module, GPT2Model):
            _install_world_safe_forward(module)
        for name, child in list(module.named_children()):
            if isinstance(child, GPT2Attention) and not isinstance(child, RankAgnosticGPT2Attention):
                new = RankAgnosticGPT2Attention(
                    child.config,
                    is_cross_attention=child.is_cross_attention,
                    layer_idx=child.layer_idx,
                )
                new.load_state_dict(child.state_dict())  # identical params
                new.to(next(child.parameters()).device)
                new.train(child.training)
                setattr(module, name, new)
    return model

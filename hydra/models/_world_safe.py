"""Patches that let Hugging Face causal LMs accept inputs with leading ChiRho world dims.

Under a ChiRho counterfactual a site's value gains world dims on the left,
e.g. ``[World, B, S, H]`` for a ``[B, S, H]`` activation. Stock attention,
backbone and LM-head code index fixed axes and break on that. The Llama,
Qwen2, Qwen3 and Gemma-2 modules build their patches from
:func:`make_llama_family_rank_agnostic`. GPT-2 uses the LM-head patch and the
helpers at the end of this file.
"""

from __future__ import annotations

from collections.abc import Callable
from types import ModuleType
from typing import ClassVar, Protocol, cast

import torch
import torch.nn as nn
from transformers.cache_utils import Cache


def _repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """GQA key/value expansion using negative-index axes for any-rank tensors.

    ``transformers``' ``repeat_kv`` unpacks exactly four axes; leading
    world/plate dims break this assumption.  Negative-index reshape and expand
    handle ``[..., kv_heads, S, head_dim]`` tensors of any rank.

    :param hidden_states: Key or value states, ``[..., kv_heads, S, head_dim]``.
    :param n_rep: Number of times to repeat each KV head.
    :returns: ``[..., kv_heads * n_rep, S, head_dim]``.
    """
    if n_rep == 1:
        return hidden_states
    kv_heads = hidden_states.shape[-3]
    # unsqueeze(-3) inserts a new axis between kv_heads and S for any rank.
    expanded = hidden_states.unsqueeze(-3).expand(*hidden_states.shape[:-3], kv_heads, n_rep, *hidden_states.shape[-2:])
    return expanded.reshape(*hidden_states.shape[:-3], kv_heads * n_rep, *hidden_states.shape[-2:])


def eager_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float = 0.0,
    softcap: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Eager attention that broadcasts arbitrary leading (world) dimensions.

    All axis operations use negative indices (``key.transpose(-1, -2)`` and
    ``attn_output.transpose(-3, -2)``), so they are invariant to the number of
    leading world/plate dims.  GQA expansion uses :func:`_repeat_kv`, which
    reshapes via negative axes for any rank.

    ``softcap`` is forwarded from Gemma2's ``attn_logit_softcapping`` config
    value; ``None`` (Llama, Qwen2) skips the tanh gate entirely.

    :param module: The calling attention module (for ``num_key_value_groups``
        and training / dropout).
    :param query: Query states ``[..., n_heads, S, head_dim]``.
    :param key: Key states ``[..., kv_heads, S_kv, head_dim]``.
    :param value: Value states ``[..., kv_heads, S_kv, head_dim]``.
    :param attention_mask: Additive bias mask or ``None``.
    :param scaling: Factor applied to the attention scores.
    :param dropout: Attention dropout probability (training only).
    :param softcap: Gemma2 attention-logit soft-cap value, or ``None``.
    :returns: ``(attn_output, attn_weights)`` with output transposed back to
        ``[..., S, n_heads, head_dim]``.
    """
    n_kv_groups = int(getattr(module, "num_key_value_groups"))
    key = _repeat_kv(key, n_kv_groups)
    value = _repeat_kv(value, n_kv_groups)

    attn_weights = torch.matmul(query, key.transpose(-1, -2)) * scaling

    if softcap is not None:
        attn_weights = torch.tanh(attn_weights / softcap) * softcap

    if attention_mask is not None:
        attn_weights = attn_weights + attention_mask

    attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)
    attn_weights = nn.functional.dropout(attn_weights, p=dropout, training=module.training)

    attn_output = torch.matmul(attn_weights, value)
    attn_output = attn_output.transpose(-3, -2).contiguous()
    return attn_output, attn_weights


class _RankAgnosticAttentionHost(Protocol):
    """The attributes :class:`RankAgnosticAttentionMixin` reads from ``self``, for mypy.

    At runtime they come from the stock attention class the mixin is combined
    with. Declaring them on the mixin would clash with that class's own types.
    """

    head_dim: int
    layer_idx: int
    attention_dropout: float | None
    scaling: float
    training: bool
    q_proj: nn.Module
    k_proj: nn.Module
    v_proj: nn.Module
    o_proj: nn.Module
    q_norm: nn.Module
    k_norm: nn.Module
    _apply_rotary_pos_emb: staticmethod[
        [torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]
    ]
    _qk_norm: bool


class RankAgnosticAttentionMixin:
    """Shared ``forward`` for rank-agnostic Llama-family attention variants.

    ``RankAgnosticLlamaAttention``, ``RankAgnosticQwen2Attention``,
    ``RankAgnosticQwen3Attention`` and ``RankAgnosticGemma2Attention`` run the identical q/k/v-projection,
    rotary-embedding, cache-update, and eager-attention sequence; they differ
    only in which module's ``apply_rotary_pos_emb`` applies the rotary
    embedding, and in whether ``q_norm``/``k_norm`` normalise the query/key
    head views first (Qwen3 only). A concrete subclass mixes this in ahead of
    the stock attention class it replaces and sets two class attributes:

    * ``_apply_rotary_pos_emb``: the architecture's rotary function,
      wrapped in ``staticmethod`` so it isn't bound to ``self``.
    * ``_qk_norm``: ``True`` to run ``self.q_norm``/``self.k_norm`` on the
      query/key head views before the transpose (Qwen3); ``False`` (the
      default) everywhere else.

    Weight-compatible with the stock module it's mixed with: same
    parameters, same ``state_dict``.
    """

    _qk_norm: ClassVar[bool] = False

    def forward(
        self: _RankAgnosticAttentionHost,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        attention_mask: torch.Tensor | None = None,
        past_key_values: Cache | None = None,
        **kwargs: object,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Each projection's view shape comes off that projection's own output,
        # never off hidden_states. An intervention on q_proj:out / k_proj:out /
        # v_proj:out puts a world dim on the output but not on the module input,
        # and a shape derived from the input would fold that world count into
        # the head axis.
        def heads(projected: torch.Tensor) -> torch.Tensor:
            return projected.view(*projected.shape[:-1], -1, self.head_dim)

        query_states = heads(self.q_proj(hidden_states))
        key_states = heads(self.k_proj(hidden_states))
        if self._qk_norm:
            # q_norm/k_norm act on the last axis, so they are already
            # rank-agnostic; only the transpose that follows needs negative
            # indices.
            query_states = self.q_norm(query_states)
            key_states = self.k_norm(key_states)
        query_states = query_states.transpose(-3, -2)
        key_states = key_states.transpose(-3, -2)
        value_states = heads(self.v_proj(hidden_states)).transpose(-3, -2)

        assert position_embeddings is not None
        cos, sin = position_embeddings
        query_states, key_states = self._apply_rotary_pos_emb(query_states, key_states, cos, sin)

        if past_key_values is not None:
            key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx)

        dropout_rate = float(self.attention_dropout or 0.0)
        attn_output, attn_weights = eager_attention_forward(
            self,  # type: ignore[arg-type]
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=dropout_rate if self.training else 0.0,
            scaling=self.scaling,
            # Gemma-2's attention-logit soft-cap; the other families have none
            softcap=getattr(self, "attn_logit_softcapping", None),
        )

        attn_output = attn_output.reshape(*attn_output.shape[:-2], -1).contiguous()
        attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights


def world_safe_causal_mask_wrapper(orig_fn: Callable) -> Callable:
    """Wrap a ``create_causal_mask``-style function for rank-safety.

    Stock implementations read ``inputs_embeds.shape[0]`` (batch) and
    ``inputs_embeds.shape[1]`` (seq) off fixed axes.  Under a ChiRho world
    dim both are wrong.  When world dims are present this wrapper builds the
    mask from a batch-1, rank-3 proxy so it comes out ``(1, 1, S, S)`` and
    broadcasts cleanly over any leading dims.  Rank-3 inputs fall straight
    through to the original, so ordinary padding masks are untouched.

    Assumes identical ``attention_mask`` padding across all prompts in the
    batch. A mismatched batch raises ``ValueError`` instead of silently
    applying one prompt's mask to every other.

    :param orig_fn: The original ``create_causal_mask`` (or
        ``create_sliding_window_causal_mask``) to wrap.
    :returns: A wrapper with the same call signature.
    :raises ValueError: If ``attention_mask`` rows differ when world dims
        are present.
    """

    def wrapped(**kwargs: object) -> object:
        inputs_embeds = kwargs.get("inputs_embeds")
        if isinstance(inputs_embeds, torch.Tensor) and inputs_embeds.ndim > 3:
            seq_len = inputs_embeds.shape[-2]
            hidden = inputs_embeds.shape[-1]
            kwargs = dict(kwargs)
            kwargs["inputs_embeds"] = inputs_embeds.reshape(-1, seq_len, hidden)[:1]
            attention_mask = kwargs.get("attention_mask")
            if isinstance(attention_mask, torch.Tensor) and attention_mask.shape[0] != 1:
                if not torch.all(attention_mask == attention_mask[:1]):
                    raise ValueError(
                        "attention_mask differs across the batch. Under a ChiRho world "
                        "dimension this wrapper collapses inputs_embeds to one "
                        "representative row; every prompt must share identical padding. "
                        "Batch only prompts with matching attention masks together."
                    )
                kwargs["attention_mask"] = attention_mask[:1]
        return orig_fn(**kwargs)

    return wrapped


def compute_world_safe_position_ids(args: tuple[object, ...], kwargs: dict[str, object]) -> torch.Tensor | None:
    """Derive ``position_ids`` that stay correct under a leading world dim.

    Stock backbones compute ``position_ids = torch.arange(inputs_embeds.shape[1])``,
    reading the sequence length off a fixed axis. Under a ChiRho world dim that
    axis is a world or plate dim, not sequence, so every token would get
    position 0's embedding. This derives the length from ``input_ids`` (always
    world-free, shape ``[B, S]``) or, failing that, ``inputs_embeds``'s ``-2``
    axis, and offsets by the KV cache's current length for incremental decoding.

    :param args: Positional arguments passed to the wrapped ``forward``
        (``input_ids`` may be ``args[0]``).
    :param kwargs: Keyword arguments passed to the wrapped ``forward``.
    :returns: A ``(1, S)`` position_ids tensor, or ``None`` if ``position_ids``
        was already supplied by the caller, or no tensor source is available.
    """
    if kwargs.get("position_ids") is not None:
        return None
    input_ids = args[0] if args else kwargs.get("input_ids")
    inputs_embeds = kwargs.get("inputs_embeds")
    src = input_ids if isinstance(input_ids, torch.Tensor) else inputs_embeds
    if not isinstance(src, torch.Tensor):
        return None
    seq_len = src.shape[-1] if src is input_ids else src.shape[-2]
    past = kwargs.get("past_key_values")
    offset = past.get_seq_length() if isinstance(past, Cache) else 0
    return (torch.arange(seq_len, device=src.device) + offset).unsqueeze(0)


def install_world_safe_lm_head_forward(causal_lm: nn.Module, backbone_attr: str = "model") -> None:
    """Patch a ``*ForCausalLM`` so its ``lm_head`` slice uses an ellipsis index.

    Stock implementations slice ``hidden_states[:, slice_indices, :]`` before
    ``self.lm_head``, an absolute axis-1 index that misfires under a ChiRho
    world dim by landing on the batch axis.  This installs a forward-pre-hook
    on ``lm_head`` that rewrites the incoming argument to
    ``hidden_states[..., slice_indices, :]`` whenever world dims are detected.

    A forward hook on ``getattr(causal_lm, backbone_attr)`` captures the
    backbone's ``last_hidden_state`` so the pre-hook can access it; both hooks
    are registered fresh on each call and removed in a ``finally`` block,
    avoiding persistent shared state across unrelated calls.

    Requires the backbone's own world-safe forward (position_ids, causal mask)
    to already be installed.  Idempotent.

    :param causal_lm: A ``*ForCausalLM`` instance whose backbone is at
        ``getattr(causal_lm, backbone_attr)``.
    :param backbone_attr: Attribute name of the backbone submodule on
        ``causal_lm`` (``"model"`` for Llama/Qwen2/Qwen3, ``"transformer"``
        for GPT-2).
    """
    if getattr(causal_lm, "_hydra_world_safe_lm_head", False):
        return
    orig_forward = causal_lm.forward

    def forward(*args: object, **kwargs: object) -> object:
        logits_to_keep = kwargs.get("logits_to_keep", 0)
        captured: dict[str, object] = {}

        def _capture_hidden(_module: object, _inputs: object, out: object) -> None:
            captured["hidden_states"] = getattr(out, "last_hidden_state", None)

        def _fix_lm_head_input(_module: object, call_args: tuple, call_kwargs: dict) -> tuple[tuple, dict] | None:
            hidden_states = captured.get("hidden_states")
            if not (isinstance(hidden_states, torch.Tensor) and hidden_states.ndim > 3):
                return None
            slice_indices: slice | torch.Tensor
            if isinstance(logits_to_keep, int):
                slice_indices = slice(-logits_to_keep, None)
            else:
                assert isinstance(logits_to_keep, torch.Tensor), (
                    f"logits_to_keep must be int or Tensor, got {type(logits_to_keep)}"
                )
                slice_indices = logits_to_keep
            fixed = hidden_states[..., slice_indices, :]
            if call_args:
                return (fixed, *call_args[1:]), call_kwargs
            call_kwargs = dict(call_kwargs)
            call_kwargs["input"] = fixed
            return call_args, call_kwargs

        backbone = cast(nn.Module, getattr(causal_lm, backbone_attr))
        lm_head = cast(nn.Module, getattr(causal_lm, "lm_head"))
        backbone_hook = backbone.register_forward_hook(_capture_hidden)
        lm_head_hook = lm_head.register_forward_pre_hook(_fix_lm_head_input, with_kwargs=True)
        try:
            return orig_forward(*args, **kwargs)
        finally:
            backbone_hook.remove()
            lm_head_hook.remove()

    causal_lm.forward = forward
    setattr(causal_lm, "_hydra_world_safe_lm_head", True)


def _force_eager_attention(model: nn.Module) -> None:
    """Force every reachable submodule's ``config._attn_implementation`` to eager.

    ``from_pretrained`` defaults these architectures to SDPA, under which
    ``create_causal_mask`` returns ``None`` (SDPA applies causality internally
    through ``is_causal``). :func:`eager_attention_forward` has no such
    fallback, so without this it would receive no mask and silently attend
    across future tokens. Under eager the explicit additive mask is built and
    the patched model matches the stock one to kernel noise.

    Submodules commonly share one config object, and ``model.modules()``
    yields the top-level model too, so this reaches every config reachable
    from ``model``.

    :param model: A causal-LM model (or any module containing one).
    """
    for module in model.modules():
        cfg = getattr(module, "config", None)
        if cfg is not None:
            cfg._attn_implementation = "eager"


def _replace_attention_module(
    module: nn.Module,
    name: str,
    child: nn.Module,
    new_cls: type[nn.Module],
    **ctor_kwargs: object,
) -> None:
    """Replace ``child`` with a ``new_cls`` built from its config and loaded with its weights.

    The construction runs under ``fork_rng``, so the random init of the new
    module, which ``load_state_dict`` then overwrites, does not advance the
    caller's random number generator.

    :param module: Parent module whose child attribute is being replaced.
    :param name: Attribute name of ``child`` on ``module``.
    :param child: The stock attention module being replaced; must expose
        ``.config`` and be constructible as ``new_cls(child.config, **ctor_kwargs)``.
    :param new_cls: The rank-agnostic attention class to construct.
    :param ctor_kwargs: Extra keyword arguments for ``new_cls``'s constructor
        beyond ``child.config`` (e.g. ``layer_idx``, ``is_cross_attention``).
    """
    with torch.random.fork_rng(devices=[]):
        new = new_cls(getattr(child, "config"), **ctor_kwargs)
    ref = next(child.parameters())
    new.to(device=ref.device, dtype=ref.dtype)
    new.load_state_dict(child.state_dict())
    new.train(child.training)
    setattr(module, name, new)


def install_world_safe_backbone_forward(backbone: nn.Module, hf_module: ModuleType, mask_fns: tuple[str, ...]) -> None:
    """Patch the ``forward`` of a backbone such as ``LlamaModel`` to accept leading world dims. Idempotent.

    The stock forward reads two values off fixed axes. It computes
    ``position_ids`` from ``inputs_embeds.shape[1]``; the patch passes
    ``position_ids`` from :func:`compute_world_safe_position_ids`. It builds the
    causal mask with functions such as ``create_causal_mask`` from
    ``hf_module``; for each call the patch wraps every function named in
    ``mask_fns`` with :func:`world_safe_causal_mask_wrapper`.

    :param backbone: The backbone to patch in place.
    :param hf_module: The ``transformers`` module that defines the backbone,
        e.g. ``transformers.models.llama.modeling_llama``.
    :param mask_fns: Names of the mask functions in ``hf_module`` the forward calls.
    """
    if getattr(backbone, "_hydra_world_safe", False):
        return
    orig_forward = backbone.forward

    def forward(*args: object, **kwargs: object) -> object:
        position_ids = compute_world_safe_position_ids(args, kwargs)
        if position_ids is not None:
            kwargs["position_ids"] = position_ids
        # The forward looks the mask functions up in hf_module at call time.
        originals = {name: getattr(hf_module, name) for name in mask_fns}
        for name, fn in originals.items():
            setattr(hf_module, name, world_safe_causal_mask_wrapper(fn))
        try:
            return orig_forward(*args, **kwargs)
        finally:
            for name, fn in originals.items():
                setattr(hf_module, name, fn)

    backbone.forward = forward
    setattr(backbone, "_hydra_world_safe", True)


def make_llama_family_rank_agnostic(
    model: nn.Module,
    *,
    hf_module: ModuleType,
    backbone_cls: type[nn.Module],
    causal_lm_cls: type[nn.Module],
    attention_cls: type[nn.Module],
    rank_agnostic_cls: type[nn.Module],
    mask_fns: tuple[str, ...],
) -> nn.Module:
    """Make a Llama-family model accept leading world dims, in place. Weight-preserving and idempotent.

    Forces eager attention (see :func:`_force_eager_attention`), then:

    * replaces every ``attention_cls`` with ``rank_agnostic_cls``;
    * patches every ``backbone_cls`` with :func:`install_world_safe_backbone_forward`;
    * patches every ``causal_lm_cls`` with :func:`install_world_safe_lm_head_forward`.

    The Llama, Qwen2, Qwen3 and Gemma-2 modules call this with their own classes.

    :param model: The model, or any module containing one.
    :param hf_module: The ``transformers`` module that defines the classes.
    :param mask_fns: Names of the mask functions the backbone's forward calls.
    :returns: ``model``.
    """
    _force_eager_attention(model)
    for module in model.modules():
        if isinstance(module, backbone_cls):
            install_world_safe_backbone_forward(module, hf_module, mask_fns)
        if isinstance(module, causal_lm_cls):
            install_world_safe_lm_head_forward(module)
        for name, child in list(module.named_children()):
            if isinstance(child, attention_cls) and not isinstance(child, rank_agnostic_cls):
                _replace_attention_module(module, name, child, rank_agnostic_cls, layer_idx=getattr(child, "layer_idx"))
    return model

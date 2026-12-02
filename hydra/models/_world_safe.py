"""Patches that let Hugging Face causal LMs accept inputs with leading ChiRho world dims.

Under a ChiRho counterfactual a site's value gains world dims on the left,
e.g. ``[World, B, S, H]`` for a ``[B, S, H]`` activation. Stock attention,
backbone and LM-head code index fixed axes and fail on such inputs. The Llama,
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
    """Repeat each key/value head for GQA, for tensors of any rank.

    ``repeat_kv`` in ``transformers`` accepts only rank 4.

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
    """Eager attention for inputs with any number of leading world/plate dims.

    Every axis operation uses negative indices. GQA expansion uses
    :func:`_repeat_kv`.

    :param module: The calling attention module (for ``num_key_value_groups``
        and training / dropout).
    :param query: Query states ``[..., n_heads, S, head_dim]``.
    :param key: Key states ``[..., kv_heads, S_kv, head_dim]``.
    :param value: Value states ``[..., kv_heads, S_kv, head_dim]``.
    :param attention_mask: Additive bias mask or ``None``.
    :param scaling: Factor applied to the attention scores.
    :param dropout: Attention dropout probability (training only).
    :param softcap: Gemma2 ``attn_logit_softcapping``, or ``None`` (Llama,
        Qwen2) to skip the tanh cap.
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
    """Attributes :class:`RankAgnosticAttentionMixin` reads from ``self``, declared for mypy.

    At runtime the stock attention class combined with the mixin provides them.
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
    """Shared ``forward`` for rank-agnostic Llama-family attention.

    The Llama, Qwen2, Qwen3 and Gemma-2 variants differ only in their rotary
    function and in whether ``q_norm``/``k_norm`` normalize the query/key head
    views (Qwen3 only). A subclass mixes this in ahead of the stock attention
    class and sets two class attributes:

    * ``_apply_rotary_pos_emb``: the architecture's ``apply_rotary_pos_emb``,
      wrapped in ``staticmethod``.
    * ``_qk_norm``: ``True`` to run ``self.q_norm``/``self.k_norm`` on the
      query/key head views before the transpose (Qwen3). Defaults to ``False``.

    Parameters and ``state_dict`` match the stock module.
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
    """Wrap a ``create_causal_mask``-style function to accept leading world dims.

    Stock implementations read batch and sequence length from
    ``inputs_embeds.shape[0]`` and ``shape[1]``. If ``inputs_embeds`` has world
    dims, the wrapper builds the mask from a batch-1, rank-3 proxy. The mask
    then has shape ``(1, 1, S, S)`` and broadcasts over any leading dims. Rank-3
    inputs go to the original function unchanged.

    Under world dims every prompt in the batch must have the same
    ``attention_mask`` padding.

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
    """Return ``position_ids`` that stay correct under a leading world dim.

    Stock backbones use ``torch.arange(inputs_embeds.shape[1])``, and under a
    world dim axis 1 is not the sequence axis. This takes the length from
    ``input_ids`` (world-free, ``[B, S]``), or else from axis ``-2`` of
    ``inputs_embeds``, and offsets it by the current KV cache length.

    :param args: Positional arguments of the wrapped ``forward``
        (``input_ids`` may be ``args[0]``).
    :param kwargs: Keyword arguments of the wrapped ``forward``.
    :returns: A ``(1, S)`` tensor, or ``None`` if the caller passed
        ``position_ids`` or neither ``input_ids`` nor ``inputs_embeds`` is a
        tensor.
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
    """Patch a ``*ForCausalLM`` to slice ``hidden_states`` with an ellipsis before ``lm_head``. Idempotent.

    Stock implementations slice ``hidden_states[:, slice_indices, :]``, and
    under a world dim axis 1 is the batch axis. On each call the patched
    ``forward`` hooks the backbone to capture ``last_hidden_state`` and hooks
    ``lm_head`` to receive ``hidden_states[..., slice_indices, :]`` if world
    dims are present. Both hooks are removed when the call returns.

    Requires the world-safe backbone forward (``position_ids``, causal mask)
    to be installed already.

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
    """Set ``config._attn_implementation`` to ``"eager"`` on ``model`` and every submodule with a config.

    Under SDPA, the default of ``from_pretrained``, ``create_causal_mask``
    returns ``None``, and :func:`eager_attention_forward` would then attend to
    future tokens. Under eager the patched model matches the stock one to
    kernel noise.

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

    Construction runs under ``fork_rng`` and does not advance the caller's
    random number generator.

    :param module: Parent of ``child``.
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

    The patched forward passes ``position_ids`` from
    :func:`compute_world_safe_position_ids`. For each call it wraps every
    function in ``hf_module`` named in ``mask_fns`` with
    :func:`world_safe_causal_mask_wrapper`.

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

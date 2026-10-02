"""Shared rank-agnostic-attention contract, parametrized over every architecture.

``tests/interventions/test_gpt2.py`` and ``test_qwen3.py`` used to each carry a
full copy of this suite (one against real pretrained GPT-2, one against a
small hand-built Qwen3 config), with ~26 of their test bodies identical apart
from which model, config, attention class and site names were plugged in.
This module holds that shared contract once, parametrized by an :class:`Arch`
fixture over all four supported architectures (GPT-2, Llama, Qwen2, Qwen3), so
adding a fifth architecture means adding one ``Arch`` entry. Mirrors the
``Arch``/``ARCHS`` pattern in
``tests/graph/test_rank_agnostic.py`` and the ``Ingredients`` pattern in
``tests/test_pci.py``.

Every architecture runs on a small hand-built config (no network, no
pretrained-weight download), the way ``test_qwen3.py`` always has. What stays
behind in ``test_gpt2.py`` is only what a small config can't cover: matching
the real pretrained checkpoint bit-for-bit, and GPT-2's cross-attention
branch (the other three architectures are self-attention only). What stays in
``test_qwen3.py`` is only its ``q_norm``/``k_norm`` weights, since Qwen3 is the
sole architecture with a query/key norm.

Four layers of coverage, one generic body per layer, arch-parametrized:
  * ``make_rank_agnostic``: weight preservation, idempotency, forced eager
    attention, no change to ordinary-input behavior, GQA head-count asymmetry
    where it applies.
  * ``RankAgnostic*Attention``: the reshape/transpose fixes, the world-dim
    broadcast, and the KV-cache update path.
  * The world-safe backbone ``forward`` patch: ``position_ids``, the causal
    mask, and the returned ``last_hidden_state`` under an upstream world dim.
  * ``as_pyro_model`` / ChiRho interventions at every granularity circuit
    analysis needs: whole matrix, qkv/contiguous head slice, token position.
"""

from __future__ import annotations

import contextlib
import copy
import gc
import weakref
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, cast

import pyro.poutine as poutine
import pytest
import torch
import torch.nn as nn
from chirho.counterfactual.handlers.counterfactual import BatchedAction, BatchedWorldCounterfactual, batch_scenarios
from chirho.indexed.ops import IndexSet, gather
from chirho.interventional.handlers import do
from transformers import (
    Gemma2Config,
    Gemma2ForCausalLM,
    GPT2Config,
    GPT2LMHeadModel,
    LlamaConfig,
    LlamaForCausalLM,
    Qwen2Config,
    Qwen2ForCausalLM,
    Qwen3Config,
    Qwen3ForCausalLM,
)
from transformers.models.gemma2.modeling_gemma2 import Gemma2Attention
from transformers.models.gpt2.modeling_gpt2 import GPT2Attention
from transformers.models.llama.modeling_llama import LlamaAttention
from transformers.models.qwen2.modeling_qwen2 import Qwen2Attention
from transformers.models.qwen3.modeling_qwen3 import Qwen3Attention

from hydra.models._world_safe import world_safe_causal_mask_wrapper
from hydra.models.gemma2 import RankAgnosticGemma2Attention
from hydra.models.gemma2 import make_rank_agnostic as gemma2_patch
from hydra.models.gpt2 import RankAgnosticGPT2Attention
from hydra.models.gpt2 import make_rank_agnostic as gpt2_patch
from hydra.models.llama import RankAgnosticLlamaAttention
from hydra.models.llama import make_rank_agnostic as llama_patch
from hydra.models.qwen2 import RankAgnosticQwen2Attention
from hydra.models.qwen2 import make_rank_agnostic as qwen2_patch
from hydra.models.qwen3 import RankAgnosticQwen3Attention
from hydra.models.qwen3 import make_rank_agnostic as qwen3_patch
from hydra.utils.heads import ARCH_REGISTRY
from hydra.utils.wrapper import as_pyro_model

# --------------------------------------------------------------------------- #
# Per-architecture spec.
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Arch:
    """One architecture's config, classes and site geometry.

    Every generic test body below reads sites off the ``*_site``/``*_module``
    properties, so the same body runs against GPT-2's fused
    ``c_attn``/``c_proj`` and the separate ``q/k/v/o_proj`` the other three
    architectures share.

    :param qkv_fused: ``True`` for GPT-2 (one ``c_attn`` projection carries
        q, k and v); ``False`` for the separate-projection architectures.
    :param is_gqa: ``True`` when ``n_kv_heads < n_heads``; gates the
        grouped-query head-count test, which is meaningless on GPT-2.
    :param needs_position_embeddings: ``True`` for the RoPE architectures,
        whose attention ``forward`` takes a ``position_embeddings`` argument
        GPT-2's does not.
    """

    name: str
    config_cls: type
    config_kwargs: dict[str, Any]
    model_cls: type
    attn_cls: type
    ra_attn_cls: type
    make_rank_agnostic: Callable[[nn.Module], nn.Module]
    backbone_attr: str  # "transformer" | "model"
    layers_attr: str  # "h" | "layers"
    embed_leaf: str  # "wte" | "embed_tokens": site name relative to the backbone
    norm_leaf: str  # "ln_f" | "norm"
    needs_position_embeddings: bool
    qkv_fused: bool
    is_gqa: bool
    n_heads: int
    n_kv_heads: int
    head_dim: int
    hidden_size: int
    vocab_size: int
    seq_len: int
    n_layers: int

    def build(self) -> nn.Module:
        model = self.model_cls(self.config_cls(**self.config_kwargs))
        model.eval()
        return model

    @property
    def attn_dir(self) -> str:
        return "attn" if self.qkv_fused else "self_attn"

    @property
    def embed_site(self) -> str:
        return f"{self.backbone_attr}.{self.embed_leaf}"

    @property
    def norm_site(self) -> str:
        return f"{self.backbone_attr}.{self.norm_leaf}"

    @property
    def block_site(self) -> str:
        """A whole-block site, one layer after the head-level probes below."""
        return f"{self.backbone_attr}.{self.layers_attr}.1"

    @property
    def mlp_site(self) -> str:
        """An MLP-input site, one layer after ``block_site``."""
        return f"{self.backbone_attr}.{self.layers_attr}.2.mlp"

    def _proj(self, layer: int, proj: str) -> str:
        return f"{self.backbone_attr}.{self.layers_attr}.{layer}.{self.attn_dir}.{proj}"

    @property
    def probe_out_module(self) -> str:
        """Layer 0, ``:out``-separable, query-head-count projection."""
        return self._proj(0, "c_attn" if self.qkv_fused else "q_proj")

    @property
    def kv_probe_module(self) -> str:
        """Layer 0, ``:out``-separable, key/value-head-count projection."""
        return self.probe_out_module if self.qkv_fused else self._proj(0, "v_proj")

    @property
    def kv_probe_suffix(self) -> str:
        return ":head0:v" if self.qkv_fused else ":head0"

    @property
    def out_proj_module(self) -> str:
        """Layer 0, ``:in``-separable, query-head-count projection."""
        return self._proj(0, "c_proj" if self.qkv_fused else "o_proj")

    @property
    def pos_site_module(self) -> str:
        """Layer 1's counterpart of ``out_proj_module``, for position tests."""
        return self._proj(1, "c_proj" if self.qkv_fused else "o_proj")

    @property
    def q_proj_module(self) -> str | None:
        return None if self.qkv_fused else self._proj(0, "q_proj")

    @property
    def v_proj_module(self) -> str | None:
        return None if self.qkv_fused else self._proj(0, "v_proj")


_LLAMA_FAMILY_KW: dict[str, Any] = dict(
    hidden_size=16,
    intermediate_size=32,
    num_hidden_layers=4,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=4,
    vocab_size=50,
)

ARCHS = [
    Arch(
        name="gemma2",
        config_cls=Gemma2Config,
        # sliding_window 4 against seq_len 6, so the sliding layers really do cut off
        # early tokens; soft-cap values are Gemma-2 2B's
        config_kwargs=dict(
            _LLAMA_FAMILY_KW,
            query_pre_attn_scalar=4,
            sliding_window=4,
            attn_logit_softcapping=50.0,
            final_logit_softcapping=30.0,
        ),
        model_cls=Gemma2ForCausalLM,
        attn_cls=Gemma2Attention,
        ra_attn_cls=RankAgnosticGemma2Attention,
        make_rank_agnostic=gemma2_patch,
        backbone_attr="model",
        layers_attr="layers",
        embed_leaf="embed_tokens",
        norm_leaf="norm",
        needs_position_embeddings=True,
        qkv_fused=False,
        is_gqa=True,
        n_heads=4,
        n_kv_heads=2,
        head_dim=4,
        hidden_size=16,
        vocab_size=50,
        seq_len=6,
        n_layers=4,
    ),
    Arch(
        name="gpt2",
        config_cls=GPT2Config,
        config_kwargs=dict(
            n_embd=16, n_head=4, n_layer=4, n_inner=32, vocab_size=50, n_positions=64, bos_token_id=0, eos_token_id=1
        ),
        model_cls=GPT2LMHeadModel,
        attn_cls=GPT2Attention,
        ra_attn_cls=RankAgnosticGPT2Attention,
        make_rank_agnostic=gpt2_patch,
        backbone_attr="transformer",
        layers_attr="h",
        embed_leaf="wte",
        norm_leaf="ln_f",
        needs_position_embeddings=False,
        qkv_fused=True,
        is_gqa=False,
        n_heads=4,
        n_kv_heads=4,
        head_dim=4,
        hidden_size=16,
        vocab_size=50,
        seq_len=6,
        n_layers=4,
    ),
    Arch(
        name="llama",
        config_cls=LlamaConfig,
        config_kwargs=dict(_LLAMA_FAMILY_KW),
        model_cls=LlamaForCausalLM,
        attn_cls=LlamaAttention,
        ra_attn_cls=RankAgnosticLlamaAttention,
        make_rank_agnostic=llama_patch,
        backbone_attr="model",
        layers_attr="layers",
        embed_leaf="embed_tokens",
        norm_leaf="norm",
        needs_position_embeddings=True,
        qkv_fused=False,
        is_gqa=True,
        n_heads=4,
        n_kv_heads=2,
        head_dim=4,
        hidden_size=16,
        vocab_size=50,
        seq_len=6,
        n_layers=4,
    ),
    Arch(
        name="qwen2",
        config_cls=Qwen2Config,
        config_kwargs=dict(_LLAMA_FAMILY_KW),
        model_cls=Qwen2ForCausalLM,
        attn_cls=Qwen2Attention,
        ra_attn_cls=RankAgnosticQwen2Attention,
        make_rank_agnostic=qwen2_patch,
        backbone_attr="model",
        layers_attr="layers",
        embed_leaf="embed_tokens",
        norm_leaf="norm",
        needs_position_embeddings=True,
        qkv_fused=False,
        is_gqa=True,
        n_heads=4,
        n_kv_heads=2,
        head_dim=4,
        hidden_size=16,
        vocab_size=50,
        seq_len=6,
        n_layers=4,
    ),
    Arch(
        name="qwen3",
        config_cls=Qwen3Config,
        config_kwargs=dict(_LLAMA_FAMILY_KW),
        model_cls=Qwen3ForCausalLM,
        attn_cls=Qwen3Attention,
        ra_attn_cls=RankAgnosticQwen3Attention,
        make_rank_agnostic=qwen3_patch,
        backbone_attr="model",
        layers_attr="layers",
        embed_leaf="embed_tokens",
        norm_leaf="norm",
        needs_position_embeddings=True,
        qkv_fused=False,
        is_gqa=True,
        n_heads=4,
        n_kv_heads=2,
        head_dim=4,
        hidden_size=16,
        vocab_size=50,
        seq_len=6,
        n_layers=4,
    ),
]


@pytest.fixture(scope="module", params=ARCHS, ids=lambda a: a.name)
def arch(request: pytest.FixtureRequest) -> Arch:
    return request.param


@pytest.fixture(scope="module")
def stock_model(arch: Arch) -> nn.Module:
    torch.manual_seed(0)
    return arch.build()


@pytest.fixture(scope="module")
def rank_agnostic_model(arch: Arch, stock_model: nn.Module) -> nn.Module:
    model = copy.deepcopy(stock_model)
    arch.make_rank_agnostic(model)
    return model


@pytest.fixture
def enc(arch: Arch) -> dict[str, torch.Tensor]:
    torch.manual_seed(1)
    ids = torch.randint(0, arch.vocab_size, (1, arch.seq_len))
    return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}


def _tensor(value: object) -> torch.Tensor:
    """Narrow a traced ``["value"]`` to ``torch.Tensor``, for mypy and as a runtime check."""
    assert isinstance(value, torch.Tensor)
    return value


def _paired_attention(arch: Arch, config: object, layer_idx: int = 0) -> tuple[nn.Module, nn.Module]:
    """A (stock, rank-agnostic) attention pair sharing identical weights,
    forced to eager attention: what ``make_rank_agnostic`` does to one block."""
    cfg = copy.deepcopy(config)
    cfg._attn_implementation = "eager"  # type: ignore[attr-defined]
    torch.manual_seed(0)
    stock = arch.attn_cls(cfg, layer_idx=layer_idx)
    stock.eval()
    ra = arch.ra_attn_cls(cfg, layer_idx=layer_idx)
    ra.load_state_dict(stock.state_dict())
    ra.eval()
    return stock, ra


def _rotary(arch: Arch, model: nn.Module, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Position embeddings for a sequence, built world-free off a rank-3 proxy.
    ``None`` for GPT-2, whose attention takes no ``position_embeddings``."""
    if not arch.needs_position_embeddings:
        return None
    backbone = getattr(model, arch.backbone_attr)
    seq_len = hidden.shape[-2]
    proxy = hidden.reshape(-1, seq_len, hidden.shape[-1])[:1]
    position_ids = torch.arange(seq_len).unsqueeze(0)
    return backbone.rotary_emb(proxy, position_ids)


def _call_attn(
    arch: Arch,
    module: nn.Module,
    hidden: torch.Tensor,
    *,
    attention_mask: torch.Tensor | None = None,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if arch.needs_position_embeddings:
        return module(hidden, position_embeddings=position_embeddings, attention_mask=attention_mask)
    return module(hidden, attention_mask=attention_mask)


def _last_block(arch: Arch, backbone: nn.Module) -> nn.Module:
    return getattr(backbone, arch.layers_attr)[-1]


# --------------------------------------------------------------------------- #
# 1. make_rank_agnostic: weight preservation, idempotency, output equivalence
# --------------------------------------------------------------------------- #


def test_swaps_every_attention_module(arch: Arch, rank_agnostic_model: nn.Module) -> None:
    attns = [m for m in rank_agnostic_model.modules() if isinstance(m, arch.attn_cls)]
    assert len(attns) == arch.n_layers
    assert all(isinstance(a, arch.ra_attn_cls) for a in attns)


def test_forces_eager_attention_everywhere(arch: Arch, rank_agnostic_model: nn.Module) -> None:
    for module in rank_agnostic_model.modules():
        cfg = getattr(module, "config", None)
        if cfg is not None:
            assert cfg._attn_implementation == "eager"


def test_preserves_weights_exactly(arch: Arch, stock_model: nn.Module, rank_agnostic_model: nn.Module) -> None:
    stock_sd = stock_model.state_dict()
    ra_sd = rank_agnostic_model.state_dict()
    assert stock_sd.keys() == ra_sd.keys()
    for key, value in stock_sd.items():
        torch.testing.assert_close(ra_sd[key], value, atol=0, rtol=0)


def test_registers_arch_identical_to_stock_attention(arch: Arch) -> None:
    assert ARCH_REGISTRY[arch.ra_attn_cls.__name__] is ARCH_REGISTRY[arch.attn_cls.__name__]


def test_qk_norm_flag_is_scoped_to_qwen3() -> None:
    """``RankAgnosticAttentionMixin.forward`` gates ``self.q_norm``/``self.k_norm``
    behind ``_qk_norm``, ``False`` by default. Only ``Qwen3Attention`` carries
    ``q_norm``/``k_norm`` modules at all, so if this flag were ever flipped on
    for Llama or Qwen2 their ``forward`` would reach for an attribute that
    does not exist. The equivalence tests above (``test_self_attention_matches_stock``
    and friends) would already catch that indirectly, as a crash for Llama/Qwen2
    or a silent divergence from stock for Qwen3. This test pins the class
    attribute directly, as an explicit contract rather than a side effect of
    those other tests happening to run for every architecture.
    """
    assert RankAgnosticLlamaAttention._qk_norm is False
    assert RankAgnosticQwen2Attention._qk_norm is False
    assert RankAgnosticQwen3Attention._qk_norm is True
    # GPT-2 does not mix in RankAgnosticAttentionMixin at all: its forward is
    # its own, with no _qk_norm branch to gate.
    assert not hasattr(RankAgnosticGPT2Attention, "_qk_norm")


def test_idempotent_on_already_converted_model(
    arch: Arch, rank_agnostic_model: nn.Module, enc: dict[str, torch.Tensor]
) -> None:
    # Operate on a private copy: a bug here must not corrupt the shared module fixture.
    model = copy.deepcopy(rank_agnostic_model)
    with torch.no_grad():
        before = model(**enc).logits.clone()

    arch.make_rank_agnostic(model)  # second call: must be a no-op

    attns = [m for m in model.modules() if isinstance(m, arch.attn_cls)]
    assert len(attns) == arch.n_layers  # not re-wrapped/doubled
    with torch.no_grad():
        after = model(**enc).logits
    torch.testing.assert_close(after, before)


def test_logits_match_stock_on_ordinary_input(
    arch: Arch, stock_model: nn.Module, rank_agnostic_model: nn.Module, enc: dict[str, torch.Tensor]
) -> None:
    with torch.no_grad():
        stock_logits = stock_model(**enc).logits
        ra_logits = rank_agnostic_model(**enc).logits
    torch.testing.assert_close(ra_logits, stock_logits, atol=1e-4, rtol=1e-4)


def test_greedy_completion_matches_stock(arch: Arch, stock_model: nn.Module, rank_agnostic_model: nn.Module) -> None:
    torch.manual_seed(3)
    ids = torch.randint(0, arch.vocab_size, (1, 4))
    with torch.no_grad():
        stock_out = stock_model.generate(ids, max_new_tokens=8, do_sample=False)  # type: ignore[operator]
        ra_out = rank_agnostic_model.generate(ids, max_new_tokens=8, do_sample=False)  # type: ignore[operator]
    assert torch.equal(_tensor(stock_out), _tensor(ra_out))


# --------------------------------------------------------------------------- #
# 2. RankAgnostic*Attention: self-attention, GQA expansion, KV-cache, and the
#    world-dim broadcast the whole rewrite exists for.
# --------------------------------------------------------------------------- #


def test_self_attention_matches_stock(arch: Arch, stock_model: nn.Module) -> None:
    stock, ra = _paired_attention(arch, stock_model.config)
    torch.manual_seed(1)
    hidden = torch.randn(2, 5, arch.hidden_size)
    pos = _rotary(arch, stock_model, hidden)
    stock_out, _ = _call_attn(arch, stock, hidden, position_embeddings=pos)
    ra_out, _ = _call_attn(arch, ra, hidden, position_embeddings=pos)
    torch.testing.assert_close(ra_out, stock_out)


def test_self_attention_with_mask_matches_stock(arch: Arch, stock_model: nn.Module) -> None:
    stock, ra = _paired_attention(arch, stock_model.config)
    torch.manual_seed(1)
    hidden = torch.randn(2, 5, arch.hidden_size)
    pos = _rotary(arch, stock_model, hidden)
    mask = torch.zeros(2, 1, 5, 5)
    mask[..., -1] = float("-inf")  # last key position masked out for every query
    stock_out, _ = _call_attn(arch, stock, hidden, attention_mask=mask, position_embeddings=pos)
    ra_out, _ = _call_attn(arch, ra, hidden, attention_mask=mask, position_embeddings=pos)
    torch.testing.assert_close(ra_out, stock_out)


def test_self_attention_broadcasts_leading_world_dims(arch: Arch, stock_model: nn.Module) -> None:
    # The core rank-agnostic claim: feeding [World, 1, 1, B, S, H] must equal
    # running each world's rank-3 slice through the ordinary forward independently.
    # For the GQA architectures this is also what exercises _repeat_kv.
    _, ra = _paired_attention(arch, stock_model.config)
    torch.manual_seed(2)
    hidden = torch.randn(3, 1, 1, 2, 5, arch.hidden_size)
    pos = _rotary(arch, stock_model, hidden)
    batched_out, _ = _call_attn(arch, ra, hidden, position_embeddings=pos)
    for w in range(3):
        single_out, _ = _call_attn(arch, ra, hidden[w, 0, 0], position_embeddings=pos)
        torch.testing.assert_close(batched_out[w, 0, 0], single_out, atol=1e-5, rtol=1e-5)


def test_grouped_query_head_counts_are_asymmetric(arch: Arch, rank_agnostic_model: nn.Module) -> None:
    # The GQA fact the head registry has to get right: q_proj and o_proj carry
    # the query-head count, k_proj and v_proj the smaller key/value count.
    # Meaningless on GPT-2, whose c_attn gives every head its own key/value pair.
    if not arch.is_gqa:
        pytest.skip(f"{arch.name} is not grouped-query (n_kv_heads == n_heads)")
    assert arch.q_proj_module is not None and arch.v_proj_module is not None
    pm = as_pyro_model(
        rank_agnostic_model, input_sites=[arch.out_proj_module], output_sites=[arch.q_proj_module, arch.v_proj_module]
    )
    torch.manual_seed(1)
    ids = torch.randint(0, arch.vocab_size, (1, arch.seq_len))
    with poutine.trace() as tr:
        pm(input_ids=ids)
    counts = {
        prefix: len([s for s in tr.trace.nodes if s.startswith(prefix)])
        for prefix in (
            f"{arch.q_proj_module}:out:head",
            f"{arch.v_proj_module}:out:head",
            f"{arch.out_proj_module}:in:head",
        )
    }
    assert counts[f"{arch.q_proj_module}:out:head"] == arch.n_heads
    assert counts[f"{arch.out_proj_module}:in:head"] == arch.n_heads
    assert counts[f"{arch.v_proj_module}:out:head"] == arch.n_kv_heads


def test_kv_cache_stepwise_matches_full_recompute(
    arch: Arch, rank_agnostic_model: nn.Module, enc: dict[str, torch.Tensor]
) -> None:
    # Exercises past_key_values.update() inside the rank-agnostic attention's
    # forward: decoding one token at a time with a growing KV cache must
    # reproduce the same logits as a single full-sequence forward with no cache.
    input_ids = enc["input_ids"]
    with torch.no_grad():
        full = rank_agnostic_model(input_ids=input_ids, use_cache=False).logits
        past = None
        stepwise = []
        for t in range(input_ids.shape[1]):
            out = rank_agnostic_model(input_ids=input_ids[:, t : t + 1], past_key_values=past, use_cache=True)
            past = out.past_key_values
            stepwise.append(out.logits)
        stepwise_logits = torch.cat(stepwise, dim=1)
    torch.testing.assert_close(stepwise_logits, full, atol=1e-4, rtol=1e-4)


# --------------------------------------------------------------------------- #
# 3. World-safe backbone forward: position_ids / causal-mask / last_hidden_state.
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("use_cache", [False, True], ids=["no_cache", "with_cache"])
def test_world_safe_forward_position_ids_direct(arch: Arch, rank_agnostic_model: nn.Module, use_cache: bool) -> None:
    # Bypasses the pyro wrapper to isolate the position_ids fix: stock backbones
    # read the sequence length off inputs_embeds.shape[1], which a world dim
    # displaces, giving every token position 0's embedding.
    backbone = getattr(rank_agnostic_model, arch.backbone_attr)
    torch.manual_seed(5)
    embeds = torch.randn(2, 5, arch.hidden_size)
    world_embeds = torch.stack([embeds, embeds * 2.0])  # (world=2, batch=2, seq=5, hidden)

    captured: dict[str, torch.Tensor] = {}

    def hook(_module: object, _inp: object, out: torch.Tensor | tuple[torch.Tensor, ...]) -> None:
        captured["last_block"] = out if isinstance(out, torch.Tensor) else out[0]

    handle = _last_block(arch, backbone).register_forward_hook(hook)
    try:
        with torch.no_grad():
            backbone(inputs_embeds=world_embeds, use_cache=use_cache)
        batched = captured["last_block"]
        assert batched.shape == (2, 2, 5, arch.hidden_size)  # no fold: world dim intact
        for w in range(2):
            captured.clear()
            with torch.no_grad():
                backbone(inputs_embeds=world_embeds[w], use_cache=use_cache)
            single = captured["last_block"]
            torch.testing.assert_close(batched[w], single, atol=1e-4, rtol=1e-4)
    finally:
        handle.remove()


def test_world_safe_forward_is_idempotent(arch: Arch, rank_agnostic_model: nn.Module) -> None:
    model = copy.deepcopy(rank_agnostic_model)
    backbone = getattr(model, arch.backbone_attr)
    assert backbone._hydra_world_safe is True
    forward_before = backbone.forward
    arch.make_rank_agnostic(model)  # must not re-wrap an already-world-safe forward
    assert backbone.forward is forward_before


def test_world_safety_regression_upstream_of_blocks(
    arch: Arch, rank_agnostic_model: nn.Module, enc: dict[str, torch.Tensor]
) -> None:
    # A BatchedWorldCounterfactual world dim on an UPSTREAM site (the token
    # embeddings) reaches the backbone forward's position_ids and causal mask,
    # both of which read fixed axes of inputs_embeds.
    pm = as_pyro_model(rank_agnostic_model, output_sites=[arch.embed_site, arch.norm_site])
    with poutine.trace() as tr0:
        pm(**enc)
    clean_embed = _tensor(tr0.trace.nodes[f"{arch.embed_site}:out"]["value"])
    clean_norm = _tensor(tr0.trace.nodes[f"{arch.norm_site}:out"]["value"])
    n_tokens = clean_embed.shape[1]

    # One scenario per token position: zero that position's embedding, nothing else.
    acts = clean_embed.unsqueeze(0).repeat(n_tokens, 1, 1, 1).clone()
    for i in range(n_tokens):
        acts[i, :, i, :] = 0.0

    with BatchedWorldCounterfactual():
        with do(actions={f"{arch.embed_site}:out": BatchedAction(act=acts, event_dim=3)}):
            with poutine.trace() as trb:
                pm(**enc)
        readout = _tensor(trb.trace.nodes[f"{arch.norm_site}:out"]["value"])
        # No fold: the batch axis must stay 1 regardless of world count.
        assert readout.shape[-3] == 1, (
            f"batch axis folded to {readout.shape[-3]} against a world count of {n_tokens + 1}"
        )
        worlds = [
            gather(readout, IndexSet(batched_interventions={w}), event_dim=3).squeeze() for w in range(n_tokens + 1)
        ]

    torch.testing.assert_close(worlds[0], clean_norm.squeeze())
    for i in range(n_tokens):
        with do(actions={f"{arch.embed_site}:out": acts[i]}):
            with poutine.trace() as tri:
                pm(**enc)
        independent = _tensor(tri.trace.nodes[f"{arch.norm_site}:out"]["value"]).squeeze()
        torch.testing.assert_close(worlds[i + 1], independent, atol=1e-4, rtol=1e-4)


def test_last_hidden_state_matches_traced_norm_per_world(
    arch: Arch, rank_agnostic_model: nn.Module, enc: dict[str, torch.Tensor]
) -> None:
    # GPT-2's own hidden_states.view(output_shape) folds the world count into
    # "batch" on the *returned* last_hidden_state (design issue #5 in
    # hydra/models/gpt2.py), so make_rank_agnostic substitutes the traced norm
    # output back in; the other three backbones return that output directly
    # and need no substitution. Either way, the returned last_hidden_state and
    # the traced norm site must agree exactly, per world, with no fold.
    backbone = getattr(rank_agnostic_model, arch.backbone_attr)
    pm = as_pyro_model(backbone, output_sites=[arch.embed_leaf, arch.norm_leaf])
    with poutine.trace() as tr0:
        pm(**enc)
    clean_embed = _tensor(tr0.trace.nodes[f"{arch.embed_leaf}:out"]["value"])
    clean_norm = _tensor(tr0.trace.nodes[f"{arch.norm_leaf}:out"]["value"])
    n_tokens = clean_embed.shape[1]

    acts = clean_embed.unsqueeze(0).repeat(n_tokens, 1, 1, 1).clone()
    for i in range(n_tokens):
        acts[i, :, i, :] = 0.0

    with BatchedWorldCounterfactual():
        with do(actions={f"{arch.embed_leaf}:out": BatchedAction(act=acts, event_dim=3)}):
            with poutine.trace() as trb:
                out = pm(**enc)
        traced = _tensor(trb.trace.nodes[f"{arch.norm_leaf}:out"]["value"])
        returned = _tensor(out.last_hidden_state)
        assert returned.shape[-3] == 1, (
            f"batch axis folded to {returned.shape[-3]} against a world count of {n_tokens + 1}"
        )
        traced_worlds = [
            gather(traced, IndexSet(batched_interventions={w}), event_dim=3).squeeze() for w in range(n_tokens + 1)
        ]
        return_worlds = [
            gather(returned, IndexSet(batched_interventions={w}), event_dim=3).squeeze() for w in range(n_tokens + 1)
        ]

    for w in range(n_tokens + 1):
        torch.testing.assert_close(traced_worlds[w], return_worlds[w])

    torch.testing.assert_close(return_worlds[0], clean_norm.squeeze())
    for i in range(n_tokens):
        with do(actions={f"{arch.embed_leaf}:out": acts[i]}):
            independent = pm(**enc).last_hidden_state.squeeze()
        torch.testing.assert_close(return_worlds[i + 1], independent, atol=1e-4, rtol=1e-4)


def test_world_safety_regression_lm_head_output(
    arch: Arch, rank_agnostic_model: nn.Module, enc: dict[str, torch.Tensor]
) -> None:
    # *ForCausalLM.forward slices hidden_states[:, slice_indices, :] before
    # self.lm_head. slice_indices is an absolute-position index that drops
    # ChiRho's index tracking under a world dim before lm_head ever runs,
    # breaking gather on both the traced lm_head:out site and the returned
    # .logits.
    pm = as_pyro_model(rank_agnostic_model, output_sites=[arch.embed_site, "lm_head"])
    with poutine.trace() as tr0:
        pm(**enc)
    clean_embed = _tensor(tr0.trace.nodes[f"{arch.embed_site}:out"]["value"])
    clean_logits_site = _tensor(tr0.trace.nodes["lm_head:out"]["value"])
    n_tokens = clean_embed.shape[1]

    acts = clean_embed.unsqueeze(0).repeat(n_tokens, 1, 1, 1).clone()
    for i in range(n_tokens):
        acts[i, :, i, :] = 0.0

    with BatchedWorldCounterfactual():
        with do(actions={f"{arch.embed_site}:out": BatchedAction(act=acts, event_dim=3)}):
            with poutine.trace() as trb:
                out = pm(**enc)
        traced_readout = _tensor(trb.trace.nodes["lm_head:out"]["value"])
        return_readout = _tensor(out.logits)
        assert traced_readout.shape[-3] == 1, (
            f"batch axis folded to {traced_readout.shape[-3]} (traced site) against {n_tokens + 1} worlds"
        )
        assert return_readout.shape[-3] == 1, (
            f"batch axis folded to {return_readout.shape[-3]} (return value) against {n_tokens + 1} worlds"
        )
        traced_worlds = [
            gather(traced_readout, IndexSet(batched_interventions={w}), event_dim=3).squeeze()
            for w in range(n_tokens + 1)
        ]
        return_worlds = [
            gather(return_readout, IndexSet(batched_interventions={w}), event_dim=3).squeeze()
            for w in range(n_tokens + 1)
        ]

    # The traced lm_head:out site and the returned .logits read the exact same
    # self.lm_head(...) call, so they must agree exactly per world.
    for w in range(n_tokens + 1):
        torch.testing.assert_close(traced_worlds[w], return_worlds[w])

    torch.testing.assert_close(traced_worlds[0], clean_logits_site.squeeze(), atol=1e-4, rtol=1e-4)
    for i in range(n_tokens):
        with do(actions={f"{arch.embed_site}:out": acts[i]}):
            with poutine.trace() as tri:
                out_i = pm(**enc)
        independent_traced = _tensor(tri.trace.nodes["lm_head:out"]["value"]).squeeze()
        torch.testing.assert_close(traced_worlds[i + 1], independent_traced, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(return_worlds[i + 1], out_i.logits.squeeze(), atol=1e-4, rtol=1e-4)


def test_world_safe_lm_head_respects_logits_to_keep(
    arch: Arch, rank_agnostic_model: nn.Module, enc: dict[str, torch.Tensor]
) -> None:
    # At the default logits_to_keep=0 the stock slice is slice(0, None), a full
    # slice that is harmless wherever it lands. At logits_to_keep=n it becomes
    # slice(-n, None), which under a world dim addresses a world axis instead of
    # the sequence axis and silently keeps every position. This is generate()'s path.
    pm = as_pyro_model(rank_agnostic_model, output_sites=[arch.embed_site])
    with poutine.trace() as tr0:
        pm(**enc)
    clean_embed = _tensor(tr0.trace.nodes[f"{arch.embed_site}:out"]["value"])

    # Control: no world dim, so the stock slice is already correct.
    assert pm(**enc, logits_to_keep=1).logits.shape[-2] == 1

    acts = torch.stack([torch.zeros_like(clean_embed), clean_embed * 2.0])
    with BatchedWorldCounterfactual():
        with do(actions={f"{arch.embed_site}:out": BatchedAction(act=acts, event_dim=3)}):
            logits = pm(**enc, logits_to_keep=1).logits
        assert logits.shape[-2] == 1, (
            f"logits_to_keep=1 ignored under a world dim: kept {logits.shape[-2]} positions, expected 1"
        )
        worlds = [gather(logits, IndexSet(batched_interventions={w}), event_dim=3).squeeze() for w in range(3)]

    for w, act in enumerate([None, acts[0], acts[1]]):
        ctx = contextlib.nullcontext() if act is None else do(actions={f"{arch.embed_site}:out": act})
        with ctx:
            reference = pm(**enc, logits_to_keep=1).logits.squeeze()
        torch.testing.assert_close(worlds[w], reference, atol=1e-4, rtol=1e-4)


def test_lm_head_hooks_are_removed_after_each_call(
    arch: Arch, rank_agnostic_model: nn.Module, enc: dict[str, torch.Tensor]
) -> None:
    # install_world_safe_lm_head_forward registers one hook on the backbone and
    # one pre-hook on lm_head per call, and removes both in a finally. A leak
    # would accumulate hooks across calls and pin each call's hidden states.
    model = rank_agnostic_model
    backbone = getattr(model, arch.backbone_attr)
    lm_head = cast(nn.Module, getattr(model, "lm_head"))
    before = (len(backbone._forward_hooks), len(lm_head._forward_pre_hooks))
    with torch.no_grad():
        model(**enc)
        model(**enc)
    assert (len(backbone._forward_hooks), len(lm_head._forward_pre_hooks)) == before


def test_captured_hidden_state_is_collectable_after_call(
    arch: Arch, rank_agnostic_model: nn.Module, enc: dict[str, torch.Tensor]
) -> None:
    # The per-call capture dict must not outlive the call: a dead weakref
    # proves no reference lingers anywhere in the process.
    probe: dict[str, torch.Tensor] = {}

    def _probe(_module: object, _inputs: object, out: object) -> None:
        probe["hidden"] = _tensor(getattr(out, "last_hidden_state"))

    backbone = getattr(rank_agnostic_model, arch.backbone_attr)
    handle = backbone.register_forward_hook(_probe)
    try:
        with torch.no_grad():
            result = rank_agnostic_model(**enc)
    finally:
        handle.remove()

    tensor_ref = weakref.ref(probe["hidden"])
    del probe["hidden"], result
    gc.collect()
    assert tensor_ref() is None, "hidden state still alive after call, drop, and gc.collect()"


def test_world_safe_causal_mask_allows_uniform_batch_padding() -> None:
    # Every architecture's backbone forward now wraps create_causal_mask (and,
    # where applicable, create_sliding_window_causal_mask) through this one
    # shared function (see hydra/models/_world_safe.py). This test covers it
    # once for every architecture.
    #
    # Every prompt shares the same attention_mask, so collapsing to one
    # representative row for the causal-mask proxy loses nothing.
    seen: dict[str, torch.Tensor] = {}

    def fake_orig(**kwargs: object) -> str:
        seen["attention_mask"] = _tensor(kwargs["attention_mask"])
        return "mask"

    wrapped = world_safe_causal_mask_wrapper(fake_orig)
    ie = torch.randn(2, 1, 1, 3, 4, 8)  # world dims prepended, batch=3, seq=4, hidden=8
    wrapped(inputs_embeds=ie, attention_mask=torch.ones(3, 4))

    assert seen["attention_mask"].shape[0] == 1


def test_world_safe_causal_mask_rejects_mismatched_batch_padding() -> None:
    # Collapsing to prompt 0's mask and broadcasting it would silently give
    # prompt 1 the wrong causal mask, so this must raise instead.
    wrapped = world_safe_causal_mask_wrapper(lambda **kwargs: "mask")
    ie = torch.randn(2, 1, 1, 3, 4, 8)
    attention_mask = torch.ones(3, 4)
    attention_mask[1, 0] = 0  # prompt 1 is padded differently than prompts 0 and 2

    with pytest.raises(ValueError, match="attention_mask differs across the batch"):
        wrapped(inputs_embeds=ie, attention_mask=attention_mask)


# --------------------------------------------------------------------------- #
# 4. Wrapping is a no-op: a mixed spread of sites, no intervention.
# --------------------------------------------------------------------------- #


def test_wrapping_is_noop_across_mixed_sites(
    arch: Arch, rank_agnostic_model: nn.Module, enc: dict[str, torch.Tensor]
) -> None:
    # An embedding output, a fused-or-separate query projection, a contiguous
    # output projection, a whole block, an MLP input, and the final norm.
    input_sites = [arch.out_proj_module, arch.mlp_site]
    output_sites = [arch.embed_site, arch.probe_out_module, arch.block_site, arch.norm_site]
    pm = as_pyro_model(rank_agnostic_model, input_sites=input_sites, output_sites=output_sites)

    with torch.no_grad(), poutine.trace() as tr:
        wrapped_logits = pm(**enc).logits
    with torch.no_grad():
        plain_logits = rank_agnostic_model(**enc).logits

    assert torch.equal(wrapped_logits, plain_logits)  # bit-for-bit, not merely close

    emitted = [s for s in tr.trace.nodes if s not in ("_INPUT", "_RETURN")]
    head_sites = [s for s in emitted if ":head" in s]
    # Fused qkv: one node per head per tensor (q, k, v) plus c_proj's heads.
    # Separate projections: q_proj:out heads plus o_proj:in heads.
    expected = arch.n_heads * 3 + arch.n_heads if arch.qkv_fused else arch.n_heads * 2
    assert len(head_sites) == expected
    assert pm.site_names == [
        f"{arch.embed_site}:out",
        f"{arch.probe_out_module}:out",
        f"{arch.out_proj_module}:in",
        f"{arch.block_site}:out",
        f"{arch.mlp_site}:in",
        f"{arch.norm_site}:out",
    ]


# --------------------------------------------------------------------------- #
# 5. Batched intervention breadth: granularity x hook side x use case.
# --------------------------------------------------------------------------- #

_SITE_KEYS = ["embed-post", "kv-head-post", "outproj-head-pre", "block-post", "mlp-pre"]
_USE_CASES = ["sweep", "masked", "scenarios", "pci"]


def _site_and_kw(arch: Arch, key: str) -> tuple[str, dict]:
    if key == "embed-post":
        return f"{arch.embed_site}:out", {"output_sites": [arch.embed_site]}
    if key == "kv-head-post":
        return f"{arch.kv_probe_module}:out{arch.kv_probe_suffix}", {"output_sites": [arch.kv_probe_module]}
    if key == "outproj-head-pre":
        return f"{arch.out_proj_module}:in:head2", {"input_sites": [arch.out_proj_module]}
    if key == "block-post":
        return f"{arch.block_site}:out", {"output_sites": [arch.block_site]}
    if key == "mlp-pre":
        return f"{arch.mlp_site}:in", {"input_sites": [arch.mlp_site]}
    raise ValueError(key)


def _batched_case(use_case: str, site: str, v0: torch.Tensor, v1: torch.Tensor, event_dim: int):
    """Return ``(actions, per_world)``; ``per_world[k]`` is world k's intervention
    value, or ``None`` for a factual / masked-out world."""
    if use_case == "sweep":  # N values, no mask
        return {site: BatchedAction(torch.stack([v0, v1]), event_dim=event_dim)}, [None, v0, v1]
    if use_case == "masked":  # scenario 2 masked out -> factual
        return {site: BatchedAction(torch.stack([v0, v1]), mask=torch.tensor([True, False]), event_dim=event_dim)}, [
            None,
            v0,
            None,
        ]
    if use_case == "scenarios":  # absence infers mask=False for scenario 2
        return batch_scenarios({site: v0}, {}), [None, v0, None]
    # pci: sufficiency + necessity stacked on one axis
    return {
        site: BatchedAction(torch.cat([v0[None], v1[None]]), mask=torch.tensor([True, True]), event_dim=event_dim)
    }, [None, v0, v1]


def _pm_with_norm_readout(arch: Arch, model: nn.Module, kw: dict):
    return as_pyro_model(
        model,
        input_sites=list(kw.get("input_sites", [])),
        output_sites=[*kw.get("output_sites", []), arch.norm_site],
    )


@pytest.mark.parametrize("site_key", _SITE_KEYS)
@pytest.mark.parametrize("use_case", _USE_CASES)
def test_batched_use_cases_across_sites(
    arch: Arch, rank_agnostic_model: nn.Module, enc: dict[str, torch.Tensor], site_key: str, use_case: str
) -> None:
    site, kw = _site_and_kw(arch, site_key)
    pm = _pm_with_norm_readout(arch, rank_agnostic_model, kw)
    with poutine.trace() as tr0:
        pm(**enc)
    clean_site_val = _tensor(tr0.trace.nodes[site]["value"])
    clean_norm = _tensor(tr0.trace.nodes[f"{arch.norm_site}:out"]["value"])

    torch.manual_seed(11)
    v0, v1 = torch.randn_like(clean_site_val), torch.randn_like(clean_site_val)
    actions, per_world = _batched_case(use_case, site, v0, v1, v0.ndim)

    def reference(value):
        if value is None:
            return clean_norm.squeeze()
        with do(actions={site: value}):
            with poutine.trace() as tr:
                pm(**enc)
            return _tensor(tr.trace.nodes[f"{arch.norm_site}:out"]["value"]).squeeze()

    refs = [reference(v) for v in per_world]

    with BatchedWorldCounterfactual():
        with do(actions=actions):
            with poutine.trace() as trb:
                pm(**enc)
        readout = _tensor(trb.trace.nodes[f"{arch.norm_site}:out"]["value"])
        assert readout.shape[-3] == 1, f"batch axis folded to {readout.shape[-3]}"
        for w, ref in enumerate(refs):
            got = gather(readout, IndexSet(batched_interventions={w}), event_dim=3).squeeze()
            torch.testing.assert_close(got, ref, atol=1e-4, rtol=1e-4, msg=f"world {w} ({use_case}, {site})")


# --------------------------------------------------------------------------- #
# 6. Heterogeneous scenarios: two different sites, and two head slices of one
#    site, in a single batched call.
# --------------------------------------------------------------------------- #


def test_batched_two_different_sites_heterogeneous_mask(
    arch: Arch, rank_agnostic_model: nn.Module, enc: dict[str, torch.Tensor]
) -> None:
    site_a, site_b = f"{arch.block_site}:out", f"{arch.mlp_site}:in"
    pm = as_pyro_model(rank_agnostic_model, output_sites=[arch.block_site, arch.norm_site], input_sites=[arch.mlp_site])
    with poutine.trace() as tr0:
        pm(**enc)
    clean_a = _tensor(tr0.trace.nodes[site_a]["value"])
    clean_b = _tensor(tr0.trace.nodes[site_b]["value"])
    clean_norm = _tensor(tr0.trace.nodes[f"{arch.norm_site}:out"]["value"])

    scenario_a = {site_a: torch.zeros_like(clean_a)}
    scenario_b = {site_b: torch.zeros_like(clean_b)}

    with BatchedWorldCounterfactual():
        with do(actions=batch_scenarios(scenario_a, scenario_b)):
            with poutine.trace() as tr:
                pm(**enc)
        readout = _tensor(tr.trace.nodes[f"{arch.norm_site}:out"]["value"])
        assert readout.shape[-3] == 1
        worlds = [gather(readout, IndexSet(batched_interventions={w}), event_dim=3).squeeze() for w in range(3)]

    torch.testing.assert_close(worlds[0], clean_norm.squeeze())
    for i, sc in enumerate([scenario_a, scenario_b]):
        with do(actions=sc):
            with poutine.trace() as tri:
                pm(**enc)
        independent = _tensor(tri.trace.nodes[f"{arch.norm_site}:out"]["value"]).squeeze()
        torch.testing.assert_close(worlds[i + 1], independent, atol=1e-4, rtol=1e-4)


def test_batched_scenarios_on_head_slices(
    arch: Arch, rank_agnostic_model: nn.Module, enc: dict[str, torch.Tensor]
) -> None:
    h1, h3 = f"{arch.out_proj_module}:in:head1", f"{arch.out_proj_module}:in:head3"
    pm = as_pyro_model(rank_agnostic_model, input_sites=[arch.out_proj_module], output_sites=[arch.norm_site])
    with poutine.trace() as tr0:
        pm(**enc)
    clean_h1, clean_h3 = _tensor(tr0.trace.nodes[h1]["value"]), _tensor(tr0.trace.nodes[h3]["value"])
    clean_norm = _tensor(tr0.trace.nodes[f"{arch.norm_site}:out"]["value"])

    scenarios = [
        {h1: torch.zeros_like(clean_h1)},
        {h3: torch.ones_like(clean_h3)},
        {h1: torch.zeros_like(clean_h1), h3: torch.ones_like(clean_h3)},
    ]

    with BatchedWorldCounterfactual():
        with do(actions=batch_scenarios(*scenarios)):
            with poutine.trace() as tr:
                pm(**enc)
        readout = _tensor(tr.trace.nodes[f"{arch.norm_site}:out"]["value"])
        assert readout.shape[-3] == 1
        worlds = [gather(readout, IndexSet(batched_interventions={w}), event_dim=3).squeeze() for w in range(4)]

    torch.testing.assert_close(worlds[0], clean_norm.squeeze())
    for i, sc in enumerate(scenarios):
        with do(actions=sc):
            with poutine.trace() as tri:
                pm(**enc)
        independent = _tensor(tri.trace.nodes[f"{arch.norm_site}:out"]["value"]).squeeze()
        torch.testing.assert_close(worlds[i + 1], independent, atol=1e-4, rtol=1e-4)


# --------------------------------------------------------------------------- #
# 7. Position-level sites.
# --------------------------------------------------------------------------- #


def _traced(pm, enc_, actions=None):
    ctx = do(actions=actions) if actions else contextlib.nullcontext()
    with ctx, poutine.trace() as tr:
        pm(**enc_)
    return {k: v["value"] for k, v in tr.trace.nodes.items() if k not in ("_INPUT", "_RETURN")}


def _run(pm, enc_, actions):
    with do(actions=actions):
        return pm(**enc_)


def test_positions_default_off(arch: Arch, rank_agnostic_model: nn.Module, enc: dict[str, torch.Tensor]) -> None:
    pm = as_pyro_model(rank_agnostic_model, input_sites=[arch.pos_site_module])
    assert not any(":pos" in s for s in _traced(pm, enc))


def test_positions_head_nested_shape(arch: Arch, rank_agnostic_model: nn.Module, enc: dict[str, torch.Tensor]) -> None:
    end = enc["input_ids"].shape[1] - 1
    pos_site = f"{arch.pos_site_module}:in"
    pm = as_pyro_model(
        rank_agnostic_model, input_sites=[arch.pos_site_module], split_positions={pos_site: {"END": end}}
    )
    val = _traced(pm, enc)[f"{pos_site}:head2:posEND"]
    assert tuple(val.shape) == (1, 1, arch.head_dim)


def test_positions_whole_matrix_shape_when_heads_off(
    arch: Arch, rank_agnostic_model: nn.Module, enc: dict[str, torch.Tensor]
) -> None:
    end = enc["input_ids"].shape[1] - 1
    pos_site = f"{arch.pos_site_module}:in"
    pm = as_pyro_model(
        rank_agnostic_model,
        input_sites=[arch.pos_site_module],
        split_heads={pos_site: None},
        split_positions={pos_site: {"END": end}},
    )
    val = _traced(pm, enc)[f"{pos_site}:posEND"]
    assert tuple(val.shape) == (1, 1, arch.hidden_size)


def test_position_only_patch_leaves_coarser_sites_untouched(
    arch: Arch, rank_agnostic_model: nn.Module, enc: dict[str, torch.Tensor]
) -> None:
    end = enc["input_ids"].shape[1] - 1
    pos_site = f"{arch.pos_site_module}:in"
    pm = as_pyro_model(
        rank_agnostic_model, input_sites=[arch.pos_site_module], split_positions={pos_site: {"END": end}}
    )
    repl = torch.full((1, 1, arch.head_dim), 9.0)
    clean = _traced(pm, enc)
    dirty = _traced(pm, enc, {f"{pos_site}:head2:posEND": repl})

    torch.testing.assert_close(dirty[f"{pos_site}:head2:posEND"], repl)
    torch.testing.assert_close(clean[pos_site], dirty[pos_site])  # whole site unchanged
    torch.testing.assert_close(clean[f"{pos_site}:head2"], dirty[f"{pos_site}:head2"])  # head site unchanged
    assert not torch.allclose(
        _run(pm, enc, {f"{pos_site}:head2:posEND": repl}).logits, rank_agnostic_model(**enc).logits
    )  # but output moved


def test_ioi_style_position_sweep(arch: Arch, rank_agnostic_model: nn.Module, enc: dict[str, torch.Tensor]) -> None:
    # The IOI-shaped granularity (Wang et al., 2022): one head, one token position.
    end = enc["input_ids"].shape[1] - 1
    pos_site = f"{arch.pos_site_module}:in"
    site = f"{pos_site}:head2:posEND"
    pm = as_pyro_model(
        rank_agnostic_model,
        input_sites=[arch.pos_site_module],
        output_sites=[arch.norm_site],
        split_positions={pos_site: {"END": end}},
    )
    with poutine.trace() as tr0:
        pm(**enc)
    clean_val = _tensor(tr0.trace.nodes[site]["value"])
    clean_norm = _tensor(tr0.trace.nodes[f"{arch.norm_site}:out"]["value"])

    tensors = [torch.zeros_like(clean_val), torch.full_like(clean_val, 3.0), -clean_val]

    with BatchedWorldCounterfactual():
        with do(actions={site: BatchedAction(torch.stack(tensors), event_dim=clean_val.ndim)}):
            with poutine.trace() as tr:
                pm(**enc)
        readout = _tensor(tr.trace.nodes[f"{arch.norm_site}:out"]["value"])
        assert readout.shape[-3] == 1
        worlds = [gather(readout, IndexSet(batched_interventions={w}), event_dim=3).squeeze() for w in range(4)]

    torch.testing.assert_close(worlds[0], clean_norm.squeeze())
    for i, tensor in enumerate(tensors):
        with do(actions={site: tensor}):
            with poutine.trace() as tri:
                pm(**enc)
        independent = _tensor(tri.trace.nodes[f"{arch.norm_site}:out"]["value"]).squeeze()
        torch.testing.assert_close(worlds[i + 1], independent, atol=1e-4, rtol=1e-4)

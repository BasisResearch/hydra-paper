"""Tests for GPT-2-specific correctness and intervention semantics.

Runs against the real pretrained ``gpt2`` checkpoint (downloads on first run,
then reads from the local HuggingFace cache — see
``docs/source/gpt2_interventions.ipynb``), not a toy or randomly-initialized
config. Marked ``gpt2`` (deselect with ``-m "not gpt2"``) and pinned to one
xdist group (see ``--dist=loadgroup`` in ``pyproject.toml``) so the ~500MB
model loads once per session rather than once per worker.

Four layers of coverage, building on ``hydra/models/gpt2.py``:
  * ``make_rank_agnostic`` — weight preservation, idempotency, no change to
    GPT-2's behavior on ordinary (non-counterfactual) input.
  * ``RankAgnosticGPT2Attention`` — the reshape/transpose fixes themselves,
    including branches ``ToyAttention`` has no analogue for: cross-attention
    and the KV-cache update path.
  * The world-safe ``GPT2Model.forward`` patch — the ``position_ids``/causal
    mask bug in ``docs/source/gpt2_rank_agnostic_notes.md``, where a ChiRho
    world dimension upstream of the blocks collapsed every token's position to
    0 and folded the world count into the batch axis.
  * ``as_pyro_model`` / ChiRho interventions at the granularities and hook
    sides circuit-analysis work needs (whole matrix, qkv head slice,
    contiguous head slice, token position), mirroring ``test_heads.py`` /
    ``test_positions.py`` but against real weights.
"""

from __future__ import annotations

import contextlib
import copy
import gc
import weakref

import pyro.poutine as poutine
import pytest
import torch
from chirho.counterfactual.handlers.counterfactual import BatchedAction, BatchedWorldCounterfactual, batch_scenarios
from chirho.indexed.ops import IndexSet, gather
from chirho.interventional.handlers import do
from transformers import GPT2TokenizerFast  # type: ignore[attr-defined]
from transformers.models.gpt2.modeling_gpt2 import GPT2Attention, GPT2LMHeadModel

from hydra.models.gpt2 import RankAgnosticGPT2Attention, make_rank_agnostic
from hydra.utils.heads import ARCH_REGISTRY
from hydra.utils.wrapper import as_pyro_model

pytestmark = [pytest.mark.gpt2, pytest.mark.xdist_group(name="gpt2")]

PROMPTS = [
    "The ChiRho causal programming language is awesome, because",
    "My code doesn't work and I have no idea why, but",
]

# --------------------------------------------------------------------------- #
# ``tokenizer``/``stock_gpt2``/``rank_agnostic_gpt2`` come from tests/conftest.py,
# shared (and loaded once per session) with every other gpt2-marked module.
# --------------------------------------------------------------------------- #


@pytest.fixture
def tokenizer(gpt2_tokenizer: GPT2TokenizerFast) -> GPT2TokenizerFast:
    return gpt2_tokenizer


@pytest.fixture
def enc(tokenizer: GPT2TokenizerFast):
    return tokenizer(PROMPTS[0], return_tensors="pt")


def _tensor(value: object) -> torch.Tensor:
    """Narrow a traced ``["value"]`` to ``torch.Tensor``, for mypy and as a runtime check."""
    assert isinstance(value, torch.Tensor)
    return value


def _paired_attention(
    config, *, is_cross_attention: bool = False, layer_idx: int = 0
) -> tuple[GPT2Attention, RankAgnosticGPT2Attention]:
    """A (stock, rank-agnostic) ``GPT2Attention`` pair sharing identical weights,
    forced to eager attention — mirrors what ``make_rank_agnostic`` does to one
    real transformer block's attention module."""
    cfg = copy.deepcopy(config)
    cfg._attn_implementation = "eager"
    torch.manual_seed(0)
    stock = GPT2Attention(cfg, is_cross_attention=is_cross_attention, layer_idx=layer_idx)
    stock.eval()
    ra = RankAgnosticGPT2Attention(cfg, is_cross_attention=is_cross_attention, layer_idx=layer_idx)
    ra.load_state_dict(stock.state_dict())
    ra.eval()
    return stock, ra


# --------------------------------------------------------------------------- #
# 1. make_rank_agnostic: weight preservation, idempotency, output equivalence
# --------------------------------------------------------------------------- #


def test_swaps_every_attention_module(rank_agnostic_gpt2: GPT2LMHeadModel) -> None:
    attns = [m for m in rank_agnostic_gpt2.modules() if isinstance(m, GPT2Attention)]
    assert len(attns) == rank_agnostic_gpt2.config.n_layer
    assert all(isinstance(a, RankAgnosticGPT2Attention) for a in attns)


def test_forces_eager_attention_everywhere(rank_agnostic_gpt2: GPT2LMHeadModel) -> None:
    for module in rank_agnostic_gpt2.modules():
        cfg = getattr(module, "config", None)
        if cfg is not None:
            assert cfg._attn_implementation == "eager"


def test_preserves_weights_exactly(stock_gpt2: GPT2LMHeadModel, rank_agnostic_gpt2: GPT2LMHeadModel) -> None:
    stock_sd = stock_gpt2.state_dict()
    ra_sd = rank_agnostic_gpt2.state_dict()
    assert stock_sd.keys() == ra_sd.keys()
    for key, value in stock_sd.items():
        torch.testing.assert_close(ra_sd[key], value, atol=0, rtol=0)


def test_registers_arch_identical_to_gpt2attention() -> None:
    assert ARCH_REGISTRY["RankAgnosticGPT2Attention"] is ARCH_REGISTRY["GPT2Attention"]


def test_idempotent_on_already_converted_model(rank_agnostic_gpt2: GPT2LMHeadModel, enc) -> None:
    # Operate on a private copy: a bug here must not corrupt the shared session fixture.
    model = copy.deepcopy(rank_agnostic_gpt2)
    with torch.no_grad():
        before = model(**enc).logits.clone()

    make_rank_agnostic(model)  # second call: must be a no-op

    attns = [m for m in model.modules() if isinstance(m, GPT2Attention)]
    assert len(attns) == model.config.n_layer  # not re-wrapped/doubled
    with torch.no_grad():
        after = model(**enc).logits
    torch.testing.assert_close(after, before)


def test_logits_match_stock_on_ordinary_input(
    stock_gpt2: GPT2LMHeadModel, rank_agnostic_gpt2: GPT2LMHeadModel, enc
) -> None:
    with torch.no_grad():
        stock_logits = stock_gpt2(**enc).logits
        ra_logits = rank_agnostic_gpt2(**enc).logits
    # eager vs sdpa kernels differ by ~1e-4 (see hydra/models/gpt2.py module docstring).
    torch.testing.assert_close(ra_logits, stock_logits, atol=1e-3, rtol=1e-3)


@pytest.mark.parametrize("prompt", PROMPTS)
def test_greedy_completion_matches_stock(
    stock_gpt2: GPT2LMHeadModel, rank_agnostic_gpt2: GPT2LMHeadModel, tokenizer: GPT2TokenizerFast, prompt: str
) -> None:
    encoded = tokenizer(prompt, return_tensors="pt")
    with torch.no_grad():
        stock_ids = stock_gpt2.generate(  # type: ignore[misc]
            **encoded, max_new_tokens=15, do_sample=False, pad_token_id=tokenizer.eos_token_id
        )
        ra_ids = rank_agnostic_gpt2.generate(  # type: ignore[misc]
            **encoded, max_new_tokens=15, do_sample=False, pad_token_id=tokenizer.eos_token_id
        )
    stock_text = tokenizer.decode(stock_ids[0], skip_special_tokens=True)
    ra_text = tokenizer.decode(ra_ids[0], skip_special_tokens=True)
    assert stock_text == ra_text


# --------------------------------------------------------------------------- #
# 2. RankAgnosticGPT2Attention: self-attention, cross-attention, KV-cache,
#    and the world-dim broadcast the whole rewrite exists for.
# --------------------------------------------------------------------------- #


def test_self_attention_matches_stock(stock_gpt2: GPT2LMHeadModel) -> None:
    stock, ra = _paired_attention(stock_gpt2.config)
    torch.manual_seed(1)
    hidden = torch.randn(2, 5, stock.embed_dim)
    stock_out, _ = stock(hidden)
    ra_out, _ = ra(hidden)
    torch.testing.assert_close(ra_out, stock_out)


def test_self_attention_with_mask_matches_stock(stock_gpt2: GPT2LMHeadModel) -> None:
    stock, ra = _paired_attention(stock_gpt2.config)
    torch.manual_seed(1)
    hidden = torch.randn(2, 5, stock.embed_dim)
    mask = torch.zeros(2, 1, 5, 5)
    mask[..., -1] = float("-inf")  # last key position masked out for every query
    stock_out, _ = stock(hidden, attention_mask=mask)
    ra_out, _ = ra(hidden, attention_mask=mask)
    torch.testing.assert_close(ra_out, stock_out)


def test_self_attention_broadcasts_leading_world_dims(stock_gpt2: GPT2LMHeadModel) -> None:
    # The core rank-agnostic claim: feeding [World, 1, 1, B, S, H] must equal
    # running each world's rank-3 slice through the ordinary forward independently.
    _, ra = _paired_attention(stock_gpt2.config)
    torch.manual_seed(2)
    hidden = torch.randn(3, 1, 1, 2, 5, ra.embed_dim)
    batched_out, _ = ra(hidden)
    for w in range(3):
        single_out, _ = ra(hidden[w, 0, 0])
        torch.testing.assert_close(batched_out[w, 0, 0], single_out, atol=1e-5, rtol=1e-5)


def test_cross_attention_matches_stock(stock_gpt2: GPT2LMHeadModel) -> None:
    stock, ra = _paired_attention(stock_gpt2.config, is_cross_attention=True)
    torch.manual_seed(3)
    decoder_hidden = torch.randn(2, 4, stock.embed_dim)  # query length 4
    encoder_hidden = torch.randn(2, 7, stock.embed_dim)  # kv length 7 (deliberately different)
    stock_out, _ = stock(decoder_hidden, encoder_hidden_states=encoder_hidden)
    ra_out, _ = ra(decoder_hidden, encoder_hidden_states=encoder_hidden)
    torch.testing.assert_close(ra_out, stock_out)


def test_cross_attention_broadcasts_leading_world_dims(stock_gpt2: GPT2LMHeadModel) -> None:
    _, ra = _paired_attention(stock_gpt2.config, is_cross_attention=True)
    torch.manual_seed(4)
    decoder_hidden = torch.randn(3, 1, 1, 2, 4, ra.embed_dim)  # world dim on the query side only
    encoder_hidden = torch.randn(2, 7, ra.embed_dim)  # no world dim; broadcasts against every world
    batched_out, _ = ra(decoder_hidden, encoder_hidden_states=encoder_hidden)
    for w in range(3):
        single_out, _ = ra(decoder_hidden[w, 0, 0], encoder_hidden_states=encoder_hidden)
        torch.testing.assert_close(batched_out[w, 0, 0], single_out, atol=1e-4, rtol=1e-4)


def test_kv_cache_stepwise_matches_full_recompute(rank_agnostic_gpt2: GPT2LMHeadModel, enc) -> None:
    # Exercises curr_past_key_values.update() inside RankAgnosticGPT2Attention.forward:
    # decoding one token at a time with a growing KV cache must reproduce the
    # same logits as a single full-sequence forward pass with no cache.
    input_ids = enc["input_ids"]
    with torch.no_grad():
        full = rank_agnostic_gpt2(input_ids=input_ids, use_cache=False).logits
        past = None
        stepwise = []
        for t in range(input_ids.shape[1]):
            out = rank_agnostic_gpt2(input_ids=input_ids[:, t : t + 1], past_key_values=past, use_cache=True)
            past = out.past_key_values
            stepwise.append(out.logits)
        stepwise_logits = torch.cat(stepwise, dim=1)
    torch.testing.assert_close(stepwise_logits, full, atol=1e-3, rtol=1e-3)


# --------------------------------------------------------------------------- #
# 3. World-safe GPT2Model.forward: the position_ids / causal-mask regression
#    from docs/source/gpt2_rank_agnostic_notes.md.
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("use_cache", [False, True], ids=["no_cache", "with_cache"])
def test_world_safe_forward_position_ids_direct(rank_agnostic_gpt2: GPT2LMHeadModel, use_cache: bool) -> None:
    # Bypasses the pyro wrapper: a plain forward hook on the last block reads the
    # pre-final-view hidden state, since GPT2Model.forward's own `view` still
    # collapses a world dim on its *return* value (design issue #5, hydra/models/gpt2.py).
    # Isolates _install_world_safe_forward's position_ids fix from pyro/ChiRho.
    gpt2 = rank_agnostic_gpt2.transformer
    torch.manual_seed(5)
    embeds = torch.randn(2, 5, gpt2.config.n_embd)
    world_embeds = torch.stack([embeds, embeds * 2.0])  # (world=2, batch=2, seq=5, hidden)

    captured: dict[str, torch.Tensor] = {}

    def hook(_module: object, _inp: object, out: torch.Tensor) -> None:
        # GPT2Block.forward returns a bare tensor (not a tuple) in this transformers version.
        captured["last_block"] = out

    handle = gpt2.h[-1].register_forward_hook(hook)
    try:
        with torch.no_grad():
            gpt2(inputs_embeds=world_embeds, use_cache=use_cache)
        batched = captured["last_block"]
        assert batched.shape == (2, 2, 5, gpt2.config.n_embd)  # no fold: world dim intact
        for w in range(2):
            captured.clear()
            with torch.no_grad():
                gpt2(inputs_embeds=world_embeds[w], use_cache=use_cache)
            single = captured["last_block"]
            torch.testing.assert_close(batched[w], single, atol=1e-4, rtol=1e-4)
    finally:
        handle.remove()


def test_world_safe_forward_is_idempotent(rank_agnostic_gpt2: GPT2LMHeadModel, enc) -> None:
    model = copy.deepcopy(rank_agnostic_gpt2)
    gpt2 = model.transformer
    assert gpt2._hydra_world_safe is True
    forward_before = gpt2.forward
    make_rank_agnostic(model)  # must not re-wrap an already-world-safe GPT2Model.forward
    assert gpt2.forward is forward_before


def test_world_safety_regression_upstream_of_blocks(rank_agnostic_gpt2: GPT2LMHeadModel, enc) -> None:
    # Regression test for docs/source/gpt2_rank_agnostic_notes.md: a BatchedWorldCounterfactual
    # world dim on an UPSTREAM site (the token embeddings) used to leak into GPT2Model.forward's
    # position_ids and causal mask (both read fixed axes of inputs_embeds), collapsing every
    # token's position to 0 and folding the world count into the batch axis.
    pm = as_pyro_model(rank_agnostic_gpt2, output_sites=["transformer.wte", "transformer.ln_f"])
    with poutine.trace() as tr0:
        pm(**enc)
    clean_wte = _tensor(tr0.trace.nodes["transformer.wte:out"]["value"])
    clean_lnf = _tensor(tr0.trace.nodes["transformer.ln_f:out"]["value"])
    n_tokens = clean_wte.shape[1]

    # One scenario per token position: zero that position's embedding, nothing else.
    acts = clean_wte.unsqueeze(0).repeat(n_tokens, 1, 1, 1).clone()
    for i in range(n_tokens):
        acts[i, :, i, :] = 0.0

    with BatchedWorldCounterfactual():
        with do(actions={"transformer.wte:out": BatchedAction(act=acts, event_dim=3)}):
            with poutine.trace() as trb:
                pm(**enc)
        readout = _tensor(trb.trace.nodes["transformer.ln_f:out"]["value"])
        # No fold: the batch axis must stay 1 regardless of world count.
        assert readout.shape[-3] == 1, (
            f"batch axis folded to {readout.shape[-3]} against a world count of {n_tokens + 1}"
        )
        worlds = [
            gather(readout, IndexSet(batched_interventions={w}), event_dim=3).squeeze() for w in range(n_tokens + 1)
        ]

    torch.testing.assert_close(worlds[0], clean_lnf.squeeze())
    for i in range(n_tokens):
        with do(actions={"transformer.wte:out": acts[i]}):
            with poutine.trace() as tri:
                pm(**enc)
        independent = _tensor(tri.trace.nodes["transformer.ln_f:out"]["value"]).squeeze()
        torch.testing.assert_close(worlds[i + 1], independent, atol=1e-3, rtol=1e-3)


def test_world_safety_regression_last_hidden_state_return_value(rank_agnostic_gpt2: GPT2LMHeadModel, enc) -> None:
    # Regression test (design issue #5): GPT2Model.forward's final
    # `hidden_states.view(output_shape)` infers batch size from the total element
    # count (`output_shape`'s leading `-1`), so under a world dim it silently folds
    # the world count into "batch" on the *returned* last_hidden_state -- even
    # though the traced ln_f:out site itself (tested in
    # test_world_safety_regression_upstream_of_blocks) stays correct -- and, since
    # our fix substitutes that same ln_f output back in as last_hidden_state, the
    # two must now agree exactly, not just each separately match a reference.
    # Wraps rank_agnostic_gpt2.transformer directly (a GPT2Model) so its return
    # value has .last_hidden_state.
    gpt2_model = rank_agnostic_gpt2.transformer
    pm = as_pyro_model(gpt2_model, output_sites=["wte", "ln_f"])
    with poutine.trace() as tr0:
        pm(**enc)
    clean_wte = _tensor(tr0.trace.nodes["wte:out"]["value"])
    n_tokens = clean_wte.shape[1]

    acts = clean_wte.unsqueeze(0).repeat(n_tokens, 1, 1, 1).clone()
    for i in range(n_tokens):
        acts[i, :, i, :] = 0.0

    with BatchedWorldCounterfactual():
        with do(actions={"wte:out": BatchedAction(act=acts, event_dim=3)}):
            with poutine.trace() as trb:
                out = pm(**enc)
        traced_readout = _tensor(trb.trace.nodes["ln_f:out"]["value"])
        return_readout = _tensor(out.last_hidden_state)
        assert return_readout.shape[-3] == 1, (
            f"batch axis folded to {return_readout.shape[-3]} against a world count of {n_tokens + 1}"
        )
        traced_worlds = [
            gather(traced_readout, IndexSet(batched_interventions={w}), event_dim=3).squeeze()
            for w in range(n_tokens + 1)
        ]
        return_worlds = [
            gather(return_readout, IndexSet(batched_interventions={w}), event_dim=3).squeeze()
            for w in range(n_tokens + 1)
        ]

    # The traced ln_f:out site and the returned last_hidden_state are the exact
    # same substitution, just two different ways of reading it -- must agree
    # exactly per world, not merely each separately match a reference.
    for w in range(n_tokens + 1):
        torch.testing.assert_close(traced_worlds[w], return_worlds[w])

    with torch.no_grad():
        clean = pm(**enc).last_hidden_state.squeeze()
    torch.testing.assert_close(return_worlds[0], clean)
    for i in range(n_tokens):
        with do(actions={"wte:out": acts[i]}):
            independent = pm(**enc).last_hidden_state.squeeze()
        torch.testing.assert_close(return_worlds[i + 1], independent, atol=1e-3, rtol=1e-3)


def test_world_safety_regression_lm_head_output(rank_agnostic_gpt2: GPT2LMHeadModel, enc) -> None:
    # Regression test (design issue #6): GPT2LMHeadModel.forward slices
    # hidden_states[:, slice_indices, :] (an absolute-position index) before
    # self.lm_head. Under a world dim this drops ChiRho's index tracking before
    # lm_head ever runs, breaking gather both on the traced lm_head:out site and
    # (once issue #5 above is fixed) on the returned .logits.
    pm = as_pyro_model(rank_agnostic_gpt2, output_sites=["transformer.wte", "lm_head"])
    with poutine.trace() as tr0:
        pm(**enc)
    clean_wte = _tensor(tr0.trace.nodes["transformer.wte:out"]["value"])
    clean_logits_site = _tensor(tr0.trace.nodes["lm_head:out"]["value"])
    n_tokens = clean_wte.shape[1]

    acts = clean_wte.unsqueeze(0).repeat(n_tokens, 1, 1, 1).clone()
    for i in range(n_tokens):
        acts[i, :, i, :] = 0.0

    with BatchedWorldCounterfactual():
        with do(actions={"transformer.wte:out": BatchedAction(act=acts, event_dim=3)}):
            with poutine.trace() as trb:
                out = pm(**enc)
        traced_readout = _tensor(trb.trace.nodes["lm_head:out"]["value"])
        return_readout = _tensor(out.logits)
        assert traced_readout.shape[-3] == 1, (
            f"batch axis folded to {traced_readout.shape[-3]} (traced site) against a world count of {n_tokens + 1}"
        )
        assert return_readout.shape[-3] == 1, (
            f"batch axis folded to {return_readout.shape[-3]} (return value) against a world count of {n_tokens + 1}"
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
    # self.lm_head(...) call, just two different ways -- they must agree exactly
    # per world, not merely each separately match an independent reference.
    for w in range(n_tokens + 1):
        torch.testing.assert_close(traced_worlds[w], return_worlds[w])

    # World 0 and the clean run are two separate forward passes over different
    # batch shapes, so their GEMMs accumulate in a different order. Logits reach
    # ~140 here, putting that noise within 2% of torch's default float32 rtol --
    # it passes on some hosts and fails on others. Same tolerance as the
    # per-world comparisons below, which cross forward passes for the same reason.
    torch.testing.assert_close(traced_worlds[0], clean_logits_site.squeeze(), atol=1e-3, rtol=1e-3)
    for i in range(n_tokens):
        with do(actions={"transformer.wte:out": acts[i]}):
            with poutine.trace() as tri:
                out_i = pm(**enc)
        independent_traced = _tensor(tri.trace.nodes["lm_head:out"]["value"]).squeeze()
        independent_return = out_i.logits.squeeze()
        torch.testing.assert_close(traced_worlds[i + 1], independent_traced, atol=1e-3, rtol=1e-3)
        torch.testing.assert_close(return_worlds[i + 1], independent_return, atol=1e-3, rtol=1e-3)


def test_world_safe_causal_mask_allows_uniform_batch_padding() -> None:
    # Every prompt shares the same attention_mask, so collapsing to one
    # representative row for the causal-mask proxy loses nothing.
    from hydra.models.gpt2 import _world_safe_create_causal_mask

    seen: dict[str, torch.Tensor] = {}

    def fake_orig(**kwargs: object) -> str:
        seen["attention_mask"] = _tensor(kwargs["attention_mask"])
        return "mask"

    wrapped = _world_safe_create_causal_mask(fake_orig)
    ie = torch.randn(2, 1, 1, 3, 4, 8)  # world dims prepended, batch=3, seq=4, hidden=8
    attention_mask = torch.ones(3, 4)

    wrapped(inputs_embeds=ie, attention_mask=attention_mask)

    assert seen["attention_mask"].shape[0] == 1


def test_world_safe_causal_mask_rejects_mismatched_batch_padding() -> None:
    # Two prompts in the batch have different padding. Collapsing to prompt
    # 0's mask and broadcasting it over the rest would silently give prompt 1
    # the wrong causal mask, so this must raise instead.
    from hydra.models.gpt2 import _world_safe_create_causal_mask

    wrapped = _world_safe_create_causal_mask(lambda **kwargs: "mask")
    ie = torch.randn(2, 1, 1, 3, 4, 8)
    attention_mask = torch.ones(3, 4)
    attention_mask[1, 0] = 0  # prompt 1 is padded differently than prompts 0 and 2

    with pytest.raises(ValueError, match="attention_mask differs across the batch"):
        wrapped(inputs_embeds=ie, attention_mask=attention_mask)


# --------------------------------------------------------------------------- #
# 4. Wrapping is a no-op: a mixed spread of real GPT-2 sites, no intervention.
# --------------------------------------------------------------------------- #


def test_wrapping_is_noop_across_mixed_sites(rank_agnostic_gpt2: GPT2LMHeadModel, enc) -> None:
    # Mirrors docs/source/gpt2_interventions.ipynb's own site spread: an embedding
    # output, a fused qkv projection, a contiguous output projection, a whole
    # block (tuple output), an MLP input, and the final layer norm.
    input_sites = ["transformer.h.0.attn.c_proj", "transformer.h.6.mlp"]
    output_sites = ["transformer.wte", "transformer.h.0.attn.c_attn", "transformer.h.3", "transformer.ln_f"]
    pm = as_pyro_model(rank_agnostic_gpt2, input_sites=input_sites, output_sites=output_sites)

    with torch.no_grad(), poutine.trace() as tr:
        wrapped_logits = pm(**enc).logits
    with torch.no_grad():
        plain_logits = rank_agnostic_gpt2(**enc).logits

    assert torch.equal(wrapped_logits, plain_logits)  # bit-for-bit, not merely close

    emitted = [s for s in tr.trace.nodes if s not in ("_INPUT", "_RETURN")]
    head_sites = [s for s in emitted if ":head" in s]
    n_heads = rank_agnostic_gpt2.config.n_head
    assert len(head_sites) == n_heads * 3 + n_heads  # c_attn: qkv x heads; c_proj: heads
    assert pm.site_names == [
        "transformer.wte:out",
        "transformer.h.0.attn.c_attn:out",
        "transformer.h.0.attn.c_proj:in",
        "transformer.h.3:out",
        "transformer.h.6.mlp:in",
        "transformer.ln_f:out",
    ]


# --------------------------------------------------------------------------- #
# 5. Batched intervention breadth: granularity x hook side x use case, over
#    real GPT-2 sites. Mirrors test_heads.py's _BATCHED_CONFIGS/_USE_CASES.
# --------------------------------------------------------------------------- #

_BATCHED_SITE_CONFIGS = [
    pytest.param("transformer.wte:out", {"output_sites": ["transformer.wte"]}, id="wte-whole-post-upstream"),
    pytest.param(
        "transformer.h.0.attn.c_attn:out:head0:v",
        {"output_sites": ["transformer.h.0.attn.c_attn"]},
        id="c_attn-qkv-head-post",
    ),
    pytest.param(
        "transformer.h.0.attn.c_proj:in:head2",
        {"input_sites": ["transformer.h.0.attn.c_proj"]},
        id="c_proj-contiguous-head-pre",
    ),
    pytest.param("transformer.h.3:out", {"output_sites": ["transformer.h.3"]}, id="block-whole-post"),
    pytest.param("transformer.h.6.mlp:in", {"input_sites": ["transformer.h.6.mlp"]}, id="mlp-whole-pre"),
]

_USE_CASES = ["sweep", "masked", "scenarios", "pci"]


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


def _pm_with_ln_f_readout(model: GPT2LMHeadModel, kw: dict):
    input_sites = list(kw.get("input_sites", []))
    output_sites = [*kw.get("output_sites", []), "transformer.ln_f"]
    return as_pyro_model(model, input_sites=input_sites, output_sites=output_sites)


@pytest.mark.parametrize("site, kw", _BATCHED_SITE_CONFIGS)
@pytest.mark.parametrize("use_case", _USE_CASES)
def test_batched_use_cases_across_real_gpt2_sites(
    rank_agnostic_gpt2: GPT2LMHeadModel, enc, site: str, kw: dict, use_case: str
) -> None:
    pm = _pm_with_ln_f_readout(rank_agnostic_gpt2, kw)
    with poutine.trace() as tr0:
        pm(**enc)
    clean_site_val = _tensor(tr0.trace.nodes[site]["value"])
    clean_lnf = _tensor(tr0.trace.nodes["transformer.ln_f:out"]["value"])

    torch.manual_seed(11)
    v0, v1 = torch.randn_like(clean_site_val), torch.randn_like(clean_site_val)
    actions, per_world = _batched_case(use_case, site, v0, v1, v0.ndim)

    def reference(value):
        if value is None:
            return clean_lnf.squeeze()
        with do(actions={site: value}):
            with poutine.trace() as tr:
                pm(**enc)
            return _tensor(tr.trace.nodes["transformer.ln_f:out"]["value"]).squeeze()

    refs = [reference(v) for v in per_world]

    with BatchedWorldCounterfactual():
        with do(actions=actions):
            with poutine.trace() as trb:
                pm(**enc)
        readout = _tensor(trb.trace.nodes["transformer.ln_f:out"]["value"])
        assert readout.shape[-3] == 1, f"batch axis folded to {readout.shape[-3]}"
        for w, ref in enumerate(refs):
            got = gather(readout, IndexSet(batched_interventions={w}), event_dim=3).squeeze()
            torch.testing.assert_close(got, ref, atol=1e-3, rtol=1e-3, msg=f"world {w} ({use_case}, {site})")


# --------------------------------------------------------------------------- #
# 6. Heterogeneous scenarios: two different sites, and two head slices of one
#    site, in a single batched call (batch_scenarios' inferred per-site mask).
# --------------------------------------------------------------------------- #


def test_batched_two_different_sites_heterogeneous_mask(rank_agnostic_gpt2: GPT2LMHeadModel, enc) -> None:
    site_a, site_b = "transformer.h.3:out", "transformer.h.6.mlp:in"
    pm = as_pyro_model(
        rank_agnostic_gpt2, output_sites=["transformer.h.3", "transformer.ln_f"], input_sites=["transformer.h.6.mlp"]
    )
    with poutine.trace() as tr0:
        pm(**enc)
    clean_a = _tensor(tr0.trace.nodes[site_a]["value"])
    clean_b = _tensor(tr0.trace.nodes[site_b]["value"])
    clean_lnf = _tensor(tr0.trace.nodes["transformer.ln_f:out"]["value"])

    scenario_a = {site_a: torch.zeros_like(clean_a)}
    scenario_b = {site_b: torch.zeros_like(clean_b)}
    actions = batch_scenarios(scenario_a, scenario_b)

    with BatchedWorldCounterfactual():
        with do(actions=actions):
            with poutine.trace() as tr:
                pm(**enc)
        readout = _tensor(tr.trace.nodes["transformer.ln_f:out"]["value"])
        assert readout.shape[-3] == 1
        worlds = [gather(readout, IndexSet(batched_interventions={w}), event_dim=3).squeeze() for w in range(3)]

    torch.testing.assert_close(worlds[0], clean_lnf.squeeze())
    for i, sc in enumerate([scenario_a, scenario_b]):
        with do(actions=sc):
            with poutine.trace() as tri:
                pm(**enc)
        independent = _tensor(tri.trace.nodes["transformer.ln_f:out"]["value"]).squeeze()
        torch.testing.assert_close(worlds[i + 1], independent, atol=1e-3, rtol=1e-3)


def test_batched_scenarios_on_head_slices(rank_agnostic_gpt2: GPT2LMHeadModel, enc) -> None:
    h1 = "transformer.h.0.attn.c_proj:in:head1"
    h3 = "transformer.h.0.attn.c_proj:in:head3"
    pm = as_pyro_model(
        rank_agnostic_gpt2, input_sites=["transformer.h.0.attn.c_proj"], output_sites=["transformer.ln_f"]
    )
    with poutine.trace() as tr0:
        pm(**enc)
    clean_h1, clean_h3 = _tensor(tr0.trace.nodes[h1]["value"]), _tensor(tr0.trace.nodes[h3]["value"])
    clean_lnf = _tensor(tr0.trace.nodes["transformer.ln_f:out"]["value"])

    scenarios = [
        {h1: torch.zeros_like(clean_h1)},
        {h3: torch.ones_like(clean_h3)},
        {h1: torch.zeros_like(clean_h1), h3: torch.ones_like(clean_h3)},
    ]
    actions = batch_scenarios(*scenarios)

    with BatchedWorldCounterfactual():
        with do(actions=actions):
            with poutine.trace() as tr:
                pm(**enc)
        readout = _tensor(tr.trace.nodes["transformer.ln_f:out"]["value"])
        assert readout.shape[-3] == 1
        worlds = [gather(readout, IndexSet(batched_interventions={w}), event_dim=3).squeeze() for w in range(4)]

    torch.testing.assert_close(worlds[0], clean_lnf.squeeze())
    for i, sc in enumerate(scenarios):
        with do(actions=sc):
            with poutine.trace() as tri:
                pm(**enc)
        independent = _tensor(tri.trace.nodes["transformer.ln_f:out"]["value"]).squeeze()
        torch.testing.assert_close(worlds[i + 1], independent, atol=1e-3, rtol=1e-3)


# --------------------------------------------------------------------------- #
# 7. Position-level sites on real GPT-2.
# --------------------------------------------------------------------------- #

POS_SITE = "transformer.h.1.attn.c_proj:in"


def _traced(pm, enc_, actions=None):
    ctx = do(actions=actions) if actions else contextlib.nullcontext()
    with ctx, poutine.trace() as tr:
        pm(**enc_)
    return {k: v["value"] for k, v in tr.trace.nodes.items() if k not in ("_INPUT", "_RETURN")}


def test_positions_default_off(rank_agnostic_gpt2: GPT2LMHeadModel, enc) -> None:
    pm = as_pyro_model(rank_agnostic_gpt2, input_sites=["transformer.h.1.attn.c_proj"])
    assert not any(":pos" in s for s in _traced(pm, enc))


def test_positions_head_nested_shape(rank_agnostic_gpt2: GPT2LMHeadModel, enc) -> None:
    end = enc["input_ids"].shape[1] - 1
    pm = as_pyro_model(
        rank_agnostic_gpt2, input_sites=["transformer.h.1.attn.c_proj"], split_positions={POS_SITE: {"END": end}}
    )
    val = _traced(pm, enc)[f"{POS_SITE}:head2:posEND"]
    assert tuple(val.shape) == (1, 1, rank_agnostic_gpt2.config.n_embd // rank_agnostic_gpt2.config.n_head)


def test_positions_whole_matrix_shape_when_heads_off(rank_agnostic_gpt2: GPT2LMHeadModel, enc) -> None:
    end = enc["input_ids"].shape[1] - 1
    pm = as_pyro_model(
        rank_agnostic_gpt2,
        input_sites=["transformer.h.1.attn.c_proj"],
        split_heads={POS_SITE: None},
        split_positions={POS_SITE: {"END": end}},
    )
    val = _traced(pm, enc)[f"{POS_SITE}:posEND"]
    assert tuple(val.shape) == (1, 1, rank_agnostic_gpt2.config.n_embd)


def test_position_only_patch_leaves_coarser_sites_untouched(rank_agnostic_gpt2: GPT2LMHeadModel, enc) -> None:
    end = enc["input_ids"].shape[1] - 1
    pm = as_pyro_model(
        rank_agnostic_gpt2, input_sites=["transformer.h.1.attn.c_proj"], split_positions={POS_SITE: {"END": end}}
    )
    head_dim = rank_agnostic_gpt2.config.n_embd // rank_agnostic_gpt2.config.n_head
    repl = torch.full((1, 1, head_dim), 9.0)
    clean = _traced(pm, enc)
    dirty = _traced(pm, enc, {f"{POS_SITE}:head2:posEND": repl})

    torch.testing.assert_close(dirty[f"{POS_SITE}:head2:posEND"], repl)
    torch.testing.assert_close(clean[POS_SITE], dirty[POS_SITE])  # whole site unchanged
    torch.testing.assert_close(clean[f"{POS_SITE}:head2"], dirty[f"{POS_SITE}:head2"])  # head site unchanged
    assert not torch.allclose(
        _run(pm, enc, {f"{POS_SITE}:head2:posEND": repl}).logits, rank_agnostic_gpt2(**enc).logits
    )  # but output moved


def _run(pm, enc_, actions):
    with do(actions=actions):
        return pm(**enc_)


def test_ioi_style_position_sweep(rank_agnostic_gpt2: GPT2LMHeadModel, enc) -> None:
    # The IOI-shaped granularity (Wang et al., 2022): one head, one token position.
    end = enc["input_ids"].shape[1] - 1
    site = f"{POS_SITE}:head2:posEND"
    pm = as_pyro_model(
        rank_agnostic_gpt2,
        input_sites=["transformer.h.1.attn.c_proj"],
        output_sites=["transformer.ln_f"],
        split_positions={POS_SITE: {"END": end}},
    )
    with poutine.trace() as tr0:
        pm(**enc)
    clean_val = _tensor(tr0.trace.nodes[site]["value"])
    clean_lnf = _tensor(tr0.trace.nodes["transformer.ln_f:out"]["value"])

    tensors = [torch.zeros_like(clean_val), torch.full_like(clean_val, 3.0), -clean_val]

    with BatchedWorldCounterfactual():
        with do(actions={site: BatchedAction(torch.stack(tensors), event_dim=clean_val.ndim)}):
            with poutine.trace() as tr:
                pm(**enc)
        readout = _tensor(tr.trace.nodes["transformer.ln_f:out"]["value"])
        assert readout.shape[-3] == 1
        worlds = [gather(readout, IndexSet(batched_interventions={w}), event_dim=3).squeeze() for w in range(4)]

    torch.testing.assert_close(worlds[0], clean_lnf.squeeze())
    for i, tensor in enumerate(tensors):
        with do(actions={site: tensor}):
            with poutine.trace() as tri:
                pm(**enc)
        independent = _tensor(tri.trace.nodes["transformer.ln_f:out"]["value"]).squeeze()
        torch.testing.assert_close(worlds[i + 1], independent, atol=1e-3, rtol=1e-3)


def test_world_safe_lm_head_respects_logits_to_keep(rank_agnostic_gpt2: GPT2LMHeadModel, enc) -> None:
    # Regression test (design issue #6) for the branch the test above never
    # reaches. At the default logits_to_keep=0 the stock slice is slice(0, None)
    # -- a full slice, harmless wherever it lands -- so the patch is a no-op and
    # removing it changes nothing. At logits_to_keep=n the slice becomes
    # slice(-n, None), an absolute-position index that under a world dim lands
    # on a leading world axis instead of the sequence axis. logits_to_keep is
    # then silently ignored: the returned logits keep every position rather than
    # the last n, with no error. This is the path generate() takes.
    pm = as_pyro_model(rank_agnostic_gpt2, output_sites=["transformer.wte"])
    with poutine.trace() as tr0:
        pm(**enc)
    clean_wte = _tensor(tr0.trace.nodes["transformer.wte:out"]["value"])

    # Control: no world dim, so the stock slice is already correct.
    assert pm(**enc, logits_to_keep=1).logits.shape[-2] == 1

    acts = torch.stack([torch.zeros_like(clean_wte), clean_wte * 2.0])
    with BatchedWorldCounterfactual():
        with do(actions={"transformer.wte:out": BatchedAction(act=acts, event_dim=3)}):
            logits = pm(**enc, logits_to_keep=1).logits
        assert logits.shape[-2] == 1, (
            f"logits_to_keep=1 ignored under a world dim: kept {logits.shape[-2]} positions, "
            f"expected 1 (the slice hit a world axis instead of the sequence axis)"
        )
        worlds = [gather(logits, IndexSet(batched_interventions={w}), event_dim=3).squeeze() for w in range(3)]

    # Each world's last-position logits must match that world run on its own.
    for w, act in enumerate([None, acts[0], acts[1]]):
        ctx = contextlib.nullcontext() if act is None else do(actions={"transformer.wte:out": act})
        with ctx:
            reference = pm(**enc, logits_to_keep=1).logits.squeeze()
        torch.testing.assert_close(worlds[w], reference, atol=1e-3, rtol=1e-3)


# --------------------------------------------------------------------------- #
# 8. ln_f capture hook: permanently registered, captured value cleared per
#    call.
# --------------------------------------------------------------------------- #


def test_ln_f_hook_captured_value_cleared_after_forward(rank_agnostic_gpt2: GPT2LMHeadModel, enc) -> None:
    """The ln_f capture hook stays registered for the model's lifetime:
    per-call registration silently breaks candidate-mask gradient flow
    through a do()-nested, BatchedWorldCounterfactual-wrapped forward pass
    (see hydra/models/gpt2.py's _install_world_safe_forward docstring for
    the full invariant). The memory property this fix actually needs -- no
    stale activation tensor pinned between calls -- comes from clearing the
    *captured value*, not the hook, after each read.
    """
    gpt2 = rank_agnostic_gpt2.transformer
    assert gpt2._hydra_world_safe is True, "model must be world-safe to run this test"

    with torch.no_grad():
        _ = gpt2(**enc)

    # The hook stays installed -- that's the current, deliberate design.
    hooks = gpt2.ln_f._forward_hooks
    assert len(hooks) == 1

    # But the closure's own captured dict must be empty again after the call:
    # the hook popped its entry once read, so nothing lingers between calls.
    (hook_fn,) = hooks.values()
    captured = hook_fn.__closure__[0].cell_contents
    assert captured == {}

    # A second call confirms this holds on every call, not just the first.
    with torch.no_grad():
        _ = gpt2(**enc)
    assert captured == {}


def test_ln_f_hook_captured_tensor_is_collectable_after_call(rank_agnostic_gpt2: GPT2LMHeadModel, enc) -> None:
    """Once a forward call's own captured-then-popped ln_f_out tensor has no
    other references (the persistent hook's dict no longer holds it -- see
    test_ln_f_hook_captured_value_cleared_after_forward), it must be
    garbage-collectable. Verified via weakref, since a dead weakref is proof
    of no lingering reference anywhere, not just in the one place we checked.

    On this rank-3 (no world dim) input, ``result.last_hidden_state`` is a
    *different* Python object from the tensor the ln_f hook captured --
    ``GPT2Model.forward`` runs it through ``.view(output_shape)`` after
    ``ln_f``, and the world-safe substitution that would make them the same
    object only fires when a world dim is present (``ndim > 3``). So
    weakref-ing ``result.last_hidden_state`` would not test this hook's
    behavior at all. A probe hook registered alongside the real one captures
    the exact same object the real hook receives (forward hooks on one
    module all see the same output, since neither hook replaces it), giving
    a weakref on the tensor the fix actually needs to release.
    """
    gpt2 = rank_agnostic_gpt2.transformer
    assert gpt2._hydra_world_safe is True

    (hook_fn,) = gpt2.ln_f._forward_hooks.values()
    captured = hook_fn.__closure__[0].cell_contents

    probe: dict[str, torch.Tensor] = {}

    def _probe(_module: object, _inputs: object, out: torch.Tensor) -> None:
        probe["ln_f_out"] = out

    handle = gpt2.ln_f.register_forward_hook(_probe)
    try:
        with torch.no_grad():
            result = gpt2(**enc)
    finally:
        handle.remove()

    assert probe["ln_f_out"] is not result.last_hidden_state, (
        "probe captured the same object as last_hidden_state -- this input no longer "
        "exercises the view-aliasing path this test relies on; rewrite the weakref target"
    )
    tensor_ref = weakref.ref(probe["ln_f_out"])
    storage_ref = weakref.ref(probe["ln_f_out"].untyped_storage())
    del probe["ln_f_out"], result
    assert captured == {}  # already popped by forward() before returning
    gc.collect()

    assert tensor_ref() is None, "ln_f_out tensor still alive after call, drop, and gc.collect()."
    assert storage_ref() is None, "ln_f_out tensor's storage still alive after call, drop, and gc.collect()."


def test_world_safe_forward_correctness_unchanged(rank_agnostic_gpt2: GPT2LMHeadModel, enc) -> None:
    """World-safe forward must still correctly substitute ln_f's output as
    last_hidden_state under a world dim, with the ln_f hook permanently
    registered and its captured value cleared per call."""
    gpt2_model = rank_agnostic_gpt2.transformer
    pm = as_pyro_model(gpt2_model, output_sites=["wte", "ln_f"])

    # Clean run (rank-3 input, no world dims).
    with poutine.trace() as tr0, torch.no_grad():
        _ = pm(**enc)

    clean_wte = _tensor(tr0.trace.nodes["wte:out"]["value"])
    n_tokens = clean_wte.shape[1]

    # Under a world dim (BatchedWorldCounterfactual), the world-safe forward must
    # still correctly substitute ln_f's output as last_hidden_state.
    acts = clean_wte.unsqueeze(0).repeat(n_tokens, 1, 1, 1).clone()
    for i in range(n_tokens):
        acts[i, :, i, :] = 0.0

    with BatchedWorldCounterfactual(), torch.no_grad():
        with do(actions={"wte:out": BatchedAction(act=acts, event_dim=3)}):
            with poutine.trace() as trb:
                result_world = pm(**enc)
        readout = _tensor(trb.trace.nodes["ln_f:out"]["value"])
        # Batch axis must stay 1 (world dims prepended, not folded into batch).
        assert readout.shape[-3] == 1
        return_readout = _tensor(result_world.last_hidden_state)
        assert return_readout.shape[-3] == 1

        # Both the traced ln_f:out and the returned last_hidden_state must
        # come from the same capture (the hook fires once per forward call),
        # so they must agree exactly.
        torch.testing.assert_close(readout, return_readout)

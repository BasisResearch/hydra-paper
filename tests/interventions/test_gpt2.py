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
# Fixtures: real pretrained GPT-2, loaded (and rank-agnostic-converted) once
# per session, plus a same-xdist-group guarantee so that "once" is literal.
# --------------------------------------------------------------------------- #


@pytest.fixture(scope="session")
def tokenizer() -> GPT2TokenizerFast:
    return GPT2TokenizerFast.from_pretrained("gpt2")


@pytest.fixture(scope="session")
def stock_gpt2() -> GPT2LMHeadModel:
    model = GPT2LMHeadModel.from_pretrained("gpt2")
    model.eval()
    return model


@pytest.fixture(scope="session")
def rank_agnostic_gpt2(stock_gpt2: GPT2LMHeadModel) -> GPT2LMHeadModel:
    model = copy.deepcopy(stock_gpt2)
    make_rank_agnostic(model)
    return model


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
        with do(actions={"transformer.wte:out": BatchedAction(act=acts)}):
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


def _batched_case(use_case: str, site: str, v0: torch.Tensor, v1: torch.Tensor):
    """Return ``(actions, per_world)``; ``per_world[k]`` is world k's intervention
    value, or ``None`` for a factual / masked-out world."""
    if use_case == "sweep":  # N values, no mask
        return {site: BatchedAction(torch.stack([v0, v1]))}, [None, v0, v1]
    if use_case == "masked":  # scenario 2 masked out -> factual
        return {site: BatchedAction(torch.stack([v0, v1]), mask=torch.tensor([True, False]))}, [None, v0, None]
    if use_case == "scenarios":  # absence infers mask=False for scenario 2
        return batch_scenarios({site: v0}, {}), [None, v0, None]
    # pci: sufficiency + necessity stacked on one axis
    return {site: BatchedAction(torch.cat([v0[None], v1[None]]), mask=torch.tensor([True, True]))}, [None, v0, v1]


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
    actions, per_world = _batched_case(use_case, site, v0, v1)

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
        with do(actions={site: BatchedAction(torch.stack(tensors))}):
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

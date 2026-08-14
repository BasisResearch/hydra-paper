"""Tests for per-token-position activation sites (wrapper ``split_positions``).

Position sites slice the token axis (dim -2) one slot wide, on top of — and
nested under — the whole-matrix and head sites.  Coverage mirrors the head suite
in three layers:

  * enumeration / naming / gating (which sites exist, and default-off parity);
  * resolution errors (range, collision, unmatched key, bad label/type);
  * intervention semantics + downstream propagation and the four batched
    patterns, on ``TwoLayerModel`` with a 3-D (batch, seq, hidden) input read as
    2 heads of head_dim 2, and on ``ToyGPT`` (multi-layer, fused qkv, residual).

The nesting rule under test: positions subdivide the finest head granularity
present — each head when the site is head-split, else the whole matrix — and you
never have to patch a coarser level to patch a finer one.
"""

import contextlib
from typing import Any, cast

import pyro.poutine as poutine
import pytest
import torch
from chirho.counterfactual.handlers.counterfactual import (
    BatchedAction,
    BatchedWorldCounterfactual,
    batch_scenarios,
)
from chirho.indexed.ops import IndexSet, gather
from chirho.interventional.handlers import do

from hydra.models.toy import ToyGPT
from hydra.utils.heads import HeadSpec
from hydra.utils.wrapper import as_pyro_model

# TwoLayerModel hidden=4 read as 2 heads of head_dim 2: head0 = cols 0:2, head1 = 2:4.
TWO_HEAD = HeadSpec(n_heads=2, head_dim=2)


@pytest.fixture
def gpt() -> ToyGPT:
    torch.manual_seed(0)
    return ToyGPT(embed_dim=32, num_heads=4, num_layers=3)


@pytest.fixture
def xg() -> torch.Tensor:
    torch.manual_seed(1)
    return torch.randn(2, 5, 32)  # (batch, seq, embed)


def _sites(pm, x) -> set[str]:
    with poutine.trace() as tr:
        pm(x)
    return {s for s in tr.trace.nodes if s not in ("_INPUT", "_RETURN")}


def _traced(pm, x, actions=None):
    ctx = do(actions=actions) if actions else contextlib.nullcontext()
    with ctx, poutine.trace() as tr:
        pm(x)
    return {k: v["value"] for k, v in tr.trace.nodes.items() if k not in ("_INPUT", "_RETURN")}


# --------------------------------------------------------------------------- #
# 1. Enumeration / naming / gating
# --------------------------------------------------------------------------- #


def test_positions_default_off(gpt: ToyGPT, xg: torch.Tensor) -> None:
    # No split_positions → byte-identical site set to today (no :pos sites).
    with_pos = _sites(as_pyro_model(gpt, input_sites=["blocks.1.attn.c_proj"]), xg)
    assert not any(":pos" in s for s in with_pos)


def test_positions_nest_under_heads(gpt: ToyGPT, xg: torch.Tensor) -> None:
    site = "blocks.1.attn.c_proj:in"
    pm = as_pyro_model(gpt, input_sites=["blocks.1.attn.c_proj"], split_positions={site: {"S2": 2, "END": 4}})
    sites = _sites(pm, xg)
    # every (head, position) pair, plus the head sites and the whole-matrix site.
    for h in range(4):
        assert f"{site}:head{h}" in sites
        assert f"{site}:head{h}:posS2" in sites
        assert f"{site}:head{h}:posEND" in sites
    assert site in sites


def test_positions_whole_matrix_when_heads_off(gpt: ToyGPT, xg: torch.Tensor) -> None:
    site = "blocks.1.attn.c_proj:in"
    pm = as_pyro_model(
        gpt,
        input_sites=["blocks.1.attn.c_proj"],
        split_heads={site: None},
        split_positions={site: {"END": 4}},
    )
    tr = _traced(pm, xg)
    assert f"{site}:posEND" in tr
    assert not any(":head" in s for s in tr)
    assert tuple(tr[f"{site}:posEND"].shape) == (2, 1, 32)  # (batch, 1, full width — all heads)


def test_positions_nest_under_qkv(gpt: ToyGPT, xg: torch.Tensor) -> None:
    site = "blocks.0.attn.c_attn:out"
    pm = as_pyro_model(gpt, output_sites=["blocks.0.attn.c_attn"], split_positions={site: {"END": 4}})
    tr = _traced(pm, xg)
    for h in range(4):
        for t in "qkv":
            assert f"{site}:head{h}:{t}:posEND" in tr
    assert tuple(tr[f"{site}:head0:q:posEND"].shape) == (2, 1, 8)


def test_position_name_forms(gpt: ToyGPT, xg: torch.Tensor) -> None:
    site = "blocks.1.attn.c_proj:in"
    # int list → :pos{i}; negative kept verbatim in the name; dict → :pos{label}.
    pm = as_pyro_model(gpt, input_sites=["blocks.1.attn.c_proj"], split_positions={site: [0, -1]})
    sites = _sites(pm, xg)
    assert f"{site}:head0:pos0" in sites
    assert f"{site}:head0:pos-1" in sites


def test_positions_compose_with_head_subset(gpt: ToyGPT, xg: torch.Tensor) -> None:
    # "which heads" (split_heads subset) and "which tokens" (split_positions) compose:
    # only head 2 exists, so only head 2 gets a position site.
    site = "blocks.1.attn.c_proj:in"
    pm = as_pyro_model(
        gpt,
        input_sites=["blocks.1.attn.c_proj"],
        split_heads={site: [2]},
        split_positions={site: {"END": 4}},
    )
    pos = sorted(s for s in _sites(pm, xg) if ":pos" in s)
    assert pos == [f"{site}:head2:posEND"]


def test_position_value_shape_and_event_dim(gpt: ToyGPT, xg: torch.Tensor) -> None:
    site = "blocks.1.attn.c_proj:in"
    pm = as_pyro_model(gpt, input_sites=["blocks.1.attn.c_proj"], split_positions={site: {"END": 4}})
    with poutine.trace() as tr:
        pm(xg)
    node = tr.trace.nodes[f"{site}:head2:posEND"]
    value = node["value"]
    assert isinstance(value, torch.Tensor)
    assert tuple(value.shape) == (2, 1, 8)  # size-1 token axis kept
    assert cast(Any, node["fn"]).event_dim == 3  # same rank as the whole activation


# --------------------------------------------------------------------------- #
# 2. Resolution errors
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "spec, message",
    [
        ({"blocks.1.attn.c_proj:in": {"END": 99}}, "out of range"),
        ({"blocks.1.attn.c_proj:in": [1, -4]}, "would overlap"),  # 1 and -4%5=1 collide
        ({"blocks.1.attn.c_proj:in": {"a": 1, "b": 1}}, "would overlap"),
        ({"nope.attn.c_proj:in": [0]}, "match no hooked site"),
        ({"blocks.1.attn.c_proj:in": {"x:y": 0}}, "may not contain"),
        ({"blocks.1.attn.c_proj:in": {"a": 1.5}}, "must be an int"),
        ({"blocks.1.attn.c_proj:in": 4}, "list of token indices or a"),
    ],
)
def test_position_errors(gpt: ToyGPT, xg: torch.Tensor, spec, message) -> None:
    with pytest.raises(ValueError, match=message):
        as_pyro_model(gpt, input_sites=["blocks.1.attn.c_proj"], split_positions=spec)(xg)


# --------------------------------------------------------------------------- #
# 3. Intervention semantics
# --------------------------------------------------------------------------- #


def test_do_position_equals_whole_head_token(gpt: ToyGPT, xg: torch.Tensor) -> None:
    # Patching a position site must equal patching the whole head with a tensor
    # that differs only at that token — the exact scatter contract.
    site = "blocks.1.attn.c_proj:in"
    pm = as_pyro_model(gpt, input_sites=["blocks.1.attn.c_proj"], split_positions={site: {"END": 4}})
    clean_head2 = _traced(pm, xg)[f"{site}:head2"].clone()  # (2, 5, 8)

    repl = torch.full((2, 1, 8), 9.0)
    out_pos = _run(pm, xg, {f"{site}:head2:posEND": repl})

    whole = clean_head2.clone()
    whole[:, 4, :] = 9.0
    out_whole = _run(pm, xg, {f"{site}:head2": whole})
    torch.testing.assert_close(out_pos, out_whole)


def test_patch_position_leaves_coarser_sites_untouched(gpt: ToyGPT, xg: torch.Tensor) -> None:
    # Patching only the position site changes the output but leaves the whole and
    # head sites' sampled values untouched (they alias through, refined by the child).
    site = "blocks.1.attn.c_proj:in"
    pm = as_pyro_model(gpt, input_sites=["blocks.1.attn.c_proj"], split_positions={site: {"END": 4}})
    repl = torch.full((2, 1, 8), 9.0)
    clean = _traced(pm, xg)
    dirty = _traced(pm, xg, {f"{site}:head2:posEND": repl})

    torch.testing.assert_close(dirty[f"{site}:head2:posEND"], repl)
    torch.testing.assert_close(clean[site], dirty[site])  # whole site unchanged
    for h in range(4):
        torch.testing.assert_close(clean[f"{site}:head{h}"], dirty[f"{site}:head{h}"])  # head sites unchanged
    assert not torch.allclose(_run(pm, xg, {f"{site}:head2:posEND": repl}), gpt(xg))  # but output moved


def test_negative_index_matches_positive(gpt: ToyGPT, xg: torch.Tensor) -> None:
    site = "blocks.1.attn.c_proj:in"
    repl = torch.full((2, 1, 8), 3.0)
    pos = as_pyro_model(gpt, input_sites=["blocks.1.attn.c_proj"], split_positions={site: {"END": 4}})
    neg = as_pyro_model(gpt, input_sites=["blocks.1.attn.c_proj"], split_positions={site: [-1]})
    out_pos = _run(pos, xg, {f"{site}:head2:posEND": repl})
    out_neg = _run(neg, xg, {f"{site}:head2:pos-1": repl})
    torch.testing.assert_close(out_pos, out_neg)


def test_position_reverts_outside_context(gpt: ToyGPT, xg: torch.Tensor) -> None:
    site = "blocks.1.attn.c_proj:in"
    pm = as_pyro_model(gpt, input_sites=["blocks.1.attn.c_proj"], split_positions={site: {"END": 4}})
    base = gpt(xg)
    with do(actions={f"{site}:head2:posEND": torch.full((2, 1, 8), 5.0)}):
        pm(xg)
    torch.testing.assert_close(pm(xg), base)  # no residual mutation


def test_three_tier_compose(model, x_3d) -> None:
    # whole → head → position all patched at once: coarser applies first, finer
    # refines.  The composed activation flowing downstream is: head 0 from the
    # whole-matrix background, head 1 from its head override, token 1 of head 1
    # from the position override.
    site = "layer_a:out"
    pm = as_pyro_model(model, output_sites=["layer_a"], split_heads={site: TWO_HEAD}, split_positions={site: {"T1": 1}})
    whole = torch.full((2, 3, 4), 0.5)  # coarse: whole matrix
    head = torch.full((2, 3, 2), 0.2)  # head 1 background
    pos = torch.full((2, 1, 2), 9.0)  # head 1 at token 1
    out = _run(pm, x_3d, {site: whole, f"{site}:head1": head, f"{site}:head1:posT1": pos})

    expected = torch.empty(2, 3, 4)
    expected[..., 0:2] = 0.5  # head 0 ← whole background (unpatched at head level)
    expected[..., 2:4] = 0.2  # head 1 ← head override
    expected[:, 1, 2:4] = 9.0  # head 1, token 1 ← position override
    torch.testing.assert_close(out, model.layer_b(expected))


def test_position_patch_propagates_downstream(gpt: ToyGPT, xg: torch.Tensor) -> None:
    site = "blocks.1.attn.c_proj:in"
    pm = as_pyro_model(gpt, input_sites=["blocks.1.attn.c_proj"], split_positions={site: {"END": 4}})
    out = _run(pm, xg, {f"{site}:head2:posEND": torch.zeros(2, 1, 8)})
    assert not torch.allclose(out, gpt(xg))


def test_whole_matrix_position_patches_all_heads(gpt: ToyGPT, xg: torch.Tensor) -> None:
    # A whole-matrix position patch (heads off) equals zeroing every head at that token.
    site = "blocks.1.attn.c_proj:in"
    whole_pm = as_pyro_model(
        gpt, input_sites=["blocks.1.attn.c_proj"], split_heads={site: None}, split_positions={site: {"END": 4}}
    )
    head_pm = as_pyro_model(gpt, input_sites=["blocks.1.attn.c_proj"], split_positions={site: {"END": 4}})
    out_whole = _run(whole_pm, xg, {f"{site}:posEND": torch.zeros(2, 1, 32)})
    out_heads = _run(head_pm, xg, {f"{site}:head{h}:posEND": torch.zeros(2, 1, 8) for h in range(4)})
    torch.testing.assert_close(out_whole, out_heads)


# --------------------------------------------------------------------------- #
# 4. BatchedWorldCounterfactual patterns on position sites
# --------------------------------------------------------------------------- #


def test_bwc_position_sweep(gpt: ToyGPT, xg: torch.Tensor) -> None:
    site = "blocks.1.attn.c_proj:in"
    pm = as_pyro_model(gpt, input_sites=["blocks.1.attn.c_proj"], split_positions={site: {"END": 4}})
    sweep = torch.stack([torch.full((2, 1, 8), v) for v in (-1.0, 0.0, 1.0)])  # (3, 2, 1, 8)
    with BatchedWorldCounterfactual():
        with do(actions={f"{site}:head2:posEND": BatchedAction(act=sweep, event_dim=3)}):
            out = pm(xg)
        worlds = [gather(out, IndexSet(batched_interventions={w}), event_dim=3).squeeze() for w in range(4)]
    torch.testing.assert_close(worlds[0], gpt(xg))  # world 0 factual
    assert not torch.allclose(worlds[1], worlds[3])


def test_bwc_position_under_head_split_world(model, x_3d) -> None:
    # A position patch composes correctly even when a sibling head is world-expanded.
    site = "layer_a:out"
    pm = as_pyro_model(model, output_sites=["layer_a"], split_heads={site: TWO_HEAD}, split_positions={site: {"T0": 0}})
    with BatchedWorldCounterfactual():
        with do(
            actions={
                f"{site}:head0": BatchedAction(torch.zeros(2, 2, 3, 2), event_dim=3),  # 2 scenarios, whole head 0
                f"{site}:head1:posT0": BatchedAction(torch.ones(2, 2, 1, 2), event_dim=3),  # 2 scenarios, head1 token 0
            }
        ):
            out = pm(x_3d)
        factual = gather(out, IndexSet(batched_interventions={0}), event_dim=3).squeeze()
    torch.testing.assert_close(factual, model(x_3d))


def test_batch_scenarios_positions(gpt: ToyGPT, xg: torch.Tensor) -> None:
    site = "blocks.1.attn.c_proj:in"
    pm = as_pyro_model(gpt, input_sites=["blocks.1.attn.c_proj"], split_positions={site: {"S2": 2, "END": 4}})
    s2, end = f"{site}:head1:posS2", f"{site}:head3:posEND"
    actions = batch_scenarios(
        {s2: torch.zeros(2, 1, 8)},  # scenario 0: head1 @ S2
        {end: torch.ones(2, 1, 8)},  # scenario 1: head3 @ END
        {s2: torch.zeros(2, 1, 8), end: torch.ones(2, 1, 8)},  # scenario 2: both
    )
    with BatchedWorldCounterfactual():
        with do(actions=actions):
            out = pm(xg)
        worlds = [gather(out, IndexSet(batched_interventions={w}), event_dim=3).squeeze() for w in range(4)]
    torch.testing.assert_close(worlds[0], gpt(xg))  # world 0 factual
    for w in (1, 2, 3):
        assert not torch.allclose(worlds[w], gpt(xg))


def test_bwc_position_mask_false_passes_through(gpt: ToyGPT, xg: torch.Tensor) -> None:
    site = "blocks.1.attn.c_proj:in"
    pm = as_pyro_model(gpt, input_sites=["blocks.1.attn.c_proj"], split_positions={site: {"END": 4}})
    act = BatchedAction(torch.zeros(1, 2, 1, 8), mask=torch.tensor([False]), event_dim=3)  # one scenario, masked off
    with BatchedWorldCounterfactual():
        with do(actions={f"{site}:head2:posEND": act}):
            out = pm(xg)
        scenario = gather(out, IndexSet(batched_interventions={1}), event_dim=3).squeeze()
    torch.testing.assert_close(scenario, gpt(xg))  # masked → factual


def _run(pm, x, actions) -> torch.Tensor:
    with do(actions=actions):
        return pm(x)

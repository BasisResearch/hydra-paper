"""Tests for per-head activation sites (hydra.utils.heads + wrapper split_heads).

Replaces the SliceIntervention / BatchedSliceAction test suite: head-level
patching is now done with plain ``do()`` values or ChiRho ``BatchedAction`` on
per-head site names, so the slice-specific action classes are gone.

Three layers of coverage:
  * registry / geometry unit tests (HeadSpec, resolve_head_spec, GQA, qkv);
  * wrapper head-splitting behavior (enumeration, gating, split_heads forms);
  * intervention semantics + downstream propagation, on TwoLayerModel (via an
    explicit HeadSpec, mirroring the old slice tests: hidden=4 = 2 heads of
    head_dim=2) and on ToyGPT (multi-layer, fused qkv, residual stream).
"""

import contextlib
from unittest.mock import patch

import pyro.poutine as poutine
import pytest
import torch
import torch.nn as nn
from chirho.counterfactual.handlers.counterfactual import (
    BatchedAction,
    BatchedWorldCounterfactual,
    batch_scenarios,
)
from chirho.indexed.ops import IndexSet, gather
from chirho.interventional.handlers import do

from hydra.utils.heads import (
    ARCH_REGISTRY,
    ArchSpec,
    HeadSpec,
    ProjRole,
    register_arch,
    resolve_head_spec,
)
from hydra.utils.wrapper import as_pyro_model
from tests.wrapper.models import ToyAttention, ToyGPT, TwoLayerModel

# TwoLayerModel hidden=4 read as 2 heads of head_dim=2: head0 = cols 0:2, head1 = 2:4.
TWO_HEAD = HeadSpec(n_heads=2, head_dim=2)


def _make_two_layer() -> tuple[TwoLayerModel, torch.Tensor]:
    torch.manual_seed(0)
    model = TwoLayerModel()
    torch.manual_seed(1)
    return model, torch.randn(2, 4)


def _make_toygpt() -> tuple[ToyGPT, torch.Tensor]:
    torch.manual_seed(0)
    model = ToyGPT(embed_dim=32, num_heads=4, num_layers=3)
    torch.manual_seed(1)
    return model, torch.randn(2, 5, 32)


@pytest.fixture
def gpt() -> ToyGPT:
    torch.manual_seed(0)
    return ToyGPT(embed_dim=32, num_heads=4, num_layers=3)


@pytest.fixture
def xg() -> torch.Tensor:
    torch.manual_seed(1)
    return torch.randn(2, 5, 32)  # (batch, seq, embed)


# --------------------------------------------------------------------------- #
# 1. Registry / geometry unit tests
# --------------------------------------------------------------------------- #


def test_headspec_contiguous_column_sites() -> None:
    spec = HeadSpec(n_heads=3, head_dim=4)
    assert spec.width == 12
    assert spec.column_sites("s") == [
        ("s:head0", slice(0, 4)),
        ("s:head1", slice(4, 8)),
        ("s:head2", slice(8, 12)),
    ]


def test_headspec_qkv_column_sites() -> None:
    spec = HeadSpec(n_heads=2, head_dim=4, layout="qkv")
    assert spec.width == 24  # 3 blocks x 2 heads x 4
    sites = dict(spec.column_sites("s"))
    # head h of block q/k/v lives at block_offset + h*head_dim.
    assert sites["s:head0:q"] == slice(0, 4)
    assert sites["s:head1:q"] == slice(4, 8)
    assert sites["s:head0:k"] == slice(8, 12)
    assert sites["s:head0:v"] == slice(16, 20)


def test_headspec_column_sites_subset() -> None:
    spec = HeadSpec(n_heads=4, head_dim=2)
    names = [n for n, _ in spec.column_sites("s", heads={1, 3})]
    assert names == ["s:head1", "s:head3"]


def test_resolve_toy_attention_roles() -> None:
    attn = ToyAttention(embed_dim=32, num_heads=4)
    # c_proj input is head-separable (contiguous), its output is not.
    assert resolve_head_spec(attn, "c_proj", "in") == HeadSpec(4, 8, "contiguous")
    assert resolve_head_spec(attn, "c_proj", "out") is None
    # c_attn output is head-separable (qkv), its input is not.
    assert resolve_head_spec(attn, "c_attn", "out") == HeadSpec(4, 8, "qkv")
    assert resolve_head_spec(attn, "c_attn", "in") is None
    # Unknown projection name → not separable.
    assert resolve_head_spec(attn, "mystery", "in") is None


def test_resolve_unregistered_arch_is_none() -> None:
    assert resolve_head_spec(nn.Linear(4, 4), "c_proj", "in") is None


def test_resolve_gqa_head_counts() -> None:
    # A GQA arch: q/o use the query-head count, k/v use the (smaller) kv count.
    class GQAToyAttention(nn.Module):
        num_attention_heads = 4
        num_key_value_heads = 2
        head_dim = 8

    register_arch(
        "GQAToyAttention",
        ArchSpec(
            n_heads=lambda m: m.num_attention_heads,
            n_kv_heads=lambda m: m.num_key_value_heads,
            head_dim=lambda m: m.head_dim,
            projections={
                "q_proj": ProjRole("out", "contiguous", "q"),
                "k_proj": ProjRole("out", "contiguous", "kv"),
                "o_proj": ProjRole("in", "contiguous", "q"),
            },
        ),
    )
    m = GQAToyAttention()
    assert resolve_head_spec(m, "q_proj", "out") == HeadSpec(4, 8)  # query heads
    assert resolve_head_spec(m, "k_proj", "out") == HeadSpec(2, 8)  # fewer kv heads
    assert resolve_head_spec(m, "o_proj", "in") == HeadSpec(4, 8)


def test_resolve_head_spec_returns_none_for_incomplete_registry_lookup() -> None:
    class WeirdAttn:
        pass

    register_arch(
        "WeirdAttn",
        ArchSpec(
            n_heads=lambda m: None,
            n_kv_heads=lambda m: None,
            head_dim=lambda m: 2,
            projections={"proj": ProjRole(side="in", layout="contiguous", heads="q")},
        ),
    )
    assert resolve_head_spec(WeirdAttn(), "proj", "in") is None


def test_builtin_registry_has_gpt2_and_llama() -> None:
    assert "GPT2Attention" in ARCH_REGISTRY
    assert "LlamaAttention" in ARCH_REGISTRY
    gpt2 = ARCH_REGISTRY["GPT2Attention"]
    assert gpt2.projections["c_attn"].layout == "qkv"
    assert gpt2.projections["c_proj"].side == "in"
    llama = ARCH_REGISTRY["LlamaAttention"]
    # GQA: k/v draw on the kv-head count, q/o on the query-head count.
    assert llama.projections["k_proj"].heads == "kv"
    assert llama.projections["q_proj"].heads == "q"
    assert llama.projections["o_proj"].side == "in"


# --------------------------------------------------------------------------- #
# 2. Wrapper head-splitting behavior
# --------------------------------------------------------------------------- #


def _sites(pm, x) -> set[str]:
    with poutine.trace() as tr:
        pm(x)
    return {s for s in tr.trace.nodes if s not in ("_INPUT", "_RETURN")}


def test_head_sites_enumerated(gpt: ToyGPT, xg: torch.Tensor) -> None:
    # c_proj:in → whole + 4 contiguous heads; c_attn:out → whole + 4x{q,k,v}.
    pm = as_pyro_model(gpt, input_sites=["blocks.0.attn.c_proj"], output_sites=["blocks.0.attn.c_attn"])
    sites = _sites(pm, xg)
    assert "blocks.0.attn.c_proj:in" in sites
    assert {f"blocks.0.attn.c_proj:in:head{h}" for h in range(4)} <= sites
    assert {f"blocks.0.attn.c_attn:out:head{h}:{t}" for h in range(4) for t in "qkv"} <= sites


def test_mlp_c_proj_is_gated(gpt: ToyGPT, xg: torch.Tensor) -> None:
    # attn.c_proj splits; the identically-named mlp.c_proj has no attention
    # ancestor in the registry and must NOT split.
    pm = as_pyro_model(gpt, input_sites=["blocks.1.attn.c_proj", "blocks.1.mlp.c_proj"])
    sites = _sites(pm, xg)
    assert any("attn.c_proj:in:head" in s for s in sites)
    assert not any("mlp.c_proj:in:head" in s for s in sites)


def test_in_out_trap_c_proj_out_not_split(gpt: ToyGPT, xg: torch.Tensor) -> None:
    pm = as_pyro_model(gpt, output_sites=["blocks.0.attn.c_proj"])  # :out is mixed, not separable
    assert not any(":out:head" in s for s in _sites(pm, xg))


def test_wrong_explicit_geometry_raises(gpt: ToyGPT, xg: torch.Tensor) -> None:
    # HeadSpec width 4*16=64 != activation width 32 → raise on first forward.
    pm = as_pyro_model(
        gpt,
        input_sites=["blocks.0.attn.c_proj"],
        split_heads={"blocks.0.attn.c_proj:in": HeadSpec(4, 16)},
    )
    with pytest.raises(ValueError, match="expects last-dim width 64"):
        pm(xg)


def test_split_heads_subset(gpt: ToyGPT, xg: torch.Tensor) -> None:
    pm = as_pyro_model(gpt, input_sites=["blocks.0.attn.c_proj"], split_heads={"blocks.0.attn.c_proj:in": [1, 3]})
    heads = {s for s in _sites(pm, xg) if ":in:head" in s}
    assert heads == {"blocks.0.attn.c_proj:in:head1", "blocks.0.attn.c_proj:in:head3"}


def test_split_heads_explicit_spec_and_subset() -> None:
    torch.manual_seed(0)
    model = TwoLayerModel()
    x = torch.randn(2, 4)
    pm = as_pyro_model(model, output_sites=["layer_a"], split_heads={"layer_a:out": (TWO_HEAD, [1])})
    heads = {s for s in _sites(pm, x) if ":out:head" in s}
    assert heads == {"layer_a:out:head1"}


def test_split_heads_none_disables(gpt: ToyGPT, xg: torch.Tensor) -> None:
    pm = as_pyro_model(gpt, input_sites=["blocks.0.attn.c_proj"], split_heads={"blocks.0.attn.c_proj:in": None})
    assert not any(":in:head" in s for s in _sites(pm, xg))


def test_split_heads_unmatched_key_raises(gpt: ToyGPT, xg: torch.Tensor) -> None:
    pm = as_pyro_model(gpt, input_sites=["blocks.0.attn.c_proj"], split_heads={"blocks.0.attn.c_proj:out": [1]})
    with pytest.raises(ValueError, match="match no hooked site"):
        pm(xg)


def test_split_heads_out_of_range_index_raises(gpt: ToyGPT, xg: torch.Tensor) -> None:
    pm = as_pyro_model(gpt, input_sites=["blocks.0.attn.c_proj"], split_heads={"blocks.0.attn.c_proj:in": [99]})
    with pytest.raises(ValueError, match="c_proj:in"):
        pm(xg)


def test_split_heads_wrong_side_explicit_key_raises_in_wrapper(gpt: ToyGPT, xg: torch.Tensor) -> None:
    pm = as_pyro_model(gpt, output_sites=["blocks.0.attn.c_proj"], split_heads={"blocks.0.attn.c_proj:out": [0]})
    with pytest.raises(ValueError, match="c_proj:out"):
        pm(xg)


def test_overlapping_head_slices_raises() -> None:
    # A HeadSpec subclass whose column_sites returns overlapping slices should
    # raise at resolve time, not silently clobber the earlier patch.
    class _OverlappingSpec(HeadSpec):
        def column_sites(self, base_name, heads=None):
            return [(f"{base_name}:head0", slice(0, 3)), (f"{base_name}:head1", slice(2, 5))]

    torch.manual_seed(0)
    model = TwoLayerModel()
    x = torch.randn(2, 4)
    pm = as_pyro_model(model, output_sites=["layer_a"], split_heads={"layer_a:out": _OverlappingSpec(2, 2)})
    with pytest.raises(ValueError, match="overlapping slices"):
        pm(x)


def test_multi_head_patch_single_clone() -> None:
    # Patching N heads must produce exactly one clone of the full activation.
    # This test patches wrapper.py's module-level _clone seam and counts the calls.
    torch.manual_seed(0)
    model = TwoLayerModel()
    x = torch.randn(2, 4)
    pm = as_pyro_model(model, output_sites=["layer_a"], split_heads={"layer_a:out": TWO_HEAD})
    pm(x)  # populate _slice_tree via probe

    clone_count = 0

    def counting_clone(tensor: torch.Tensor) -> torch.Tensor:
        nonlocal clone_count
        clone_count += 1
        return tensor.clone()

    key = next(iter(pm._slice_tree))
    full = model.layer_a(x).detach()
    head0_replacement = torch.zeros(2, 2)
    head1_replacement = torch.ones(2, 2)

    with patch("hydra.utils.wrapper._clone", counting_clone):
        with poutine.condition(data={"layer_a:out:head0": head0_replacement, "layer_a:out:head1": head1_replacement}):
            result = pm._sample_tree(full, pm._slice_tree[key], full.ndim)

    assert clone_count == 1, f"expected 1 clone, got {clone_count}"
    torch.testing.assert_close(result[:, :2], head0_replacement)
    torch.testing.assert_close(result[:, 2:], head1_replacement)
    torch.testing.assert_close(full, model.layer_a(x))  # original unchanged


# --------------------------------------------------------------------------- #
# 3. Intervention semantics on TwoLayerModel (migrated from the slice suite)
# --------------------------------------------------------------------------- #


def _pm_two(model: TwoLayerModel, site: str = "layer_a:out"):
    heads = {site: TWO_HEAD}
    if site.endswith(":out"):
        return as_pyro_model(model, output_sites=["layer_a"], split_heads=heads)
    return as_pyro_model(model, input_sites=["layer_b"], split_heads=heads)


def test_do_head0_patches_columns(model: TwoLayerModel, x: torch.Tensor) -> None:
    replacement = torch.ones(2, 2)
    pm = _pm_two(model)
    with do(actions={"layer_a:out:head0": replacement}):
        out = pm(x)

    expected_a = model.layer_a(x).clone()
    expected_a[:, :2] = replacement
    torch.testing.assert_close(out, model.layer_b(expected_a))
    # head1 columns untouched.
    torch.testing.assert_close(expected_a[:, 2:], model.layer_a(x)[:, 2:])


def test_do_head_on_input_site(model: TwoLayerModel, x: torch.Tensor) -> None:
    # layer_b:in is the concatenated rep entering the projection: the o_proj:in analogue.
    replacement = torch.ones(2, 2)
    pm = as_pyro_model(model, input_sites=["layer_b"], split_heads={"layer_b:in": TWO_HEAD})
    with do(actions={"layer_b:in:head0": replacement}):
        out = pm(x)
    expected_input = model.layer_a(x).clone()
    expected_input[:, :2] = replacement
    torch.testing.assert_close(out, model.layer_b(expected_input))


def test_head_patch_reverts_outside_context(model: TwoLayerModel, x: torch.Tensor) -> None:
    pm = _pm_two(model)
    with do(actions={"layer_a:out:head0": torch.ones(2, 2)}):
        pm(x)
    torch.testing.assert_close(pm(x), model(x))


def test_bwc_head_factual_and_scenarios(model: TwoLayerModel, x: torch.Tensor) -> None:
    rep_1, rep_2 = torch.ones(2, 2), -torch.ones(2, 2)
    pm = _pm_two(model)
    with BatchedWorldCounterfactual():
        with do(actions={"layer_a:out:head0": BatchedAction(torch.stack([rep_1, rep_2]), event_dim=2)}):
            out = pm(x)
        factual = gather(out, IndexSet(batched_interventions={0}), event_dim=2).squeeze()
        s1 = gather(out, IndexSet(batched_interventions={1}), event_dim=2).squeeze()
        s2 = gather(out, IndexSet(batched_interventions={2}), event_dim=2).squeeze()

    torch.testing.assert_close(factual, model(x))
    for rep, s in [(rep_1, s1), (rep_2, s2)]:
        expected_a = model.layer_a(x).clone()
        expected_a[:, :2] = rep
        torch.testing.assert_close(s, model.layer_b(expected_a))


def test_bwc_head_mask_false_passes_through(model: TwoLayerModel, x: torch.Tensor) -> None:
    rep = torch.ones(2, 2)
    act = torch.stack([rep, torch.zeros(2, 2)])  # scenario 1 patched, scenario 2 masked out
    pm = _pm_two(model)
    with BatchedWorldCounterfactual():
        with do(actions={"layer_a:out:head0": BatchedAction(act, mask=torch.tensor([True, False]), event_dim=2)}):
            out = pm(x)
        s1 = gather(out, IndexSet(batched_interventions={1}), event_dim=2).squeeze()
        s2 = gather(out, IndexSet(batched_interventions={2}), event_dim=2).squeeze()

    expected_a = model.layer_a(x).clone()
    expected_a[:, :2] = rep
    torch.testing.assert_close(s1, model.layer_b(expected_a))
    torch.testing.assert_close(s2, model(x))  # masked → factual


def test_bwc_head_3d_activations(model: TwoLayerModel, x_3d: torch.Tensor) -> None:
    rep_1, rep_2 = torch.ones(2, 3, 2), -torch.ones(2, 3, 2)
    pm = _pm_two(model)
    with BatchedWorldCounterfactual():
        with do(actions={"layer_a:out:head0": BatchedAction(torch.stack([rep_1, rep_2]), event_dim=3)}):
            out = pm(x_3d)
        factual = gather(out, IndexSet(batched_interventions={0}), event_dim=3).squeeze()
        s1 = gather(out, IndexSet(batched_interventions={1}), event_dim=3).squeeze()

    torch.testing.assert_close(factual, model(x_3d))
    expected_a = model.layer_a(x_3d).clone()
    expected_a[..., :2] = rep_1
    torch.testing.assert_close(s1, model.layer_b(expected_a))


def test_single_scenario_batched_matches_do(model: TwoLayerModel, x: torch.Tensor) -> None:
    rep = torch.ones(2, 2)
    pm = _pm_two(model)
    with do(actions={"layer_a:out:head1": rep}):
        expected = pm(x)

    with BatchedWorldCounterfactual():
        with do(actions={"layer_a:out:head1": BatchedAction(rep.unsqueeze(0), event_dim=2)}):
            out = pm(x)
        actual = gather(out, IndexSet(batched_interventions={1}), event_dim=2).squeeze()
    torch.testing.assert_close(actual, expected)


def test_two_head_sites_share_plate(model: TwoLayerModel, x: torch.Tensor) -> None:
    # Patch head0 of layer_a AND head0 of layer_b; the layer_a patch must flow
    # into layer_b (propagation) and both share one world axis.
    rep_a1, rep_a2 = torch.ones(2, 2), -torch.ones(2, 2)
    rep_b1, rep_b2 = torch.full((2, 2), 2.0), torch.full((2, 2), -2.0)
    pm = as_pyro_model(
        model,
        output_sites=["layer_a", "layer_b"],
        split_heads={"layer_a:out": TWO_HEAD, "layer_b:out": TWO_HEAD},
    )
    with BatchedWorldCounterfactual():
        with do(
            actions={
                "layer_a:out:head0": BatchedAction(torch.stack([rep_a1, rep_a2]), event_dim=2),
                "layer_b:out:head0": BatchedAction(torch.stack([rep_b1, rep_b2]), event_dim=2),
            }
        ):
            out = pm(x)
        factual = gather(out, IndexSet(batched_interventions={0}), event_dim=2).squeeze()
        s1 = gather(out, IndexSet(batched_interventions={1}), event_dim=2).squeeze()
        s2 = gather(out, IndexSet(batched_interventions={2}), event_dim=2).squeeze()

    torch.testing.assert_close(factual, model(x))
    for rep_a, rep_b, s in [(rep_a1, rep_b1, s1), (rep_a2, rep_b2, s2)]:
        a = model.layer_a(x).clone()
        a[:, :2] = rep_a
        b = model.layer_b(a).clone()
        b[:, :2] = rep_b
        torch.testing.assert_close(s, b)


@pytest.mark.parametrize(
    "make, base_site, kw, lead, whole_width, head_dim, patched, other",
    [
        pytest.param(
            _make_two_layer,
            "layer_a:out",
            {"output_sites": ["layer_a"], "split_heads": {"layer_a:out": TWO_HEAD}},
            (2,),
            4,
            2,
            0,
            1,
            id="twolayer",
        ),
        pytest.param(
            _make_toygpt,
            "blocks.1.attn.c_proj:in",
            {"input_sites": ["blocks.1.attn.c_proj"]},
            (2, 5),
            32,
            8,
            1,
            0,
            id="toygpt",
        ),
    ],
)
def test_head_and_whole_site_compose(make, base_site, kw, lead, whole_width, head_dim, patched, other) -> None:
    # Whole-site patch is the background; the head patch overrides one slot on top.
    model, x = make()
    pm = as_pyro_model(model, **kw)
    whole = torch.randn(*lead, whole_width)
    fine = torch.zeros(*lead, head_dim)
    with do(actions={base_site: whole, f"{base_site}:head{patched}": fine}), poutine.trace() as tr:
        pm(x)
    patched_val = tr.trace.nodes[f"{base_site}:head{patched}"]["value"]
    other_val = tr.trace.nodes[f"{base_site}:head{other}"]["value"]
    torch.testing.assert_close(patched_val, fine)  # fine patch overrides its slot
    lo = other * head_dim
    torch.testing.assert_close(other_val, whole[..., lo : lo + head_dim])  # background from whole


# --------------------------------------------------------------------------- #
# 4. Downstream-propagation contract on ToyGPT
# --------------------------------------------------------------------------- #


def _trace_values(pm, xg, actions=None):
    ctx = do(actions=actions) if actions else contextlib.nullcontext()
    with ctx, poutine.trace() as tr:
        pm(xg)
    return {k: v["value"] for k, v in tr.trace.nodes.items() if k not in ("_INPUT", "_RETURN")}


def test_head_patch_propagates_downstream(gpt: ToyGPT, xg: torch.Tensor) -> None:
    # Patch block 1 head 2; assert upstream unchanged, surgical at the site,
    # and downstream + final output changed.
    sites = ["blocks.0.attn.c_proj", "blocks.1.attn.c_proj", "blocks.2.attn.c_proj"]
    pm = as_pyro_model(gpt, input_sites=sites)
    base_out = pm(xg)
    base = _trace_values(pm, xg)

    repl = torch.full((2, 5, 8), 0.0)
    with do(actions={"blocks.1.attn.c_proj:in:head2": repl}):
        out = pm(xg)
    patched = _trace_values(pm, xg, actions={"blocks.1.attn.c_proj:in:head2": repl})

    up = "blocks.0.attn.c_proj:in"
    down = "blocks.2.attn.c_proj:in"

    def head(h: int) -> str:
        return f"blocks.1.attn.c_proj:in:head{h}"

    torch.testing.assert_close(base[up], patched[up])  # upstream unchanged
    torch.testing.assert_close(patched[head(2)], repl)  # patched head slot replaced
    for h in (0, 1, 3):  # other head slots untouched
        torch.testing.assert_close(base[head(h)], patched[head(h)])
    assert not torch.allclose(base[down], patched[down])  # downstream changed
    assert not torch.allclose(base_out, out)  # final output changed


def test_qkv_head_patch_changes_output(gpt: ToyGPT, xg: torch.Tensor) -> None:
    pm = as_pyro_model(gpt, output_sites=["blocks.0.attn.c_attn"])
    base = pm(xg)
    with do(actions={"blocks.0.attn.c_attn:out:head1:q": torch.zeros(2, 5, 8)}):
        out = pm(xg)
    assert not torch.allclose(base, out)


def test_bwc_factual_recovers_downstream(gpt: ToyGPT, xg: torch.Tensor) -> None:
    # Under BWC on a head site, world 0 (factual) must match the un-intervened
    # run at every downstream site, and a scenario must differ.
    pm = as_pyro_model(gpt, input_sites=["blocks.1.attn.c_proj", "blocks.2.attn.c_proj"])
    clean = _trace_values(pm, xg)

    act = torch.randn(3, 2, 5, 8)
    down = "blocks.2.attn.c_proj:in"
    with BatchedWorldCounterfactual():
        with do(actions={"blocks.1.attn.c_proj:in:head2": BatchedAction(act, event_dim=3)}), poutine.trace() as tr:
            pm(xg)
        d = tr.trace.nodes[down]["value"]
        factual = gather(d, IndexSet(batched_interventions={0}), event_dim=3).squeeze()
        scenario = gather(d, IndexSet(batched_interventions={1}), event_dim=3).squeeze()

    torch.testing.assert_close(factual, clean[down])
    assert not torch.allclose(scenario, clean[down])


# --------------------------------------------------------------------------- #
# 5. Batched intervention use cases: full product over models
# --------------------------------------------------------------------------- #
#
# The four documented BatchedWorldCounterfactual patterns, each on a whole
# matrix and a head slice, through a pre-hook and a post-hook, on both
# TwoLayerModel and ToyGPT. The test checks each BWC world against an
# independent single-world do() run, so nothing here hand-derives
# model-specific arithmetic.

_USE_CASES = ["sweep", "masked", "scenarios", "pci"]


def _batched_case(use_case: str, site: str, v0: torch.Tensor, v1: torch.Tensor, event_dim: int):
    """Return ``(actions, per_world)`` for one use case; ``per_world[k]`` is
    world k's intervention value, or ``None`` for a factual / masked-out world."""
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


_BATCHED_CONFIGS = [
    pytest.param(_make_two_layer, "layer_a:out", (2,), 4, 2, {"output_sites": ["layer_a"]}, id="2l-whole-post"),
    pytest.param(_make_two_layer, "layer_b:in", (2,), 4, 2, {"input_sites": ["layer_b"]}, id="2l-whole-pre"),
    pytest.param(
        _make_two_layer,
        "layer_a:out:head0",
        (2,),
        2,
        2,
        {"output_sites": ["layer_a"], "split_heads": {"layer_a:out": TWO_HEAD}},
        id="2l-slice-post",
    ),
    pytest.param(
        _make_two_layer,
        "layer_b:in:head0",
        (2,),
        2,
        2,
        {"input_sites": ["layer_b"], "split_heads": {"layer_b:in": TWO_HEAD}},
        id="2l-slice-pre",
    ),
    pytest.param(
        _make_toygpt,
        "blocks.2.attn.c_proj:out",
        (2, 5),
        32,
        3,
        {"output_sites": ["blocks.2.attn.c_proj"]},
        id="gpt-whole-post",
    ),
    pytest.param(
        _make_toygpt,
        "blocks.0.mlp.c_fc:in",
        (2, 5),
        32,
        3,
        {"input_sites": ["blocks.0.mlp.c_fc"]},
        id="gpt-whole-pre",
    ),
    pytest.param(
        _make_toygpt,
        "blocks.0.attn.c_attn:out:head0:q",
        (2, 5),
        8,
        3,
        {"output_sites": ["blocks.0.attn.c_attn"]},
        id="gpt-slice-post",
    ),
    pytest.param(
        _make_toygpt,
        "blocks.1.attn.c_proj:in:head2",
        (2, 5),
        8,
        3,
        {"input_sites": ["blocks.1.attn.c_proj"]},
        id="gpt-slice-pre",
    ),
]


@pytest.mark.parametrize("make, site, lead, width, event_dim, kw", _BATCHED_CONFIGS)
@pytest.mark.parametrize("use_case", _USE_CASES)
def test_batched_use_cases(make, site, lead, width, event_dim, kw, use_case) -> None:
    model, x = make()
    pm = as_pyro_model(model, **kw)
    torch.manual_seed(7)
    v0, v1 = torch.randn(*lead, width), torch.randn(*lead, width)
    actions, per_world = _batched_case(use_case, site, v0, v1, event_dim)

    def reference(value):
        if value is None:
            return model(x)
        with do(actions={site: value}):
            return pm(x)

    refs = [reference(v) for v in per_world]

    with BatchedWorldCounterfactual():
        with do(actions=actions):
            out = pm(x)
        for w, ref in enumerate(refs):
            got = gather(out, IndexSet(batched_interventions={w}), event_dim=event_dim).squeeze()
            torch.testing.assert_close(got, ref, msg=f"world {w} ({use_case}, {site})")

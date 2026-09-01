"""Tests for do() interventions through HookedModel.

Uses small synthetic PyTorch models only, with no HuggingFace dependency.
"""

from collections.abc import Callable

import pyro.poutine as poutine
import pytest
import torch
import torch.nn as nn
from chirho.counterfactual.handlers.counterfactual import BatchedAction, BatchedWorldCounterfactual
from chirho.indexed.ops import IndexSet, gather
from chirho.interventional.handlers import do

from hydra.utils.heads import HeadSpec
from hydra.utils.wrapper import as_pyro_model
from tests.wrapper.models import FakeUnsafeModel, TwoLayerModel

# hidden=4 read as 2 heads of head_dim=2 for the per-head intervention cases.
_TWO_HEAD = HeadSpec(n_heads=2, head_dim=2)


def test_do_on_head_site(model: TwoLayerModel, x: torch.Tensor) -> None:
    # Patching one head site replaces only its columns and propagates through layer_b.
    pm = as_pyro_model(model, output_sites=["layer_a"], split_heads={"layer_a:out": _TWO_HEAD})
    rep = torch.ones(2, 2)
    with do(actions={"layer_a:out:head0": rep}):
        out = pm(x)
    expected = model.layer_a(x).clone()
    expected[:, :2] = rep
    torch.testing.assert_close(out, model.layer_b(expected))


def test_batched_world_counterfactual_on_head_site(model: TwoLayerModel, x: torch.Tensor) -> None:
    pm = as_pyro_model(model, output_sites=["layer_a"], split_heads={"layer_a:out": _TWO_HEAD})
    rep_1, rep_2 = torch.ones(2, 2), -torch.ones(2, 2)
    with BatchedWorldCounterfactual():
        with do(actions={"layer_a:out:head0": BatchedAction(torch.stack([rep_1, rep_2]), event_dim=2)}):
            out = pm(x)
        factual = gather(out, IndexSet(batched_interventions={0}), event_dim=2).squeeze()
        world_1 = gather(out, IndexSet(batched_interventions={1}), event_dim=2).squeeze()

    torch.testing.assert_close(factual, model(x))
    expected = model.layer_a(x).clone()
    expected[:, :2] = rep_1
    torch.testing.assert_close(world_1, model.layer_b(expected))


# On TwoLayerModel (layer_b(layer_a(x))) the tensor layer_a produces is exactly
# the tensor layer_b consumes, so "layer_a:out" (post-hook) and "layer_b:in"
# (pre-hook) name the same wire.  Intervening on either with a replacement r
# yields the same output, model.layer_b(r), so every test on this wire runs
# identically for both hook types.  Parametrizing over WIRE gives the pre-hook
# path the same do()/BWC/autograd coverage as the post-hook path.
WIRE = [
    pytest.param({"output_sites": ["layer_a"]}, "layer_a:out", id="post"),
    pytest.param({"input_sites": ["layer_b"]}, "layer_b:in", id="pre"),
]


@pytest.mark.parametrize("hook_kwargs, site", WIRE)
def test_do_with_factual_value_is_noop(model: TwoLayerModel, x: torch.Tensor, hook_kwargs: dict, site: str) -> None:
    pm = as_pyro_model(model, **hook_kwargs)
    # The value is cloned so it has a different data_ptr, exercising reconstruct_fn.
    # Identical values should still match the clean model's output.
    factual = model.layer_a(x).detach().clone()

    with do(actions={site: factual}):
        out = pm(x)

    torch.testing.assert_close(out, model(x))


@pytest.mark.parametrize("hook_kwargs, site", WIRE)
def test_do_replaces_activation_and_propagates(
    model: TwoLayerModel, x: torch.Tensor, hook_kwargs: dict, site: str
) -> None:
    pm = as_pyro_model(model, **hook_kwargs)
    replacement = torch.zeros_like(model.layer_a(x))

    with do(actions={site: replacement}):
        out = pm(x)

    # Replacement flows through layer_b, so the output must equal layer_b(replacement).
    torch.testing.assert_close(out, model.layer_b(replacement))
    assert not torch.allclose(out, model(x))


@pytest.mark.parametrize("hook_kwargs, site", WIRE)
def test_do_reverts_outside_context(model: TwoLayerModel, x: torch.Tensor, hook_kwargs: dict, site: str) -> None:
    pm = as_pyro_model(model, **hook_kwargs)
    replacement = torch.zeros_like(model.layer_a(x))

    with do(actions={site: replacement}):
        pm(x)

    torch.testing.assert_close(pm(x), model(x))


def test_do_two_sites_single_handler(model: TwoLayerModel, x: torch.Tensor) -> None:
    pm = as_pyro_model(model, output_sites=["layer_a", "layer_b"])
    rep_a = torch.zeros(x.shape)
    rep_b = torch.ones(x.shape)

    with do(actions={"layer_a:out": rep_a, "layer_b:out": rep_b}):
        out = pm(x)

    # layer_b intervention is last; its replacement becomes the model output directly.
    torch.testing.assert_close(out, rep_b)


def test_do_nested_equals_combined(model: TwoLayerModel, x: torch.Tensor) -> None:
    pm = as_pyro_model(model, output_sites=["layer_a", "layer_b"])
    rep_a = torch.zeros(x.shape)
    rep_b = torch.ones(x.shape)

    with do(actions={"layer_a:out": rep_a}):
        with do(actions={"layer_b:out": rep_b}):
            out_a_outer = pm(x)

    with do(actions={"layer_b:out": rep_b}):
        with do(actions={"layer_a:out": rep_a}):
            out_b_outer = pm(x)

    with do(actions={"layer_a:out": rep_a, "layer_b:out": rep_b}):
        out_combined = pm(x)

    torch.testing.assert_close(out_a_outer, out_combined)
    torch.testing.assert_close(out_b_outer, out_combined)


def test_do_on_tuple_output(x: torch.Tensor) -> None:
    class AttnLayer(nn.Module):
        """Returns (hidden_state, kv_cache), mimicking GPT-2 attention."""

        def forward(self, inp: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            return inp * 2.0, inp * 3.0

    class Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.attn = AttnLayer()
            self.proj = nn.Linear(4, 4)

        def forward(self, inp: torch.Tensor) -> torch.Tensor:
            hidden, _cache = self.attn(inp)
            return self.proj(hidden)

    torch.manual_seed(0)
    model = Model()
    replacement = torch.zeros_like(x)
    pm = as_pyro_model(model, output_sites=["attn"])

    with do(actions={"attn:out": replacement}):
        out = pm(x)

    # attn site is the hidden state (tuple[0]); replacement flows into proj.
    torch.testing.assert_close(out, model.proj(replacement))


def test_do_on_residual_model(x: torch.Tensor) -> None:
    class ResidualModel(nn.Module):
        """Two-layer block with skip connections, mimicking a transformer block."""

        def __init__(self) -> None:
            super().__init__()
            self.attn = nn.Linear(4, 4)
            self.ff = nn.Linear(4, 4)

        def forward(self, inp: torch.Tensor) -> torch.Tensor:
            inp = inp + self.attn(inp)
            inp = inp + self.ff(inp)
            return inp

    torch.manual_seed(0)
    model = ResidualModel()
    pm = as_pyro_model(model, output_sites=["attn"])
    replacement = torch.zeros_like(x)

    with do(actions={"attn:out": replacement}):
        out = pm(x)

    # Hook replaces attn output; residual sum becomes x + replacement = x.
    # ff then receives x and the second residual adds its output.
    after_attn = x + replacement
    torch.testing.assert_close(out, after_attn + model.ff(after_attn))


def test_do_mixed_pre_and_post(model: TwoLayerModel, x: torch.Tensor) -> None:
    pm = as_pyro_model(model, output_sites=["layer_a"], input_sites=["layer_b"])
    out_replacement = torch.ones_like(model.layer_a(x))
    in_replacement = torch.zeros_like(model.layer_a(x))

    with do(actions={"layer_a:out": out_replacement, "layer_b:in": in_replacement}):
        out = pm(x)

    # layer_b:in replacement overrides what layer_a produced; layer_b sees in_replacement.
    torch.testing.assert_close(out, model.layer_b(in_replacement))


def test_do_pre_hook_on_residual_model(x: torch.Tensor) -> None:
    class ResidualModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.attn = nn.Linear(4, 4)
            self.ff = nn.Linear(4, 4)

        def forward(self, inp: torch.Tensor) -> torch.Tensor:
            inp = inp + self.attn(inp)
            inp = inp + self.ff(inp)
            return inp

    torch.manual_seed(0)
    model = ResidualModel()
    pm = as_pyro_model(model, input_sites=["ff"])
    replacement = torch.zeros_like(x)

    with do(actions={"ff:in": replacement}):
        out = pm(x)

    # ff receives replacement as its input; the residual stream already holds
    # x + attn(x) at that point, since the hook overrides only what ff sees.
    after_attn = x + model.attn(x)
    torch.testing.assert_close(out, after_attn + model.ff(replacement))


def test_do_pre_hook_preserves_extra_args() -> None:
    torch.manual_seed(0)

    class CrossAttnModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.attn = nn.MultiheadAttention(4, 1, batch_first=True)

        def forward(self, query: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
            out, _ = self.attn(query, context, context)
            return out

    model = CrossAttnModel()
    query = torch.randn(2, 3, 4)
    context = torch.randn(2, 5, 4)
    replacement = torch.zeros(2, 3, 4)

    pm = as_pyro_model(model, input_sites=["attn"])
    with do(actions={"attn:in": replacement}):
        out = pm(query, context)

    # replacement substitutes for query; key and value (context) pass through unchanged
    torch.testing.assert_close(out, model.attn(replacement, context, context)[0])


def test_do_pre_hook_input_passed_as_kwarg() -> None:
    # HuggingFace transformer blocks call submodules with the primary input as a
    # keyword (block(hidden_states=..., attention_mask=...)).  A plain pre-hook
    # never sees keyword args, so the wrapper registers with with_kwargs=True and
    # locates the tensor in kwargs.  attention_mask affects the output, so if the
    # wrapper dropped it the reconstructed result would diverge.
    torch.manual_seed(0)

    class MaskedLayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(4, 4)

        def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
            return self.lin(hidden_states) * attention_mask

    class Parent(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.block = MaskedLayer()

        def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
            return self.block(hidden_states=x, attention_mask=mask)

    model = Parent()
    x = torch.randn(2, 4)
    mask = torch.tensor([[1.0, 0.0, 1.0, 1.0], [1.0, 1.0, 0.0, 1.0]])
    replacement = torch.zeros(2, 4)

    pm = as_pyro_model(model, input_sites=["block"])

    # Trace: the input site captures the tensor even though it arrived as a kwarg.
    with poutine.trace() as tr:
        pm(x, mask)
    torch.testing.assert_close(tr.trace.nodes["block:in"]["value"], x)

    with do(actions={"block:in": replacement}):
        out = pm(x, mask)

    # replacement substitutes for hidden_states; attention_mask passes through unchanged.
    torch.testing.assert_close(out, model.block(hidden_states=replacement, attention_mask=mask))
    # The specific mask survived: swapping in a different mask changes the result,
    # confirming the passthrough forwards the real kwarg unchanged.
    assert not torch.allclose(out, model.block(hidden_states=replacement, attention_mask=torch.ones_like(mask)))


def test_do_pre_hook_positional_input_with_extra_kwargs() -> None:
    # Mixed call: primary input positional, secondary input by keyword.  The
    # positional branch must still fire and the kwarg must pass through.
    torch.manual_seed(0)

    class MaskedLayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(4, 4)

        def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
            return self.lin(hidden_states) * attention_mask

    class Parent(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.block = MaskedLayer()

        def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
            return self.block(x, attention_mask=mask)

    model = Parent()
    x = torch.randn(2, 4)
    mask = torch.tensor([[1.0, 0.0, 1.0, 1.0], [1.0, 1.0, 0.0, 1.0]])
    replacement = torch.zeros(2, 4)

    pm = as_pyro_model(model, input_sites=["block"])
    with do(actions={"block:in": replacement}):
        out = pm(x, mask)

    torch.testing.assert_close(out, model.block(replacement, attention_mask=mask))


@pytest.mark.parametrize("hook_kwargs, site", WIRE)
def test_batched_world_counterfactual(model: TwoLayerModel, x: torch.Tensor, hook_kwargs: dict, site: str) -> None:
    pm = as_pyro_model(model, **hook_kwargs)
    rep_1 = torch.zeros_like(model.layer_a(x))
    rep_2 = torch.ones_like(model.layer_a(x))

    # event_dim is the number of data dimensions in the activation tensor;
    # gather must happen inside the context while world dimensions are live.
    event_dim = x.ndim
    actions = {
        site: BatchedAction(torch.stack([rep_1, rep_2]), event_dim=event_dim),
    }

    with BatchedWorldCounterfactual():
        with do(actions=actions):
            out = pm(x)
        factual = gather(out, IndexSet(batched_interventions={0}), event_dim=event_dim).squeeze()
        world_1 = gather(out, IndexSet(batched_interventions={1}), event_dim=event_dim).squeeze()
        world_2 = gather(out, IndexSet(batched_interventions={2}), event_dim=event_dim).squeeze()

    torch.testing.assert_close(factual, model(x))
    torch.testing.assert_close(world_1, model.layer_b(rep_1))
    torch.testing.assert_close(world_2, model.layer_b(rep_2))


def test_batched_world_counterfactual_two_sites(model: TwoLayerModel, x: torch.Tensor) -> None:
    pm = as_pyro_model(model, output_sites=["layer_a", "layer_b"])
    layer_a_out = model.layer_a(x)
    layer_b_out = model.layer_b(layer_a_out)
    rep_a1, rep_a2 = torch.zeros_like(layer_a_out), torch.ones_like(layer_a_out)
    rep_b1, rep_b2 = torch.ones_like(layer_b_out), torch.zeros_like(layer_b_out)

    event_dim = x.ndim
    actions = {
        "layer_a:out": BatchedAction(torch.stack([rep_a1, rep_a2]), event_dim=event_dim),
        "layer_b:out": BatchedAction(torch.stack([rep_b1, rep_b2]), event_dim=event_dim),
    }

    with BatchedWorldCounterfactual():
        with do(actions=actions):
            out = pm(x)
        factual = gather(out, IndexSet(batched_interventions={0}), event_dim=event_dim).squeeze()
        world_1 = gather(out, IndexSet(batched_interventions={1}), event_dim=event_dim).squeeze()
        world_2 = gather(out, IndexSet(batched_interventions={2}), event_dim=event_dim).squeeze()

    torch.testing.assert_close(factual, model(x))
    # layer_b replacement is last in the forward pass; it becomes the output directly.
    torch.testing.assert_close(world_1, rep_b1)
    torch.testing.assert_close(world_2, rep_b2)


def test_batched_world_counterfactual_heterogeneous_mask(model: TwoLayerModel, x: torch.Tensor) -> None:
    # Scenario 1 intervenes on layer_a only; scenario 2 intervenes on layer_b only.
    # This is the PCI-style pattern (chirho PR #606, use cases 2/4): each scenario
    # masks a different subset of sites, and a masked-out site must propagate the
    # *upstream-intervened* value within that scenario, not the global factual.
    pm = as_pyro_model(model, output_sites=["layer_a", "layer_b"])
    layer_a_out = model.layer_a(x)
    layer_b_out = model.layer_b(layer_a_out)
    rep_a1 = torch.zeros_like(layer_a_out)
    rep_b2 = torch.ones_like(layer_b_out)

    event_dim = x.ndim
    actions = {
        "layer_a:out": BatchedAction(
            act=torch.stack([rep_a1, torch.zeros_like(layer_a_out)]),
            mask=torch.tensor([True, False]),
            event_dim=event_dim,
        ),
        "layer_b:out": BatchedAction(
            act=torch.stack([torch.zeros_like(layer_b_out), rep_b2]),
            mask=torch.tensor([False, True]),
            event_dim=event_dim,
        ),
    }

    with BatchedWorldCounterfactual():
        with do(actions=actions):
            out = pm(x)
        factual = gather(out, IndexSet(batched_interventions={0}), event_dim=event_dim).squeeze()
        world_1 = gather(out, IndexSet(batched_interventions={1}), event_dim=event_dim).squeeze()
        world_2 = gather(out, IndexSet(batched_interventions={2}), event_dim=event_dim).squeeze()

    torch.testing.assert_close(factual, model(x))
    # World 1: layer_a pinned to rep_a1; layer_b is unmasked here, so it inherits
    # that intervened value directly.
    torch.testing.assert_close(world_1, model.layer_b(rep_a1))
    # World 2: layer_a unmasked (factual) feeds into layer_b, but layer_b is
    # pinned to rep_b2 directly, overriding whatever layer_a produced.
    torch.testing.assert_close(world_2, rep_b2)


def test_probe_failure_warns_and_still_runs(x: torch.Tensor) -> None:
    # A fake-unsafe model (.item()) makes the FakeTensor probe raise.  The wrapper
    # must not swallow that silently: it warns and falls back to lazy event_dim.
    model = FakeUnsafeModel()
    pm = as_pyro_model(model, output_sites=["layer_a", "layer_b"])
    with pytest.warns(RuntimeWarning, match="did not capture event_dim"):
        out = pm(x)
    # With no counterfactual active, the lazy fallback is still correct.
    torch.testing.assert_close(out, model(x))


def test_probe_failure_is_visible_under_counterfactual(x: torch.Tensor) -> None:
    # The dangerous path: the probe is skipped, then an intervention world-expands
    # the activation before it reaches a downstream site.  Left unchecked, that
    # failure would corrupt the result with no sign of it; this test only checks
    # that the probe failure surfaces as a warning instead (see wrapper.py probe
    # block).  The event_dim itself doesn't get fixed here.
    model = FakeUnsafeModel()
    pm = as_pyro_model(model, output_sites=["layer_a", "layer_b"])
    a_out = model.layer_a(x)
    actions = {"layer_a:out": BatchedAction(torch.stack([torch.zeros_like(a_out)]), event_dim=a_out.ndim)}
    with pytest.warns(RuntimeWarning, match="counterfactual"):
        with BatchedWorldCounterfactual():
            with do(actions=actions):
                pm(x)


@pytest.mark.parametrize(
    "hook_kwargs, hook_type",
    [
        pytest.param({"output_sites": ["layer_a", "layer_b"]}, "out", id="post"),
        pytest.param({"input_sites": ["layer_a", "layer_b"]}, "in", id="pre"),
    ],
)
def test_probe_caches_native_event_dim(
    model: TwoLayerModel, x: torch.Tensor, hook_kwargs: dict, hook_type: str
) -> None:
    # The probe exists to cache each site's *native* event_dim (activation ndim
    # before any world-expansion).  Assert that directly, for both hook types.
    from hydra.utils.wrapper import _parse_site

    pm = as_pyro_model(model, **hook_kwargs)
    pm(x)  # first call runs the probe
    key_to_name = {(id(mod), _parse_site(name)[1]): name for name, mod in pm._sites}
    cached = {key_to_name[k]: entry[2] for k, entry in pm._hook_cache.items()}
    assert cached == {f"layer_a:{hook_type}": x.ndim, f"layer_b:{hook_type}": x.ndim}


@pytest.mark.parametrize(
    "hook_kwargs, intervene_site, downstream_site, transform, factual_base",
    [
        pytest.param(
            {"output_sites": ["layer_a", "layer_b"]},
            "layer_a:out",
            "layer_b:out",
            lambda m, t: m.layer_b(t),
            lambda m, x: m.layer_a(x),
            id="post",
        ),
        pytest.param(
            {"input_sites": ["layer_a", "layer_b"]},
            "layer_a:in",
            "layer_b:in",
            lambda m, t: m.layer_a(t),
            lambda m, x: x,
            id="pre",
        ),
    ],
)
def test_downstream_site_reuses_world_axis(
    model: TwoLayerModel,
    x: torch.Tensor,
    hook_kwargs: dict,
    intervene_site: str,
    downstream_site: str,
    transform: Callable,
    factual_base: Callable,
) -> None:
    # Intervene only on the upstream site.  The downstream hooked site must reuse
    # the single world axis, so each gathered world matches an independent run.
    # A wrong cached event_dim on the downstream site (the probe-failure path)
    # would break this invariant, for either hook type.
    pm = as_pyro_model(model, **hook_kwargs)
    a_out = model.layer_a(x)
    rep_1, rep_2 = torch.zeros_like(a_out), torch.ones_like(a_out)
    event_dim = x.ndim
    actions = {intervene_site: BatchedAction(torch.stack([rep_1, rep_2]), event_dim=event_dim)}

    with BatchedWorldCounterfactual():
        with do(actions=actions):
            with poutine.trace() as tr:
                pm(x)
        down = tr.trace.nodes[downstream_site]["value"]
        factual = gather(down, IndexSet(batched_interventions={0}), event_dim=event_dim).squeeze()
        world_1 = gather(down, IndexSet(batched_interventions={1}), event_dim=event_dim).squeeze()
        world_2 = gather(down, IndexSet(batched_interventions={2}), event_dim=event_dim).squeeze()

    torch.testing.assert_close(factual, transform(model, factual_base(model, x)))
    torch.testing.assert_close(world_1, transform(model, rep_1))
    torch.testing.assert_close(world_2, transform(model, rep_2))


# --- autograd through Delta sites and interventions -------------------------


@pytest.mark.parametrize("hook_kwargs, site", WIRE)
def test_grad_flows_without_intervention(model: TwoLayerModel, x: torch.Tensor, hook_kwargs: dict, site: str) -> None:
    model.zero_grad()
    as_pyro_model(model, **hook_kwargs)(x).sum().backward()
    assert model.layer_a.weight.grad is not None
    assert model.layer_b.weight.grad is not None
    assert model.layer_a.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("hook_kwargs, site", WIRE)
def test_do_detached_constant_cuts_upstream_grad(
    model: TwoLayerModel, x: torch.Tensor, hook_kwargs: dict, site: str
) -> None:
    model.zero_grad()
    const = torch.zeros_like(model.layer_a(x))  # detached, no grad history
    with do(actions={site: const}):
        as_pyro_model(model, **hook_kwargs)(x).sum().backward()
    # do() overwrites the wire value into layer_b with a detached constant, so
    # layer_a's parameters no longer reach the loss.
    assert model.layer_a.weight.grad is None
    # layer_b is downstream of the replacement, so it still learns.
    assert model.layer_b.weight.grad is not None


@pytest.mark.parametrize("hook_kwargs, site", WIRE)
def test_do_graph_connected_replacement_differentiates(
    model: TwoLayerModel, x: torch.Tensor, hook_kwargs: dict, site: str
) -> None:
    z = torch.randn_like(model.layer_a(x)).requires_grad_(True)
    with do(actions={site: z * 3.0}):
        as_pyro_model(model, **hook_kwargs)(x).sum().backward()
    # Gradient flows through the intervention to the replacement's input.
    assert z.grad is not None
    assert z.grad.abs().sum() > 0


@pytest.mark.parametrize("hook_kwargs, site", WIRE)
def test_grad_flows_through_masked_batched_action(
    model: TwoLayerModel, x: torch.Tensor, hook_kwargs: dict, site: str
) -> None:
    # PCI-style gradient-based search needs autograd to work through a masked,
    # graph-connected BatchedAction: scenario 1 intervenes with a replacement
    # depending on a leaf tensor z; scenario 2 is masked out (factual wire).
    model.zero_grad()
    a_out = model.layer_a(x)
    z = torch.randn_like(a_out).requires_grad_(True)

    actions = {
        site: BatchedAction(
            act=torch.stack([z * 3.0, torch.zeros_like(a_out)]),
            mask=torch.tensor([True, False]),
            event_dim=a_out.ndim,
        ),
    }

    with BatchedWorldCounterfactual():
        with do(actions=actions):
            out = as_pyro_model(model, **hook_kwargs)(x)
        out.sum().backward()

    # World 1's intervention is graph-connected, so grad reaches z.
    assert z.grad is not None
    assert z.grad.abs().sum() > 0
    # Worlds 0 (factual) and 2 (masked out) still run layer_a for real, so its
    # parameters keep learning; layer_b is never intervened, so it always does.
    assert model.layer_a.weight.grad is not None
    assert model.layer_a.weight.grad.abs().sum() > 0
    assert model.layer_b.weight.grad is not None
    assert model.layer_b.weight.grad.abs().sum() > 0

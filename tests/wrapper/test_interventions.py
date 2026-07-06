"""Tests for do() interventions through HookedModel.

Uses small synthetic PyTorch models only — no HuggingFace dependencies.
"""

import pyro.poutine as poutine
import pytest
import torch
import torch.nn as nn
from chirho.counterfactual.handlers.counterfactual import BatchedAction, BatchedWorldCounterfactual
from chirho.indexed.ops import IndexSet, gather
from chirho.interventional.handlers import do

from hydra.utils.wrapper import as_pyro_model
from tests.wrapper.models import FakeUnsafeModel, TwoLayerModel


def test_do_with_factual_value_is_noop(model: TwoLayerModel, x: torch.Tensor) -> None:
    pm = as_pyro_model(model, sites=["layer_a"])
    # Capture the actual layer_a output on a clean run.
    factual = model.layer_a(x).detach().clone()

    # factual is a clone (different data_ptr), so reconstruct_fn is called, but
    # the values are identical so the output must match the unpatched model.
    with do(actions={"layer_a": factual}):
        out = pm(x)

    torch.testing.assert_close(out, model(x))


def test_do_replaces_activation_and_propagates(model: TwoLayerModel, x: torch.Tensor) -> None:
    pm = as_pyro_model(model, sites=["layer_a"])
    replacement = torch.zeros_like(model.layer_a(x))

    with do(actions={"layer_a": replacement}):
        out = pm(x)

    # Replacement flows through layer_b; output must match layer_b(replacement), not model(x).
    torch.testing.assert_close(out, model.layer_b(replacement))
    assert not torch.allclose(out, model(x))


def test_do_reverts_outside_context(model: TwoLayerModel, x: torch.Tensor) -> None:
    pm = as_pyro_model(model, sites=["layer_a"])
    replacement = torch.zeros_like(model.layer_a(x))

    with do(actions={"layer_a": replacement}):
        pm(x)

    torch.testing.assert_close(pm(x), model(x))


def test_do_two_sites_single_handler(model: TwoLayerModel, x: torch.Tensor) -> None:
    pm = as_pyro_model(model, sites=["layer_a", "layer_b"])
    rep_a = torch.zeros(x.shape)
    rep_b = torch.ones(x.shape)

    with do(actions={"layer_a": rep_a, "layer_b": rep_b}):
        out = pm(x)

    # layer_b intervention is last; its replacement becomes the model output directly.
    torch.testing.assert_close(out, rep_b)


def test_do_nested_equals_combined(model: TwoLayerModel, x: torch.Tensor) -> None:
    pm = as_pyro_model(model, sites=["layer_a", "layer_b"])
    rep_a = torch.zeros(x.shape)
    rep_b = torch.ones(x.shape)

    with do(actions={"layer_a": rep_a}):
        with do(actions={"layer_b": rep_b}):
            out_a_outer = pm(x)

    with do(actions={"layer_b": rep_b}):
        with do(actions={"layer_a": rep_a}):
            out_b_outer = pm(x)

    with do(actions={"layer_a": rep_a, "layer_b": rep_b}):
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
    pm = as_pyro_model(model, sites=["attn"])

    with do(actions={"attn": replacement}):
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
    pm = as_pyro_model(model, sites=["attn"])
    replacement = torch.zeros_like(x)

    with do(actions={"attn": replacement}):
        out = pm(x)

    # Hook replaces attn output; residual sum becomes x + replacement = x.
    # ff then receives x and the second residual adds its output.
    after_attn = x + replacement
    torch.testing.assert_close(out, after_attn + model.ff(after_attn))


def test_batched_world_counterfactual(model: TwoLayerModel, x: torch.Tensor) -> None:
    pm = as_pyro_model(model, sites=["layer_a"])
    rep_1 = torch.zeros_like(model.layer_a(x))
    rep_2 = torch.ones_like(model.layer_a(x))

    actions = {
        "layer_a": BatchedAction(torch.stack([rep_1, rep_2])),
    }

    # event_dim is the number of data dimensions in the activation tensor;
    # gather must happen inside the context while world dimensions are live.
    event_dim = x.ndim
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
    pm = as_pyro_model(model, sites=["layer_a", "layer_b"])
    layer_a_out = model.layer_a(x)
    layer_b_out = model.layer_b(layer_a_out)
    rep_a1, rep_a2 = torch.zeros_like(layer_a_out), torch.ones_like(layer_a_out)
    rep_b1, rep_b2 = torch.ones_like(layer_b_out), torch.zeros_like(layer_b_out)

    actions = {
        "layer_a": BatchedAction(torch.stack([rep_a1, rep_a2])),
        "layer_b": BatchedAction(torch.stack([rep_b1, rep_b2])),
    }

    event_dim = x.ndim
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
    pm = as_pyro_model(model, sites=["layer_a", "layer_b"])
    layer_a_out = model.layer_a(x)
    layer_b_out = model.layer_b(layer_a_out)
    rep_a1 = torch.zeros_like(layer_a_out)
    rep_b2 = torch.ones_like(layer_b_out)

    actions = {
        "layer_a": BatchedAction(
            act=torch.stack([rep_a1, torch.zeros_like(layer_a_out)]),
            mask=torch.tensor([True, False]),
        ),
        "layer_b": BatchedAction(
            act=torch.stack([torch.zeros_like(layer_b_out), rep_b2]),
            mask=torch.tensor([False, True]),
        ),
    }

    event_dim = x.ndim
    with BatchedWorldCounterfactual():
        with do(actions=actions):
            out = pm(x)
        factual = gather(out, IndexSet(batched_interventions={0}), event_dim=event_dim).squeeze()
        world_1 = gather(out, IndexSet(batched_interventions={1}), event_dim=event_dim).squeeze()
        world_2 = gather(out, IndexSet(batched_interventions={2}), event_dim=event_dim).squeeze()

    torch.testing.assert_close(factual, model(x))
    # World 1: layer_a pinned to rep_a1; layer_b unmasked here, so it propagates
    # the intervened layer_a value rather than the factual one.
    torch.testing.assert_close(world_1, model.layer_b(rep_a1))
    # World 2: layer_a unmasked (factual) feeds into layer_b, but layer_b is
    # pinned to rep_b2 directly, overriding whatever layer_a produced.
    torch.testing.assert_close(world_2, rep_b2)


def test_probe_failure_warns_and_still_runs(x: torch.Tensor) -> None:
    # A fake-unsafe model (.item()) makes the FakeTensor probe raise.  The wrapper
    # must not swallow that silently: it warns and falls back to lazy event_dim.
    model = FakeUnsafeModel()
    pm = as_pyro_model(model, sites=["layer_a", "layer_b"])
    with pytest.warns(RuntimeWarning, match="did not capture event_dim"):
        out = pm(x)
    # With no counterfactual active, the lazy fallback is still correct.
    torch.testing.assert_close(out, model(x))


def test_probe_failure_is_visible_under_counterfactual(x: torch.Tensor) -> None:
    # The dangerous path: probe skipped, then an intervention world-expands the
    # activation reaching a downstream site.  We do not fix the event_dim here,
    # but the probe failure is surfaced as a warning rather than silently
    # corrupting the result (see wrapper.py probe block / P0-2).
    model = FakeUnsafeModel()
    pm = as_pyro_model(model, sites=["layer_a", "layer_b"])
    a_out = model.layer_a(x)
    actions = {"layer_a": BatchedAction(torch.stack([torch.zeros_like(a_out)]))}
    with pytest.warns(RuntimeWarning, match="counterfactual"):
        with BatchedWorldCounterfactual():
            with do(actions=actions):
                pm(x)


# --- item 4: the FakeTensor probe's core invariant -------------------------


def test_probe_caches_native_event_dim(model: TwoLayerModel, x: torch.Tensor) -> None:
    # The probe exists to cache each site's *native* event_dim (activation ndim
    # before any world-expansion).  Assert that directly.
    pm = as_pyro_model(model, sites=["layer_a", "layer_b"])
    pm(x)  # first call runs the probe
    names = {id(mod): name for name, mod in pm._sites}
    cached = {names[mod_id]: entry[2] for mod_id, entry in pm._output_fns.items()}
    assert cached == {"layer_a": x.ndim, "layer_b": x.ndim}


def test_downstream_site_reuses_world_axis(model: TwoLayerModel, x: torch.Tensor) -> None:
    # Intervene ONLY on the upstream site.  The downstream hooked site (layer_b)
    # must reuse the single world axis rather than spawn a second one — i.e. each
    # gathered world equals an independent run.  A wrong cached event_dim on the
    # downstream site (the P0-2 failure) would break this.
    pm = as_pyro_model(model, sites=["layer_a", "layer_b"])
    a_out = model.layer_a(x)
    rep_1, rep_2 = torch.zeros_like(a_out), torch.ones_like(a_out)
    actions = {"layer_a": BatchedAction(torch.stack([rep_1, rep_2]))}
    event_dim = x.ndim

    with BatchedWorldCounterfactual():
        with do(actions=actions):
            with poutine.trace() as tr:
                pm(x)
        down = tr.trace.nodes["layer_b"]["value"]
        factual = gather(down, IndexSet(batched_interventions={0}), event_dim=event_dim).squeeze()
        world_1 = gather(down, IndexSet(batched_interventions={1}), event_dim=event_dim).squeeze()
        world_2 = gather(down, IndexSet(batched_interventions={2}), event_dim=event_dim).squeeze()

    torch.testing.assert_close(factual, model.layer_b(model.layer_a(x)))
    torch.testing.assert_close(world_1, model.layer_b(rep_1))
    torch.testing.assert_close(world_2, model.layer_b(rep_2))


# --- P2-7: autograd through Delta sites and interventions ------------------


def test_grad_flows_without_intervention(model: TwoLayerModel, x: torch.Tensor) -> None:
    model.zero_grad()
    as_pyro_model(model, sites=["layer_a"])(x).sum().backward()
    assert model.layer_a.weight.grad is not None
    assert model.layer_b.weight.grad is not None
    assert model.layer_a.weight.grad.abs().sum() > 0


def test_do_detached_constant_cuts_upstream_grad(model: TwoLayerModel, x: torch.Tensor) -> None:
    model.zero_grad()
    const = torch.zeros_like(model.layer_a(x))  # detached, no grad history
    with do(actions={"layer_a": const}):
        as_pyro_model(model, sites=["layer_a"])(x).sum().backward()
    # layer_a's output was overwritten, so its params no longer reach the loss.
    assert model.layer_a.weight.grad is None
    # layer_b is downstream of the replacement, so it still learns.
    assert model.layer_b.weight.grad is not None


def test_do_graph_connected_replacement_differentiates(model: TwoLayerModel, x: torch.Tensor) -> None:
    z = torch.randn_like(model.layer_a(x)).requires_grad_(True)
    with do(actions={"layer_a": z * 3.0}):
        as_pyro_model(model, sites=["layer_a"])(x).sum().backward()
    # Gradient flows through the intervention to the replacement's input.
    assert z.grad is not None
    assert z.grad.abs().sum() > 0


def test_grad_flows_through_masked_batched_action(model: TwoLayerModel, x: torch.Tensor) -> None:
    # PCI-style gradient-based search needs autograd to work through a masked,
    # graph-connected BatchedAction: scenario 1 intervenes with a replacement
    # depending on a leaf tensor z; scenario 2 is masked out (factual layer_a).
    model.zero_grad()
    a_out = model.layer_a(x)
    z = torch.randn_like(a_out).requires_grad_(True)

    actions = {
        "layer_a": BatchedAction(
            act=torch.stack([z * 3.0, torch.zeros_like(a_out)]),
            mask=torch.tensor([True, False]),
        ),
    }

    with BatchedWorldCounterfactual():
        with do(actions=actions):
            out = as_pyro_model(model, sites=["layer_a"])(x)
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

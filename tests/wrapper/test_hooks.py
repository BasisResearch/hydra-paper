"""HookedModel hook registration and teardown, on small synthetic models."""

import pyro.poutine as poutine
import pytest
import torch
import torch.nn as nn
from chirho.interventional.handlers import do

from hydra.utils.heads import HeadSpec
from hydra.utils.wrapper import (
    HookedModel,
    UnsupportedModuleReuseError,
    UnsupportedOutputTypeError,
    as_pyro_model,
)
from tests.wrapper.models import ReusedCellModel, TwoLayerModel

# hidden=4 read as 2 heads of head_dim=2 for the head-splitting hook tests.
_TWO_HEAD = HeadSpec(n_heads=2, head_dim=2)


def test_head_sites_emitted_alongside_whole(model: TwoLayerModel, x: torch.Tensor) -> None:
    pm = as_pyro_model(model, output_sites=["layer_a"], split_heads={"layer_a:out": _TWO_HEAD})
    with poutine.trace() as tr:
        pm(x)
    assert {"layer_a:out", "layer_a:out:head0", "layer_a:out:head1"} <= set(tr.trace.nodes)


def test_head_sites_are_noop_without_intervention(model: TwoLayerModel, x: torch.Tensor) -> None:
    # Each head sample aliases its slice, so reconstruct_fn is never called.
    pm = as_pyro_model(model, output_sites=["layer_a"], split_heads={"layer_a:out": _TWO_HEAD})
    torch.testing.assert_close(pm(x), model(x))


def test_head_split_hooks_removed_after_call(model: TwoLayerModel, x: torch.Tensor) -> None:
    pm = as_pyro_model(model, output_sites=["layer_a"], split_heads={"layer_a:out": _TWO_HEAD})
    pm(x)
    assert pm._handles == []  # remove=True by default


def test_unknown_site_raises(model: TwoLayerModel) -> None:
    with pytest.raises(KeyError, match="layer_c"):
        as_pyro_model(model, output_sites=["layer_c"])


def test_output_unchanged_no_handler(model: TwoLayerModel, x: torch.Tensor) -> None:
    torch.testing.assert_close(as_pyro_model(model, output_sites=["layer_a", "layer_b"])(x), model(x))


def test_trace_excludes_unrequested_sites(model: TwoLayerModel, x: torch.Tensor) -> None:
    pm = as_pyro_model(model, output_sites=["layer_b"])
    with poutine.trace() as tr:
        pm(x)
    assert "layer_b:out" in tr.trace.nodes
    assert "layer_a:out" not in tr.trace.nodes


def test_traced_values_match_module_output(model: TwoLayerModel, x: torch.Tensor) -> None:
    pm = as_pyro_model(model, output_sites=["layer_a", "layer_b"])
    with poutine.trace() as tr:
        pm(x)
    torch.testing.assert_close(tr.trace.nodes["layer_a:out"]["value"], model.layer_a(x))
    torch.testing.assert_close(tr.trace.nodes["layer_b:out"]["value"], model.layer_b(model.layer_a(x)))


def test_no_hooks_persist_after_call(model: TwoLayerModel, x: torch.Tensor) -> None:
    as_pyro_model(model, output_sites=["layer_a", "layer_b"])(x)
    assert len(model.layer_a._forward_hooks) == 0
    assert len(model.layer_b._forward_hooks) == 0


def test_no_hooks_persist_after_exception() -> None:
    class BoomLayer(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            raise RuntimeError("boom")

    model = nn.Sequential()
    model.add_module("linear", nn.Linear(4, 4))
    model.add_module("boom", BoomLayer())

    pm = as_pyro_model(model, output_sites=["linear"])
    with pytest.raises(RuntimeError, match="boom"):
        pm(torch.randn(2, 4))
    assert len(model._modules["linear"]._forward_hooks) == 0


def test_no_pre_hooks_persist_after_exception() -> None:
    class BoomLayer(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            raise RuntimeError("boom")

    model = nn.Sequential()
    model.add_module("linear", nn.Linear(4, 4))
    model.add_module("boom", BoomLayer())

    pm = as_pyro_model(model, input_sites=["linear"])
    with pytest.raises(RuntimeError, match="boom"):
        pm(torch.randn(2, 4))
    assert len(model._modules["linear"]._forward_pre_hooks) == 0


def test_tuple_output_site(x: torch.Tensor) -> None:
    class AttnLayer(nn.Module):
        """Returns (hidden_state, kv_cache), mimicking GPT-2 attention."""

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            return x * 2.0, x * 3.0

    class Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.attn = AttnLayer()
            self.proj = nn.Linear(4, 4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out, _cache = self.attn(x)
            return self.proj(out)

    pm = as_pyro_model(Model(), output_sites=["attn"])
    with poutine.trace() as tr:
        pm(x)
    torch.testing.assert_close(tr.trace.nodes["attn:out"]["value"], x * 2.0)


def test_remove_false_persists_hooks(model: TwoLayerModel, x: torch.Tensor) -> None:
    pm = HookedModel(model, [("layer_a", model.layer_a)], remove=False)
    pm(x)
    assert len(model.layer_a._forward_hooks) == 1
    pm.remove_hooks()
    assert len(model.layer_a._forward_hooks) == 0


def test_remove_false_persists_pre_hooks(model: TwoLayerModel, x: torch.Tensor) -> None:
    pm = HookedModel(model, [("layer_b:in", model.layer_b)], remove=False)
    pm(x)
    assert len(model.layer_b._forward_pre_hooks) == 1
    pm.remove_hooks()
    assert len(model.layer_b._forward_pre_hooks) == 0


def test_remove_false_installs_hooks_only_once(model: TwoLayerModel, x: torch.Tensor) -> None:
    pm = HookedModel(model, [("layer_a", model.layer_a), ("layer_b", model.layer_b)], remove=False)
    pm(x)
    handles_after_first = list(pm._handles)
    pm(x)
    pm(x)
    assert pm._handles == handles_after_first
    assert len(pm._handles) == 2
    assert len(model.layer_a._forward_hooks) == 1
    assert len(model.layer_b._forward_hooks) == 1


def test_remove_false_does_not_reinstall_when_present(
    model: TwoLayerModel, x: torch.Tensor, monkeypatch: pytest.MonkeyPatch
) -> None:
    pm = HookedModel(model, [("layer_a", model.layer_a)], remove=False)
    pm(x)
    install_calls: list[int] = []
    monkeypatch.setattr(pm, "_install_hooks", lambda: install_calls.append(1))
    pm(x)
    pm(x)
    assert install_calls == []


def test_remove_false_reinstalls_after_remove_hooks(model: TwoLayerModel, x: torch.Tensor) -> None:
    pm = HookedModel(model, [("layer_a", model.layer_a)], remove=False)
    pm(x)
    pm.remove_hooks()
    assert pm._handles == []
    pm(x)
    assert len(pm._handles) == 1
    assert len(model.layer_a._forward_hooks) == 1


def test_remove_false_traced_values_correct_on_repeated_calls(model: TwoLayerModel, x: torch.Tensor) -> None:
    pm = HookedModel(model, [("layer_a", model.layer_a)], remove=False)
    for _ in range(3):
        with poutine.trace() as tr:
            pm(x)
        torch.testing.assert_close(tr.trace.nodes["layer_a"]["value"], model.layer_a(x))
        assert "layer_a.1" not in tr.trace.nodes  # the name counter resets each call


def test_remove_true_removes_and_reinstalls_each_call(model: TwoLayerModel, x: torch.Tensor) -> None:
    pm = HookedModel(model, [("layer_a", model.layer_a)], remove=True)
    pm(x)
    assert pm._handles == []
    with poutine.trace() as tr:
        pm(x)
    assert "layer_a" in tr.trace.nodes
    assert pm._handles == []


def test_as_pyro_model_defaults_to_remove_true(model: TwoLayerModel, x: torch.Tensor) -> None:
    pm = as_pyro_model(model, output_sites=["layer_a"])
    assert pm._remove is True
    pm(x)
    assert pm._handles == []
    assert len(model.layer_a._forward_hooks) == 0


def test_as_pyro_model_threads_remove_false(model: TwoLayerModel, x: torch.Tensor) -> None:
    pm = as_pyro_model(model, output_sites=["layer_a"], remove=False)
    assert pm._remove is False
    pm(x)
    assert len(pm._handles) == 1
    assert len(model.layer_a._forward_hooks) == 1
    pm.remove_hooks()
    assert pm._handles == []
    assert len(model.layer_a._forward_hooks) == 0


# Hand-made inputs with the leading world dims a ChiRho intervention prepends,
# one set per intervened site: [World, 1, 1, batch, event].
WORLD_SHAPES = [
    pytest.param((2, 4), id="plain"),
    pytest.param((3, 1, 1, 2, 4), id="single_world"),
    pytest.param((3, 1, 5, 1, 2, 4), id="multi_world"),
]


@pytest.mark.parametrize("shape", WORLD_SHAPES)
def test_world_dims_broadcast(model: TwoLayerModel, shape: tuple[int, ...]) -> None:
    x = torch.randn(*shape)
    raw_out = model(x)
    pm = as_pyro_model(model, output_sites=["layer_a", "layer_b"])
    with poutine.trace() as tr:
        wrapped_out = pm(x)

    torch.testing.assert_close(wrapped_out, raw_out)
    assert wrapped_out.shape == torch.Size(shape)

    layer_a_val = tr.trace.nodes["layer_a:out"]["value"]
    layer_b_val = tr.trace.nodes["layer_b:out"]["value"]
    assert isinstance(layer_a_val, torch.Tensor)
    assert isinstance(layer_b_val, torch.Tensor)
    assert layer_a_val.shape == torch.Size(shape)
    assert layer_b_val.shape == torch.Size(shape)
    torch.testing.assert_close(layer_a_val, model.layer_a(x))
    torch.testing.assert_close(layer_b_val, model.layer_b(model.layer_a(x)))


def test_pre_hook_traces_input(model: TwoLayerModel, x: torch.Tensor) -> None:
    pm = as_pyro_model(model, input_sites=["layer_b"])
    with poutine.trace() as tr:
        pm(x)
    torch.testing.assert_close(tr.trace.nodes["layer_b:in"]["value"], model.layer_a(x))


def test_site_names_in_execution_order(model: TwoLayerModel, x: torch.Tensor) -> None:
    # Sites listed in reverse; the probe sorts them into forward-pass order.
    pm = as_pyro_model(model, input_sites=["layer_b"], output_sites=["layer_a"])
    pm(x)
    assert pm.site_names == ["layer_a:out", "layer_b:in"]


def test_no_pre_hooks_persist_after_call(model: TwoLayerModel, x: torch.Tensor) -> None:
    as_pyro_model(model, input_sites=["layer_a", "layer_b"])(x)
    assert len(model.layer_a._forward_pre_hooks) == 0
    assert len(model.layer_b._forward_pre_hooks) == 0


def test_pre_hook_output_unchanged_no_handler(model: TwoLayerModel, x: torch.Tensor) -> None:
    # With no handler the pre-hook returns None, so PyTorch keeps the module inputs.
    torch.testing.assert_close(as_pyro_model(model, input_sites=["layer_b"])(x), model(x))


def test_pre_hook_unsupported_input_raises() -> None:
    class DictInputLayer(nn.Module):
        def forward(self, d: dict) -> torch.Tensor:
            return d["key"]

    class Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.bad = DictInputLayer()

        def forward(self, inp: torch.Tensor) -> torch.Tensor:
            return self.bad({"key": inp})

    pm = as_pyro_model(Model(), input_sites=["bad"])
    with pytest.warns(RuntimeWarning, match="did not capture event_dim"):
        with pytest.raises(UnsupportedOutputTypeError):
            pm(torch.randn(2, 4))


def test_pre_and_post_same_module(model: TwoLayerModel, x: torch.Tensor) -> None:
    pm = as_pyro_model(model, input_sites=["layer_a"], output_sites=["layer_a"])
    with poutine.trace() as tr:
        pm(x)
    assert "layer_a:in" in tr.trace.nodes
    assert "layer_a:out" in tr.trace.nodes
    torch.testing.assert_close(tr.trace.nodes["layer_a:in"]["value"], x)
    torch.testing.assert_close(tr.trace.nodes["layer_a:out"]["value"], model.layer_a(x))
    assert pm.site_names == ["layer_a:in", "layer_a:out"]


def test_unsupported_output_raises(x: torch.Tensor) -> None:
    class DictLayer(nn.Module):
        def forward(self, x: torch.Tensor) -> dict:
            return {"out": x}

    model = nn.Sequential()
    model.add_module("bad", DictLayer())
    pm = as_pyro_model(model, output_sites=["bad"])
    # The probe warns before the real forward raises.
    with pytest.warns(RuntimeWarning, match="did not capture event_dim"):
        with pytest.raises(UnsupportedOutputTypeError, match="dict"):
            pm(x)


def test_reused_module_raises_under_trace(x: torch.Tensor) -> None:
    # Pyro also rejects the duplicate site under a trace, with a less clear message.
    pm = as_pyro_model(ReusedCellModel(), output_sites=["cell"])
    with pytest.raises(UnsupportedModuleReuseError, match="cell"):
        poutine.trace(pm)(x)


def test_reused_module_raises_bare(x: torch.Tensor) -> None:
    # Pyro does not complain without a handler.
    pm = as_pyro_model(ReusedCellModel(), output_sites=["cell"])
    with pytest.raises(UnsupportedModuleReuseError, match="fired more than once"):
        pm(x)


def test_reused_module_raises_under_do(x: torch.Tensor) -> None:
    # Under do() Pyro is silent and would intervene on every firing.
    pm = as_pyro_model(ReusedCellModel(), output_sites=["cell"])
    with pytest.raises(UnsupportedModuleReuseError, match="cell"):
        with do(actions={"cell:out": torch.zeros(2, 4)}):
            pm(x)


def test_reuse_guard_resets_across_calls(model: TwoLayerModel, x: torch.Tensor) -> None:
    # The per-pass set of fired names is cleared on each __call__.
    pm = as_pyro_model(model, output_sites=["layer_a"], remove=False)
    for _ in range(3):
        pm(x)


def test_empty_sites_is_noop(model: TwoLayerModel, x: torch.Tensor) -> None:
    pm = as_pyro_model(model)
    with poutine.trace() as tr:
        out = pm(x)
    torch.testing.assert_close(out, model(x))
    assert [k for k in tr.trace.nodes if k not in ("_INPUT", "_RETURN")] == []
    assert len(model.layer_a._forward_hooks) == 0
    assert len(model.layer_b._forward_hooks) == 0


def test_duplicate_output_sites_raises(model: TwoLayerModel) -> None:
    with pytest.raises(ValueError, match="Duplicate path"):
        as_pyro_model(model, output_sites=["layer_a", "layer_a"])


def test_duplicate_input_sites_raises(model: TwoLayerModel) -> None:
    with pytest.raises(ValueError, match="Duplicate path"):
        as_pyro_model(model, input_sites=["layer_b", "layer_b"])

import gc
import weakref

import networkx as nx
import pytest
import torch
import torch.nn as nn

from hydra.graph import AmbiguousModuleOrderError, build_causal_graph
from tests.graph.models import (
    ConvFirstLeafModel,
    DisconnectedLeafModel,
    GatedBranchModel,
    IdentityChainModel,
    InPlaceReluModel,
    NeverFiredLeafModel,
    NoTensorOutputModel,
    SequentialModel,
    UnrecognizedFirstLeafModel,
    UnsupportedLeafOutputModel,
    UntracedLeafKeywordModel,
    UntracedLeafModel,
    UnvalidatedWidthModel,
)
from tests.wrapper.models import ReusedCellModel


def test_node_set_is_leaf_modules(x: torch.Tensor) -> None:
    graph = build_causal_graph(SequentialModel(), x)
    assert set(graph.nodes) == {"layer_a", "layer_b", "layer_c"}


def test_node_attributes(x: torch.Tensor) -> None:
    model = SequentialModel()
    graph = build_causal_graph(model, x)
    node = graph.nodes["layer_a"]
    assert node["module_type"] == "Linear"
    assert node["width_in"] == 4
    assert node["width_out"] == 4
    assert node["head_spec_in"] is None  # Linear isn't a registered attention arch
    assert node["head_spec_out"] is None
    assert node["traced"] is True
    assert "module" not in node
    assert "parent_module" not in node


def test_graph_does_not_keep_the_model_alive() -> None:
    model = nn.Sequential(nn.Linear(4, 4))
    ref = weakref.ref(model)
    # Retain the returned graph: the property under test is that a live graph
    # holds no reference back to the model, which is only observable while the
    # graph itself is alive.
    graph = build_causal_graph(model, torch.randn(2, 4))
    del model
    gc.collect()
    assert ref() is None
    assert graph.number_of_nodes() == 1


def test_transitive_closure(x: torch.Tensor) -> None:
    graph = build_causal_graph(SequentialModel(), x)
    assert set(graph.edges) == {("layer_a", "layer_b"), ("layer_b", "layer_c"), ("layer_a", "layer_c")}
    assert nx.is_directed_acyclic_graph(graph)


def test_frozen_model_degrades_to_approximate_graph(x: torch.Tensor) -> None:
    model = SequentialModel()
    model.requires_grad_(False)
    with pytest.warns(RuntimeWarning, match="requires_grad"):
        graph = build_causal_graph(model, x)
    assert set(graph.nodes) == {"layer_a", "layer_b", "layer_c"}
    assert graph.number_of_edges() == 3
    assert all(not data["traced"] for _, data in graph.nodes(data=True))
    assert all(data.get("approximate") is True for _, _, data in graph.edges(data=True))
    assert nx.is_directed_acyclic_graph(graph)


def test_identity_passthrough_leaves_omitted(x: torch.Tensor) -> None:
    model = IdentityChainModel()
    model.eval()
    graph = build_causal_graph(model, x)
    assert set(graph.nodes) == {"layer_a", "layer_b"}
    assert set(graph.edges) == {("layer_a", "layer_b")}


def test_in_place_op_not_misclassified_as_passthrough(x: torch.Tensor) -> None:
    graph = build_causal_graph(InPlaceReluModel(), x)
    assert set(graph.nodes) == {"layer_a", "relu", "layer_b"}
    assert set(graph.edges) == {("layer_a", "relu"), ("relu", "layer_b"), ("layer_a", "layer_b")}


def test_never_fired_leaf_omitted(x: torch.Tensor) -> None:
    graph = build_causal_graph(NeverFiredLeafModel(), x)
    assert set(graph.nodes) == {"layer_a", "layer_b"}
    assert graph.has_edge("layer_a", "layer_b")


def test_untraced_leaf_precise_ancestor_approximate_descendant(recwarn, x: torch.Tensor) -> None:
    graph = build_causal_graph(UntracedLeafModel(), x)
    assert not recwarn  # only one leaf is untraced; the all-untraced warning must not fire
    assert set(graph.nodes) == {"layer_a", "no_grad_leaf", "layer_b"}
    assert graph.nodes["no_grad_leaf"]["traced"] is False
    assert graph.nodes["layer_b"]["traced"] is True
    assert set(nx.ancestors(graph, "no_grad_leaf")) == {"layer_a"}
    assert graph.edges["layer_a", "no_grad_leaf"].get("approximate") is None
    assert graph.edges["no_grad_leaf", "layer_b"]["approximate"] is True
    assert nx.is_directed_acyclic_graph(graph)


def test_untraced_leaf_keyword_call_keeps_its_ancestors(x: torch.Tensor) -> None:
    graph = build_causal_graph(UntracedLeafKeywordModel(), x)
    assert set(nx.ancestors(graph, "no_grad_leaf")) == {"layer_a"}


def test_disconnected_untraced_leaf_has_no_ancestors(x: torch.Tensor) -> None:
    graph = build_causal_graph(DisconnectedLeafModel(), x)
    assert set(nx.ancestors(graph, "disconnected")) == set()
    assert graph.edges["disconnected", "layer_b"]["approximate"] is True


def test_real_gpt2_omits_never_fired_attn_dropout() -> None:
    """GPT-2's attn_dropout submodule is registered but never called under
    the default sdpa attention implementation (it reads only its dropout
    probability as a float and calls the fused SDPA kernel directly) --
    confirmed by direct hooking against the installed transformers version.
    Locks in the never-fired-leaf omission against the real target
    architecture, not just a toy model.
    """
    from transformers import GPT2Config, GPT2LMHeadModel

    config = GPT2Config(n_layer=1, n_head=2, n_embd=8, vocab_size=50, bos_token_id=0, eos_token_id=1)
    model = GPT2LMHeadModel(config)
    token_ids = torch.randint(0, 50, (1, 4))

    graph = build_causal_graph(model, token_ids)

    assert not any("attn_dropout" in node for node in graph.nodes)
    assert any("resid_dropout" in node for node in graph.nodes)


def test_real_llama_rotary_emb_untraced_with_precise_ancestor() -> None:
    """Llama's rotary_emb forward is @torch.no_grad()-decorated (it computes
    its cos/sin output from a fixed buffer and position_ids, never a
    training target), so its own output never carries gradient history --
    confirmed empirically. Locks in the precise-ancestor/approximate-
    descendant fallback against the real target architecture this fix
    exists for.
    """
    from transformers import LlamaConfig, LlamaModel

    config = LlamaConfig(
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        vocab_size=50,
    )
    model = LlamaModel(config)
    token_ids = torch.randint(0, 50, (1, 4))

    graph = build_causal_graph(model, token_ids)

    assert nx.is_directed_acyclic_graph(graph)
    assert graph.nodes["rotary_emb"]["traced"] is False
    assert "embed_tokens" in nx.ancestors(graph, "rotary_emb")


def test_real_gpt2_multilayer_inter_layer_ancestry() -> None:
    """A single transformer layer can't distinguish real cross-layer
    dependency from an artifact of only one block existing to trace --
    locks in that ancestry threads correctly across layer boundaries on a
    real multi-layer model, not just within one block or on the toy
    multi-layer model (hydra.models.toy.ToyGPT).
    """
    from transformers import GPT2Config, GPT2LMHeadModel

    config = GPT2Config(n_layer=3, n_head=2, n_embd=8, vocab_size=50, bos_token_id=0, eos_token_id=1)
    model = GPT2LMHeadModel(config)
    token_ids = torch.randint(0, 50, (1, 4))

    graph = build_causal_graph(model, token_ids)

    assert nx.is_directed_acyclic_graph(graph)
    assert "transformer.h.0.attn.c_proj" in nx.ancestors(graph, "transformer.h.2.mlp.c_proj")
    assert "transformer.h.2.mlp.c_proj" not in nx.ancestors(graph, "transformer.h.0.attn.c_proj")


def test_real_gpt2_double_heads_model_connects_second_output() -> None:
    """GPT2DoubleHeadsModel has two genuinely separate outputs -- logits
    (from lm_head) and mc_logits (from multiple_choice_head), siblings off
    the shared transformer trunk, neither reachable from the other. Seeding
    the walk from only one (whichever to_tuple() happens to return first)
    would silently isolate every leaf that only feeds the other -- locks in
    that both outputs are considered, against the real target class this
    bug was found on.
    """
    from transformers import GPT2Config, GPT2DoubleHeadsModel

    config = GPT2Config(n_layer=1, n_head=2, n_embd=8, vocab_size=50, bos_token_id=0, eos_token_id=1)
    model = GPT2DoubleHeadsModel(config)
    token_ids = torch.randint(0, 50, (1, 4))

    graph = build_causal_graph(model, token_ids)

    assert nx.is_directed_acyclic_graph(graph)
    assert graph.in_degree("multiple_choice_head.summary") > 0
    assert "transformer.wte" in nx.ancestors(graph, "multiple_choice_head.summary")


def test_parallel_branches_no_false_edge(x: torch.Tensor) -> None:
    graph = build_causal_graph(GatedBranchModel(), x)
    assert set(graph.nodes) == {"gate_proj", "up_proj", "down_proj"}
    assert not graph.has_edge("gate_proj", "up_proj")
    assert not graph.has_edge("up_proj", "gate_proj")


def test_parallel_branches_both_precede_join(x: torch.Tensor) -> None:
    graph = build_causal_graph(GatedBranchModel(), x)
    assert graph.has_edge("gate_proj", "down_proj")
    assert graph.has_edge("up_proj", "down_proj")


@pytest.mark.parametrize(
    ("model_cls", "exception", "match"),
    [
        pytest.param(ReusedCellModel, AmbiguousModuleOrderError, "cell", id="reused_module"),
        pytest.param(UnsupportedLeafOutputModel, TypeError, "dict", id="unsupported_leaf_output_type"),
        pytest.param(NoTensorOutputModel, TypeError, "dict", id="no_tensor_in_model_output"),
    ],
)
def test_build_causal_graph_raises(
    model_cls: type[nn.Module], exception: type[Exception], match: str, x: torch.Tensor
) -> None:
    with pytest.raises(exception, match=match):
        build_causal_graph(model_cls(), x)


@pytest.mark.parametrize(
    ("model_cls", "expected_nodes"),
    [
        pytest.param(SequentialModel, {"layer_a", "layer_b", "layer_c"}, id="linear"),
        pytest.param(UnvalidatedWidthModel, {"proj"}, id="layernorm"),
        pytest.param(ConvFirstLeafModel, {"proj"}, id="conv1d"),
    ],
)
def test_omitted_example_input_infers_dummy_for_first_leaf(
    model_cls: type[nn.Module], expected_nodes: set[str]
) -> None:
    graph = build_causal_graph(model_cls())
    assert set(graph.nodes) == expected_nodes


def test_omitted_example_input_infers_token_ids_for_real_gpt2() -> None:
    from transformers import GPT2Config, GPT2LMHeadModel

    config = GPT2Config(n_layer=1, n_head=2, n_embd=8, vocab_size=50, bos_token_id=0, eos_token_id=1)
    graph = build_causal_graph(GPT2LMHeadModel(config))
    assert "transformer.wte" in graph.nodes


def test_omitted_example_input_infers_token_ids_for_real_llama() -> None:
    from transformers import LlamaConfig, LlamaModel

    config = LlamaConfig(
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        vocab_size=50,
    )
    graph = build_causal_graph(LlamaModel(config))
    assert "embed_tokens" in graph.nodes


def test_omitted_example_input_unrecognized_first_leaf_raises() -> None:
    with pytest.raises(ValueError, match="ReLU"):
        build_causal_graph(UnrecognizedFirstLeafModel())


def test_omitted_example_input_is_deterministic() -> None:
    graph_a = build_causal_graph(SequentialModel())
    graph_b = build_causal_graph(SequentialModel())
    assert set(graph_a.edges) == set(graph_b.edges)


def test_omitted_example_input_does_not_perturb_caller_rng() -> None:
    model = SequentialModel()  # construct before seeding: weight init also draws from the global RNG

    torch.manual_seed(0)
    expected = torch.randn(1).item()

    torch.manual_seed(0)
    build_causal_graph(model)  # omits example_input, draws internally
    actual = torch.randn(1).item()

    assert actual == expected


def test_leaf_model_raises_instead_of_returning_empty_graph() -> None:
    with pytest.raises(ValueError, match="no leaf submodules"):
        build_causal_graph(nn.Linear(4, 4), torch.randn(2, 4))

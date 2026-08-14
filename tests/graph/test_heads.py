import networkx as nx
import pytest
import torch

from hydra.graph import build_causal_graph, expand_heads, node_to_site
from hydra.models.toy import ToyGPT
from hydra.utils.heads import HeadSpec
from tests.graph.models import SequentialModel, UnvalidatedWidthModel


def _gpt2_model_and_input():
    from transformers import GPT2Config, GPT2LMHeadModel

    config = GPT2Config(n_layer=1, n_head=2, n_embd=8, vocab_size=50, bos_token_id=0, eos_token_id=1)
    model = GPT2LMHeadModel(config)
    token_ids = torch.randint(0, 50, (1, 4))
    return model, token_ids


def _llama_gqa_model_and_input():
    from transformers import LlamaConfig, LlamaModel

    config = LlamaConfig(
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=50,
    )
    model = LlamaModel(config)
    token_ids = torch.randint(0, 50, (1, 4))
    return model, token_ids


def _head_nodes(graph):
    return {n for n, d in graph.nodes(data=True) if d.get("kind") == "head"}


def test_expand_heads_default_false_returns_base_graph() -> None:
    model, token_ids = _gpt2_model_and_input()
    graph = build_causal_graph(model, token_ids)
    assert not any(d.get("kind") == "head" for _, d in graph.nodes(data=True))


def test_expand_heads_true_matches_manual_expand_heads() -> None:
    model, token_ids = _gpt2_model_and_input()
    via_param = build_causal_graph(model, token_ids, expand_heads=True)
    via_manual = expand_heads(build_causal_graph(model, token_ids))
    assert set(via_param.nodes) == set(via_manual.nodes)
    assert set(via_param.edges) == set(via_manual.edges)


def test_expand_heads_true_with_split_heads_matches_manual_expand_heads() -> None:
    model, token_ids = _gpt2_model_and_input()
    override = {"transformer.h.0.attn.c_proj:in": [1]}
    via_param = build_causal_graph(model, token_ids, expand_heads=True, split_heads=override)
    via_manual = expand_heads(build_causal_graph(model, token_ids), split_heads=override)
    assert set(via_param.nodes) == set(via_manual.nodes)


def test_split_heads_without_expand_heads_raises() -> None:
    model, token_ids = _gpt2_model_and_input()
    with pytest.raises(ValueError, match="expand_heads=True"):
        build_causal_graph(model, token_ids, split_heads={"transformer.h.0.attn.c_proj:in": [1]})


def test_auto_split_defaults_to_every_separable_site() -> None:
    model, token_ids = _gpt2_model_and_input()
    graph = build_causal_graph(model, token_ids)
    expanded = expand_heads(graph)

    qkv_sites = {f"transformer.h.0.attn.c_attn:out:head{h}:{t}" for h in range(2) for t in "qkv"}
    proj_sites = {f"transformer.h.0.attn.c_proj:in:head{h}" for h in range(2)}
    assert _head_nodes(expanded) == qkv_sites | proj_sites


def test_in_out_trap_only_separable_side_is_split() -> None:
    # c_proj:in (concatenated per-head context) and c_attn:out (fused qkv) are
    # separable; c_proj:out (mixed across heads) and c_attn:in are not, despite
    # matching widths -- the trap hydra.utils.heads' own docstring calls out.
    model, token_ids = _gpt2_model_and_input()
    graph = build_causal_graph(model, token_ids)
    expanded = expand_heads(graph)

    head_nodes = _head_nodes(expanded)
    assert not any("c_proj:out" in n for n in head_nodes)
    assert not any("c_attn:in" in n for n in head_nodes)


def test_gqa_gives_kv_projections_fewer_heads_than_query() -> None:
    model, token_ids = _llama_gqa_model_and_input()
    graph = build_causal_graph(model, token_ids)
    expanded = expand_heads(graph)

    head_nodes = _head_nodes(expanded)
    assert len({n for n in head_nodes if "q_proj" in n}) == 4
    assert len({n for n in head_nodes if "k_proj" in n}) == 2
    assert len({n for n in head_nodes if "v_proj" in n}) == 2
    assert len({n for n in head_nodes if "o_proj" in n}) == 4


def test_unregistered_architecture_has_no_auto_split(x: torch.Tensor) -> None:
    graph = build_causal_graph(SequentialModel(), x)
    assert _head_nodes(expand_heads(graph)) == set()


def test_split_heads_explicit_headspec_for_unregistered_architecture(x: torch.Tensor) -> None:
    graph = build_causal_graph(SequentialModel(), x)
    expanded = expand_heads(graph, split_heads={"layer_a:out": HeadSpec(n_heads=2, head_dim=2)})
    assert _head_nodes(expanded) == {"layer_a:out:head0", "layer_a:out:head1"}


def test_split_heads_wrong_geometry_raises(x: torch.Tensor) -> None:
    graph = build_causal_graph(SequentialModel(), x)
    with pytest.raises(ValueError, match="layer_a:out"):
        expand_heads(graph, split_heads={"layer_a:out": HeadSpec(n_heads=3, head_dim=2)})


def test_split_heads_skips_validation_for_unrecognized_module_type(x: torch.Tensor) -> None:
    graph = build_causal_graph(UnvalidatedWidthModel(), x)
    # head_dim=1000 doesn't match nn.LayerNorm(4)'s real width -- this must
    # NOT raise, proving validation is genuinely skipped for a module type
    # _module_width doesn't recognize, not just coincidentally satisfied.
    expanded = expand_heads(graph, split_heads={"proj:out": HeadSpec(n_heads=2, head_dim=1000)})
    assert _head_nodes(expanded) == {"proj:out:head0", "proj:out:head1"}


def test_split_heads_none_disables_a_default_site() -> None:
    model, token_ids = _gpt2_model_and_input()
    graph = build_causal_graph(model, token_ids)
    expanded = expand_heads(graph, split_heads={"transformer.h.0.attn.c_proj:in": None})

    head_nodes = _head_nodes(expanded)
    assert not any("c_proj:in" in n for n in head_nodes)
    assert any("c_attn:out" in n for n in head_nodes)  # other default sites unaffected


def test_split_heads_index_list_subsets_registry_geometry() -> None:
    model, token_ids = _gpt2_model_and_input()
    graph = build_causal_graph(model, token_ids)
    expanded = expand_heads(graph, split_heads={"transformer.h.0.attn.c_proj:in": [1]})

    head_nodes = {n for n in _head_nodes(expanded) if "c_proj:in" in n}
    assert head_nodes == {"transformer.h.0.attn.c_proj:in:head1"}


def test_split_heads_headspec_and_indices_tuple(x: torch.Tensor) -> None:
    graph = build_causal_graph(SequentialModel(), x)
    expanded = expand_heads(graph, split_heads={"layer_a:out": (HeadSpec(n_heads=2, head_dim=2), [0])})
    assert _head_nodes(expanded) == {"layer_a:out:head0"}


def test_split_heads_unmatched_key_raises(x: torch.Tensor) -> None:
    graph = build_causal_graph(SequentialModel(), x)
    with pytest.raises(ValueError, match="nonexistent"):
        expand_heads(graph, split_heads={"nonexistent:out": None})


def test_expand_heads_does_not_mutate_input(x: torch.Tensor) -> None:
    graph = build_causal_graph(SequentialModel(), x)
    expand_heads(graph, split_heads={"layer_a:out": HeadSpec(n_heads=2, head_dim=2)})
    assert _head_nodes(graph) == set()


def test_expand_heads_head_node_inherits_ancestry_and_descendants(x: torch.Tensor) -> None:
    graph = build_causal_graph(SequentialModel(), x)
    expanded = expand_heads(graph, split_heads={"layer_b:out": HeadSpec(n_heads=2, head_dim=2)})
    # layer_a is layer_b's real predecessor in the base graph.
    assert expanded.has_edge("layer_a", "layer_b:out:head0")
    assert expanded.has_edge("layer_a", "layer_b:out:head1")
    # layer_b's head sites precede layer_b's real successor, layer_c.
    assert expanded.has_edge("layer_b:out:head0", "layer_c")
    assert expanded.has_edge("layer_b:out:head1", "layer_c")
    # An output-side head site only exists after layer_b runs, so the edge
    # points from layer_b into the head site, not the reverse.
    assert expanded.has_edge("layer_b", "layer_b:out:head0")
    assert not expanded.has_edge("layer_b:out:head0", "layer_b")


def test_output_side_head_does_not_precede_its_own_module(x: torch.Tensor) -> None:
    graph = build_causal_graph(SequentialModel(), x)
    expanded = expand_heads(graph, split_heads={"layer_b:out": HeadSpec(n_heads=2, head_dim=2)})

    assert not expanded.has_edge("layer_b:out:head0", "layer_b")
    assert "layer_b:out:head0" not in nx.ancestors(expanded, "layer_b")
    assert expanded.has_edge("layer_b", "layer_b:out:head0")


def test_expand_heads_no_edge_between_sibling_heads(x: torch.Tensor) -> None:
    graph = build_causal_graph(SequentialModel(), x)
    expanded = expand_heads(graph, split_heads={"layer_b:out": HeadSpec(n_heads=2, head_dim=2)})
    assert not expanded.has_edge("layer_b:out:head0", "layer_b:out:head1")
    assert not expanded.has_edge("layer_b:out:head1", "layer_b:out:head0")


def test_expand_heads_slice_spec(x: torch.Tensor) -> None:
    graph = build_causal_graph(SequentialModel(), x)
    expanded = expand_heads(graph, split_heads={"layer_a:out": HeadSpec(n_heads=2, head_dim=2)})
    assert expanded.nodes["layer_a:out:head0"]["slice_spec"] == (0, 2)
    assert expanded.nodes["layer_a:out:head1"]["slice_spec"] == (2, 4)


def test_node_to_site_regular_node(x: torch.Tensor) -> None:
    graph = build_causal_graph(SequentialModel(), x)
    assert node_to_site(graph, "layer_a", hook="in") == "layer_a:in"
    assert node_to_site(graph, "layer_a") == "layer_a:out"


def test_node_to_site_head_node_returns_node_id_unchanged(x: torch.Tensor) -> None:
    graph = build_causal_graph(SequentialModel(), x)
    expanded = expand_heads(graph, split_heads={"layer_a:out": HeadSpec(n_heads=2, head_dim=2)})
    head_node = "layer_a:out:head0"
    assert node_to_site(expanded, head_node) == head_node


def test_real_toy_gpt_matches_gpt2_style_head_pattern() -> None:
    model = ToyGPT(embed_dim=8, num_heads=2, num_layers=2)
    x = torch.randn(2, 3, 8)
    graph = build_causal_graph(model, x)
    expanded = expand_heads(graph)

    head_nodes = _head_nodes(expanded)
    assert len(head_nodes) == 16  # (6 qkv + 2 contiguous) head sites per layer * 2 layers
    assert not any("mlp" in n for n in head_nodes)


def test_out_of_range_head_index_raises(x: torch.Tensor) -> None:
    graph = build_causal_graph(SequentialModel(), x)
    with pytest.raises(ValueError, match="layer_a:out"):
        expand_heads(graph, split_heads={"layer_a:out": [99]})


def test_split_heads_wrong_side_explicit_key_raises() -> None:
    model, token_ids = _gpt2_model_and_input()
    graph = build_causal_graph(model, token_ids)
    with pytest.raises(ValueError, match="c_proj:out"):
        expand_heads(graph, split_heads={"transformer.h.0.attn.c_proj:out": [0]})


def test_out_of_range_head_index_on_resolvable_site_raises() -> None:
    # Unlike test_out_of_range_head_index_raises (SequentialModel's Linear
    # layers aren't a registered architecture, so the index never reaches
    # column_sites), c_proj:in resolves to a real HeadSpec here -- this
    # exercises the empty-column_sites raise specifically, not the
    # unresolvable-spec one.
    model, token_ids = _gpt2_model_and_input()
    graph = build_causal_graph(model, token_ids)
    with pytest.raises(ValueError, match="c_proj:in"):
        expand_heads(graph, split_heads={"transformer.h.0.attn.c_proj:in": [99]})


def test_expand_heads_twice_raises_error(x: torch.Tensor) -> None:
    graph = build_causal_graph(SequentialModel(), x)
    expanded = expand_heads(graph, split_heads={"layer_b:out": HeadSpec(n_heads=2, head_dim=2)})
    with pytest.raises(ValueError, match="already"):
        expand_heads(expanded, split_heads={"layer_a:out": HeadSpec(n_heads=2, head_dim=2)})

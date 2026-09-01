"""``drop_sink_nodes`` truth tables, plus the GPT-2 readout it exists to exclude."""

import networkx as nx
import torch
from transformers import GPT2Config, GPT2LMHeadModel

from hydra.graph import build_causal_graph, drop_sink_nodes
from hydra.models.gpt2 import make_rank_agnostic
from hydra.samplers.witnesses import WitnessSampler


def _path_graph() -> nx.DiGraph:
    return nx.DiGraph([("a", "b"), ("b", "c")])


def _branching_graph() -> nx.DiGraph:
    # c1 -> w1 (sink) ; c1 -> w2 -> w3 (sink)
    return nx.DiGraph([("c1", "w1"), ("c1", "w2"), ("w2", "w3")])


def test_the_lone_sink_is_removed() -> None:
    pruned = drop_sink_nodes(_path_graph())
    assert set(pruned.nodes) == {"a", "b"}


def test_every_sink_is_removed_leaving_non_sinks_and_their_edges() -> None:
    pruned = drop_sink_nodes(_branching_graph())
    assert set(pruned.nodes) == {"c1", "w2"}
    assert set(pruned.edges) == {("c1", "w2")}


def test_original_graph_is_not_mutated() -> None:
    graph = _path_graph()
    drop_sink_nodes(graph)
    assert set(graph.nodes) == {"a", "b", "c"}


def _small_gpt2_graph() -> nx.DiGraph:
    """A tiny, randomly-initialized (no network) rank-agnostic GPT-2 graph."""
    torch.manual_seed(0)
    config = GPT2Config(n_layer=2, n_head=2, n_embd=8, vocab_size=50, bos_token_id=0, eos_token_id=1)
    model = GPT2LMHeadModel(config).eval()
    make_rank_agnostic(model)
    token_ids = torch.randint(0, 50, (1, 5))
    return build_causal_graph(model, token_ids, expand_heads=True)


def test_lm_head_is_the_gpt2_graphs_only_sink() -> None:
    graph = _small_gpt2_graph()
    sinks = [n for n in graph.nodes if graph.out_degree(n) == 0]
    assert sinks == ["lm_head"]


def test_lm_head_is_never_a_potential_witness_after_pruning() -> None:
    graph = _small_gpt2_graph()
    candidates = ["transformer.h.0.attn.c_proj:in:head0"]

    unpruned = WitnessSampler(graph=graph, candidate_names=candidates, k=0, mode="drop")
    assert "lm_head" in unpruned.witness_names, "test setup: lm_head should be reachable before pruning"

    pruned = WitnessSampler(graph=drop_sink_nodes(graph), candidate_names=candidates, k=0, mode="drop")
    assert "lm_head" not in pruned.witness_names

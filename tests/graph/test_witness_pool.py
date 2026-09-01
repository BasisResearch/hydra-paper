"""``witness_pool`` truth tables, plus the GPT-2 node it exists to exclude."""

import networkx as nx
import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel

from hydra.graph import build_causal_graph, drop_sink_nodes, witness_pool
from hydra.models.gpt2 import make_rank_agnostic


def _two_routes() -> nx.DiGraph:
    # c reaches the sink two ways, so neither route is unavoidable.
    return nx.DiGraph([("c", "a"), ("c", "b"), ("a", "s"), ("b", "s")])


def _bottleneck() -> nx.DiGraph:
    return nx.DiGraph([("c", "m"), ("m", "s")])


def _one_candidate_mediated() -> nx.DiGraph:
    # c1 reaches the sink only through m; c2 reaches it directly.
    return nx.DiGraph([("c1", "m"), ("m", "s"), ("c2", "s")])


def test_a_sink_reachable_two_ways_leaves_both_routes_in() -> None:
    assert witness_pool(_two_routes(), ["c"]) == ["a", "b"]


def test_the_sink_itself_is_excluded() -> None:
    assert "s" not in witness_pool(_two_routes(), ["c"])


def test_a_bottleneck_leaves_nothing() -> None:
    assert witness_pool(_bottleneck(), ["c"]) == []


def test_a_mediator_for_one_candidate_stays() -> None:
    """Pinning m measures c1 at zero and c2 at its own value, which is
    mediation rather than a flattened objective."""
    assert witness_pool(_one_candidate_mediated(), ["c1", "c2"]) == ["m"]


def test_the_same_mediator_goes_when_it_is_the_only_candidates_route() -> None:
    assert witness_pool(_one_candidate_mediated(), ["c1"]) == []


def test_exclude_severing_false_returns_the_raw_reach() -> None:
    assert witness_pool(_bottleneck(), ["c"], exclude_severing=False) == ["m", "s"]


def test_a_node_unavoidable_for_one_sink_of_two_stays() -> None:
    """``m`` and ``s1`` each carry the whole route to ``s1``, and the route to
    ``s2`` survives pinning either, so neither flattens the graph's output."""
    graph = nx.DiGraph([("c", "m"), ("m", "s1"), ("c", "s2")])
    assert witness_pool(graph, ["c"]) == ["m", "s1", "s2"]


def test_an_unknown_candidate_raises() -> None:
    with pytest.raises(ValueError, match="not present in graph"):
        witness_pool(_two_routes(), ["nope"])


def _small_gpt2_graph() -> nx.DiGraph:
    """A tiny, randomly-initialized (no network) rank-agnostic GPT-2 graph."""
    torch.manual_seed(0)
    config = GPT2Config(n_layer=3, n_head=2, n_embd=8, vocab_size=50, bos_token_id=0, eos_token_id=1)
    model = GPT2LMHeadModel(config).eval()
    make_rank_agnostic(model)
    return build_causal_graph(model, torch.randint(0, 50, (1, 5)), expand_heads=True)


def test_ln_f_survives_drop_sink_nodes_and_this_removes_it() -> None:
    """``drop_sink_nodes`` takes ``lm_head``, which promotes ``transformer.ln_f``
    to the last node every path runs through."""
    graph = drop_sink_nodes(_small_gpt2_graph())
    candidates = [f"transformer.h.{layer}.attn.c_proj:in:head0" for layer in range(2)]

    raw = witness_pool(graph, candidates, exclude_severing=False)
    assert "transformer.ln_f" in raw

    assert "transformer.ln_f" not in witness_pool(graph, candidates)


def test_head_slices_downstream_of_a_candidate_stay_in_the_gpt2_pool() -> None:
    graph = drop_sink_nodes(_small_gpt2_graph())
    pool = witness_pool(graph, ["transformer.h.0.attn.c_proj:in:head0"])
    assert "transformer.h.1.attn.c_proj:in:head0" in pool
    assert "transformer.h.2.mlp.c_proj" in pool

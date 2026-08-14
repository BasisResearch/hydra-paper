"""``candidate_witnesses`` truth tables on small hand-built graphs."""

import networkx as nx
import pytest

from hydra.graph import candidate_witnesses


def _path_graph() -> nx.DiGraph:
    return nx.DiGraph([("a", "b"), ("b", "c"), ("c", "d")])


def _disjoint_branches_graph() -> nx.DiGraph:
    return nx.DiGraph([("c1", "w1"), ("c2", "w2")])


def _leaf_and_nonleaf_graph() -> nx.DiGraph:
    graph = nx.DiGraph([("c1", "w1")])
    graph.add_node("c2")
    return graph


def _candidate_chain_graph() -> nx.DiGraph:
    # c1 -> c2 -> w1 ; c2 -> w2. c2 is both a candidate and a legitimate
    # descendant of c1 -- candidate_witnesses must NOT drop it.
    return nx.DiGraph([("c1", "c2"), ("c2", "w1"), ("c2", "w2")])


def test_rejects_candidate_name_not_in_graph() -> None:
    with pytest.raises(ValueError, match="not present in graph"):
        candidate_witnesses(_path_graph(), ["not_a_node"])


def test_single_candidate_returns_its_full_descendant_set() -> None:
    result = candidate_witnesses(_path_graph(), ["a"])
    assert result == {"a": {"b", "c", "d"}}


def test_disjoint_branches_are_independent() -> None:
    result = candidate_witnesses(_disjoint_branches_graph(), ["c1", "c2"])
    assert result == {"c1": {"w1"}, "c2": {"w2"}}


def test_leaf_candidate_gets_an_empty_set() -> None:
    result = candidate_witnesses(_leaf_and_nonleaf_graph(), ["c1", "c2"])
    assert result == {"c1": {"w1"}, "c2": set()}


def test_a_candidate_downstream_of_another_candidate_is_not_subtracted() -> None:
    result = candidate_witnesses(_candidate_chain_graph(), ["c1", "c2"])
    assert result == {"c1": {"c2", "w1", "w2"}, "c2": {"w1", "w2"}}

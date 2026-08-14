import networkx as nx
import pytest

from hydra.graph import validate_sites


def _path_graph() -> nx.DiGraph:
    return nx.DiGraph([("a", "b"), ("b", "c")])


def test_all_present_is_a_no_op():
    validate_sites(_path_graph(), ["a", "b"])  # must not raise


def test_empty_names_is_a_no_op():
    validate_sites(_path_graph(), [])  # must not raise


def test_missing_name_raises_listing_it():
    with pytest.raises(ValueError, match=r"not present in graph.*x"):
        validate_sites(_path_graph(), ["a", "x"])


def test_multiple_missing_names_are_all_listed():
    with pytest.raises(ValueError) as exc_info:
        validate_sites(_path_graph(), ["x", "y", "a"])
    assert "x" in str(exc_info.value)
    assert "y" in str(exc_info.value)

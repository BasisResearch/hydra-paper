"""``site_to_node``: the translation that lets a whole-module write be a candidate.

:func:`~hydra.graph.expand_heads` gives a head write a node whose ID *is* its
full site name, so a head candidate reaches the graph unchanged. A whole-module
write does not: its node is the bare module path while the site that patches it
carries a ``:out`` hook. Until :func:`~hydra.graph.site_to_node` reconciled the
two, an MLP write could serve as a witness (which PCI translates first) but
not as a candidate, which is what kept ``candidate_pool="heads_and_mlp"`` out of
reach for the tasks whose published circuits run through the MLPs.
"""

import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel

from hydra.graph import build_causal_graph, candidate_witnesses, downstream_of, node_to_site, site_to_node

CONFIG = dict(n_layer=2, n_head=2, n_embd=8, vocab_size=50, bos_token_id=0, eos_token_id=1)


@pytest.fixture(scope="module")
def graph():
    torch.manual_seed(0)
    model = GPT2LMHeadModel(GPT2Config(**CONFIG)).eval()
    ids = torch.randint(0, CONFIG["vocab_size"], (1, 4))
    return build_causal_graph(model, ids, expand_heads=True)


def test_a_head_node_is_already_its_own_site_name(graph) -> None:
    head = next(n for n in graph.nodes if ":in:head" in n)
    assert site_to_node(graph, head) == head
    assert node_to_site(graph, head) == head


def test_a_whole_module_site_resolves_to_its_bare_path(graph) -> None:
    module = next(n for n in graph.nodes if n.endswith("mlp.c_proj"))
    site = node_to_site(graph, module)
    assert site == f"{module}:out"
    assert site_to_node(graph, site) == module


def test_round_trip_holds_for_every_node(graph) -> None:
    """Whatever ``node_to_site`` emits must come back to the node it came from."""
    for node in graph.nodes:
        assert site_to_node(graph, node_to_site(graph, node)) == node


def test_an_unknown_name_resolves_to_none(graph) -> None:
    """``None`` rather than a raise: the caller reports every missing name at once."""
    assert site_to_node(graph, "not.a.module:out") is None
    assert site_to_node(graph, "gibberish") is None


def test_candidate_witnesses_takes_a_whole_module_site(graph) -> None:
    """The reach is the module's, keyed by the name the caller passed in."""
    module = next(n for n in graph.nodes if n.endswith("h.0.mlp.c_proj"))
    site = f"{module}:out"
    reach = candidate_witnesses(graph, [site])
    assert set(reach) == {site}
    assert reach[site] == downstream_of(graph, module)


def test_candidate_witnesses_still_rejects_a_name_naming_nothing(graph) -> None:
    with pytest.raises(ValueError, match="not present in graph"):
        candidate_witnesses(graph, ["not.a.module:out"])

"""Every graph node is a usable Pyro site and a usable ``do()`` target.

``hydra.graph``'s reason for naming nodes the way it does is that a node ID
needs no translation before it reaches ``as_pyro_model`` / ``do()``.  Elsewhere
that claim is checked only on ``node_to_site``'s string output; here it is
checked against a real wrapped model, exhaustively, for every node of every
kind the expander produces:

* regular nodes on both hook sides (``path:in`` / ``path:out``),
* contiguous head slices (``attn.c_proj:in:head{h}``),
* fused qkv head slices (``attn.c_attn:out:head{h}:{q,k,v}``).

Run against ToyGPT and the rank-agnostic GPT-2, so a change that breaks the
naming contract for one architecture but not the other still fails.
"""

import networkx as nx
import pyro.poutine as poutine
import pytest
import torch
from chirho.interventional.handlers import do
from transformers import GPT2Config, GPT2LMHeadModel

from hydra.graph import build_causal_graph, node_to_site
from hydra.models.gpt2 import make_rank_agnostic
from hydra.models.toy import ToyGPT
from hydra.utils.wrapper import HookedModel, as_pyro_model
from tests.graph.conftest import trace_value


def _toygpt() -> tuple[torch.nn.Module, dict, object]:
    torch.manual_seed(0)
    model = ToyGPT(embed_dim=8, num_heads=2, num_layers=2).eval()
    x = torch.randn(2, 5, 8)
    return model, {"x": x}, x


def _rank_agnostic_gpt2() -> tuple[torch.nn.Module, dict, object]:
    torch.manual_seed(0)
    config = GPT2Config(n_layer=2, n_head=2, n_embd=8, vocab_size=50, bos_token_id=0, eos_token_id=1)
    model = GPT2LMHeadModel(config).eval()
    make_rank_agnostic(model)
    torch.manual_seed(1)
    ids = torch.randint(0, 50, (1, 4))
    return model, {"input_ids": ids}, ids


MODELS = {"toygpt": _toygpt, "gpt2_agnostic": _rank_agnostic_gpt2}


def _readout(output: object) -> torch.Tensor:
    logits = getattr(output, "logits", output)
    assert isinstance(logits, torch.Tensor)
    return logits


def _wrap(build) -> tuple[HookedModel, dict, nx.DiGraph]:
    """Build the expanded graph, then wrap the model hooking every path it names."""
    model, call_kwargs, example_input = build()
    graph = build_causal_graph(model, example_input, expand_heads=True)
    paths = sorted({node.split(":")[0] for node in graph.nodes})
    return as_pyro_model(model, input_sites=paths, output_sites=paths), call_kwargs, graph


def _sites_for(graph: nx.DiGraph, node: str) -> list[str]:
    """Every site name this node can be read or intervened at."""
    if graph.nodes[node].get("kind") == "head":
        return [node_to_site(graph, node)]
    return [node_to_site(graph, node, "in"), node_to_site(graph, node, "out")]


@pytest.mark.parametrize("name", sorted(MODELS))
def test_every_graph_node_names_a_real_site(name: str) -> None:
    pm, call_kwargs, graph = _wrap(MODELS[name])
    with poutine.trace() as tr:
        pm(**call_kwargs)
    traced = set(tr.trace.nodes)

    missing = [site for node in graph.nodes for site in _sites_for(graph, node) if site not in traced]
    assert not missing, f"{len(missing)} graph node(s) do not name a traced site: {missing[:8]}"


@pytest.mark.parametrize("name", sorted(MODELS))
def test_every_graph_node_is_a_working_do_target(name: str) -> None:
    """Zero-ablating each node in turn must run without error and move the output.

    A node that silently accepted the intervention without changing anything
    would mean the site name resolved to something the forward pass never
    consumes -- exactly the failure mode a stale or mis-sided name produces.
    """
    pm, call_kwargs, graph = _wrap(MODELS[name])
    with poutine.trace() as tr:
        baseline = _readout(pm(**call_kwargs))
    values = {site: trace_value(tr.trace, site) for node in graph.nodes for site in _sites_for(graph, node)}

    inert = []
    for site, value in sorted(values.items()):
        with do(actions={site: torch.zeros_like(value)}):
            intervened = _readout(pm(**call_kwargs))
        if torch.allclose(intervened, baseline):
            inert.append(site)
    assert not inert, f"{len(inert)} site(s) accepted an intervention that changed nothing: {inert[:8]}"


@pytest.mark.parametrize("name", sorted(MODELS))
def test_intervention_stays_inside_the_graph_descendants(name: str) -> None:
    """An intervention must not move a node the graph says is upstream of it.

    Checked on an attention output-head slice, the wiring ``expand_heads``
    treats specially: ``c_attn:out:head0:q`` is produced *by* ``c_attn``, so
    ``c_attn`` itself must not be reachable from it.
    """
    pm, call_kwargs, graph = _wrap(MODELS[name])
    prefix = "blocks.0.attn" if name == "toygpt" else "transformer.h.0.attn"
    head_node = f"{prefix}.c_attn:out:head0:q"
    upstream, downstream = f"{prefix}.c_attn", f"{prefix}.c_proj"
    assert head_node in graph.nodes

    descendants = nx.descendants(graph, head_node)
    assert upstream not in descendants
    assert downstream in descendants

    with poutine.trace() as tr:
        pm(**call_kwargs)
    clean = {site: trace_value(tr.trace, site) for site in (f"{upstream}:out", f"{downstream}:out")}

    with do(actions={head_node: torch.zeros_like(trace_value(tr.trace, head_node))}):
        with poutine.trace() as tr_cf:
            pm(**call_kwargs)

    torch.testing.assert_close(trace_value(tr_cf.trace, f"{upstream}:out"), clean[f"{upstream}:out"])
    assert not torch.allclose(trace_value(tr_cf.trace, f"{downstream}:out"), clean[f"{downstream}:out"])

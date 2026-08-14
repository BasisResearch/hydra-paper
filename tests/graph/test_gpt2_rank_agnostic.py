"""Graph construction against the rank-agnostic GPT-2 from ``hydra/models/gpt2.py``.

``make_rank_agnostic`` rewrites GPT-2 in three ways that could each plausibly
perturb :func:`~hydra.graph.build_causal_graph`, since the graph is built by
tracing one real forward pass:

* every ``GPT2Attention`` is replaced by a ``RankAgnosticGPT2Attention``
  subclass, and the head registry keys on ``type(module).__name__``;
* ``_attn_implementation`` is forced to ``"eager"``, which changes which leaf
  submodules actually fire (``attn_dropout`` runs under eager but not sdpa);
* ``GPT2Model.forward`` and ``GPT2LMHeadModel.forward`` are wrapped in Python
  closures that install their own forward hooks.

The load-bearing claim these tests protect is that none of that is visible to
the graph: the rank-agnostic model yields the same nodes, the same edges and
the same head geometry as stock GPT-2, so a graph built from either one is a
valid intervention plan for the other.  The last two tests close the loop that
motivates the module -- a graph node ID is used directly as a ``do()`` target,
and the graph's reachability claims are checked against what the intervention
actually moves.

These use a small randomly-initialized config rather than the pretrained
checkpoint (as the rest of ``tests/graph`` does), so they need no network and
carry no ``gpt2`` marker.
"""

import gc
import weakref
from typing import Any

import networkx as nx
import pyro.poutine as poutine
import torch
from chirho.counterfactual.handlers.counterfactual import BatchedAction, BatchedWorldCounterfactual
from chirho.indexed.ops import IndexSet, gather
from chirho.interventional.handlers import do
from transformers import GPT2Config, GPT2LMHeadModel

from hydra.graph import build_causal_graph, node_to_site
from hydra.models.gpt2 import RankAgnosticGPT2Attention, make_rank_agnostic
from hydra.utils.heads import ARCH_REGISTRY
from hydra.utils.wrapper import as_pyro_model
from tests.graph.conftest import trace_value

CONFIG: dict[str, Any] = dict(n_layer=2, n_head=2, n_embd=8, vocab_size=50, bos_token_id=0, eos_token_id=1)
HEAD_NODE = "transformer.h.0.attn.c_proj:in:head0"


def _gpt2(rank_agnostic: bool) -> GPT2LMHeadModel:
    """A deterministic small GPT-2, optionally rank-agnostic-converted."""
    torch.manual_seed(0)
    model = GPT2LMHeadModel(GPT2Config(**CONFIG))
    model.eval()
    if rank_agnostic:
        make_rank_agnostic(model)
    return model


def _token_ids() -> torch.Tensor:
    torch.manual_seed(1)
    return torch.randint(0, CONFIG["vocab_size"], (1, 4))


def test_rank_agnostic_attention_is_registered() -> None:
    """The registry keys on class name, so the swapped-in subclass needs its own
    entry -- without it every attention projection would silently resolve to no
    head geometry and expand_heads would produce zero head nodes.
    """
    assert "RankAgnosticGPT2Attention" in ARCH_REGISTRY
    assert ARCH_REGISTRY["RankAgnosticGPT2Attention"] is ARCH_REGISTRY["GPT2Attention"]


def test_rank_agnostic_graph_is_identical_to_stock() -> None:
    """The whole point: converting the model must not change its causal graph."""
    ids = _token_ids()
    stock = build_causal_graph(_gpt2(False), ids, expand_heads=True)
    agnostic = build_causal_graph(_gpt2(True), ids, expand_heads=True)

    assert set(agnostic.nodes) == set(stock.nodes)
    assert set(agnostic.edges) == set(stock.edges)
    assert nx.is_directed_acyclic_graph(agnostic)


def test_rank_agnostic_attention_swap_preserves_head_geometry() -> None:
    """Head specs come off the parent attention module, whose class changed."""
    model = _gpt2(True)
    assert isinstance(model.transformer.h[0].attn, RankAgnosticGPT2Attention)
    graph = build_causal_graph(model, _token_ids(), expand_heads=True)

    c_proj = graph.nodes["transformer.h.0.attn.c_proj"]
    assert c_proj["head_spec_in"] is not None
    assert (c_proj["head_spec_in"].n_heads, c_proj["head_spec_in"].head_dim) == (2, 4)
    assert c_proj["head_spec_out"] is None  # :out mixes heads -- the in/out trap

    # c_attn is fused qkv on the output side: 2 heads x 3 tensors per layer.
    qkv = {n for n in graph.nodes if n.startswith("transformer.h.0.attn.c_attn:out:head")}
    assert qkv == {f"transformer.h.0.attn.c_attn:out:head{h}:{t}" for h in range(2) for t in "qkv"}


def test_rank_agnostic_graph_does_not_keep_the_model_alive() -> None:
    """The world-safe forward patches close over the model and register hooks on
    it, which is exactly the shape that could reintroduce a strong reference
    from the returned graph back into the model.
    """
    model = _gpt2(True)
    ref = weakref.ref(model)
    build_causal_graph(model, _token_ids())
    del model
    gc.collect()
    assert ref() is None


def test_rank_agnostic_omitted_example_input_matches_explicit() -> None:
    """The inferred-dummy path must survive the wrapped forward: GPT-2's first
    leaf is an nn.Embedding, so the dummy is random token ids.
    """
    model = _gpt2(True)
    explicit = build_causal_graph(model, _token_ids(), expand_heads=True)
    inferred = build_causal_graph(model, expand_heads=True)
    assert set(inferred.edges) == set(explicit.edges)


def test_graph_head_node_is_a_valid_do_target() -> None:
    """A node ID from the graph is used verbatim as a pyro site and a do() key,
    with no translation step.  Results are read straight off the returned
    ``.logits`` rather than a traced site, which the world-safe
    ``GPT2Model.forward`` patch (design issue #5) is what makes possible.
    """
    model = _gpt2(True)
    ids = _token_ids()
    graph = build_causal_graph(model, ids, expand_heads=True)

    assert HEAD_NODE in graph.nodes
    assert node_to_site(graph, HEAD_NODE) == HEAD_NODE

    module_path = HEAD_NODE.split(":")[0]
    pm = as_pyro_model(model, input_sites=[module_path])
    with poutine.trace() as tr:
        pm(input_ids=ids)
    assert HEAD_NODE in tr.trace.nodes
    clean = trace_value(tr.trace, HEAD_NODE)

    # Two scenarios: zero-ablate the head, and amplify it.
    act = torch.stack([torch.zeros_like(clean[0]), clean[0] * 5.0])
    with BatchedWorldCounterfactual():
        with do(actions={HEAD_NODE: BatchedAction(act=act, event_dim=clean[0].ndim)}):
            logits = pm(input_ids=ids).logits
        # World dim survived to the returned tensor: factual + 2 scenarios.
        worlds = [gather(logits, IndexSet(batched_interventions={k}), event_dim=2).squeeze() for k in range(3)]

    assert logits.ndim > 3, "world dim should reach the returned logits"
    assert not torch.allclose(worlds[0], worlds[1]), "ablating the head should move the logits"
    assert not torch.allclose(worlds[0], worlds[2]), "amplifying the head should move the logits"


def test_intervention_reaches_only_graph_descendants() -> None:
    """The graph's reachability claims are what downstream circuit analysis
    prunes on, so they have to match what an intervention actually moves.  This
    also pins the :in/:out head wiring on a real model: c_attn runs *before*
    c_proj, so it must not be reachable from a c_proj input head.
    """
    model = _gpt2(True)
    ids = _token_ids()
    graph = build_causal_graph(model, ids, expand_heads=True)
    descendants = nx.descendants(graph, HEAD_NODE)

    upstream = "transformer.h.0.attn.c_attn"
    downstream = "transformer.h.1.attn.c_proj"
    assert upstream not in descendants
    assert downstream in descendants
    assert "lm_head" in descendants

    pm = as_pyro_model(model, input_sites=[HEAD_NODE.split(":")[0]], output_sites=[upstream, downstream])
    with poutine.trace() as tr:
        pm(input_ids=ids)
    clean = {name: trace_value(tr.trace, f"{name}:out") for name in (upstream, downstream)}
    head_act = trace_value(tr.trace, HEAD_NODE)

    with BatchedWorldCounterfactual():
        with do(actions={HEAD_NODE: BatchedAction(act=torch.zeros_like(head_act))}):
            with poutine.trace() as tr_cf:
                pm(input_ids=ids)
        ablated = {
            name: gather(
                trace_value(tr_cf.trace, f"{name}:out"),
                IndexSet(batched_interventions={1}),
                event_dim=clean[name].ndim,
            ).squeeze()
            for name in (upstream, downstream)
        }

    assert torch.allclose(ablated[upstream], clean[upstream].squeeze()), "non-descendant must be untouched"
    assert not torch.allclose(ablated[downstream], clean[downstream].squeeze()), "descendant must move"

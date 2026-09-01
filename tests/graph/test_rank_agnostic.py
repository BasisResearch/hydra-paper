"""Graph construction against the rank-agnostic models in ``hydra/models/``.

``make_rank_agnostic`` rewrites a model in ways that could each plausibly
perturb :func:`~hydra.graph.build_causal_graph`, since the graph is built by
tracing one real forward pass:

* every attention module is replaced by a ``RankAgnostic*`` subclass, and the
  head registry keys on ``type(module).__name__``;
* ``_attn_implementation`` is forced to ``"eager"``, which changes which leaf
  submodules actually fire (GPT-2's ``attn_dropout`` runs under eager but not
  sdpa) and, for the Llama-family models, is what makes ``create_causal_mask``
  emit a mask at all;
* the backbone's and the causal-LM's ``forward`` are wrapped in Python closures
  that install their own forward hooks.

The load-bearing claim these tests protect is that none of that is visible to
the graph: the rank-agnostic model yields the same nodes, the same edges and
the same head geometry as the stock one, so a graph built from either is a
valid intervention plan for the other.  The last two tests close the loop that
motivates the modules: a graph node ID is used directly as a ``do()`` target,
and the graph's reachability claims are checked against what the intervention
actually moves.

Every case runs on a small randomly-initialized config rather than a pretrained
checkpoint, so they need no network and carry no download marker.

GPT-2 and Qwen3 differ in the one place the head registry has to get right.
GPT-2 fuses q, k and v into ``c_attn`` and gives every head its own key/value
pair.  Qwen3 is grouped-query: four separate projections, with ``q_proj`` and
``o_proj`` carrying the full query-head count while ``k_proj`` and ``v_proj``
carry fewer.  ``ARCH.head_nodes`` pins that asymmetry per architecture.
"""

import gc
import weakref
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import networkx as nx
import pyro.poutine as poutine
import pytest
import torch
from chirho.counterfactual.handlers.counterfactual import BatchedAction, BatchedWorldCounterfactual
from chirho.indexed.ops import IndexSet, gather
from chirho.interventional.handlers import do
from transformers import (
    GPT2Config,
    GPT2LMHeadModel,
    LlamaConfig,
    LlamaForCausalLM,
    Qwen2Config,
    Qwen2ForCausalLM,
    Qwen3Config,
    Qwen3ForCausalLM,
)

from hydra.graph import build_causal_graph, node_to_site
from hydra.models.gpt2 import RankAgnosticGPT2Attention
from hydra.models.gpt2 import make_rank_agnostic as gpt2_patch
from hydra.models.llama import RankAgnosticLlamaAttention
from hydra.models.llama import make_rank_agnostic as llama_patch
from hydra.models.qwen2 import RankAgnosticQwen2Attention
from hydra.models.qwen2 import make_rank_agnostic as qwen2_patch
from hydra.models.qwen3 import RankAgnosticQwen3Attention
from hydra.models.qwen3 import make_rank_agnostic as qwen3_patch
from hydra.utils.heads import ARCH_REGISTRY
from hydra.utils.wrapper import as_pyro_model
from tests.graph.conftest import trace_value

VOCAB = 50


@dataclass(frozen=True)
class Arch:
    """One architecture's names and geometry, so every test below reads generic.

    :param stock_attn: Class name of the stock attention module, the key its
        :class:`~hydra.utils.heads.ArchSpec` is registered under.
    :param agnostic_attn: The ``RankAgnostic*`` subclass swapped in for it.
    :param attn_of: Returns layer 0's attention module from a model.
    :param head_node: A head site on the concatenated-head input projection.
    :param head_geometry: ``(n_heads, head_dim)`` expected on that projection.
    :param head_nodes: Node-name prefix to expected head-node count, covering
        the query/key-value split that grouped-query attention introduces.
    :param upstream: A module that runs *before* ``head_node``'s projection.
    :param downstream: The next layer's equivalent projection.
    """

    name: str
    build: Callable[[], torch.nn.Module]
    patch: Callable[[torch.nn.Module], torch.nn.Module]
    stock_attn: str
    agnostic_attn: type
    attn_of: Callable[[Any], torch.nn.Module]
    head_node: str
    head_geometry: tuple[int, int]
    head_nodes: dict[str, int]
    upstream: str
    downstream: str

    @property
    def separable(self) -> str:
        """The whole-matrix site the head sites hang off."""
        return self.head_node.split(":")[0]


GPT2_CONFIG: dict[str, Any] = dict(n_layer=2, n_head=2, n_embd=8, vocab_size=VOCAB, bos_token_id=0, eos_token_id=1)
# Llama, Qwen2 and Qwen3 share the same GQA-shaped config (4 query heads, 2
# key/value heads, head_dim=4); only the config/model/attention classes differ.
_LLAMA_FAMILY_CONFIG: dict[str, Any] = dict(
    hidden_size=16,
    intermediate_size=32,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=4,
    vocab_size=VOCAB,
)
LLAMA_CONFIG = _LLAMA_FAMILY_CONFIG
QWEN2_CONFIG = _LLAMA_FAMILY_CONFIG
QWEN3_CONFIG = _LLAMA_FAMILY_CONFIG

ARCHS = [
    Arch(
        name="gpt2",
        build=lambda: GPT2LMHeadModel(GPT2Config(**GPT2_CONFIG)),
        patch=gpt2_patch,
        stock_attn="GPT2Attention",
        agnostic_attn=RankAgnosticGPT2Attention,
        attn_of=lambda m: m.transformer.h[0].attn,
        head_node="transformer.h.0.attn.c_proj:in:head0",
        head_geometry=(2, 4),
        # fused qkv: one node per head per tensor, so 2 heads x 3 tensors.
        head_nodes={"transformer.h.0.attn.c_attn:out:head": 6},
        upstream="transformer.h.0.attn.c_attn",
        downstream="transformer.h.1.attn.c_proj",
    ),
    Arch(
        name="llama",
        build=lambda: LlamaForCausalLM(LlamaConfig(**LLAMA_CONFIG)),
        patch=llama_patch,
        stock_attn="LlamaAttention",
        agnostic_attn=RankAgnosticLlamaAttention,
        attn_of=lambda m: m.model.layers[0].self_attn,
        head_node="model.layers.0.self_attn.o_proj:in:head0",
        head_geometry=(4, 4),
        head_nodes={
            "model.layers.0.self_attn.q_proj:out:head": 4,
            "model.layers.0.self_attn.k_proj:out:head": 2,
            "model.layers.0.self_attn.v_proj:out:head": 2,
            "model.layers.0.self_attn.o_proj:in:head": 4,
        },
        upstream="model.layers.0.self_attn.q_proj",
        downstream="model.layers.1.self_attn.o_proj",
    ),
    Arch(
        name="qwen2",
        build=lambda: Qwen2ForCausalLM(Qwen2Config(**QWEN2_CONFIG)),
        patch=qwen2_patch,
        stock_attn="Qwen2Attention",
        agnostic_attn=RankAgnosticQwen2Attention,
        attn_of=lambda m: m.model.layers[0].self_attn,
        head_node="model.layers.0.self_attn.o_proj:in:head0",
        head_geometry=(4, 4),
        head_nodes={
            "model.layers.0.self_attn.q_proj:out:head": 4,
            "model.layers.0.self_attn.k_proj:out:head": 2,
            "model.layers.0.self_attn.v_proj:out:head": 2,
            "model.layers.0.self_attn.o_proj:in:head": 4,
        },
        upstream="model.layers.0.self_attn.q_proj",
        downstream="model.layers.1.self_attn.o_proj",
    ),
    Arch(
        name="qwen3",
        build=lambda: Qwen3ForCausalLM(Qwen3Config(**QWEN3_CONFIG)),
        patch=qwen3_patch,
        stock_attn="Qwen3Attention",
        agnostic_attn=RankAgnosticQwen3Attention,
        attn_of=lambda m: m.model.layers[0].self_attn,
        head_node="model.layers.0.self_attn.o_proj:in:head0",
        head_geometry=(4, 4),
        head_nodes={
            "model.layers.0.self_attn.q_proj:out:head": 4,
            "model.layers.0.self_attn.k_proj:out:head": 2,
            "model.layers.0.self_attn.v_proj:out:head": 2,
            "model.layers.0.self_attn.o_proj:in:head": 4,
        },
        upstream="model.layers.0.self_attn.q_proj",
        downstream="model.layers.1.self_attn.o_proj",
    ),
]


@pytest.fixture(params=ARCHS, ids=lambda a: a.name)
def arch(request: pytest.FixtureRequest) -> Arch:
    return request.param


def _model(arch: Arch, rank_agnostic: bool) -> torch.nn.Module:
    """A deterministic small model, optionally rank-agnostic-converted."""
    torch.manual_seed(0)
    model = arch.build()
    model.eval()
    if rank_agnostic:
        arch.patch(model)
    return model


def _token_ids() -> torch.Tensor:
    torch.manual_seed(1)
    return torch.randint(0, VOCAB, (1, 4))


def test_rank_agnostic_attention_is_registered(arch: Arch) -> None:
    """The registry keys on class name, so the swapped-in subclass needs its own
    entry: without it, every attention projection would silently resolve to no
    head geometry and expand_heads would produce zero head nodes.
    """
    assert arch.agnostic_attn.__name__ in ARCH_REGISTRY
    assert ARCH_REGISTRY[arch.agnostic_attn.__name__] is ARCH_REGISTRY[arch.stock_attn]


def test_rank_agnostic_logits_match_stock(arch: Arch) -> None:
    """Patching rewrites axis arguments only, so ordinary rank-3 input is
    untouched.  This is also what catches a model left on SDPA: the eager kernel
    the patch installs would then get no causal mask and attend forward in time.
    """
    ids = _token_ids()
    with torch.no_grad():
        stock = _model(arch, False)(ids).logits
        agnostic = _model(arch, True)(ids).logits
    assert torch.allclose(stock, agnostic, atol=1e-5)


def test_rank_agnostic_forces_eager_attention(arch: Arch) -> None:
    """The eager kernel is the only one that broadcasts leading world dims, and
    for the Llama-family masks it is also what makes a causal mask exist.
    """
    model = _model(arch, True)
    for module in model.modules():
        config = getattr(module, "config", None)
        if config is not None:
            assert config._attn_implementation == "eager"


def test_rank_agnostic_graph_is_identical_to_stock(arch: Arch) -> None:
    """The whole point: converting the model must not change its causal graph."""
    ids = _token_ids()
    stock = build_causal_graph(_model(arch, False), ids, expand_heads=True)
    agnostic = build_causal_graph(_model(arch, True), ids, expand_heads=True)

    assert set(agnostic.nodes) == set(stock.nodes)
    assert set(agnostic.edges) == set(stock.edges)
    assert nx.is_directed_acyclic_graph(agnostic)


def test_rank_agnostic_attention_swap_preserves_head_geometry(arch: Arch) -> None:
    """Head specs come off the parent attention module, whose class changed."""
    model = _model(arch, True)
    assert isinstance(arch.attn_of(model), arch.agnostic_attn)
    graph = build_causal_graph(model, _token_ids(), expand_heads=True)

    projection = graph.nodes[arch.separable]
    assert projection["head_spec_in"] is not None
    spec = projection["head_spec_in"]
    assert (spec.n_heads, spec.head_dim) == arch.head_geometry
    assert projection["head_spec_out"] is None  # :out mixes heads (the in/out trap)

    for prefix, expected in arch.head_nodes.items():
        found = {n for n in graph.nodes if n.startswith(prefix)}
        assert len(found) == expected, f"{prefix}: {sorted(found)}"


def test_rank_agnostic_graph_does_not_keep_the_model_alive(arch: Arch) -> None:
    """The world-safe forward patches close over the model and register hooks on
    it, which is exactly the shape that could reintroduce a strong reference
    from the returned graph back into the model.
    """
    model = _model(arch, True)
    ref = weakref.ref(model)
    build_causal_graph(model, _token_ids())
    del model
    gc.collect()
    assert ref() is None


def test_rank_agnostic_omitted_example_input_matches_explicit(arch: Arch) -> None:
    """The inferred-dummy path must survive the wrapped forward: the first leaf
    of either model is an nn.Embedding, so the dummy is random token ids.
    """
    model = _model(arch, True)
    explicit = build_causal_graph(model, _token_ids(), expand_heads=True)
    inferred = build_causal_graph(model, expand_heads=True)
    assert set(inferred.edges) == set(explicit.edges)


def test_graph_head_node_is_a_valid_do_target(arch: Arch) -> None:
    """A node ID from the graph is used verbatim as a pyro site and a do() key,
    with no translation step.  Results are read straight off the returned
    ``.logits``, which the world-safe backbone and lm-head patches make
    possible.
    """
    model = _model(arch, True)
    ids = _token_ids()
    graph = build_causal_graph(model, ids, expand_heads=True)

    assert arch.head_node in graph.nodes
    assert node_to_site(graph, arch.head_node) == arch.head_node

    pm = as_pyro_model(model, input_sites=[arch.separable])
    with poutine.trace() as tr:
        pm(input_ids=ids)
    assert arch.head_node in tr.trace.nodes
    clean = trace_value(tr.trace, arch.head_node)

    # Two scenarios: zero-ablate the head, and amplify it.
    act = torch.stack([torch.zeros_like(clean[0]), clean[0] * 5.0])
    with BatchedWorldCounterfactual():
        with do(actions={arch.head_node: BatchedAction(act=act, event_dim=clean[0].ndim)}):
            logits = pm(input_ids=ids).logits
        # World dim survived to the returned tensor: factual + 2 scenarios.
        worlds = [gather(logits, IndexSet(batched_interventions={k}), event_dim=2).squeeze() for k in range(3)]

    assert logits.ndim > 3, "world dim should reach the returned logits"
    assert not torch.allclose(worlds[0], worlds[1]), "ablating the head should move the logits"
    assert not torch.allclose(worlds[0], worlds[2]), "amplifying the head should move the logits"


def test_intervention_reaches_only_graph_descendants(arch: Arch) -> None:
    """The graph's reachability claims are what downstream circuit analysis
    prunes on, so they have to match what an intervention actually moves.  This
    also pins the :in/:out head wiring on a real model: the query projection
    runs *before* the output projection, so it must not be reachable from an
    output-projection input head.
    """
    model = _model(arch, True)
    ids = _token_ids()
    graph = build_causal_graph(model, ids, expand_heads=True)
    descendants = nx.descendants(graph, arch.head_node)

    assert arch.upstream not in descendants
    assert arch.downstream in descendants
    assert "lm_head" in descendants

    pm = as_pyro_model(model, input_sites=[arch.separable], output_sites=[arch.upstream, arch.downstream])
    with poutine.trace() as tr:
        pm(input_ids=ids)
    clean = {name: trace_value(tr.trace, f"{name}:out") for name in (arch.upstream, arch.downstream)}
    head_act = trace_value(tr.trace, arch.head_node)

    with BatchedWorldCounterfactual():
        with do(actions={arch.head_node: BatchedAction(act=torch.zeros_like(head_act))}):
            with poutine.trace() as tr_cf:
                pm(input_ids=ids)
        ablated = {
            name: gather(
                trace_value(tr_cf.trace, f"{name}:out"),
                IndexSet(batched_interventions={1}),
                event_dim=clean[name].ndim,
            ).squeeze()
            for name in (arch.upstream, arch.downstream)
        }

    assert torch.allclose(ablated[arch.upstream], clean[arch.upstream].squeeze()), "non-descendant must be untouched"
    assert not torch.allclose(ablated[arch.downstream], clean[arch.downstream].squeeze()), "descendant must move"

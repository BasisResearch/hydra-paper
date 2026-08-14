"""``downstream_of`` truth tables, at module, head and token-position granularity.

The reachability answer is what callers prune interventions on, so a wrong
"not downstream" silently drops a real edge from a circuit.  These tests pin
the answer for named site pairs rather than for whole-graph invariants, and
:func:`test_not_downstream_is_never_contradicted` grounds every negative entry
by running the intervention on the rank-agnostic GPT-2 and checking nothing
moved.  Positive entries are deliberately not required to be exact --
:func:`test_downstream_claims_are_conservative` pins a case where the graph
over-approximates on purpose.

Sites are shaped like the ones ``docs/source/pci_prototype.ipynb`` uses:
``<attn>.c_proj:in:head{h}:posEND`` for a single head at the final token, and
``lm_head:out:pos{tag}`` for that token's logits.
"""

import networkx as nx
import pyro.poutine as poutine
import pytest
import torch
from chirho.interventional.handlers import do
from transformers import GPT2Config, GPT2LMHeadModel

from hydra.graph import build_causal_graph, downstream_of, expand_positions
from hydra.models.gpt2 import make_rank_agnostic
from hydra.utils.wrapper import as_pyro_model
from tests.graph.conftest import trace_value

N_TOKENS, END, MID = 5, 4, 2
L0, L1, L2 = (f"transformer.h.{i}.attn" for i in range(3))
SITE = f"{L1}.c_proj:in"
POSITIONS = {SITE: {"END": END, "MID": MID}, "lm_head:out": {"END": END, "MID": MID}}


def _model() -> GPT2LMHeadModel:
    torch.manual_seed(0)
    config = GPT2Config(n_layer=3, n_head=2, n_embd=8, vocab_size=50, bos_token_id=0, eos_token_id=1)
    model = GPT2LMHeadModel(config).eval()
    make_rank_agnostic(model)
    return model


def _token_ids() -> torch.Tensor:
    torch.manual_seed(1)
    return torch.randint(0, 50, (1, N_TOKENS))


@pytest.fixture(scope="module")
def head_graph() -> nx.DiGraph:
    return build_causal_graph(_model(), _token_ids(), expand_heads=True)


@pytest.fixture(scope="module")
def position_graph(head_graph: nx.DiGraph) -> nx.DiGraph:
    return expand_positions(head_graph, POSITIONS)


# (source, target, is target downstream of source?)
HEAD_CASES = [
    # An :out head really does feed the :in heads of the module it flows into.
    (f"{L0}.c_attn:out:head1:q", f"{L0}.c_proj:in:head1", True),
    (f"{L0}.c_attn:out:head1:q", f"{L0}.c_proj:in:head0", True),
    # Parallel slices of one tensor are never ordered, in either direction.
    (f"{L0}.c_proj:in:head1", f"{L0}.c_proj:in:head0", False),
    (f"{L0}.c_attn:out:head0:q", f"{L0}.c_attn:out:head0:k", False),
    # An :in head precedes its own module; an :out head follows it.
    (f"{L0}.c_proj:in:head0", f"{L0}.c_proj", True),
    (f"{L0}.c_attn:out:head0:q", f"{L0}.c_attn", False),
    # Across blocks, and never backwards.
    (f"{L0}.c_proj:in:head0", "lm_head", True),
    (f"{L0}.c_proj:in:head0", f"{L2}.c_proj:in:head1", True),
    (f"{L2}.c_proj:in:head0", f"{L0}.c_attn", False),
    ("transformer.wte", f"{L2}.c_proj:in:head0", True),
    (f"{L2}.c_proj:in:head0", "transformer.wte", False),
]

POSITION_CASES = [
    # Same token: ordinary downstream flow.
    (f"{SITE}:head1:posEND", "lm_head:out:posEND", True),
    (f"{SITE}:head1:posMID", "lm_head:out:posMID", True),
    # A causal mask lets a token reach later tokens, never earlier ones.
    (f"{SITE}:head1:posMID", "lm_head:out:posEND", True),
    (f"{SITE}:head1:posEND", "lm_head:out:posMID", False),
    (f"{SITE}:head1:posEND", f"{L2}.c_attn:out:head0:q:posEND", True),
    (f"{SITE}:head1:posEND", f"{L2}.c_attn:out:head0:q:posMID", False),
    (f"{SITE}:head1:posMID", f"{L2}.c_attn:out:head0:q:posEND", True),
    # The PCI primary/backup pair: two heads of one site at the same token are
    # simultaneous, so ablating one cannot move the other.
    (f"{SITE}:head1:posEND", f"{SITE}:head0:posEND", False),
    (f"{SITE}:head1:posEND", f"{SITE}:head0:posMID", False),
    # Two tokens of one head slice are parallel too.
    (f"{SITE}:head1:posEND", f"{SITE}:head1:posMID", False),
    # An unsplit node upstream stands for every token, so it reaches them all.
    ("transformer.wte", "lm_head:out:posMID", True),
    ("transformer.wte", f"{SITE}:head1:posEND", True),
    ("lm_head:out:posEND", "transformer.wte", False),
]


@pytest.mark.parametrize(("source", "target", "expected"), HEAD_CASES)
def test_head_granularity_truth_table(head_graph: nx.DiGraph, source: str, target: str, expected: bool) -> None:
    assert source in head_graph and target in head_graph
    assert (target in downstream_of(head_graph, source)) is expected


@pytest.mark.parametrize(("source", "target", "expected"), POSITION_CASES)
def test_position_granularity_truth_table(position_graph: nx.DiGraph, source: str, target: str, expected: bool) -> None:
    assert source in position_graph and target in position_graph
    assert (target in downstream_of(position_graph, source)) is expected


def test_downstream_of_several_sources_is_their_union(position_graph: nx.DiGraph) -> None:
    a, b = f"{SITE}:head0:posMID", f"{SITE}:head1:posEND"
    assert downstream_of(position_graph, [a, b]) == downstream_of(position_graph, a) | downstream_of(position_graph, b)
    # The wider-reaching source subsumes the narrower one here, so the union is
    # a strict superset of either alone -- not an accidental tie.
    assert downstream_of(position_graph, [a, b]) > downstream_of(position_graph, b)


def test_downstream_of_rejects_unknown_source(position_graph: nx.DiGraph) -> None:
    with pytest.raises(ValueError, match="not in the graph"):
        downstream_of(position_graph, f"{SITE}:head0:posNOPE")


def _measure(source: str, target: str) -> bool:
    """Zero-ablate ``source`` and report whether ``target``'s activation moves."""
    model, ids = _model(), _token_ids()
    pm = as_pyro_model(
        model,
        input_sites=[f"{L1}.c_proj"],
        output_sites=[f"{L2}.c_attn", "lm_head"],
        split_positions={**POSITIONS, f"{L2}.c_attn:out": {"END": END, "MID": MID}},
    )
    with poutine.trace() as clean_trace:
        pm(input_ids=ids)
    traced = clean_trace.trace.nodes
    if source not in traced or target not in traced:
        pytest.skip(f"not both traceable as pyro sites: {source!r} -> {target!r}")

    baseline = trace_value(clean_trace.trace, target).clone()
    with do(actions={source: torch.zeros_like(trace_value(clean_trace.trace, source))}):
        with poutine.trace() as cf_trace:
            pm(input_ids=ids)
    return not torch.allclose(trace_value(cf_trace.trace, target), baseline)


@pytest.mark.parametrize(
    ("source", "target"), [(source, target) for source, target, expected in POSITION_CASES if not expected]
)
def test_not_downstream_is_never_contradicted(source: str, target: str) -> None:
    """The guarantee callers prune on: "not downstream" must mean no effect.

    This is the direction that has to be exact.  The converse is deliberately
    not asserted -- see :func:`test_downstream_claims_are_conservative`.
    """
    assert _measure(source, target) is False, (
        f"graph says {target} is NOT downstream of {source}, but the intervention moved it"
    )


def test_downstream_claims_are_conservative() -> None:
    """ "Downstream" may over-approximate at position granularity, and does here.

    ``expand_positions`` lets a token reach every later token, which is the
    weakest assumption a causal mask permits.  Real mixing happens only inside
    attention: a ``q`` projection is position-wise, so token MID cannot reach
    ``q`` at token END even though the graph allows it.  Encoding where mixing
    occurs would tighten this; over-approximating keeps pruning safe meanwhile.
    """
    graph = expand_positions(build_causal_graph(_model(), _token_ids(), expand_heads=True), POSITIONS)
    source, target = f"{SITE}:head1:posMID", f"{L2}.c_attn:out:head0:q:posEND"

    assert target in downstream_of(graph, source)
    assert _measure(source, target) is False

import unittest.mock
from collections.abc import Sequence
from typing import cast

import networkx as nx
import pyro
import pyro.poutine as poutine
import pytest
import torch
from chirho.counterfactual.handlers.counterfactual import BatchedAction, BatchedWorldCounterfactual
from chirho.indexed.ops import IndexSet, gather
from chirho.interventional.handlers import do

from hydra.samplers.candidates import CausalCandidateSampler
from hydra.samplers.witnesses import ConditionalWitnessSampler, WitnessSampler
from tests.samplers._support import DEVICES, pool_model

ACT_CANDIDATE = 5.0  # intervened candidate value, far from the unit-Normal observed values
ACT_WITNESS = -5.0  # intervened witness value, distinguishable from both ACT_CANDIDATE and the observed values


def _path_graph() -> nx.DiGraph:
    return nx.DiGraph([("a", "b"), ("b", "c"), ("c", "d")])


def _disjoint_branches_graph() -> nx.DiGraph:
    return nx.DiGraph([("c1", "w1"), ("c2", "w2")])


def _single_candidate_three_witnesses_graph() -> nx.DiGraph:
    return nx.DiGraph([("c", "w1"), ("c", "w2"), ("c", "w3")])


def _leaf_and_nonleaf_graph() -> nx.DiGraph:
    graph = nx.DiGraph([("c1", "w1")])
    graph.add_node("c2")
    return graph


def _two_candidate_graph() -> nx.DiGraph:
    return nx.DiGraph([("c1", "w1"), ("c1", "w2"), ("c2", "w3"), ("c2", "w4"), ("c2", "w5")])


def _candidate_chain_graph() -> nx.DiGraph:
    # c1 -> c2 -> w1; c2 -> w2. c2 is a candidate, and a valid witness in
    # worlds where it is not active.
    return nx.DiGraph([("c1", "c2"), ("c2", "w1"), ("c2", "w2")])


def _nonleaf_with_two_witnesses_and_a_leaf_candidate_graph() -> nx.DiGraph:
    # c1 -> w1, w2; c2 is an isolated leaf. The pool is valid, but the
    # selection {c2} has no eligible witness.
    graph = nx.DiGraph([("c1", "w1"), ("c1", "w2")])
    graph.add_node("c2")
    return graph


def _fully_self_contained_chain_graph() -> nx.DiGraph:
    # c1 -> c2 -> c3 with c3 terminal. Every candidate is reachable only from
    # other candidates, so selecting all three self-excludes everything.
    return nx.DiGraph([("c1", "c2"), ("c2", "c3")])


def _isolated_leaf_graph() -> nx.DiGraph:
    graph = nx.DiGraph()
    graph.add_node("leaf")
    return graph


@pytest.mark.parametrize(
    ("graph", "candidate_names", "match"),
    [
        pytest.param(_path_graph(), [], "non-empty", id="empty_candidate_names"),
        pytest.param(_path_graph(), ["a", "a"], "duplicate", id="duplicate_candidate_names"),
        pytest.param(_path_graph(), ["not_a_node"], "not present in graph", id="candidate_not_in_graph"),
        pytest.param(_isolated_leaf_graph(), ["leaf"], "no possible witnesses", id="candidate_no_descendants"),
    ],
)
def test_rejects_invalid_construction_arguments(graph: nx.DiGraph, candidate_names: list[str], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        WitnessSampler(graph=graph, candidate_names=candidate_names, k=0, mode="drop")


@pytest.mark.parametrize("tau", [0.0, -1.0])
def test_rejects_non_positive_tau_at_construction(tau: float) -> None:
    with pytest.raises(ValueError, match="tau must be positive"):
        WitnessSampler(graph=_disjoint_branches_graph(), candidate_names=["c1", "c2"], k=0, mode="drop", tau=tau)


@pytest.mark.parametrize("k_drop", [-1, 4])
def test_rejects_k_out_of_range(k_drop: int) -> None:
    with pytest.raises(ValueError, match="k must satisfy"):
        WitnessSampler(graph=_single_candidate_three_witnesses_graph(), candidate_names=["c"], k=k_drop, mode="drop")


@pytest.mark.parametrize("k_drop", [0, 1, 2, 3])
def test_construction_succeeds_at_k_boundaries(k_drop: int) -> None:
    WitnessSampler(graph=_single_candidate_three_witnesses_graph(), candidate_names=["c"], k=k_drop, mode="drop")


def test_construction_succeeds_with_a_leaf_candidate_present() -> None:
    sampler = WitnessSampler(graph=_leaf_and_nonleaf_graph(), candidate_names=["c1", "c2"], k=0, mode="drop")
    assert sampler.witness_names == ["w1"]


def test_witness_names_are_the_union_of_descendants() -> None:
    sampler = WitnessSampler(graph=_path_graph(), candidate_names=["a"], k=0, mode="drop")
    assert sampler.witness_names == ["b", "c", "d"]


def test_block_excludes_named_nodes_from_the_pool() -> None:
    sampler = WitnessSampler(
        graph=_single_candidate_three_witnesses_graph(), candidate_names=["c"], k=0, mode="drop", block=["w2"]
    )
    assert sampler.witness_names == ["w1", "w3"]


def test_block_does_not_cascade_to_nodes_only_reachable_through_it() -> None:
    # w2's only path in is through w1, which is blocked. w2 must survive.
    graph = nx.DiGraph([("c", "w1"), ("w1", "w2")])
    sampler = WitnessSampler(graph=graph, candidate_names=["c"], k=0, mode="drop", block=["w1"])
    assert sampler.witness_names == ["w2"]


def test_block_can_exclude_a_candidate_that_would_otherwise_be_a_witness() -> None:
    sampler = WitnessSampler(
        graph=_candidate_chain_graph(), candidate_names=["c1", "c2"], k=0, mode="drop", block=["c2"]
    )
    assert sampler.witness_names == ["w1", "w2"]


def test_block_raises_when_it_empties_the_pool() -> None:
    graph = _single_candidate_three_witnesses_graph()
    with pytest.raises(ValueError, match="no possible witnesses"):
        WitnessSampler(graph=graph, candidate_names=["c"], k=0, mode="drop", block=["w1", "w2", "w3"])


def test_downstream_indicator_matches_graph_structure() -> None:
    sampler = WitnessSampler(graph=_disjoint_branches_graph(), candidate_names=["c1", "c2"], k=0, mode="drop")
    assert sampler.witness_names == ["w1", "w2"]
    torch.testing.assert_close(sampler.downstream_indicator, torch.tensor([[True, False], [False, True]]))


def test_is_self_matches_candidates_that_are_also_witnesses() -> None:
    sampler = WitnessSampler(graph=_candidate_chain_graph(), candidate_names=["c1", "c2"], k=0, mode="drop")
    assert sampler.witness_names == ["c2", "w1", "w2"]
    torch.testing.assert_close(sampler.is_self, torch.tensor([[False, False, False], [True, False, False]]))


def test_logits_is_a_plain_parameter_not_pyro_param() -> None:
    sampler = WitnessSampler(graph=_single_candidate_three_witnesses_graph(), candidate_names=["c"], k=0, mode="drop")
    assert type(sampler.logits) is torch.nn.Parameter
    torch.testing.assert_close(sampler.logits, torch.zeros(3))


def test_sample_returns_one_tensor_per_witness() -> None:
    pyro.set_rng_seed(0)
    sampler = WitnessSampler(graph=_single_candidate_three_witnesses_graph(), candidate_names=["c"], k=1, mode="drop")
    candidate_mask = {"c": torch.ones(5)}
    result = sampler.sample(candidate_mask)
    assert set(result.keys()) == {"w1", "w2", "w3"}
    for tensor in result.values():
        assert tensor.shape == (5,)


def test_sample_values_are_zero_or_one() -> None:
    pyro.set_rng_seed(0)
    sampler = WitnessSampler(graph=_single_candidate_three_witnesses_graph(), candidate_names=["c"], k=1, mode="drop")
    candidate_mask = {"c": torch.ones(8)}
    result = sampler.sample(candidate_mask)
    stacked = torch.stack(list(result.values()), dim=-1)
    assert torch.isin(stacked, torch.tensor([0.0, 1.0])).all()


def test_eligibility_restricts_witnesses_to_the_selected_branch() -> None:
    pyro.set_rng_seed(0)
    sampler = WitnessSampler(graph=_disjoint_branches_graph(), candidate_names=["c1", "c2"], k=0, mode="drop")

    only_c1 = sampler.sample({"c1": torch.tensor([1.0]), "c2": torch.tensor([0.0])})
    assert only_c1["w1"].item() == 1.0
    assert only_c1["w2"].item() == 0.0

    only_c2 = sampler.sample({"c1": torch.tensor([0.0]), "c2": torch.tensor([1.0])})
    assert only_c2["w1"].item() == 0.0
    assert only_c2["w2"].item() == 1.0

    both = sampler.sample({"c1": torch.tensor([1.0]), "c2": torch.tensor([1.0])})
    assert both["w1"].item() == 1.0
    assert both["w2"].item() == 1.0


def test_different_worlds_in_one_batched_call_get_different_witness_pools() -> None:
    """In one batched call, worlds with disjoint active candidates get disjoint
    witness pools, with no cross-row leakage.

    k=0, mode="drop" makes eligible the final witness mask, so the test is deterministic.
    """
    graph = _two_candidate_graph()  # c1 -> w1, w2 ; c2 -> w3, w4, w5
    sampler = WitnessSampler(graph=graph, candidate_names=["c1", "c2"], k=0, mode="drop")

    candidate_mask = {
        "c1": torch.tensor([1.0, 0.0, 1.0]),  # world 0: c1 active, world 1: off, world 2: both active
        "c2": torch.tensor([0.0, 1.0, 1.0]),  # world 0: off, world 1: c2 active, world 2: both active
    }
    result = sampler.sample(candidate_mask)
    stacked = torch.stack([result[w] for w in sampler.witness_names], dim=-1)  # (3, 5)

    world0, world1, world2 = stacked[0], stacked[1], stacked[2]
    torch.testing.assert_close(world0, torch.tensor([1.0, 1.0, 0.0, 0.0, 0.0]))  # {w1, w2}
    torch.testing.assert_close(world1, torch.tensor([0.0, 0.0, 1.0, 1.0, 1.0]))  # {w3, w4, w5}
    torch.testing.assert_close(world2, torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0]))  # both

    assert not (world0.bool() & world1.bool()).any(), "worlds 0 and 1 share a witness despite disjoint candidates"


@pytest.mark.parametrize(
    ("graph", "candidate_names", "k_drop", "candidate_mask"),
    [
        pytest.param(
            _single_candidate_three_witnesses_graph(), ["c"], 2, {"c": torch.ones(50)}, id="k_drop_at_boundary"
        ),
        pytest.param(
            _two_candidate_graph(),
            ["c1", "c2"],
            1,
            {"c1": torch.ones(50), "c2": torch.zeros(50)},
            id="other_candidates_present",
        ),
    ],
)
def test_at_least_one_witness_always_survives(
    graph: nx.DiGraph, candidate_names: list[str], k_drop: int, candidate_mask: dict[str, torch.Tensor]
) -> None:
    pyro.set_rng_seed(0)
    sampler = WitnessSampler(graph=graph, candidate_names=candidate_names, k=k_drop, mode="drop")
    result = sampler.sample(candidate_mask)
    stacked = torch.stack(list(result.values()), dim=-1)
    assert (stacked.sum(dim=-1) >= 1).all()


def test_at_least_one_witness_survives_even_when_k_drop_equals_the_whole_pool() -> None:
    # Without the rescue, k=3 over the whole pool would drop every eligible
    # witness; soft_topk fills the rest of the quota with ineligible -inf entries.
    pyro.set_rng_seed(0)
    sampler = WitnessSampler(graph=_single_candidate_three_witnesses_graph(), candidate_names=["c"], k=3, mode="drop")
    result = sampler.sample({"c": torch.tensor([1.0])})
    stacked = torch.stack(list(result.values()), dim=-1)
    assert stacked.sum(dim=-1).item() == 1.0


def test_rescue_protects_the_highest_logit_eligible_witness() -> None:
    sampler = WitnessSampler(graph=_single_candidate_three_witnesses_graph(), candidate_names=["c"], k=3, mode="drop")
    with torch.no_grad():
        sampler.logits.copy_(torch.tensor([0.1, 0.2, 5.0]))  # w3 (index 2) clearly highest
    result = sampler.sample({"c": torch.tensor([1.0])})
    assert result["w1"].item() == 0.0
    assert result["w2"].item() == 0.0
    assert result["w3"].item() == 1.0


def _mixed_scenario_graph() -> nx.DiGraph:
    # c1 -> w1, w2, w3 (3 eligible witnesses when active alone: a normal drop)
    # c2 -> w1 (1 eligible witness when active alone: forces the rescue)
    # c3 -> nothing (0 eligible witnesses when active alone)
    graph = nx.DiGraph([("c1", "w1"), ("c1", "w2"), ("c1", "w3"), ("c2", "w1")])
    graph.add_node("c3")
    return graph


def test_batched_sample_matches_an_independent_per_row_computation() -> None:
    # One call under one k batches a normal drop, a rescue and a zero-eligible
    # row; each row must equal its hand-computed answer, so rows do not leak.
    # Zero noise makes scores = -biased exactly.
    sampler = WitnessSampler(graph=_mixed_scenario_graph(), candidate_names=["c1", "c2", "c3"], k=1, mode="drop")
    with torch.no_grad():
        sampler.logits.copy_(torch.tensor([0.1, 0.2, 0.3]))  # w1 lowest, w3 highest

    candidate_mask = {
        # world 0, only c1: eligible={w1,w2,w3} and k=1 < 3, so the lowest logit (w1) drops
        # world 1, only c2: eligible={w1} and k=1 >= 1, so the rescue keeps w1
        # world 2, only c3: eligible={}, so all zero
        "c1": torch.tensor([1.0, 0.0, 0.0]),
        "c2": torch.tensor([0.0, 1.0, 0.0]),
        "c3": torch.tensor([0.0, 0.0, 1.0]),
    }
    with poutine.condition(data={"witnesses_drop_noise": torch.zeros(3, 3)}):
        result = sampler.sample(candidate_mask)

    stacked = torch.stack([result["w1"], result["w2"], result["w3"]], dim=-1)
    expected = torch.tensor(
        [
            [0.0, 1.0, 1.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ]
    )
    torch.testing.assert_close(stacked, expected)


def test_eligibility_gradient_saturates_for_a_witness_with_multiple_connecting_candidates() -> None:
    graph = nx.DiGraph([("c1", "w"), ("c2", "w")])
    sampler = WitnessSampler(graph=graph, candidate_names=["c1", "c2"], k=0, mode="drop")

    one_candidate = torch.tensor([[1.0, 0.0]], requires_grad=True)
    sampler.sample({"c1": one_candidate[:, 0], "c2": one_candidate[:, 1]})["w"].sum().backward()
    assert one_candidate.grad is not None
    grad_one = one_candidate.grad[0, 0].item()

    both_candidates = torch.tensor([[1.0, 1.0]], requires_grad=True)
    sampler.sample({"c1": both_candidates[:, 0], "c2": both_candidates[:, 1]})["w"].sum().backward()
    assert both_candidates.grad is not None
    grad_both = both_candidates.grad[0, 0].item()

    assert grad_both < grad_one


def test_sample_gradient_reaches_witness_logits() -> None:
    pyro.set_rng_seed(0)
    sampler = WitnessSampler(graph=_single_candidate_three_witnesses_graph(), candidate_names=["c"], k=1, mode="drop")
    candidate_mask = {"c": torch.ones(4)}
    result = sampler.sample(candidate_mask)
    loss = torch.stack(list(result.values())).sum()
    loss.backward()
    assert sampler.logits.grad is not None
    assert torch.all(sampler.logits.grad != 0)


def test_sample_gradient_reaches_witness_logits_even_when_rescue_fires() -> None:
    pyro.set_rng_seed(0)
    sampler = WitnessSampler(graph=_single_candidate_three_witnesses_graph(), candidate_names=["c"], k=3, mode="drop")
    result = sampler.sample({"c": torch.ones(4)})
    loss = torch.stack(list(result.values())).sum()
    loss.backward()
    assert sampler.logits.grad is not None
    assert torch.any(sampler.logits.grad != 0)


def test_sample_gradient_reaches_upstream_candidate_logits() -> None:
    pyro.set_rng_seed(0)
    graph = _two_candidate_graph()
    causal_sampler = CausalCandidateSampler(candidate_names=["c1", "c2"], k=1)
    witness_sampler = WitnessSampler(graph=graph, candidate_names=["c1", "c2"], k=1, mode="drop")

    candidate_mask = causal_sampler.sample(num_samples=16)
    result = witness_sampler.sample(candidate_mask)
    loss = torch.stack(list(result.values())).sum()
    loss.backward()

    assert causal_sampler.logits.grad is not None
    assert torch.any(causal_sampler.logits.grad != 0)


def test_do_on_the_drop_scores_site_pins_which_witness_is_dropped() -> None:
    sampler = WitnessSampler(graph=_single_candidate_three_witnesses_graph(), candidate_names=["c"], k=1, mode="drop")
    candidate_mask = {"c": torch.tensor([1.0])}
    with do(actions={"witnesses_drop_scores": torch.tensor([[8.0, -8.0, -8.0]])}):
        result = sampler.sample(candidate_mask)
    assert result["w1"].item() == 0.0
    assert result["w2"].item() == 1.0
    assert result["w3"].item() == 1.0


def test_custom_name_is_used_for_the_underlying_sites() -> None:
    sampler = WitnessSampler(
        graph=_single_candidate_three_witnesses_graph(), candidate_names=["c"], k=1, mode="drop", name="custom"
    )
    candidate_mask = {"c": torch.tensor([1.0])}
    with do(actions={"custom_drop_scores": torch.tensor([[8.0, -8.0, -8.0]])}):
        result = sampler.sample(candidate_mask)
    assert result["w1"].item() == 0.0


def test_custom_tau_changes_the_gradient() -> None:
    torch.manual_seed(0)
    graph = _single_candidate_three_witnesses_graph()
    sharp = WitnessSampler(graph=graph, candidate_names=["c"], k=1, mode="drop", tau=0.05)
    flat = WitnessSampler(graph=graph, candidate_names=["c"], k=1, mode="drop", tau=5.0)

    noise = torch.distributions.Gumbel(0.0, 1.0).sample((1, 3))
    candidate_mask = {"c": torch.tensor([1.0])}
    with poutine.condition(data={"witnesses_drop_noise": noise}):
        sharp.sample(candidate_mask)["w1"].sum().backward()
    with poutine.condition(data={"witnesses_drop_noise": noise}):
        flat.sample(candidate_mask)["w1"].sum().backward()

    assert sharp.logits.grad is not None
    assert flat.logits.grad is not None
    assert not torch.allclose(sharp.logits.grad, flat.logits.grad)


@pytest.mark.parametrize(
    ("candidate_mask", "match"),
    [
        pytest.param({}, "missing", id="missing_the_only_candidate"),
        pytest.param({"c": torch.ones(4), "extra": torch.ones(4)}, "unexpected", id="extra_unknown_candidate"),
    ],
)
def test_rejects_candidate_mask_not_covering_exactly_candidate_names(
    candidate_mask: dict[str, torch.Tensor], match: str
) -> None:
    sampler = WitnessSampler(graph=_single_candidate_three_witnesses_graph(), candidate_names=["c"], k=1, mode="drop")
    with pytest.raises(ValueError, match=match):
        sampler.sample(candidate_mask)


@pytest.mark.parametrize(
    ("candidate_mask", "expected"),
    [
        pytest.param({"c1": torch.tensor([1.0]), "c2": torch.tensor([0.0])}, 1.0, id="not_itself_active"),
        pytest.param({"c1": torch.tensor([0.0]), "c2": torch.tensor([1.0])}, 0.0, id="itself_active"),
    ],
)
def test_a_candidate_is_eligible_as_a_witness_only_when_not_itself_active(
    candidate_mask: dict[str, torch.Tensor], expected: float
) -> None:
    sampler = WitnessSampler(graph=_candidate_chain_graph(), candidate_names=["c1", "c2"], k=0, mode="drop")
    result = sampler.sample(candidate_mask)
    assert result["c2"].item() == expected


def test_force_exclude_blocks_a_witness_even_when_it_is_not_the_active_candidate() -> None:
    """c2 is downstream of c1, so it is eligible whenever c1 is active, and
    self-exclusion never fires because c2 stays off. A caller scoring row c2
    needs c2 out of its own witness set; force_exclude does that and leaves
    other eligibility unchanged."""
    sampler = WitnessSampler(graph=_candidate_chain_graph(), candidate_names=["c1", "c2"], k=0, mode="drop")
    candidate_mask = {"c1": torch.tensor([1.0]), "c2": torch.tensor([0.0])}

    without = sampler.sample(candidate_mask)
    assert without["c2"].item() == 1.0  # ordinary eligibility: reachable, not self-active

    force_exclude = {"c1": torch.tensor([0.0]), "c2": torch.tensor([1.0])}
    with_exclude = sampler.sample(candidate_mask, force_exclude=force_exclude)
    assert with_exclude["c2"].item() == 0.0  # blocked by force_exclude
    assert with_exclude["w1"].item() == 1.0  # everything else's eligibility is untouched
    assert with_exclude["w2"].item() == 1.0


def test_force_exclude_of_none_matches_omitting_the_argument() -> None:
    sampler = WitnessSampler(graph=_candidate_chain_graph(), candidate_names=["c1", "c2"], k=0, mode="drop")
    candidate_mask = {"c1": torch.tensor([1.0]), "c2": torch.tensor([0.0])}
    pyro.set_rng_seed(0)
    default = sampler.sample(candidate_mask)
    pyro.set_rng_seed(0)
    explicit_none = sampler.sample(candidate_mask, force_exclude=None)
    for name in default:
        torch.testing.assert_close(default[name], explicit_none[name])


def test_force_exclude_requires_full_candidate_coverage() -> None:
    sampler = WitnessSampler(graph=_candidate_chain_graph(), candidate_names=["c1", "c2"], k=0, mode="drop")
    candidate_mask = {"c1": torch.tensor([1.0]), "c2": torch.tensor([0.0])}
    with pytest.raises(ValueError, match="missing"):
        sampler.sample(candidate_mask, force_exclude={"c1": torch.tensor([0.0])})


def test_drop_selection_never_selects_an_ineligible_witness() -> None:
    graph = _two_candidate_graph()  # c1 -> w1, w2 ; c2 -> w3, w4, w5
    sampler = WitnessSampler(graph=graph, candidate_names=["c1", "c2"], k=1, mode="drop")
    candidate_mask = {"c1": torch.tensor([1.0]), "c2": torch.tensor([0.0])}  # only c1 active: w1, w2 eligible
    ineligible_indices = [sampler.witness_names.index(w) for w in ("w3", "w4", "w5")]
    for seed in range(500):
        pyro.set_rng_seed(seed)
        trace = poutine.trace(sampler.sample).get_trace(candidate_mask)
        drop = cast(torch.Tensor, trace.nodes["witnesses_drop"]["value"])
        assert drop[0, ineligible_indices].sum().item() == 0.0


def test_sample_produces_an_all_zero_mask_not_nan_when_the_active_selection_has_no_eligible_witness() -> None:
    pyro.set_rng_seed(0)
    sampler = WitnessSampler(
        graph=_nonleaf_with_two_witnesses_and_a_leaf_candidate_graph(),
        candidate_names=["c1", "c2"],
        k=1,
        mode="drop",
    )
    candidate_mask = {"c1": torch.tensor([0.0]), "c2": torch.tensor([1.0])}  # only c2 active: none eligible
    result = sampler.sample(candidate_mask)
    for tensor in result.values():
        assert not torch.isnan(tensor).any()
        assert tensor.item() == 0.0


def test_sample_returns_an_all_zero_mask_when_every_reachable_node_is_self_excluded() -> None:
    # Construction needs only some selection to have an eligible witness.
    # Selecting all three candidates here self-excludes everything reachable.
    sampler = WitnessSampler(
        graph=_fully_self_contained_chain_graph(), candidate_names=["c1", "c2", "c3"], k=0, mode="drop"
    )
    candidate_mask = {"c1": torch.tensor([1.0]), "c2": torch.tensor([1.0]), "c3": torch.tensor([1.0])}
    result = sampler.sample(candidate_mask)
    for tensor in result.values():
        assert not torch.isnan(tensor).any()
        assert tensor.item() == 0.0


def test_sample_indexes_the_candidate_axis_under_an_enclosing_plate() -> None:
    # As in CausalCandidateSampler's test: the candidate axis is last, so an
    # outer plate's leading dims must survive. candidate_mask has the shape
    # CausalCandidateSampler.sample() gives under the same plate.
    pyro.set_rng_seed(0)
    sampler = WitnessSampler(graph=_single_candidate_three_witnesses_graph(), candidate_names=["c"], k=1, mode="drop")
    candidate_mask = {"c": torch.ones(3, 5)}  # (outer=3, draws=5)
    with pyro.plate("outer", 3, dim=-2):
        result = sampler.sample(candidate_mask)
    assert set(result.keys()) == {"w1", "w2", "w3"}
    for tensor in result.values():
        assert tensor.shape == (3, 5)


def test_sample_performs_no_graph_traversal() -> None:
    sampler = WitnessSampler(graph=_two_candidate_graph(), candidate_names=["c1", "c2"], k=1, mode="drop")
    candidate_mask = {"c1": torch.tensor([1.0, 0.0]), "c2": torch.tensor([0.0, 1.0])}
    with unittest.mock.patch("networkx.descendants") as spy:
        sampler.sample(candidate_mask)
    spy.assert_not_called()


def test_witness_sampler_is_exported_from_samplers_package() -> None:
    from hydra.samplers import WitnessSampler as ExportedWitnessSampler

    assert ExportedWitnessSampler is WitnessSampler


def _run_worlds(
    candidate_masks: dict[str, torch.Tensor],
    witness_masks: dict[str, torch.Tensor],
    num_samples: int,
) -> torch.Tensor:
    """Intervene on every candidate and witness site, gated by their masks.

    ``ACT_CANDIDATE`` and ``ACT_WITNESS`` differ, so a world's output shows which sites fired.

    :return: ``(num_samples + 1,)``: index 0 is the factual world, 1.. are
        the scenarios.
    """
    names = list(candidate_masks) + list(witness_masks)
    actions = {
        name: BatchedAction(act=torch.full((num_samples,), ACT_CANDIDATE), mask=mask)
        for name, mask in candidate_masks.items()
    }
    actions.update(
        {
            name: BatchedAction(act=torch.full((num_samples,), ACT_WITNESS), mask=mask)
            for name, mask in witness_masks.items()
        }
    )
    with BatchedWorldCounterfactual() as bwc:
        with do(actions=actions):
            out = pool_model(names)()
    with bwc:
        return torch.stack(
            [gather(out, IndexSet(batched_interventions={k})).reshape(()) for k in range(num_samples + 1)]
        )


def test_witness_mask_drives_a_batched_intervention_and_gradient_reaches_witness_and_candidate_logits() -> None:
    """The loss must reach ``WitnessSampler.logits`` and, through eligibility, the
    upstream ``CausalCandidateSampler.logits``. Extends ``test_candidates.py``'s
    ``test_mask_drives_a_batched_intervention_and_gradient_reaches_logits``.
    """
    num_samples = 6
    graph = _two_candidate_graph()  # c1 -> w1, w2 ; c2 -> w3, w4, w5
    pyro.set_rng_seed(0)
    causal_sampler = CausalCandidateSampler(candidate_names=["c1", "c2"], k=1)
    witness_sampler = WitnessSampler(graph=graph, candidate_names=["c1", "c2"], k=1, mode="drop")

    with poutine.block():  # the samplers' own sites are not under test here
        candidate_masks = causal_sampler.sample(num_samples)
        witness_masks = witness_sampler.sample(candidate_masks)

    worlds = _run_worlds(candidate_masks, witness_masks, num_samples)

    # Without a real intervention the gradient checks below would pass through a no-op.
    assert not torch.allclose(worlds[1:], worlds[0].expand(num_samples))

    (witness_grad,) = torch.autograd.grad(worlds[1:].sum(), witness_sampler.logits, retain_graph=True)
    assert (witness_grad != 0).any(), "gradient reached witness logits but is identically zero"

    (candidate_grad,) = torch.autograd.grad(worlds[1:].sum(), causal_sampler.logits, allow_unused=True)
    assert candidate_grad is not None, "no gradient path from the intervened output back to the candidate logits"
    assert (candidate_grad != 0).any(), "gradient reached the candidate logits but is identically zero"


def test_witness_float_mask_matches_a_bool_mask_on_the_forward_pass() -> None:
    """The witness version of ``test_candidates.py``'s ``test_float_mask_matches_a_bool_mask_on_the_forward_pass``."""
    num_samples = 6
    graph = _two_candidate_graph()
    pyro.set_rng_seed(0)
    causal_sampler = CausalCandidateSampler(candidate_names=["c1", "c2"], k=1)
    witness_sampler = WitnessSampler(graph=graph, candidate_names=["c1", "c2"], k=1, mode="drop")

    with poutine.block():
        candidate_masks = causal_sampler.sample(num_samples)
        witness_masks = witness_sampler.sample(candidate_masks)

    pyro.set_rng_seed(1)
    soft = _run_worlds(candidate_masks, witness_masks, num_samples)
    pyro.set_rng_seed(1)
    hard = _run_worlds(
        {name: mask.bool() for name, mask in candidate_masks.items()},
        {name: mask.bool() for name, mask in witness_masks.items()},
        num_samples,
    )

    assert torch.equal(soft, hard)


@pytest.mark.parametrize("device", DEVICES)
def test_sample_stays_on_device(device: str) -> None:
    """downstream_indicator and is_self must be registered buffers; a plain tensor
    attribute would not move with .to(device)."""
    pyro.set_rng_seed(0)
    sampler = WitnessSampler(
        graph=_single_candidate_three_witnesses_graph(), candidate_names=["c"], k=1, mode="drop"
    ).to(device)
    assert sampler.logits.device.type == torch.device(device).type
    assert sampler.downstream_indicator.device.type == torch.device(device).type
    assert sampler.is_self.device.type == torch.device(device).type

    candidate_mask = {"c": torch.ones(5, device=device)}
    result = sampler.sample(candidate_mask)
    for tensor in result.values():
        assert tensor.device.type == torch.device(device).type


@pytest.mark.parametrize("device", DEVICES)
def test_sample_gradient_reaches_upstream_candidate_logits_on_device(device: str) -> None:
    """The eligibility matmuls (candidate_mask @ downstream_indicator) must not
    fall back to CPU partway."""
    pyro.set_rng_seed(0)
    graph = _two_candidate_graph()
    causal_sampler = CausalCandidateSampler(candidate_names=["c1", "c2"], k=1).to(device)
    witness_sampler = WitnessSampler(graph=graph, candidate_names=["c1", "c2"], k=1, mode="drop").to(device)

    candidate_mask = causal_sampler.sample(num_samples=16)
    assert candidate_mask["c1"].device.type == torch.device(device).type
    result = witness_sampler.sample(candidate_mask)
    for tensor in result.values():
        assert tensor.device.type == torch.device(device).type

    loss = torch.stack(list(result.values())).sum()
    loss.backward()

    assert witness_sampler.logits.grad is not None
    assert witness_sampler.logits.grad.device.type == torch.device(device).type
    assert causal_sampler.logits.grad is not None
    assert causal_sampler.logits.grad.device.type == torch.device(device).type
    assert torch.any(causal_sampler.logits.grad != 0)


def test_downstream_indicator_and_is_self_are_bool_dtype() -> None:
    """torch.bool buffers save storage."""
    sampler = WitnessSampler(graph=_two_candidate_graph(), candidate_names=["c1", "c2"], k=1, mode="drop")
    assert sampler.downstream_indicator.dtype == torch.bool
    assert sampler.is_self.dtype == torch.bool


def test_sample_output_equal_before_and_after_bool_dtype_change() -> None:
    """bools cast losslessly to and from {0., 1.}, so float buffers give equal masks."""
    graph = _two_candidate_graph()
    sampler = WitnessSampler(graph=graph, candidate_names=["c1", "c2"], k=1, mode="drop")

    candidate_mask = {
        "c1": torch.tensor([1.0, 0.0, 1.0]),  # worlds 0,1,2
        "c2": torch.tensor([0.0, 1.0, 1.0]),
    }

    downstream_indicator_bool = sampler.downstream_indicator.clone()
    is_self_bool = sampler.is_self.clone()

    pyro.set_rng_seed(42)
    result_bool = sampler.sample(candidate_mask)
    witness_mask_bool = torch.stack([result_bool[w] for w in sampler.witness_names], dim=-1)

    # float32 baseline from the same buffers.
    downstream_indicator_float = downstream_indicator_bool.float()
    is_self_float = is_self_bool.float()
    sampler.register_buffer("downstream_indicator", downstream_indicator_float, persistent=False)
    sampler.register_buffer("is_self", is_self_float, persistent=False)

    pyro.set_rng_seed(42)
    result_float = sampler.sample(candidate_mask)
    witness_mask_float = torch.stack([result_float[w] for w in sampler.witness_names], dim=-1)

    # Restore bool buffers.
    sampler.register_buffer("downstream_indicator", downstream_indicator_bool, persistent=False)
    sampler.register_buffer("is_self", is_self_bool, persistent=False)

    assert torch.equal(witness_mask_bool, witness_mask_float)


def test_sample_gradient_equal_before_and_after_bool_dtype_change() -> None:
    """The bool buffers are cast to the mask's dtype (``.to(stacked.dtype)``) before
    the matmuls, so gradients must equal those of float32 buffers. Two samplers
    keep the two graphs and their gradients apart.
    """
    graph = _two_candidate_graph()

    torch.manual_seed(7)
    sampler_bool = WitnessSampler(graph=graph, candidate_names=["c1", "c2"], k=1, mode="drop")
    torch.manual_seed(7)
    sampler_float = WitnessSampler(graph=graph, candidate_names=["c1", "c2"], k=1, mode="drop")
    sampler_float.downstream_indicator.data = sampler_float.downstream_indicator.data.float()
    sampler_float.is_self.data = sampler_float.is_self.data.float()
    assert torch.equal(sampler_bool.logits, sampler_float.logits)

    mask_bool = {
        "c1": torch.tensor([1.0, 0.0, 1.0], requires_grad=True),
        "c2": torch.tensor([0.0, 1.0, 1.0], requires_grad=True),
    }
    mask_float = {
        "c1": torch.tensor([1.0, 0.0, 1.0], requires_grad=True),
        "c2": torch.tensor([0.0, 1.0, 1.0], requires_grad=True),
    }

    pyro.set_rng_seed(42)
    result_bool = sampler_bool.sample(mask_bool)
    pyro.set_rng_seed(42)
    result_float = sampler_float.sample(mask_float)

    torch.stack(list(result_bool.values())).sum().backward()
    torch.stack(list(result_float.values())).sum().backward()

    for name in ("c1", "c2"):
        grad_bool, grad_float = mask_bool[name].grad, mask_float[name].grad
        assert grad_bool is not None and grad_float is not None
        assert torch.equal(grad_bool, grad_float)

    logits_grad_bool, logits_grad_float = sampler_bool.logits.grad, sampler_float.logits.grad
    assert logits_grad_bool is not None and logits_grad_float is not None
    assert torch.equal(logits_grad_bool, logits_grad_float)


def test_witness_mask_clone_prevents_full_storage_retention() -> None:
    """Each returned mask is a clone, so keeping one does not keep the full
    (..., N, W) witness_mask storage alive."""
    pyro.set_rng_seed(0)
    sampler = WitnessSampler(graph=_single_candidate_three_witnesses_graph(), candidate_names=["c"], k=1, mode="drop")
    candidate_mask = {"c": torch.ones(5)}

    result = sampler.sample(candidate_mask)

    w1_result = result["w1"]
    assert w1_result.shape == (5,)

    expected_narrow = w1_result.numel() * w1_result.element_size()  # (5,) float32
    actual_storage = w1_result.untyped_storage().nbytes()
    assert actual_storage == expected_narrow


def test_witness_mask_values_remain_differentiable_after_clone() -> None:
    pyro.set_rng_seed(0)
    sampler = WitnessSampler(graph=_single_candidate_three_witnesses_graph(), candidate_names=["c"], k=1, mode="drop")
    candidate_mask = {"c": torch.ones(4)}

    result = sampler.sample(candidate_mask)
    loss = torch.stack(list(result.values())).sum()
    loss.backward()

    assert sampler.logits.grad is not None
    assert torch.any(sampler.logits.grad != 0)


def test_keep_mode_activates_exactly_k_eligible_witnesses() -> None:
    pyro.set_rng_seed(0)
    sampler = WitnessSampler(graph=_single_candidate_three_witnesses_graph(), candidate_names=["c"], k=2, mode="keep")
    result = sampler.sample({"c": torch.ones(50)})
    stacked = torch.stack(list(result.values()), dim=-1)
    assert (stacked.sum(dim=-1) == 2).all()


def test_keep_mode_only_activates_eligible_witnesses() -> None:
    pyro.set_rng_seed(0)
    sampler = WitnessSampler(graph=_disjoint_branches_graph(), candidate_names=["c1", "c2"], k=1, mode="keep")

    only_c1 = sampler.sample({"c1": torch.tensor([1.0]), "c2": torch.tensor([0.0])})
    assert only_c1["w1"].item() == 1.0
    assert only_c1["w2"].item() == 0.0

    # With both candidates active w1 and w2 are eligible, and k=1 caps the kept
    # count at 1. mode="drop" at k=0 would keep both.
    pyro.set_rng_seed(0)
    both_active = sampler.sample({"c1": torch.tensor([1.0]), "c2": torch.tensor([1.0])})
    kept = both_active["w1"].item() + both_active["w2"].item()
    assert kept == 1.0


def test_keep_mode_never_activates_a_self_active_candidate() -> None:
    sampler = WitnessSampler(graph=_candidate_chain_graph(), candidate_names=["c1", "c2"], k=3, mode="keep")
    result = sampler.sample({"c1": torch.tensor([1.0]), "c2": torch.tensor([1.0])})
    # c2 is a candidate and a witness, active here. Self-exclusion zeroes it
    # although k=3 would keep every eligible site.
    assert result["c2"].item() == 0.0


def test_keep_mode_degrades_gracefully_when_eligible_count_is_below_k() -> None:
    """k=5 in a world with 3 eligible witnesses activates those 3, so mode="keep"
    needs no rescue. k=5 passes construction because the 5-node pool is the
    union of both candidates' reach."""
    sampler = WitnessSampler(graph=_two_candidate_graph(), candidate_names=["c1", "c2"], k=5, mode="keep")
    result = sampler.sample({"c1": torch.tensor([0.0]), "c2": torch.tensor([1.0])})
    stacked = torch.stack(list(result.values()), dim=-1)
    assert stacked.sum(dim=-1).item() == 3.0
    assert result["w1"].item() == 0.0
    assert result["w2"].item() == 0.0


def test_keep_mode_block_excludes_named_nodes() -> None:
    # block removes w2 from the pool; ineligibility would only zero its mask.
    sampler = WitnessSampler(
        graph=_single_candidate_three_witnesses_graph(), candidate_names=["c"], k=2, mode="keep", block=["w2"]
    )
    result = sampler.sample({"c": torch.tensor([1.0])})
    assert "w2" not in result
    assert result["w1"].item() == 1.0
    assert result["w3"].item() == 1.0


def test_do_on_the_keep_scores_site_pins_which_witness_is_kept() -> None:
    sampler = WitnessSampler(graph=_single_candidate_three_witnesses_graph(), candidate_names=["c"], k=1, mode="keep")
    candidate_mask = {"c": torch.tensor([1.0])}
    with do(actions={"witnesses_keep_scores": torch.tensor([[8.0, -8.0, -8.0]])}):
        result = sampler.sample(candidate_mask)
    assert result["w1"].item() == 1.0
    assert result["w2"].item() == 0.0
    assert result["w3"].item() == 0.0


def test_keep_mode_gives_consistent_witness_count_across_candidates_with_different_reach() -> None:
    """c1 reaches 2 witnesses and c2 reaches 3, so mode="drop" with one k would
    leave a different count active per candidate."""
    pyro.set_rng_seed(0)
    graph = _two_candidate_graph()  # c1 -> w1, w2 ; c2 -> w3, w4, w5
    sampler = WitnessSampler(graph=graph, candidate_names=["c1", "c2"], k=1, mode="keep")

    candidate_mask = {
        "c1": torch.tensor([1.0, 0.0] * 25),
        "c2": torch.tensor([0.0, 1.0] * 25),
    }
    result = sampler.sample(candidate_mask)
    stacked = torch.stack(list(result.values()), dim=-1)
    assert (stacked.sum(dim=-1) == 1).all(), (
        "mode='keep' must activate exactly 1 witness regardless of which candidate is active"
    )


def test_sample_gradient_reaches_witness_logits_under_keep_mode() -> None:
    pyro.set_rng_seed(0)
    sampler = WitnessSampler(graph=_single_candidate_three_witnesses_graph(), candidate_names=["c"], k=1, mode="keep")
    candidate_mask = {"c": torch.ones(4)}
    result = sampler.sample(candidate_mask)
    loss = torch.stack(list(result.values())).sum()
    loss.backward()
    assert sampler.logits.grad is not None
    assert torch.all(sampler.logits.grad != 0)


def test_keep_mode_produces_an_all_zero_mask_not_nan_when_the_active_selection_has_no_eligible_witness() -> None:
    pyro.set_rng_seed(0)
    sampler = WitnessSampler(
        graph=_nonleaf_with_two_witnesses_and_a_leaf_candidate_graph(),
        candidate_names=["c1", "c2"],
        k=1,
        mode="keep",
    )
    candidate_mask = {"c1": torch.tensor([0.0]), "c2": torch.tensor([1.0])}  # only c2 active: none eligible
    result = sampler.sample(candidate_mask)
    for tensor in result.values():
        assert not torch.isnan(tensor).any()
        assert tensor.item() == 0.0


def test_keep_mode_at_k_equals_zero_activates_nothing() -> None:
    sampler = WitnessSampler(graph=_single_candidate_three_witnesses_graph(), candidate_names=["c"], k=0, mode="keep")
    result = sampler.sample({"c": torch.tensor([1.0])})
    for tensor in result.values():
        assert tensor.item() == 0.0


class TestConditionalWitnessSampler:
    """Witness preferences computed from the active candidates.

    The plain sampler learns one preference vector over every candidate
    combination. This one scores a compatibility between each active candidate
    and each witness. ``_two_candidate_graph`` gives c1 and c2 disjoint reach,
    so a preference that changes with the active candidate shows directly.
    """

    @staticmethod
    def _sampler(graph=None, candidates=("c1", "c2"), **kwargs):
        defaults = {"k": 1, "mode": "keep", "rank": 4}
        return ConditionalWitnessSampler(
            graph=graph if graph is not None else _two_candidate_graph(),
            candidate_names=list(candidates),
            **{**defaults, **kwargs},
        )

    @staticmethod
    def _spread(sampler, scale=2.0):
        torch.nn.init.normal_(sampler.candidate_embedding, std=scale)
        torch.nn.init.normal_(sampler.witness_embedding, std=scale)

    def test_the_pool_matches_the_plain_sampler(self) -> None:
        graph = _two_candidate_graph()
        conditional = self._sampler(graph)
        plain = WitnessSampler(graph=graph, candidate_names=["c1", "c2"], k=1, mode="keep")
        assert isinstance(conditional, WitnessSampler)
        assert conditional.witness_names == plain.witness_names

    def test_rank_must_be_positive(self) -> None:
        with pytest.raises(ValueError, match="rank must be at least 1"):
            self._sampler(rank=0)

    def test_two_candidate_sets_get_different_preferences(self) -> None:
        sampler = self._sampler()
        self._spread(sampler)
        rows = sampler._logits_for(torch.tensor([[1.0, 0.0], [0.0, 1.0]]))
        assert not torch.allclose(rows[0], rows[1])

    def test_an_empty_world_falls_back_to_the_bias(self) -> None:
        sampler = self._sampler()
        self._spread(sampler)
        assert torch.allclose(sampler._logits_for(torch.zeros(1, 2))[0], sampler.logits)

    def test_a_candidate_that_cannot_reach_a_witness_does_not_move_it(self) -> None:
        sampler = self._sampler()
        self._spread(sampler)
        row = sampler._logits_for(torch.tensor([[0.0, 1.0]]))[0].detach()
        reach = nx.descendants(_two_candidate_graph(), "c2")
        for j, name in enumerate(sampler.witness_names):
            if name not in reach:
                assert row[j].item() == pytest.approx(sampler.logits[j].item())

    def test_masks_still_obey_eligibility(self) -> None:
        """The embeddings set preference only; eligibility decides which sites are allowed."""
        sampler = self._sampler(k=5)  # the whole pool, so eligibility is the only filter
        self._spread(sampler, scale=3.0)
        masks = sampler.sample({"c1": torch.tensor([1.0, 0.0]), "c2": torch.tensor([0.0, 1.0])})
        reach_c1 = nx.descendants(_two_candidate_graph(), "c1")
        for name, mask in masks.items():
            if name not in reach_c1:
                assert mask[0] == 0.0

    def test_masks_are_still_zero_or_one(self) -> None:
        sampler = self._sampler(k=2)
        self._spread(sampler)
        masks = sampler.sample({"c1": torch.ones(4), "c2": torch.ones(4)})
        stacked = torch.stack(list(masks.values()))
        assert torch.isin(stacked, torch.tensor([0.0, 1.0])).all()

    def test_gradient_reaches_both_embeddings(self) -> None:
        sampler = self._sampler(k=2)
        masks = sampler.sample({"c1": torch.ones(3), "c2": torch.ones(3)})
        torch.stack(list(masks.values())).sum().backward()
        assert sampler.candidate_embedding.grad is not None
        assert sampler.witness_embedding.grad is not None
        assert sampler.candidate_embedding.grad.abs().sum() > 0

    def test_witness_parameters_covers_what_an_optimizer_needs(self) -> None:
        sampler = self._sampler()
        params = sampler.witness_parameters()
        expected = (sampler.logits, sampler.candidate_embedding, sampler.witness_embedding)
        assert all(any(p is q for q in params) for p in expected)

    def test_parameter_count_is_linear_not_quadratic(self) -> None:
        """A rank-4 compatibility needs 4 * (candidates + witnesses) parameters."""
        sampler = self._sampler(rank=4)
        learned = sum(p.numel() for p in (sampler.candidate_embedding, sampler.witness_embedding))
        assert learned == 4 * (len(sampler.candidate_names) + len(sampler.witness_names))
        assert learned < len(sampler.candidate_names) * len(sampler.witness_names) * 4


# --- fractional witness budgets -------------------------------------------------


def _uneven_depth_graph() -> nx.DiGraph:
    """``shallow`` reaches four sites, ``deep`` reaches one.

    A single absolute ``k`` pins all of ``deep``'s reach and a quarter of ``shallow``'s.
    """
    return nx.DiGraph([("shallow", "w1"), ("w1", "w2"), ("w2", "w3"), ("w3", "w4"), ("deep", "w4")])


def _fraction_sampler(fractions: Sequence[float], **kwargs: object) -> WitnessSampler:
    return WitnessSampler(
        graph=_uneven_depth_graph(),
        candidate_names=["shallow", "deep"],
        k=1,
        mode="keep",
        fractions=fractions,
        **cast(dict, kwargs),
    )


def _held_counts(sampler: WitnessSampler, active: str, n: int) -> torch.Tensor:
    mask = sampler.sample({c: torch.full((n,), float(c == active)) for c in sampler.candidate_names})
    return torch.stack([mask[w] for w in sampler.witness_names], dim=-1).sum(-1)


@pytest.mark.parametrize(
    "fractions, match",
    [
        ((), "must be non-empty"),
        ((0.5, 1.5), r"lie in \[0, 1\]"),
        ((-0.1,), r"lie in \[0, 1\]"),
    ],
)
def test_rejects_invalid_fractions(fractions: tuple[float, ...], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        _fraction_sampler(fractions)


def test_fractions_require_keep_mode() -> None:
    with pytest.raises(ValueError, match="fractions needs mode='keep'"):
        WitnessSampler(graph=_uneven_depth_graph(), candidate_names=["shallow"], k=1, mode="drop", fractions=(0.5,))


def test_fraction_one_pins_the_whole_eligible_set() -> None:
    sampler = _fraction_sampler((1.0,))
    assert torch.equal(_held_counts(sampler, "shallow", 5), torch.full((5,), 4.0))
    assert torch.equal(_held_counts(sampler, "deep", 5), torch.ones(5))


def test_fraction_zero_pins_nothing() -> None:
    sampler = _fraction_sampler((0.0,))
    assert torch.equal(_held_counts(sampler, "shallow", 5), torch.zeros(5))


def test_a_share_is_the_same_proportion_at_both_depths() -> None:
    """Half of four and half of one; an absolute k would pin one of each."""
    sampler = _fraction_sampler((0.5,))
    assert torch.equal(_held_counts(sampler, "shallow", 6), torch.full((6,), 2.0))
    assert torch.equal(_held_counts(sampler, "deep", 6), torch.ones(6))


def test_a_positive_share_never_rounds_away_to_nothing() -> None:
    """round(0.1 * 1) is 0, which would leave every deep candidate unpinned at
    all but the top rung."""
    assert torch.equal(_held_counts(_fraction_sampler((0.1,)), "deep", 5), torch.ones(5))
    assert torch.equal(_held_counts(_fraction_sampler((0.0,)), "deep", 5), torch.zeros(5))


def test_each_world_draws_its_own_rung() -> None:
    pyro.set_rng_seed(0)
    counts = _held_counts(_fraction_sampler((0.0, 0.5, 1.0)), "shallow", 200)
    assert set(counts.unique().tolist()) == {0.0, 2.0, 4.0}
    assert counts.unique(return_counts=True)[1].min() > 20, "one rung was drawn far too rarely to be uniform"


def test_the_rung_draw_does_not_depend_on_which_candidates_are_active() -> None:
    """Absolute eligibility is a descendant of the candidate draw, so a score
    cannot integrate over it. The rung is not, so the same rungs appear
    whichever candidate is on.
    """
    sampler = _fraction_sampler((0.0, 0.5, 1.0))
    rungs = []
    for active in ("shallow", "deep"):
        pyro.set_rng_seed(7)
        with poutine.trace() as tr:
            sampler.sample({c: torch.full((50,), float(c == active)) for c in sampler.candidate_names})
        rungs.append(cast(torch.Tensor, tr.trace.nodes["witnesses_fraction"]["value"]))
    assert torch.equal(rungs[0], rungs[1])


def test_a_world_reaching_nothing_stays_empty_and_finite() -> None:
    sampler = _fraction_sampler((1.0,))
    counts = _held_counts(sampler, "neither", 4)  # no candidate active
    assert torch.equal(counts, torch.zeros(4))
    assert torch.isfinite(counts).all()


def test_fractions_carry_gradient_to_the_witness_logits() -> None:
    sampler = _fraction_sampler((0.5,))
    mask = sampler.sample({c: torch.full((8,), float(c == "shallow")) for c in sampler.candidate_names})
    torch.stack(list(mask.values()), dim=-1).sum().backward()
    assert sampler.logits.grad is not None and torch.isfinite(sampler.logits.grad).all()


def test_conditional_sampler_takes_fractions_too() -> None:
    sampler = ConditionalWitnessSampler(
        graph=_uneven_depth_graph(), candidate_names=["shallow", "deep"], k=1, mode="keep", fractions=(0.5, 1.0)
    )
    counts = _held_counts(sampler, "shallow", 40)
    assert set(counts.unique().tolist()) <= {2.0, 4.0}

import unittest.mock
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
from hydra.samplers.witnesses import WitnessSampler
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
    # c1 -> c2 -> w1 ; c2 -> w2. c2 is itself a candidate, but a legitimate
    # witness whenever it isn't the one actively selected in that world.
    return nx.DiGraph([("c1", "c2"), ("c2", "w1"), ("c2", "w2")])


def _nonleaf_with_two_witnesses_and_a_leaf_candidate_graph() -> nx.DiGraph:
    # c1 -> w1, w2 ; c2 is an isolated leaf with no descendants at all. The
    # pool as a whole is valid, but the specific selection {c2} has zero
    # eligible witnesses.
    graph = nx.DiGraph([("c1", "w1"), ("c1", "w2")])
    graph.add_node("c2")
    return graph


def _fully_self_contained_chain_graph() -> nx.DiGraph:
    # c1 -> c2 -> c3, with c3 terminal (no external witness at all). Every
    # candidate is only ever reachable from other candidates, so the
    # selection where all three are active self-excludes everything.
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
        WitnessSampler(graph=graph, candidate_names=candidate_names, k_drop=0)


@pytest.mark.parametrize("tau", [0.0, -1.0])
def test_rejects_non_positive_tau_at_construction(tau: float) -> None:
    with pytest.raises(ValueError, match="tau must be positive"):
        WitnessSampler(graph=_disjoint_branches_graph(), candidate_names=["c1", "c2"], k_drop=0, tau=tau)


@pytest.mark.parametrize("k_drop", [-1, 4])
def test_rejects_k_drop_out_of_range(k_drop: int) -> None:
    with pytest.raises(ValueError, match="k_drop must satisfy"):
        WitnessSampler(graph=_single_candidate_three_witnesses_graph(), candidate_names=["c"], k_drop=k_drop)


@pytest.mark.parametrize("k_drop", [0, 1, 2, 3])
def test_construction_succeeds_at_k_drop_boundaries(k_drop: int) -> None:
    WitnessSampler(graph=_single_candidate_three_witnesses_graph(), candidate_names=["c"], k_drop=k_drop)


def test_construction_succeeds_with_a_leaf_candidate_present() -> None:
    sampler = WitnessSampler(graph=_leaf_and_nonleaf_graph(), candidate_names=["c1", "c2"], k_drop=0)
    assert sampler.witness_names == ["w1"]


def test_witness_names_are_the_union_of_descendants() -> None:
    sampler = WitnessSampler(graph=_path_graph(), candidate_names=["a"], k_drop=0)
    assert sampler.witness_names == ["b", "c", "d"]


def test_block_excludes_named_nodes_from_the_pool() -> None:
    sampler = WitnessSampler(
        graph=_single_candidate_three_witnesses_graph(), candidate_names=["c"], k_drop=0, block=["w2"]
    )
    assert sampler.witness_names == ["w1", "w3"]


def test_block_does_not_cascade_to_nodes_only_reachable_through_it() -> None:
    # w2's only path in is through w1, which is blocked -- w2 must survive.
    graph = nx.DiGraph([("c", "w1"), ("w1", "w2")])
    sampler = WitnessSampler(graph=graph, candidate_names=["c"], k_drop=0, block=["w1"])
    assert sampler.witness_names == ["w2"]


def test_block_can_exclude_a_candidate_that_would_otherwise_be_a_witness() -> None:
    sampler = WitnessSampler(graph=_candidate_chain_graph(), candidate_names=["c1", "c2"], k_drop=0, block=["c2"])
    assert sampler.witness_names == ["w1", "w2"]


def test_block_raises_when_it_empties_the_pool() -> None:
    graph = _single_candidate_three_witnesses_graph()
    with pytest.raises(ValueError, match="no possible witnesses"):
        WitnessSampler(graph=graph, candidate_names=["c"], k_drop=0, block=["w1", "w2", "w3"])


def test_downstream_indicator_matches_graph_structure() -> None:
    sampler = WitnessSampler(graph=_disjoint_branches_graph(), candidate_names=["c1", "c2"], k_drop=0)
    assert sampler.witness_names == ["w1", "w2"]
    torch.testing.assert_close(sampler.downstream_indicator, torch.tensor([[True, False], [False, True]]))


def test_is_self_matches_candidates_that_are_also_witnesses() -> None:
    sampler = WitnessSampler(graph=_candidate_chain_graph(), candidate_names=["c1", "c2"], k_drop=0)
    assert sampler.witness_names == ["c2", "w1", "w2"]
    torch.testing.assert_close(sampler.is_self, torch.tensor([[False, False, False], [True, False, False]]))


def test_logits_is_a_plain_parameter_not_pyro_param() -> None:
    sampler = WitnessSampler(graph=_single_candidate_three_witnesses_graph(), candidate_names=["c"], k_drop=0)
    assert type(sampler.logits) is torch.nn.Parameter
    torch.testing.assert_close(sampler.logits, torch.zeros(3))


def test_sample_returns_one_tensor_per_witness() -> None:
    pyro.set_rng_seed(0)
    sampler = WitnessSampler(graph=_single_candidate_three_witnesses_graph(), candidate_names=["c"], k_drop=1)
    candidate_mask = {"c": torch.ones(5)}
    result = sampler.sample(candidate_mask)
    assert set(result.keys()) == {"w1", "w2", "w3"}
    for tensor in result.values():
        assert tensor.shape == (5,)


def test_sample_values_are_zero_or_one() -> None:
    pyro.set_rng_seed(0)
    sampler = WitnessSampler(graph=_single_candidate_three_witnesses_graph(), candidate_names=["c"], k_drop=1)
    candidate_mask = {"c": torch.ones(8)}
    result = sampler.sample(candidate_mask)
    stacked = torch.stack(list(result.values()), dim=-1)
    assert torch.isin(stacked, torch.tensor([0.0, 1.0])).all()


def test_eligibility_restricts_witnesses_to_the_selected_branch() -> None:
    pyro.set_rng_seed(0)
    sampler = WitnessSampler(graph=_disjoint_branches_graph(), candidate_names=["c1", "c2"], k_drop=0)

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
    """Different active candidates per world must produce genuinely different
    witness pools -- differing content, not just which subset is picked --
    within a single, batched .sample() call, with no cross-row leakage. This
    is stronger than test_eligibility_restricts_witnesses_to_the_selected_branch,
    which only compares across separate calls.

    k_drop=0 keeps this deterministic: eligible IS the final witness mask.
    """
    graph = _two_candidate_graph()  # c1 -> w1, w2 ; c2 -> w3, w4, w5
    sampler = WitnessSampler(graph=graph, candidate_names=["c1", "c2"], k_drop=0)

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

    # The point of this test: world 0 and world 1's pools are disjoint, not
    # merely different-shaped -- a genuinely different set of witnesses, not
    # the same handful with different weights.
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
    sampler = WitnessSampler(graph=graph, candidate_names=candidate_names, k_drop=k_drop)
    result = sampler.sample(candidate_mask)
    stacked = torch.stack(list(result.values()), dim=-1)
    assert (stacked.sum(dim=-1) >= 1).all()


def test_at_least_one_witness_survives_even_when_k_drop_equals_the_whole_pool() -> None:
    # k_drop == the entire witness pool would drop everything without the
    # rescue: soft_topk's top-k_drop selects every eligible entry (and, to
    # fill the quota, some ineligible -inf ones too, which doesn't matter).
    pyro.set_rng_seed(0)
    sampler = WitnessSampler(graph=_single_candidate_three_witnesses_graph(), candidate_names=["c"], k_drop=3)
    result = sampler.sample({"c": torch.tensor([1.0])})
    stacked = torch.stack(list(result.values()), dim=-1)
    assert stacked.sum(dim=-1).item() == 1.0


def test_rescue_protects_the_highest_logit_eligible_witness() -> None:
    sampler = WitnessSampler(graph=_single_candidate_three_witnesses_graph(), candidate_names=["c"], k_drop=3)
    with torch.no_grad():
        sampler.logits.copy_(torch.tensor([0.1, 0.2, 5.0]))  # w3 (index 2) clearly highest
    result = sampler.sample({"c": torch.tensor([1.0])})
    assert result["w1"].item() == 0.0
    assert result["w2"].item() == 0.0
    assert result["w3"].item() == 1.0


def _mixed_scenario_graph() -> nx.DiGraph:
    # c1 -> w1, w2, w3 (3 eligible witnesses when active alone -- a normal drop)
    # c2 -> w1 (1 eligible witness when active alone -- forces the rescue)
    # c3 -> nothing (0 eligible witnesses when active alone)
    graph = nx.DiGraph([("c1", "w1"), ("c1", "w2"), ("c1", "w3"), ("c2", "w1")])
    graph.add_node("c3")
    return graph


def test_batched_sample_matches_an_independent_per_row_computation() -> None:
    # Batches three different worlds -- a normal drop, a rescue, and a
    # zero-eligible row -- into one .sample() call under one shared k_drop,
    # and checks each row against its exact hand-computed answer. Proves
    # there's no cross-row leakage: the batched result must equal what
    # running each row through eligibility/drop/rescue independently would.
    # Noise is zeroed so scores = -biased exactly and the outcome is fully
    # deterministic, not just "didn't crash".
    sampler = WitnessSampler(graph=_mixed_scenario_graph(), candidate_names=["c1", "c2", "c3"], k_drop=1)
    with torch.no_grad():
        sampler.logits.copy_(torch.tensor([0.1, 0.2, 0.3]))  # w1 lowest, w3 highest

    candidate_mask = {
        # only c1 (world 0): eligible={w1,w2,w3}, k_drop=1 < 3 -> normal drop of the lowest logit (w1)
        # only c2 (world 1): eligible={w1}, k_drop=1 >= 1 -> rescue (w1 always survives)
        # only c3 (world 2): eligible={} -> all zero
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
    sampler = WitnessSampler(graph=graph, candidate_names=["c1", "c2"], k_drop=0)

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
    sampler = WitnessSampler(graph=_single_candidate_three_witnesses_graph(), candidate_names=["c"], k_drop=1)
    candidate_mask = {"c": torch.ones(4)}
    result = sampler.sample(candidate_mask)
    loss = torch.stack(list(result.values())).sum()
    loss.backward()
    assert sampler.logits.grad is not None
    assert torch.all(sampler.logits.grad != 0)


def test_sample_gradient_reaches_witness_logits_even_when_rescue_fires() -> None:
    pyro.set_rng_seed(0)
    sampler = WitnessSampler(graph=_single_candidate_three_witnesses_graph(), candidate_names=["c"], k_drop=3)
    result = sampler.sample({"c": torch.ones(4)})
    loss = torch.stack(list(result.values())).sum()
    loss.backward()
    assert sampler.logits.grad is not None
    assert torch.any(sampler.logits.grad != 0)


def test_sample_gradient_reaches_upstream_candidate_logits() -> None:
    pyro.set_rng_seed(0)
    graph = _two_candidate_graph()
    causal_sampler = CausalCandidateSampler(candidate_names=["c1", "c2"], k=1)
    witness_sampler = WitnessSampler(graph=graph, candidate_names=["c1", "c2"], k_drop=1)

    candidate_mask = causal_sampler.sample(num_samples=16)
    result = witness_sampler.sample(candidate_mask)
    loss = torch.stack(list(result.values())).sum()
    loss.backward()

    assert causal_sampler.logits.grad is not None
    assert torch.any(causal_sampler.logits.grad != 0)


def test_do_on_the_drop_scores_site_pins_which_witness_is_dropped() -> None:
    sampler = WitnessSampler(graph=_single_candidate_three_witnesses_graph(), candidate_names=["c"], k_drop=1)
    candidate_mask = {"c": torch.tensor([1.0])}
    with do(actions={"witnesses_drop_scores": torch.tensor([[8.0, -8.0, -8.0]])}):
        result = sampler.sample(candidate_mask)
    assert result["w1"].item() == 0.0
    assert result["w2"].item() == 1.0
    assert result["w3"].item() == 1.0


def test_custom_name_is_used_for_the_underlying_sites() -> None:
    sampler = WitnessSampler(
        graph=_single_candidate_three_witnesses_graph(), candidate_names=["c"], k_drop=1, name="custom"
    )
    candidate_mask = {"c": torch.tensor([1.0])}
    with do(actions={"custom_drop_scores": torch.tensor([[8.0, -8.0, -8.0]])}):
        result = sampler.sample(candidate_mask)
    assert result["w1"].item() == 0.0


def test_custom_tau_changes_the_gradient() -> None:
    torch.manual_seed(0)
    graph = _single_candidate_three_witnesses_graph()
    sharp = WitnessSampler(graph=graph, candidate_names=["c"], k_drop=1, tau=0.05)
    flat = WitnessSampler(graph=graph, candidate_names=["c"], k_drop=1, tau=5.0)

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
    sampler = WitnessSampler(graph=_single_candidate_three_witnesses_graph(), candidate_names=["c"], k_drop=1)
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
    sampler = WitnessSampler(graph=_candidate_chain_graph(), candidate_names=["c1", "c2"], k_drop=0)
    result = sampler.sample(candidate_mask)
    assert result["c2"].item() == expected


def test_drop_selection_never_selects_an_ineligible_witness() -> None:
    graph = _two_candidate_graph()  # c1 -> w1, w2 ; c2 -> w3, w4, w5
    sampler = WitnessSampler(graph=graph, candidate_names=["c1", "c2"], k_drop=1)
    candidate_mask = {"c1": torch.tensor([1.0]), "c2": torch.tensor([0.0])}  # only c1 -> w1,w2 eligible; w3,w4,w5 not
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
        k_drop=1,
    )
    candidate_mask = {"c1": torch.tensor([0.0]), "c2": torch.tensor([1.0])}  # only c2 active -> zero eligible
    result = sampler.sample(candidate_mask)
    for tensor in result.values():
        assert not torch.isnan(tensor).any()
        assert tensor.item() == 0.0


def test_sample_returns_an_all_zero_mask_when_every_reachable_node_is_self_excluded() -> None:
    # Construction only requires some selection in the pool to have an
    # eligible witness, not every selection. Here every candidate is only
    # reachable from other candidates, so the one selection where all three
    # are active self-excludes everything reachable -- that degenerate draw
    # must cleanly produce "no witnesses this round".
    sampler = WitnessSampler(graph=_fully_self_contained_chain_graph(), candidate_names=["c1", "c2", "c3"], k_drop=0)
    # all three active -> self-excludes everything reachable
    candidate_mask = {"c1": torch.tensor([1.0]), "c2": torch.tensor([1.0]), "c3": torch.tensor([1.0])}
    result = sampler.sample(candidate_mask)
    for tensor in result.values():
        assert not torch.isnan(tensor).any()
        assert tensor.item() == 0.0


def test_sample_indexes_the_candidate_axis_under_an_enclosing_plate() -> None:
    # Mirrors CausalCandidateSampler's own test for the same property: the
    # candidate axis is always last, so an outer plate's leading batch dims
    # must survive untouched. candidate_mask is 3D here to simulate what it
    # would look like coming from a CausalCandidateSampler.sample() called
    # under the same outer plate.
    pyro.set_rng_seed(0)
    sampler = WitnessSampler(graph=_single_candidate_three_witnesses_graph(), candidate_names=["c"], k_drop=1)
    candidate_mask = {"c": torch.ones(3, 5)}  # (outer=3, draws=5)
    with pyro.plate("outer", 3, dim=-2):
        result = sampler.sample(candidate_mask)
    assert set(result.keys()) == {"w1", "w2", "w3"}
    for tensor in result.values():
        assert tensor.shape == (3, 5)


def test_sample_performs_no_graph_traversal() -> None:
    sampler = WitnessSampler(graph=_two_candidate_graph(), candidate_names=["c1", "c2"], k_drop=1)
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
    """Intervene on every candidate and witness site, gated by their own masks.

    Candidates and witnesses get distinct action values (``ACT_CANDIDATE`` vs
    ``ACT_WITNESS``) so a world's output pins down which sites actually fired.

    :return: ``(num_samples + 1,)`` -- index 0 is the factual world, 1.. are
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
    """The whole point of a *learnable* witness sampler: a loss on the intervened
    model output must reach both ``WitnessSampler.logits`` and, through
    eligibility, the upstream ``CausalCandidateSampler.logits`` that produced
    ``candidate_mask``.

    Mirrors ``test_candidates.py``'s ``test_mask_drives_a_batched_intervention_and_gradient_reaches_logits``,
    extended to chain a real candidate sampler into the witness sampler.
    """
    num_samples = 6
    graph = _two_candidate_graph()  # c1 -> w1, w2 ; c2 -> w3, w4, w5
    pyro.set_rng_seed(0)
    causal_sampler = CausalCandidateSampler(candidate_names=["c1", "c2"], k=1)
    witness_sampler = WitnessSampler(graph=graph, candidate_names=["c1", "c2"], k_drop=1)

    with poutine.block():  # the samplers' own sites are not under test here
        candidate_masks = causal_sampler.sample(num_samples)
        witness_masks = witness_sampler.sample(candidate_masks)

    worlds = _run_worlds(candidate_masks, witness_masks, num_samples)

    # The interventions have to actually land, or the gradients below would be
    # flowing through a no-op and the test would pass for the wrong reason.
    assert not torch.allclose(worlds[1:], worlds[0].expand(num_samples))

    (witness_grad,) = torch.autograd.grad(worlds[1:].sum(), witness_sampler.logits, retain_graph=True)
    assert (witness_grad != 0).any(), "gradient reached witness logits but is identically zero"

    (candidate_grad,) = torch.autograd.grad(worlds[1:].sum(), causal_sampler.logits, allow_unused=True)
    assert candidate_grad is not None, "no gradient path from the intervened output back to the candidate logits"
    assert (candidate_grad != 0).any(), "gradient reached the candidate logits but is identically zero"


def test_witness_float_mask_matches_a_bool_mask_on_the_forward_pass() -> None:
    """Handing chirho the float witness mask changes nothing observable.

    Mirrors ``test_candidates.py``'s ``test_float_mask_matches_a_bool_mask_on_the_forward_pass``.
    """
    num_samples = 6
    graph = _two_candidate_graph()
    pyro.set_rng_seed(0)
    causal_sampler = CausalCandidateSampler(candidate_names=["c1", "c2"], k=1)
    witness_sampler = WitnessSampler(graph=graph, candidate_names=["c1", "c2"], k_drop=1)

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
    """.to(device) must move self.logits and the graph-derived registered
    buffers (downstream_indicator, is_self), and every returned mask must land
    on that same device -- a buffer that stayed a plain (non-registered) tensor
    attribute would silently keep the wrong device here."""
    pyro.set_rng_seed(0)
    sampler = WitnessSampler(graph=_single_candidate_three_witnesses_graph(), candidate_names=["c"], k_drop=1).to(
        device
    )
    assert sampler.logits.device.type == torch.device(device).type
    assert sampler.downstream_indicator.device.type == torch.device(device).type
    assert sampler.is_self.device.type == torch.device(device).type

    candidate_mask = {"c": torch.ones(5, device=device)}
    result = sampler.sample(candidate_mask)
    for tensor in result.values():
        assert tensor.device.type == torch.device(device).type


@pytest.mark.parametrize("device", DEVICES)
def test_sample_gradient_reaches_upstream_candidate_logits_on_device(device: str) -> None:
    """Same claim as test_sample_gradient_reaches_upstream_candidate_logits, with
    both samplers and the candidate mask moved to `device` -- the eligibility
    computation (candidate_mask @ downstream_indicator, etc.) must not silently
    fall back to CPU tensors partway through."""
    pyro.set_rng_seed(0)
    graph = _two_candidate_graph()
    causal_sampler = CausalCandidateSampler(candidate_names=["c1", "c2"], k=1).to(device)
    witness_sampler = WitnessSampler(graph=graph, candidate_names=["c1", "c2"], k_drop=1).to(device)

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
    """Buffers should use torch.bool to reduce storage."""
    sampler = WitnessSampler(graph=_two_candidate_graph(), candidate_names=["c1", "c2"], k_drop=1)
    assert sampler.downstream_indicator.dtype == torch.bool
    assert sampler.is_self.dtype == torch.bool


def test_sample_output_equal_before_and_after_bool_dtype_change() -> None:
    """Values must be torch.equal before/after the dtype change, since bools
    {False, True} cast losslessly to/from {0., 1.}."""
    graph = _two_candidate_graph()
    sampler = WitnessSampler(graph=graph, candidate_names=["c1", "c2"], k_drop=1)

    candidate_mask = {
        "c1": torch.tensor([1.0, 0.0, 1.0]),  # worlds 0,1,2
        "c2": torch.tensor([0.0, 1.0, 1.0]),
    }

    # Save original bool buffers for comparison baseline.
    downstream_indicator_bool = sampler.downstream_indicator.clone()
    is_self_bool = sampler.is_self.clone()

    # Run with bool buffers (current implementation).
    pyro.set_rng_seed(42)
    result_bool = sampler.sample(candidate_mask)
    witness_mask_bool = torch.stack([result_bool[w] for w in sampler.witness_names], dim=-1)

    # float32 baseline, converted from the bool buffers, for comparison.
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

    # Verify outputs are bitwise identical: the dtype change must not alter
    # which witness gets which value, nor the numeric precision.
    assert torch.equal(witness_mask_bool, witness_mask_float)


def test_sample_gradient_equal_before_and_after_bool_dtype_change() -> None:
    """Companion to test_sample_output_equal_before_and_after_bool_dtype_change:
    the bool buffers are cast to the candidate mask's own dtype
    (``.to(stacked.dtype)``) before the matmuls that consume them, so
    gradient flow through candidate_mask/logits must be bit-identical to a
    float32 buffer used directly -- the dtype change is retention-only,
    never a numerics or autograd-path change. Two independently-constructed
    samplers (not one sampler with its buffer swapped mid-test) so each
    gets its own graph and gradients don't accumulate across the two calls.
    """
    graph = _two_candidate_graph()

    torch.manual_seed(7)
    sampler_bool = WitnessSampler(graph=graph, candidate_names=["c1", "c2"], k_drop=1)
    torch.manual_seed(7)
    sampler_float = WitnessSampler(graph=graph, candidate_names=["c1", "c2"], k_drop=1)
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
    """A single retained witness-mask reference should not keep the full
    witness_mask (..., N, W) tensor's storage alive. Test that dropping all
    references except one element's clone actually frees the parent storage."""
    pyro.set_rng_seed(0)
    sampler = WitnessSampler(graph=_single_candidate_three_witnesses_graph(), candidate_names=["c"], k_drop=1)
    candidate_mask = {"c": torch.ones(5)}

    result = sampler.sample(candidate_mask)

    # Each result[name] is a clone, so it must own only the narrow storage for
    # that single witness mask, not the full (5, 3) witness_mask's storage.
    w1_result = result["w1"]
    assert w1_result.shape == (5,)

    expected_narrow = w1_result.numel() * w1_result.element_size()  # (5,) float32
    actual_storage = w1_result.untyped_storage().nbytes()
    assert actual_storage == expected_narrow


def test_witness_mask_values_remain_differentiable_after_clone() -> None:
    """Verify that .clone() preserves the autograd graph so gradients still flow."""
    pyro.set_rng_seed(0)
    sampler = WitnessSampler(graph=_single_candidate_three_witnesses_graph(), candidate_names=["c"], k_drop=1)
    candidate_mask = {"c": torch.ones(4)}

    result = sampler.sample(candidate_mask)
    loss = torch.stack(list(result.values())).sum()
    loss.backward()

    assert sampler.logits.grad is not None
    assert torch.any(sampler.logits.grad != 0)

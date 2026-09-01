"""Tests for relaxed top-k subset sampling.

Two halves.  The first covers the primitives and the sites they emit.  The second
drives the workflow the sampler exists for (learnable intervention structure)
on a four-node model with no transformer in it: the mask picks which nodes to
patch, the loss reads the outcome, and the gradient has to reach the selection
logits carrying information about what went in.

``y = sum_i WEIGHTS_i * n_i``, every node clean at 0, so patching node ``i`` with
1.0 moves ``y`` by exactly ``WEIGHTS_i`` and the assertions have closed forms.
"""

import itertools
from typing import Any, cast

import pyro
import pyro.distributions as dist
import pyro.poutine as poutine
import pytest
import torch
from chirho.counterfactual.handlers.counterfactual import BatchedAction, BatchedWorldCounterfactual
from chirho.indexed.ops import IndexSet, gather
from chirho.interventional.handlers import do

from hydra.samplers.soft import relaxed_topk, relaxed_topk_prefix, soft_topk, soft_topk_varying


def value_at(trace: Any, name: str) -> torch.Tensor:
    """The value a trace site holds."""
    return cast(torch.Tensor, trace.nodes[name]["value"])


# --------------------------------------------------------------------------
# primitives
# --------------------------------------------------------------------------


@pytest.mark.parametrize("n_candidates", [4, 12])
@pytest.mark.parametrize("k", [1, 3])
@pytest.mark.parametrize("tau", [2.0, 0.5, 0.3])
def test_relaxed_topk_sums_to_k(n_candidates: int, k: int, tau: float) -> None:
    scores = torch.randn(16, n_candidates)
    relaxed = relaxed_topk(scores, k, tau)
    torch.testing.assert_close(relaxed.sum(-1), torch.full((16,), float(k)))
    assert (relaxed >= 0).all()


def test_relaxed_topk_peaks_match_hard_topk() -> None:
    # What straight-through assumes.  Holds at tau >= 0.3; hydra.samplers.soft
    # documents why it degrades at both extremes.
    torch.manual_seed(0)
    scores = torch.distributions.Gumbel(0.0, 1.0).sample((2000, 12))
    for tau in (2.0, 1.0, 0.5, 0.3):
        peaks = relaxed_topk(scores, 3, tau).topk(3, -1).indices.sort(-1).values
        assert (peaks == scores.topk(3, -1).indices.sort(-1).values).all(-1).float().mean() > 0.98


def test_relaxed_topk_k_zero_and_k_all() -> None:
    scores = torch.randn(5, 6)
    torch.testing.assert_close(relaxed_topk(scores, 0, 0.5), torch.zeros(5, 6))
    torch.testing.assert_close(relaxed_topk(scores, 6, 0.5).sum(-1), torch.full((5,), 6.0))


def test_hard_mask_is_exactly_k_hot() -> None:
    pyro.set_rng_seed(0)
    mask = soft_topk("s", torch.randn(32, 10), 4)
    assert set(mask.unique().tolist()) <= {0.0, 1.0}
    torch.testing.assert_close(mask.sum(-1), torch.full((32,), 4.0))


def test_hard_mask_selects_the_perturbed_top_k() -> None:
    pyro.set_rng_seed(0)
    with poutine.trace() as tr:
        mask = soft_topk("s", torch.randn(10), 3)
    scores = value_at(tr.trace, "s_scores")
    assert mask.nonzero().squeeze(-1).tolist() == sorted(scores.topk(3).indices.tolist())


def test_soft_mask_sums_to_k_and_is_not_binary() -> None:
    pyro.set_rng_seed(0)
    mask = soft_topk("s", torch.randn(10), 3, hard=False)
    torch.testing.assert_close(mask.sum(-1), torch.tensor(3.0))
    assert not set(mask.unique().tolist()) <= {0.0, 1.0}


def test_emits_expected_sites() -> None:
    with poutine.trace() as tr:
        soft_topk("sel", torch.zeros(6), 2)
    nodes = tr.trace.nodes
    assert [n for n, v in nodes.items() if v["type"] == "sample"] == [
        "sel_noise",
        "sel_scores",
        "sel_relaxed",
        "sel",
    ]
    # Exactly one stochastic site; the rest are deterministic functions of it.
    assert not cast(dict, nodes["sel_noise"]["infer"]).get("_deterministic")
    for name in ("sel_scores", "sel_relaxed", "sel"):
        assert cast(dict, nodes[name]["infer"])["_deterministic"]
    assert cast(Any, nodes["sel_noise"]["fn"]).event_shape == torch.Size([6])


def test_scores_site_is_logits_plus_noise() -> None:
    logits = torch.randn(6)
    with poutine.trace() as tr:
        soft_topk("s", logits, 2)
    torch.testing.assert_close(value_at(tr.trace, "s_scores"), logits + value_at(tr.trace, "s_noise"))


def test_batched_logits_inside_a_plate() -> None:
    # How to draw several masks per step: expand the logits under a plate.
    # Repeat calls would collide on site names.
    pyro.set_rng_seed(0)
    logits = torch.randn(8)
    with poutine.trace() as tr:
        with pyro.plate("draws", 5):
            mask = soft_topk("s", logits.expand(5, 8), 3)
    assert mask.shape == (5, 8)
    torch.testing.assert_close(mask.sum(-1), torch.full((5,), 3.0))
    # One site, five independent draws.
    assert value_at(tr.trace, "s_noise").shape == (5, 8)
    assert not (mask == mask[0]).all()


def test_conditioning_the_noise_reproduces_the_draw() -> None:
    logits = torch.randn(8)
    noise = torch.distributions.Gumbel(0.0, 1.0).sample((8,))
    draws = [poutine.condition(lambda: soft_topk("s", logits, 3), data={"s_noise": noise})() for _ in range(2)]
    torch.testing.assert_close(draws[0], draws[1])
    # ...and it is the draw the noise implies, not merely self-consistent.
    assert draws[0].nonzero().squeeze(-1).tolist() == sorted((logits + noise).topk(3).indices.tolist())


def test_do_on_the_mask_site_replaces_the_returned_value() -> None:
    forced = torch.tensor([1.0, 0.0, 1.0, 0.0])
    with do(actions={"s": forced}):
        torch.testing.assert_close(soft_topk("s", torch.randn(4), 2), forced)


def test_do_on_the_relaxed_site_reroutes_the_gradient() -> None:
    # The levels chain, so intervening on {name}_relaxed swaps out the gradient
    # the mask carries: it leads to the replacement, not the logits.  The forward
    # value stays k-hot.
    logits = torch.zeros(4, requires_grad=True)
    replacement = torch.tensor([0.0, 1.0, 1.0, 1.0], requires_grad=True)
    with do(actions={"s_relaxed": replacement}):
        pyro.set_rng_seed(0)
        mask = soft_topk("s", logits, 2)
    torch.testing.assert_close(mask.sum(), torch.tensor(2.0))
    (mask * torch.arange(4.0)).sum().backward()
    assert replacement.grad is not None and (replacement.grad != 0).any()
    assert logits.grad is None


def test_do_on_the_scores_site_pins_a_candidate() -> None:
    # What {name}_scores is for: force a candidate in or out whatever its logit.
    with do(actions={"s_scores": torch.tensor([-8.0, 0.0, 0.0, 8.0])}):
        mask = soft_topk("s", torch.zeros(4), 2)
    assert mask[3] == 1.0 and mask[0] == 0.0


def test_pinning_needs_a_finite_offset_below_the_suppression() -> None:
    # Past the ~15.9 penalty a win incurs, one entry wins every round and eats
    # the whole subset.  +-inf makes softmax compute inf - inf.  Both fail silently.
    torch.manual_seed(0)
    scores = torch.randn(500, 6)

    scores[:, 3] = 8.0
    assert (relaxed_topk(scores, 2, 0.5)[:, 3] <= 1.5).all()

    scores[:, 3] = 20.0
    assert (relaxed_topk(scores, 2, 0.5)[:, 3] > 1.5).all(), "one entry should eat both slots"

    scores[:, 3] = torch.inf
    assert relaxed_topk(scores, 2, 0.5).isnan().any()


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"k": 9}, "k must be an int"),
        ({"k": -1}, "k must be an int"),
        ({"k": 2.0}, "k must be an int"),
        ({"k": 2, "tau": 0.0}, "tau must be positive"),
        ({"k": 2, "tau": -1.0}, "tau must be positive"),
    ],
)
def test_validation(kwargs: dict, match: str) -> None:
    k = kwargs.pop("k")
    with pytest.raises(ValueError, match=match):
        soft_topk("s", torch.zeros(6), k, **kwargs)


def test_validation_rejects_scalar_logits() -> None:
    with pytest.raises(ValueError, match="candidate axis"):
        soft_topk("s", torch.tensor(0.0), 1)


def test_gradient_flows_to_logits_through_straight_through() -> None:
    logits = torch.zeros(8, requires_grad=True)
    pyro.set_rng_seed(0)
    mask = soft_topk("s", logits, 3)
    (mask * torch.randn(8)).sum().backward()
    assert logits.grad is not None and (logits.grad != 0).any()


def test_dtype_follows_logits() -> None:
    mask = soft_topk("s", torch.zeros(6, dtype=torch.float64), 2)
    assert mask.dtype == torch.float64


def test_k_zero_selects_nothing() -> None:
    torch.testing.assert_close(soft_topk("s", torch.randn(5), 0), torch.zeros(5))


def test_under_no_grad() -> None:
    # The evaluation path: still an exact k-hot draw, just no graph behind it.
    with torch.no_grad():
        mask = soft_topk("s", torch.randn(6), 2)
    assert not mask.requires_grad
    torch.testing.assert_close(mask.sum(), torch.tensor(2.0))


# --------------------------------------------------------------------------
# learnable intervention structure
# --------------------------------------------------------------------------

WEIGHTS = torch.tensor([3.0, -2.0, 1.0, 0.5])  # node i moves the outcome by WEIGHTS[i]
NODES = [f"n{i}" for i in range(len(WEIGHTS))]
K = 2


def four_node_model() -> torch.Tensor:
    """Four independent nodes feeding one outcome, every node clean at 0.0.

    ``y = sum_i WEIGHTS_i * n_i``, so patching node ``i`` with ``v`` moves ``y``
    by exactly ``WEIGHTS_i * v``.

    Accumulates one node at a time rather than stacking, which keeps it
    rank-agnostic: under a counterfactual handler each node value carries leading
    world dimensions, and ``torch.stack`` would insert the node axis before them.
    """
    outcome = torch.zeros(())
    for weight, name in zip(WEIGHTS.tolist(), NODES):
        outcome = outcome + weight * pyro.sample(name, dist.Delta(torch.tensor(0.0)))
    return pyro.deterministic("y", outcome)


def best_subset(objective) -> set[int]:
    """The k-subset maximising ``objective(y)``, by enumeration.

    WEIGHTS are signed, so subset quality is not the ranking of the individual
    effects: {0, 1} cancels (3 - 2 = 1) while {0, 2} reinforces (3 + 1 = 4).
    """
    return max(
        (set(s) for s in itertools.combinations(range(len(WEIGHTS)), K)),
        key=lambda s: objective(sum(WEIGHTS[i] for i in s)),
    )


def blended_actions(mask: torch.Tensor, alternative: torch.Tensor) -> dict[str, torch.Tensor]:
    """Per-node patch value: ``mask`` picks the alternative, ``1 - mask`` the clean 0.0."""
    return {name: mask[i] * alternative[i] for i, name in enumerate(NODES)}


def run(logits: torch.Tensor, alternative: torch.Tensor, seed: int = 0, tau: float = 0.5) -> torch.Tensor:
    """Draw a mask, patch the nodes it selects, return the outcome."""
    pyro.set_rng_seed(seed)
    with poutine.block():  # the sampler's own sites are not under test here
        mask = soft_topk("sel", logits, K, tau=tau)
    with do(actions=blended_actions(mask, alternative)):
        return four_node_model()


def test_intervention_moves_the_outcome_as_the_mask_says() -> None:
    alternative = torch.ones(4)
    pyro.set_rng_seed(0)
    with poutine.block():
        mask = soft_topk("sel", torch.zeros(4), K)
    with do(actions=blended_actions(mask, alternative)):
        y = four_node_model()
    torch.testing.assert_close(y, (WEIGHTS * mask).sum())


def test_gradient_reaches_the_logits_through_the_intervention() -> None:
    logits = torch.zeros(4, requires_grad=True)
    run(logits, torch.ones(4)).pow(2).backward()
    assert logits.grad is not None and (logits.grad != 0).any()


def test_different_intervened_values_give_different_gradients() -> None:
    # A stronger alternative value must produce a different gradient than a
    # weaker one, even when the mask selects the same node.
    def grad_for(alternative: torch.Tensor) -> torch.Tensor:
        logits = torch.zeros(4, requires_grad=True)
        run(logits, alternative, seed=0).pow(2).backward()
        assert logits.grad is not None
        return logits.grad.clone()

    weak, strong = grad_for(torch.ones(4)), grad_for(torch.full((4,), 3.0))
    assert not torch.allclose(weak, strong)
    assert strong.norm() > weak.norm()
    # Flipping the sign of every patch leaves this squared loss unchanged.
    torch.testing.assert_close(grad_for(-torch.ones(4)), weak)


def test_a_no_op_intervention_gives_exactly_zero_gradient() -> None:
    # Patching with the clean value makes the mask causally inert: no signal to
    # learn from, and none may leak in from elsewhere.
    logits = torch.zeros(4, requires_grad=True)
    run(logits, torch.zeros(4)).pow(2).backward()
    assert logits.grad is not None and (logits.grad == 0).all()


def test_the_gradient_ranks_nodes_by_their_causal_effect() -> None:
    # On a loss additive across nodes, E[y] = sum_i WEIGHTS_i * P(i selected),
    # so d(y)/d(logit_i) averaged over draws must order the nodes by WEIGHTS_i.
    total = torch.zeros(4)
    for seed in range(200):
        logits = torch.zeros(4, requires_grad=True)
        run(logits, torch.ones(4), seed=seed).backward()
        assert logits.grad is not None
        total += logits.grad
    assert total.argsort(descending=True).tolist() == WEIGHTS.argsort(descending=True).tolist()


def test_sgd_recovers_the_best_subset() -> None:
    # y^2 interacts across nodes, so the answer is not the top-K individual
    # effects; enumeration supplies the truth.
    logits = torch.zeros(4, requires_grad=True)
    opt = torch.optim.Adam([logits], lr=0.1)
    for step in range(150):
        opt.zero_grad()
        loss = -torch.stack([run(logits, torch.ones(4), seed=step * 4 + b).pow(2) for b in range(4)]).mean()
        loss.backward()
        opt.step()
    want = best_subset(lambda y: y**2)
    assert want != set(WEIGHTS.pow(2).topk(K).indices.tolist()), "objective must actually interact"
    assert set(logits.topk(K).indices.tolist()) == want


def test_counterfactual_worlds_share_one_noise_draw() -> None:
    # BWC leaves an un-intervened sample site un-expanded, so every world shares
    # one subset and differs only through the intervention.  Otherwise the worlds
    # would be independent samples, not counterfactuals.
    logits = torch.zeros(4)
    with BatchedWorldCounterfactual(), poutine.trace() as tr:
        mask = soft_topk("sel", logits, K)
        actions = {
            name: BatchedAction(act=torch.stack([mask[i] * v for v in (1.0, 2.0, 4.0)])) for i, name in enumerate(NODES)
        }
        with do(actions=actions):
            four_node_model()
    assert value_at(tr.trace, "sel_noise").shape == (4,)
    assert value_at(tr.trace, "sel").shape == (4,)


def test_counterfactual_worlds_give_distinct_gradients() -> None:
    logits = torch.zeros(4, requires_grad=True)
    pyro.set_rng_seed(0)
    with poutine.block():
        mask = soft_topk("sel", logits, K)
    scales = (1.0, 2.0, 4.0)
    actions = {name: BatchedAction(act=torch.stack([mask[i] * v for v in scales])) for i, name in enumerate(NODES)}
    with BatchedWorldCounterfactual():
        with do(actions=actions):
            y = four_node_model()
        worlds = [gather(y, IndexSet(batched_interventions={w}), event_dim=0) for w in range(len(scales) + 1)]

    torch.testing.assert_close(worlds[0].squeeze(), torch.tensor(0.0))  # factual: nothing patched
    grads: list[torch.Tensor] = []
    for world in worlds[1:]:
        logits.grad = None
        world.squeeze().pow(2).backward(retain_graph=True)
        assert logits.grad is not None
        grads.append(logits.grad.clone())

    norms = [g.norm().item() for g in grads]
    assert norms == sorted(norms), "a stronger patch must produce a stronger gradient"
    for a, b in zip(grads, grads[1:]):
        assert not torch.allclose(a, b)


# --- relaxed_topk_prefix / soft_topk_varying ------------------------------------


@pytest.mark.parametrize("j", [0, 1, 4, 7])
def test_prefix_entry_matches_a_direct_relaxed_topk(j: int) -> None:
    scores = torch.randn(3, 9)
    prefix = relaxed_topk_prefix(scores, 7, tau=0.5)
    assert torch.allclose(prefix[:, j], relaxed_topk(scores, j, tau=0.5), atol=1e-6)


def test_prefix_has_one_row_per_size_including_zero() -> None:
    assert relaxed_topk_prefix(torch.randn(3, 9), 7, tau=0.5).shape == (3, 8, 9)
    assert (relaxed_topk_prefix(torch.randn(3, 9), 7, tau=0.5)[:, 0] == 0).all()


def test_varying_k_selects_exactly_k_entries_per_row() -> None:
    k = torch.tensor([0, 2, 5, 9])
    mask = soft_topk_varying("v", torch.randn(4, 9), k)
    assert torch.equal(mask.sum(-1), k.float())


def test_varying_k_is_nested_under_a_shared_noise_draw() -> None:
    """Gumbel top-k orders once, so a smaller k is a prefix of a larger one."""
    logits = torch.randn(9).expand(4, 9)
    # one perturbation shared by every row, so all four rows order identically
    # and differ only in how far down that order their own k reaches
    noise = torch.distributions.Gumbel(torch.zeros(9), torch.ones(9)).sample().expand(4, 9)
    with poutine.condition(data={"v_noise": noise}):
        mask = soft_topk_varying("v", logits, torch.tensor([1, 3, 5, 7]))
    for smaller, larger in zip(range(3), range(1, 4)):
        assert torch.all(mask[smaller] <= mask[larger]), "a smaller k selected something a larger one did not"


def test_varying_k_matches_fixed_soft_topk_when_every_row_agrees() -> None:
    logits = torch.randn(4, 9)
    noise = torch.distributions.Gumbel(torch.zeros(4, 9), torch.ones(4, 9)).sample()
    with poutine.condition(data={"v_noise": noise}):
        varying = soft_topk_varying("v", logits, torch.full((4,), 3))
    with poutine.condition(data={"f_noise": noise}):
        fixed = soft_topk("f", logits, 3)
    assert torch.equal(varying, fixed)


def test_varying_k_relaxed_rows_sum_to_their_own_k() -> None:
    k = torch.tensor([0, 2, 5, 9])
    relaxed = soft_topk_varying("v", torch.randn(4, 9), k, hard=False)
    assert torch.allclose(relaxed.sum(-1), k.float(), atol=1e-4)


def test_varying_k_carries_gradient_to_logits() -> None:
    logits = torch.randn(4, 9, requires_grad=True)
    soft_topk_varying("v", logits, torch.tensor([1, 2, 3, 4])).sum().backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()
    assert (logits.grad != 0).any()


@pytest.mark.parametrize(
    "k, match",
    [
        (torch.tensor([1.0, 2.0]), "integer tensor"),
        (3, "integer tensor"),
        (torch.tensor([1, 2, 3]), "batch shape"),
        (torch.tensor([[1], [2]]), "batch shape"),
        (torch.tensor([-1, 2]), r"lie in \[0, 9\]"),
        (torch.tensor([1, 10]), r"lie in \[0, 9\]"),
    ],
)
def test_varying_k_rejects_bad_k(k: object, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        soft_topk_varying("v", torch.randn(2, 9), cast(torch.Tensor, k))


def test_varying_k_rejects_non_positive_tau() -> None:
    with pytest.raises(ValueError, match="tau must be positive"):
        soft_topk_varying("v", torch.randn(2, 9), torch.tensor([1, 2]), tau=0.0)


def test_varying_k_rejects_a_zero_dim_logits() -> None:
    with pytest.raises(ValueError, match="candidate axis"):
        soft_topk_varying("v", torch.tensor(1.0), torch.tensor(1))

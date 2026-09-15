"""Tests are organized in two tiers, per the design this module implements:

Isolation: sample_base and sample_from (Pi itself) are each checked for
correctness, no-grad behavior and gradient flow *on their own* -- sample_from
in particular is exercised with a hand-built base_noise tensor that never
touched sample_base at all, so its differentiability is not resting on
anything sample_base happens to provide.

Joint: sample_base and sample_from chained by hand, and sample() (which
chains them internally), are checked to agree with each other and to carry
gradient through the full two-step path, not just through each step alone.
"""

import pyro
import pyro.distributions as dist
import pyro.poutine as poutine
import pytest
import torch

from hydra.samplers.candidates import CausalCandidateSampler
from hydra.samplers.pairing import IndependentPartner, PairedCandidateSampler, SharedNoisePartner
from tests.samplers._support import DEVICES

POOL = ["a", "b", "c", "d", "e", "f", "g", "h"]


def _paired(partner=None, bias: float = 8.0) -> PairedCandidateSampler:
    return PairedCandidateSampler(CausalCandidateSampler(POOL, k=3), partner=partner, bias=bias)


# ---------------------------------------------------------------------------
# Isolation: sample_base alone.
# ---------------------------------------------------------------------------


def test_sample_base_rejects_empty_candidates() -> None:
    with pytest.raises(ValueError, match="candidates must be non-empty"):
        _paired().sample_base(5, [])


def test_sample_base_rejects_a_candidate_outside_the_pool() -> None:
    with pytest.raises(ValueError, match="unknown entries"):
        _paired().sample_base(5, ["z"])


def test_sample_base_rejects_non_positive_draws() -> None:
    with pytest.raises(ValueError, match="draws must be at least 1"):
        _paired().sample_base(0, ["a"])


def test_sample_base_shapes() -> None:
    pyro.set_rng_seed(0)
    paired = _paired()
    masks, noise = paired.sample_base(6, ["a", "b", "c"])
    assert set(masks) == set(POOL)
    for tensor in masks.values():
        assert tensor.shape == (3, 6)
    assert noise.shape == (3, 6, len(POOL))


def test_sample_base_each_row_is_a_valid_k_hot_subset() -> None:
    pyro.set_rng_seed(0)
    paired = _paired()
    masks, _ = paired.sample_base(10, POOL)
    stacked = torch.stack(list(masks.values()), dim=-1)
    assert torch.isin(stacked, torch.tensor([0.0, 1.0])).all()
    torch.testing.assert_close(stacked.sum(dim=-1), torch.full((len(POOL), 10), 3.0))


def test_sample_base_biases_each_row_s_own_candidate() -> None:
    pyro.set_rng_seed(0)
    paired = _paired(bias=8.0)
    candidates = ["a", "b", "c"]
    masks, _ = paired.sample_base(500, candidates)
    for row, own in enumerate(candidates):
        assert masks[own][row].mean().item() > 0.95
    assert masks["b"][0].mean().item() < 0.95  # "a"'s row: "b" not specially favored


def test_sample_base_no_grad_under_no_grad() -> None:
    pyro.set_rng_seed(0)
    paired = _paired()
    with torch.no_grad():
        masks, noise = paired.sample_base(5, POOL)
    for tensor in masks.values():
        assert not tensor.requires_grad
    assert not noise.requires_grad


def test_sample_base_gradient_reaches_every_row_s_own_candidate() -> None:
    """sample_base alone, with no sample_from involved at all."""
    pyro.set_rng_seed(0)
    paired = _paired(bias=8.0)
    candidates = ["a", "b", "c"]
    masks, _ = paired.sample_base(8, candidates)
    loss = torch.stack([masks[c][row].sum() for row, c in enumerate(candidates)]).sum()
    loss.backward()
    idx = [paired.cand_sampler.candidate_names.index(c) for c in candidates]
    assert paired.cand_sampler.logits.grad is not None
    assert torch.all(paired.cand_sampler.logits.grad[idx] != 0)


def test_sample_base_gradient_reaches_other_candidates_too() -> None:
    pyro.set_rng_seed(0)
    paired = _paired(bias=8.0)
    masks, _ = paired.sample_base(8, ["a"])
    others = [site for site in POOL if site != "a"]
    loss = torch.stack([masks[s].sum() for s in others]).sum()
    loss.backward()
    other_idx = [paired.cand_sampler.candidate_names.index(s) for s in others]
    assert paired.cand_sampler.logits.grad is not None
    assert torch.all(paired.cand_sampler.logits.grad[other_idx] != 0)


def test_sample_base_does_not_mutate_logits() -> None:
    pyro.set_rng_seed(0)
    paired = _paired(bias=8.0)
    before = paired.cand_sampler.logits.detach().clone()
    paired.sample_base(5, POOL)
    torch.testing.assert_close(paired.cand_sampler.logits.detach(), before)


# ---------------------------------------------------------------------------
# Isolation: sample_from alone -- Pi itself, with a hand-built base_noise that
# never touched sample_base. This is the central claim: Pi is differentiable
# on its own, not merely as a byproduct of chaining after sample_base.
# ---------------------------------------------------------------------------


def _hand_built_noise(rows: int, draws: int, pool_size: int) -> torch.Tensor:
    """A Gumbel noise tensor with no relationship whatsoever to any
    CausalCandidateSampler's logits or any prior sample_base call --
    ordinary exogenous randomness, exactly the shape sample_from expects."""
    return dist.Gumbel(torch.zeros(rows, draws, pool_size), torch.ones(rows, draws, pool_size)).sample()


@pytest.mark.parametrize("partner", [SharedNoisePartner(), IndependentPartner()])
def test_sample_from_rejects_empty_candidates(partner) -> None:
    paired = _paired(partner)
    with pytest.raises(ValueError, match="candidates must be non-empty"):
        paired.sample_from(_hand_built_noise(0, 5, len(POOL)), 5, [])


@pytest.mark.parametrize("partner", [SharedNoisePartner(), IndependentPartner()])
def test_sample_from_rejects_a_candidate_outside_the_pool(partner) -> None:
    paired = _paired(partner)
    with pytest.raises(ValueError, match="unknown entries"):
        paired.sample_from(_hand_built_noise(1, 5, len(POOL)), 5, ["z"])


@pytest.mark.parametrize("partner", [SharedNoisePartner(), IndependentPartner()])
def test_sample_from_rejects_non_positive_draws(partner) -> None:
    paired = _paired(partner)
    with pytest.raises(ValueError, match="draws must be at least 1"):
        paired.sample_from(_hand_built_noise(1, 5, len(POOL)), 0, ["a"])


@pytest.mark.parametrize("partner", [SharedNoisePartner(), IndependentPartner()])
def test_sample_from_shapes_with_hand_built_noise(partner) -> None:
    pyro.set_rng_seed(0)
    paired = _paired(partner)
    noise = _hand_built_noise(3, 6, len(POOL))
    masks = paired.sample_from(noise, 6, ["a", "b", "c"])
    assert set(masks) == set(POOL)
    for tensor in masks.values():
        assert tensor.shape == (3, 6)


@pytest.mark.parametrize("partner", [SharedNoisePartner(), IndependentPartner()])
def test_sample_from_each_row_is_a_valid_k_hot_subset_with_hand_built_noise(partner) -> None:
    pyro.set_rng_seed(0)
    paired = _paired(partner)
    noise = _hand_built_noise(len(POOL), 10, len(POOL))
    masks = paired.sample_from(noise, 10, POOL)
    stacked = torch.stack(list(masks.values()), dim=-1)
    assert torch.isin(stacked, torch.tensor([0.0, 1.0])).all()
    torch.testing.assert_close(stacked.sum(dim=-1), torch.full((len(POOL), 10), 3.0))


@pytest.mark.parametrize("partner", [SharedNoisePartner(bias=8.0), IndependentPartner(bias=8.0)])
def test_sample_from_biases_each_row_s_own_candidate_away_with_hand_built_noise(partner) -> None:
    pyro.set_rng_seed(0)
    paired = _paired(partner, bias=8.0)
    candidates = ["a", "b", "c"]
    noise = _hand_built_noise(3, 500, len(POOL))
    masks = paired.sample_from(noise, 500, candidates)
    for row, own in enumerate(candidates):
        assert masks[own][row].mean().item() < 0.05


def test_wise_partner_reliably_excludes_every_candidate_of_interest() -> None:
    """The literal ask: for WISE's own Pi, the excluded half really does
    exclude each row's own candidate of interest -- checked across several
    distinct candidates in one batched call, at a bias near soft_topk's own
    stated safe ceiling (~15.9) so the near-certain skew from the weaker
    (bias=8.0) tests above becomes a tight, non-flaky bound rather than a
    loose one. Not asserted as an exact guarantee (soft_topk's own pinning
    caveat: an extreme draw elsewhere can still overturn it), but 0.5% over
    2000 draws is far outside ordinary sampling noise."""
    pyro.set_rng_seed(0)
    paired = _paired(IndependentPartner(bias=14.0), bias=14.0)
    candidates = ["a", "d", "g"]  # spread across the pool, not adjacent indices
    included, excluded = paired.sample(2000, candidates)
    for row, own in enumerate(candidates):
        assert included[own][row].mean().item() > 0.995, f"{own} not reliably included in its own base draw"
        assert excluded[own][row].mean().item() < 0.005, f"{own} not reliably excluded from its own partner"


@pytest.mark.parametrize("partner", [SharedNoisePartner(), IndependentPartner()])
def test_sample_from_no_grad_under_no_grad_with_hand_built_noise(partner) -> None:
    pyro.set_rng_seed(0)
    paired = _paired(partner)
    noise = _hand_built_noise(1, 5, len(POOL))
    with torch.no_grad():
        masks = paired.sample_from(noise, 5, ["a"])
    for tensor in masks.values():
        assert not tensor.requires_grad


@pytest.mark.parametrize("partner", [SharedNoisePartner(), IndependentPartner()])
def test_sample_from_is_differentiable_in_isolation_own_candidate(partner) -> None:
    """The central claim: Pi (sample_from) carries gradient back to
    cand_sampler.logits using nothing but a hand-built, un-traced noise
    tensor -- proof its differentiability doesn't depend on sample_base
    having produced that noise."""
    pyro.set_rng_seed(0)
    paired = _paired(partner, bias=8.0)
    candidates = ["a", "b", "c"]
    noise = _hand_built_noise(3, 8, len(POOL))
    masks = paired.sample_from(noise, 8, candidates)
    loss = torch.stack([masks[c][row].sum() for row, c in enumerate(candidates)]).sum()
    loss.backward()
    idx = [paired.cand_sampler.candidate_names.index(c) for c in candidates]
    assert paired.cand_sampler.logits.grad is not None
    assert torch.all(paired.cand_sampler.logits.grad[idx] != 0)


@pytest.mark.parametrize("partner", [SharedNoisePartner(), IndependentPartner()])
def test_sample_from_is_differentiable_in_isolation_other_candidates(partner) -> None:
    pyro.set_rng_seed(0)
    paired = _paired(partner, bias=8.0)
    noise = _hand_built_noise(1, 8, len(POOL))
    masks = paired.sample_from(noise, 8, ["a"])
    others = [site for site in POOL if site != "a"]
    loss = torch.stack([masks[s].sum() for s in others]).sum()
    loss.backward()
    other_idx = [paired.cand_sampler.candidate_names.index(s) for s in others]
    assert paired.cand_sampler.logits.grad is not None
    assert torch.all(paired.cand_sampler.logits.grad[other_idx] != 0)


def test_sample_from_shared_noise_replays_exactly_the_noise_given() -> None:
    """With hand-built noise fed to two separate SharedNoisePartner calls,
    the results must be identical -- confirms sample_from actually replays
    base_noise rather than drawing its own."""
    paired = _paired(SharedNoisePartner())
    noise = _hand_built_noise(2, 20, len(POOL))
    first = paired.sample_from(noise, 20, ["a", "b"])
    second = paired.sample_from(noise, 20, ["a", "b"])
    for site in POOL:
        torch.testing.assert_close(first[site], second[site])


def test_sample_from_independent_partner_ignores_base_noise() -> None:
    """The mirror image: IndependentPartner must NOT reproduce the same
    result from the same hand-built noise twice, since it never reads it."""
    paired = _paired(IndependentPartner())
    noise = _hand_built_noise(1, 50, len(POOL))
    first = paired.sample_from(noise, 50, ["a"])
    second = paired.sample_from(noise, 50, ["a"])
    others = [site for site in POOL if site != "a"]
    identical = all(torch.equal(first[s], second[s]) for s in others)
    assert not identical


# ---------------------------------------------------------------------------
# Joint: sample_base and sample_from chained by hand, and sample() (which
# chains them internally), must agree and must carry gradient through the
# full two-step path.
# ---------------------------------------------------------------------------


def test_manually_chaining_sample_base_and_sample_from_matches_sample() -> None:
    pyro.set_rng_seed(0)
    paired = _paired(SharedNoisePartner())
    included_a, excluded_a = paired.sample(20, ["a", "b"])

    pyro.set_rng_seed(0)
    paired = _paired(SharedNoisePartner())
    included_b, base_noise = paired.sample_base(20, ["a", "b"])
    excluded_b = paired.sample_from(base_noise, 20, ["a", "b"])

    for site in POOL:
        torch.testing.assert_close(included_a[site], included_b[site])
        torch.testing.assert_close(excluded_a[site], excluded_b[site])


def test_manual_chaining_correlates_on_every_other_site_same_as_sample() -> None:
    pyro.set_rng_seed(0)
    paired = _paired(SharedNoisePartner())
    included, noise = paired.sample_base(300, ["a"])
    excluded = paired.sample_from(noise, 300, ["a"])
    others = [site for site in POOL if site != "a"]
    agreement = torch.stack([included[s] == excluded[s] for s in others], dim=-1).float().mean().item()
    assert agreement > 0.8  # strong correlation, matching the shared-noise construction


def test_gradient_flows_through_the_full_chained_path_to_both_halves() -> None:
    """Both sample_base's and sample_from's contributions reach
    cand_sampler.logits when chained manually, in one backward pass."""
    pyro.set_rng_seed(0)
    paired = _paired(SharedNoisePartner(), bias=8.0)
    candidates = ["a", "b", "c"]
    included, noise = paired.sample_base(8, candidates)
    excluded = paired.sample_from(noise, 8, candidates)
    loss = torch.stack([included[c][row].sum() + excluded[c][row].sum() for row, c in enumerate(candidates)]).sum()
    loss.backward()
    idx = [paired.cand_sampler.candidate_names.index(c) for c in candidates]
    assert paired.cand_sampler.logits.grad is not None
    assert torch.all(paired.cand_sampler.logits.grad[idx] != 0)


def test_default_partner_is_independent_wise() -> None:
    """WISE (eq. 8's own stochastic, no-sharing Pi) is what this codebase
    tests and builds against; SharedNoisePartner stays available but opt-in."""
    pyro.set_rng_seed(0)
    default_paired = PairedCandidateSampler(CausalCandidateSampler(POOL, k=3))
    assert isinstance(default_paired.partner, IndependentPartner)


@pytest.mark.parametrize("partner", [SharedNoisePartner(), IndependentPartner()])
def test_sample_returns_valid_pairs(partner) -> None:
    pyro.set_rng_seed(0)
    paired = _paired(partner)
    included, excluded = paired.sample(10, POOL)
    for masks in (included, excluded):
        stacked = torch.stack(list(masks.values()), dim=-1)
        assert torch.isin(stacked, torch.tensor([0.0, 1.0])).all()
        torch.testing.assert_close(stacked.sum(dim=-1), torch.full((len(POOL), 10), 3.0))


@pytest.mark.parametrize("partner", [SharedNoisePartner(), IndependentPartner()])
def test_sample_masks_require_no_grad_under_no_grad(partner) -> None:
    pyro.set_rng_seed(0)
    paired = _paired(partner)
    with torch.no_grad():
        included, excluded = paired.sample(5, POOL)
    for masks in (included, excluded):
        for tensor in masks.values():
            assert not tensor.requires_grad


def test_shared_noise_partner_correlates_far_more_than_independent_via_sample() -> None:
    pyro.set_rng_seed(0)
    shared = _paired(SharedNoisePartner())
    shared_included, shared_excluded = shared.sample(300, ["a"])
    others = [site for site in POOL if site != "a"]
    shared_agreement = (
        torch.stack([shared_included[s] == shared_excluded[s] for s in others], dim=-1).float().mean().item()
    )

    pyro.set_rng_seed(0)
    independent = _paired(IndependentPartner())
    independent_included, independent_excluded = independent.sample(300, ["a"])
    independent_agreement = (
        torch.stack([independent_included[s] == independent_excluded[s] for s in others], dim=-1).float().mean().item()
    )

    assert shared_agreement > independent_agreement + 0.2


@pytest.mark.parametrize("partner", [SharedNoisePartner(), IndependentPartner()])
def test_sample_works_when_called_inside_an_ambient_trace(partner) -> None:
    pyro.set_rng_seed(0)
    paired = _paired(partner, bias=8.0)
    with poutine.trace() as outer:
        included, excluded = paired.sample(5, ["a"])
    assert any("pi_base_included" in site for site in outer.trace.nodes)
    assert any("excluded" in site for site in outer.trace.nodes)
    for masks in (included, excluded):
        stacked = torch.stack(list(masks.values()), dim=-1)
        torch.testing.assert_close(stacked.sum(dim=-1), torch.full((1, 5), 3.0))


def test_sample_logits_are_shared_with_the_wrapped_cand_sampler_not_copied() -> None:
    """PairedCandidateSampler must train the SAME parameter its
    cand_sampler exposes, not an independent copy -- otherwise nothing about
    training this ever reaches a caller holding the original sampler."""
    cand_sampler = CausalCandidateSampler(POOL, k=3)
    paired = PairedCandidateSampler(cand_sampler, SharedNoisePartner())
    assert paired.cand_sampler.logits is cand_sampler.logits


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("partner", [SharedNoisePartner(), IndependentPartner()])
def test_sample_stays_on_device(device: str, partner) -> None:
    """Regression test: _row_offsets built its index/one-hot tensors on the
    default (CPU) device regardless of sampler.logits' own device, which
    surfaced as a cross-device RuntimeError the first time this ran on a real
    CUDA model (caught running experiments/rafal/var_nie/ioi/run_ioi.py, not
    by any test -- this is the test that should have caught it)."""
    pyro.set_rng_seed(0)
    cand_sampler = CausalCandidateSampler(POOL, k=3).to(device)
    paired = PairedCandidateSampler(cand_sampler, partner=partner)
    included, excluded = paired.sample(5, ["a", "b"])
    for masks in (included, excluded):
        for tensor in masks.values():
            assert tensor.device.type == torch.device(device).type


@pytest.mark.parametrize("device", DEVICES)
def test_sample_gradient_reaches_logits_on_device(device: str) -> None:
    pyro.set_rng_seed(0)
    cand_sampler = CausalCandidateSampler(POOL, k=3).to(device)
    paired = PairedCandidateSampler(cand_sampler)
    included, _ = paired.sample(5, ["a"])
    included["a"].sum().backward()
    assert cand_sampler.logits.grad is not None
    assert cand_sampler.logits.grad.device.type == torch.device(device).type

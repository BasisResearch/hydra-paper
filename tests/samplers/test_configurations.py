import inspect

import pytest
import torch

from hydra.samplers import configurations
from hydra.samplers.configurations import ConfigurationDraw, ConfigurationSampler

POOL = ["a", "b", "c", "d"]


def test_rejects_empty_pool() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        ConfigurationSampler(pool=[], k=1)


def test_rejects_duplicate_pool_entries() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        ConfigurationSampler(pool=["a", "b", "a"], k=1)


@pytest.mark.parametrize("k", [0, 5])
def test_rejects_k_out_of_range(k: int) -> None:
    with pytest.raises(ValueError, match="k must satisfy"):
        ConfigurationSampler(pool=POOL, k=k)


@pytest.mark.parametrize("k", [1, 4])
def test_construction_succeeds_at_k_boundaries(k: int) -> None:
    ConfigurationSampler(pool=POOL, k=k)


def test_rejects_non_positive_n() -> None:
    sampler = ConfigurationSampler(pool=POOL, k=2)
    with pytest.raises(ValueError, match="n must be at least 1"):
        sampler.sample(0)


@pytest.mark.parametrize("condition", ["include", "exclude"])
def test_rejects_a_conditioned_draw_with_no_candidate(condition: str) -> None:
    sampler = ConfigurationSampler(pool=POOL, k=2)
    with pytest.raises(ValueError, match="candidate must be a member of pool"):
        sampler.sample(3, condition=condition)  # type: ignore[arg-type]


@pytest.mark.parametrize("condition", ["include", "exclude"])
def test_rejects_a_candidate_outside_the_pool(condition: str) -> None:
    sampler = ConfigurationSampler(pool=POOL, k=2)
    with pytest.raises(ValueError, match="candidate must be a member of pool"):
        sampler.sample(3, condition=condition, candidate="z")  # type: ignore[arg-type]


def test_rejects_exclude_when_k_claims_the_whole_pool_without_the_candidate() -> None:
    # k=4 over a 4-site pool: excluding "a" leaves only 3 sites, not enough
    # to fill a set of 4.
    sampler = ConfigurationSampler(pool=POOL, k=4)
    with pytest.raises(ValueError, match="leaves no room to exclude"):
        sampler.sample(3, condition="exclude", candidate="a")


def test_every_draw_has_exactly_k_members() -> None:
    sampler = ConfigurationSampler(pool=POOL, k=2)
    draws = sampler.sample(20)
    assert all(len(draw.active) == 2 for draw in draws)


def test_include_always_contains_the_candidate() -> None:
    sampler = ConfigurationSampler(pool=POOL, k=2)
    draws = sampler.sample(20, condition="include", candidate="b")
    assert all("b" in draw.active and len(draw.active) == 2 for draw in draws)


def test_exclude_never_contains_the_candidate() -> None:
    sampler = ConfigurationSampler(pool=POOL, k=2)
    draws = sampler.sample(20, condition="exclude", candidate="b")
    assert all("b" not in draw.active and len(draw.active) == 2 for draw in draws)


def test_k_equals_one_include_gives_a_pure_singleton_with_no_randomness() -> None:
    # draw_size = k - 1 = 0: the whole draw is forced, no sampling needed.
    sampler = ConfigurationSampler(pool=POOL, k=1)
    draws = sampler.sample(5, condition="include", candidate="a")
    assert all(draw.active == frozenset({"a"}) for draw in draws)


def test_draws_return_plain_frozensets_with_no_tensor_leakage() -> None:
    """Every field on every returned draw is a plain Python frozenset[str],
    never a torch.Tensor: nothing here can carry a gradient by construction,
    independent of whether autograd happens to be enabled by a caller."""
    sampler = ConfigurationSampler(pool=POOL, k=2)
    for draw in sampler.sample(5):
        assert isinstance(draw, ConfigurationDraw)
        assert isinstance(draw.active, frozenset)
        assert all(isinstance(site, str) for site in draw.active)


def test_draws_are_reproducible_under_no_grad_and_inside_a_grad_enabled_block() -> None:
    """The sampler never builds a computation graph in the first place, so
    torch.enable_grad() around a call changes nothing about its output --
    unlike CausalCandidateSampler, whose whole point is the opposite."""
    generator = torch.Generator().manual_seed(0)
    with torch.no_grad():
        no_grad_draws = ConfigurationSampler(pool=POOL, k=2).sample(10, generator=generator)
    generator = torch.Generator().manual_seed(0)
    with torch.enable_grad():
        grad_draws = ConfigurationSampler(pool=POOL, k=2).sample(10, generator=generator)
    assert [draw.active for draw in no_grad_draws] == [draw.active for draw in grad_draws]


def test_same_generator_state_gives_reproducible_draws() -> None:
    sampler = ConfigurationSampler(pool=POOL, k=2)
    first = sampler.sample(10, generator=torch.Generator().manual_seed(0))
    second = sampler.sample(10, generator=torch.Generator().manual_seed(0))
    assert [d.active for d in first] == [d.active for d in second]


def test_different_generator_seeds_give_different_draws() -> None:
    sampler = ConfigurationSampler(pool=POOL, k=2)
    first = sampler.sample(10, generator=torch.Generator().manual_seed(0))
    second = sampler.sample(10, generator=torch.Generator().manual_seed(1))
    assert [d.active for d in first] != [d.active for d in second]


def test_unconditioned_draws_hit_every_site_at_the_uniform_marginal_rate() -> None:
    """Each site's inclusion probability under Unif({S : |S|=k}) is k/|pool|
    (Definition 14/Example 15's uniform Gamma). Checked over enough draws to
    keep the margin clear of sampling noise, mirroring
    test_zero_init_selects_candidates_approximately_uniformly's tolerance."""
    pool = [str(i) for i in range(10)]
    k = 3
    sampler = ConfigurationSampler(pool=pool, k=k)
    draws = sampler.sample(4000, generator=torch.Generator().manual_seed(0))
    counts = {site: sum(site in draw.active for draw in draws) for site in pool}
    expected = k / len(pool)
    for site, count in counts.items():
        assert abs(count / len(draws) - expected) < 0.03, (site, count)


def test_conditioned_draws_hit_every_other_site_at_the_uniform_marginal_rate() -> None:
    """Given i is forced in, every other site's inclusion probability is
    (k-1)/(|pool|-1) (uniform over the remaining slots)."""
    pool = [str(i) for i in range(10)]
    k = 3
    sampler = ConfigurationSampler(pool=pool, k=k)
    draws = sampler.sample(4000, condition="include", candidate="0", generator=torch.Generator().manual_seed(0))
    others = [site for site in pool if site != "0"]
    counts = {site: sum(site in draw.active for draw in draws) for site in others}
    expected = (k - 1) / (len(pool) - 1)
    for site, count in counts.items():
        assert abs(count / len(draws) - expected) < 0.03, (site, count)


def test_exact_enumeration_over_a_small_pool_and_cardinality() -> None:
    """Pool of 4 at k=2 has exactly 6 possible subsets; every draw must land
    on one of them and, given enough draws, all six should appear."""
    sampler = ConfigurationSampler(pool=POOL, k=2)
    draws = sampler.sample(400, generator=torch.Generator().manual_seed(0))
    possible = {frozenset(pair) for pair in [("a", "b"), ("a", "c"), ("a", "d"), ("b", "c"), ("b", "d"), ("c", "d")]}
    seen = {draw.active for draw in draws}
    assert seen <= possible
    assert seen == possible


def test_module_has_no_dependency_on_gradient_or_pyro_machinery() -> None:
    """Structural guard mirroring hydra.estimands.mediation's equivalent:
    this sampler backs only the Monte Carlo sweep, never the learned search,
    so nothing here should be able to reach into that gradient path."""
    source = inspect.getsource(configurations)
    assert "pyro" not in source
    assert "requires_grad" not in source
    assert "CausalCandidateSampler" not in source

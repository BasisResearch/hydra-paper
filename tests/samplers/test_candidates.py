import pyro
import pyro.poutine as poutine
import pytest
import torch
from chirho.counterfactual.handlers.counterfactual import BatchedAction, BatchedWorldCounterfactual
from chirho.indexed.ops import IndexSet, gather
from chirho.interventional.handlers import do

from hydra.samplers.candidates import CausalCandidateSampler
from tests.samplers._support import DEVICES, pool_model

ACT = 5.0  # intervened value, far from the unit-Normal observed values


def _run_worlds(masks: dict[str, torch.Tensor], names: list[str], num_samples: int) -> torch.Tensor:
    """Intervene on every candidate with ``ACT``, gated by ``masks``.

    :return: ``(num_samples + 1,)`` — index 0 is the factual world, 1.. are the
        scenarios, so a caller can check the interventions actually landed.
    """
    actions = {name: BatchedAction(act=torch.full((num_samples,), ACT), mask=masks[name]) for name in names}
    with BatchedWorldCounterfactual() as bwc:
        with do(actions=actions):
            out = pool_model(names)()
    with bwc:
        return torch.stack(
            [gather(out, IndexSet(batched_interventions={k})).reshape(()) for k in range(num_samples + 1)]
        )


def test_rejects_empty_candidate_names() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        CausalCandidateSampler(candidate_names=[], k=1)


def test_rejects_duplicate_candidate_names() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        CausalCandidateSampler(candidate_names=["a", "b", "a"], k=1)


@pytest.mark.parametrize("k", [0, 4])
def test_rejects_k_out_of_range(k: int) -> None:
    with pytest.raises(ValueError, match="k must satisfy"):
        CausalCandidateSampler(candidate_names=["a", "b", "c"], k=k)


@pytest.mark.parametrize("k", [1, 3])
def test_construction_succeeds_at_k_boundaries(k: int) -> None:
    CausalCandidateSampler(candidate_names=["a", "b", "c"], k=k)


@pytest.mark.parametrize("tau", [0.0, -1.0])
def test_rejects_non_positive_tau_at_construction(tau: float) -> None:
    # soft_topk would raise on the first .sample(); every other constructor
    # argument is checked eagerly, so this one should be too.
    with pytest.raises(ValueError, match="tau must be positive"):
        CausalCandidateSampler(candidate_names=["a", "b", "c"], k=1, tau=tau)


@pytest.mark.parametrize("num_samples", [0, -1])
def test_rejects_non_positive_num_samples(num_samples: int) -> None:
    sampler = CausalCandidateSampler(candidate_names=["a", "b", "c"], k=1)
    with pytest.raises(ValueError, match="num_samples must be at least 1"):
        sampler.sample(num_samples)


def test_logits_is_a_plain_parameter_not_pyro_param() -> None:
    sampler = CausalCandidateSampler(candidate_names=["a", "b", "c"], k=1)
    assert type(sampler.logits) is torch.nn.Parameter
    torch.testing.assert_close(sampler.logits, torch.zeros(3))


def test_sample_returns_one_tensor_per_candidate() -> None:
    pyro.set_rng_seed(0)
    sampler = CausalCandidateSampler(candidate_names=["a", "b", "c", "d"], k=2)
    result = sampler.sample(num_samples=5)
    assert set(result.keys()) == {"a", "b", "c", "d"}
    for tensor in result.values():
        assert tensor.shape == (5,)


def test_sample_each_row_is_a_valid_k_hot_subset() -> None:
    pyro.set_rng_seed(0)
    sampler = CausalCandidateSampler(candidate_names=["a", "b", "c", "d"], k=2)
    result = sampler.sample(num_samples=8)
    stacked = torch.stack(list(result.values()), dim=-1)  # (8, 4)
    assert torch.isin(stacked, torch.tensor([0.0, 1.0])).all()
    torch.testing.assert_close(stacked.sum(dim=-1), torch.full((8,), 2.0))


def test_sample_indexes_the_candidate_axis_under_an_enclosing_plate() -> None:
    # The candidate axis is the last one; leading batch dims belong to the
    # enclosing context.  Indexing the leading axis positionally instead would
    # silently hand back sample i's whole candidate vector labelled candidate i.
    pyro.set_rng_seed(0)
    sampler = CausalCandidateSampler(candidate_names=["a", "b", "c", "d"], k=2)
    with pyro.plate("outer", 3, dim=-2):
        result = sampler.sample(num_samples=5)
    for tensor in result.values():
        assert tensor.shape == (3, 5)
    stacked = torch.stack(list(result.values()), dim=-1)  # (3, 5, 4)
    torch.testing.assert_close(stacked.sum(dim=-1), torch.full((3, 5), 2.0))


def test_sample_gradient_reaches_logits() -> None:
    pyro.set_rng_seed(0)
    sampler = CausalCandidateSampler(candidate_names=["a", "b", "c"], k=1)
    result = sampler.sample(num_samples=4)
    loss = result["a"].sum()
    loss.backward()
    assert sampler.logits.grad is not None
    assert torch.all(sampler.logits.grad != 0)


def test_zero_init_selects_candidates_approximately_uniformly() -> None:
    pyro.set_rng_seed(0)
    sampler = CausalCandidateSampler(candidate_names=["a", "b", "c", "d"], k=1)
    with torch.no_grad():
        result = sampler.sample(num_samples=4000)
    for tensor in result.values():
        assert abs(tensor.mean().item() - 0.25) < 0.05


def test_do_on_the_scores_site_pins_a_candidate_through_sample() -> None:
    sampler = CausalCandidateSampler(candidate_names=["a", "b", "c", "d"], k=1)
    with do(actions={"candidates_scores": torch.tensor([[-8.0, 0.0, 0.0, 8.0]])}):
        result = sampler.sample(num_samples=1)
    assert result["d"].item() == 1.0
    assert result["a"].item() == 0.0
    assert result["b"].item() == 0.0
    assert result["c"].item() == 0.0


def test_custom_name_is_used_for_the_underlying_sites() -> None:
    sampler = CausalCandidateSampler(candidate_names=["a", "b", "c", "d"], k=1, name="custom")
    with do(actions={"custom_scores": torch.tensor([[-8.0, 0.0, 0.0, 8.0]])}):
        result = sampler.sample(num_samples=1)
    assert result["d"].item() == 1.0


def test_mask_drives_a_batched_intervention_and_gradient_reaches_logits() -> None:
    """The whole point of a *learnable* sampler: a loss on the intervened model
    output must reach ``self.logits``.

    The mask goes to ``BatchedAction`` as a float, uncast. Chirho blends it as
    ``w * act + (1 - w) * obs``, which is a hard gate at the straight-through
    mask's exact ``{0., 1.}`` values but keeps ``w`` on the autograd graph.
    Casting to ``bool`` anywhere on this path silently detaches it.
    """
    names, num_samples = ["a", "b", "c", "d"], 6
    pyro.set_rng_seed(0)
    sampler = CausalCandidateSampler(candidate_names=names, k=2)
    with poutine.block():  # the sampler's own sites are not under test here
        masks = sampler.sample(num_samples)

    worlds = _run_worlds(masks, names, num_samples)

    # The interventions have to actually land, or the gradient below would be
    # flowing through a no-op and the test would pass for the wrong reason.
    assert not torch.allclose(worlds[1:], worlds[0].expand(num_samples))

    (grad,) = torch.autograd.grad(worlds[1:].sum(), sampler.logits, allow_unused=True)
    assert grad is not None, "no gradient path from the intervened output back to the selection logits"
    assert (grad != 0).any(), "gradient reached the logits but is identically zero"


def test_float_mask_matches_a_bool_mask_on_the_forward_pass() -> None:
    """Handing chirho the float mask changes nothing observable.

    The straight-through mask is exactly ``{0., 1.}``, where chirho's blend and
    its ``torch.where`` gate agree bit for bit -- so the differentiable path is a
    drop-in, not an approximation of the discrete intervention.
    """
    names, num_samples = ["a", "b", "c", "d"], 6
    pyro.set_rng_seed(0)
    sampler = CausalCandidateSampler(candidate_names=names, k=2)
    with poutine.block():
        masks = sampler.sample(num_samples)

    pyro.set_rng_seed(1)
    soft = _run_worlds(masks, names, num_samples)
    pyro.set_rng_seed(1)
    hard = _run_worlds({name: mask.bool() for name, mask in masks.items()}, names, num_samples)

    assert torch.equal(soft, hard)


def test_custom_tau_changes_the_gradient() -> None:
    torch.manual_seed(0)
    sharp = CausalCandidateSampler(candidate_names=["a", "b", "c"], k=1, tau=0.05)
    flat = CausalCandidateSampler(candidate_names=["a", "b", "c"], k=1, tau=5.0)

    noise = torch.distributions.Gumbel(0.0, 1.0).sample((1, 3))
    with poutine.condition(data={"candidates_noise": noise}):
        sharp.sample(num_samples=1)["a"].sum().backward()
    with poutine.condition(data={"candidates_noise": noise}):
        flat.sample(num_samples=1)["a"].sum().backward()

    assert sharp.logits.grad is not None
    assert flat.logits.grad is not None
    assert not torch.allclose(sharp.logits.grad, flat.logits.grad)


def test_causal_candidate_sampler_is_exported_from_samplers_package() -> None:
    from hydra.samplers import CausalCandidateSampler as ExportedCausalCandidateSampler

    assert ExportedCausalCandidateSampler is CausalCandidateSampler


@pytest.mark.parametrize("device", DEVICES)
def test_sample_stays_on_device(device: str) -> None:
    """.to(device) must move self.logits, and every returned mask must land on
    that same device -- soft_topk's internal tensors (noise, scores, k_hot) are
    all built via *_like(logits), so a hardcoded CPU tensor anywhere on that
    path would surface here as a cross-device mismatch."""
    pyro.set_rng_seed(0)
    sampler = CausalCandidateSampler(candidate_names=["a", "b", "c", "d"], k=2).to(device)
    assert sampler.logits.device.type == torch.device(device).type

    result = sampler.sample(num_samples=5)
    for tensor in result.values():
        assert tensor.device.type == torch.device(device).type


@pytest.mark.parametrize("device", DEVICES)
def test_sample_gradient_reaches_logits_on_device(device: str) -> None:
    pyro.set_rng_seed(0)
    sampler = CausalCandidateSampler(candidate_names=["a", "b", "c"], k=1).to(device)
    result = sampler.sample(num_samples=4)
    result["a"].sum().backward()
    assert sampler.logits.grad is not None
    assert sampler.logits.grad.device.type == torch.device(device).type
    assert torch.all(sampler.logits.grad != 0)

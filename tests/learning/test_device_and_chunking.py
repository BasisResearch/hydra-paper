"""Running elsewhere, and splitting a step up, must not change what a step does.

Both exist for cost: the card is worth 10x to 40x, and chunking bounds peak
memory by the chunk. Both are worthless if the numbers move, so these pin them.
"""

import pytest
import torch

from hydra.learning.junta import JuntaLearner
from hydra.samplers.candidates import one_per_world_masks
from hydra.utils.io import SampleResult
from tests.conftest import requires_cuda

pytestmark = [pytest.mark.gpt2, pytest.mark.xdist_group(name="gpt2")]

TOTAL_SUBSETS = 8


def _objective(result: SampleResult | tuple[SampleResult, SampleResult]) -> torch.Tensor:
    """One number per world, differentiable in the masks that produced it.

    Only base="factual" is used here, so a bare SampleResult always arrives;
    the wider annotation matches JuntaLearner's objective type.
    """
    assert isinstance(result, SampleResult)
    return result.target_logits[..., 0].mean(dim=-1)


def _learner(pci, **kwargs) -> JuntaLearner:
    return JuntaLearner(
        pci,
        _objective,
        total_steps=6,
        k_ladder=[2],
        candidate_subsets_per_step=TOTAL_SUBSETS,
        prompts_per_step=2,
        seed=0,
        **kwargs,
    )


def _pin_draws(pci, monkeypatch) -> None:
    """Hand every call the same subsets, sliced in draw order.

    One step's chunks have to see the subsets the unchunked step would have
    seen, or the two runs compare different draws. Redrawing the whole set per
    call also gives each call its own graph, which the chunked run needs since
    the first ``backward()`` frees the one before it.
    """
    real = pci.cand_sampler.sample
    taken = 0
    # Gumbel noise is drawn wherever the logits are, so the fork has to cover
    # that device or this leaves the ambient stream perturbed for later tests.
    forked = [pci.device] if pci.device.type == "cuda" else []

    def sliced(n: int) -> dict[str, torch.Tensor]:
        nonlocal taken
        with torch.random.fork_rng(devices=forked):
            torch.manual_seed(0)
            full = real(TOTAL_SUBSETS)
        out = {name: mask[taken : taken + n] for name, mask in full.items()}
        taken += n
        return out

    monkeypatch.setattr(pci.cand_sampler, "sample", sliced)


@pytest.mark.parametrize("chunk", [1, 3, TOTAL_SUBSETS])
def test_chunking_reproduces_the_unchunked_step(make_pci, monkeypatch, chunk, device):
    """The whole point: the gradient a step applies must not depend on how many
    backward passes it was cut into."""
    pci = make_pci(k=2, device=device)
    _pin_draws(pci, monkeypatch)
    whole = _learner(pci).step()

    pci = make_pci(k=2, device=device)
    _pin_draws(pci, monkeypatch)
    chunked = _learner(pci, subset_chunk_size=chunk).step()

    torch.testing.assert_close(chunked.logit_grad, whole.logit_grad)
    torch.testing.assert_close(chunked.subset_score, whole.subset_score)
    torch.testing.assert_close(chunked.selection_mask, whole.selection_mask)
    assert chunked.loss == pytest.approx(whole.loss)


def test_a_step_covers_every_subset_however_it_is_chunked(make_pci, monkeypatch, device):
    """An uneven chunk size must not drop the remainder."""
    pci = make_pci(k=2, device=device)
    _pin_draws(pci, monkeypatch)
    record = _learner(pci, subset_chunk_size=3).step()
    assert record.selection_mask.shape[0] == TOTAL_SUBSETS
    assert record.subset_score.shape == (TOTAL_SUBSETS,)


def test_chunk_size_is_bounded_by_the_step(make_pci, device):
    with pytest.raises(ValueError, match="subset_chunk_size"):
        _learner(make_pci(k=2, device=device), subset_chunk_size=TOTAL_SUBSETS + 1)


def test_each_chunk_draws_its_own_subsets(make_pci, device):
    """Chunking calls the sampler once per chunk, and the learner's RNG stream
    has to carry across those calls. Restoring the entry state per chunk would
    hand every chunk the same draw, so an 8-subset step would be one draw of 2
    repeated four times, at four times the cost and none of the coverage."""
    record = _learner(make_pci(k=2, device=device), subset_chunk_size=2).step()
    rows = {tuple(row.tolist()) for row in record.selection_mask}
    assert len(rows) > TOTAL_SUBSETS // 2, f"only {len(rows)} distinct subsets across {TOTAL_SUBSETS} draws"


def test_the_model_is_frozen_and_the_samplers_are_not(make_pci, device):
    """The learnable state is the samplers' logits. Backward still computes
    weight gradients and throws them away, so a frozen model is the same run
    for half the backward."""
    pci = make_pci(k=2, device=device)
    assert not any(p.requires_grad for p in pci.llm_sampler.pm._model.parameters())
    assert pci.cand_sampler.logits.requires_grad


def test_freezing_leaves_the_logit_gradient_alone(make_pci, ingredients, monkeypatch, device):
    """Freezing drops the per-weight gradients and nothing else. Moving the logit
    gradient would change the run itself, not only its cost."""
    grads = {}
    for frozen in (True, False):
        ingredients.model.requires_grad_(not frozen)  # the live arm needs a live model to start from
        pci = make_pci(k=2, freeze_model=frozen, device=device)
        _pin_draws(pci, monkeypatch)
        grads[frozen] = _learner(pci).step().logit_grad
    ingredients.model.requires_grad_(False)
    torch.testing.assert_close(grads[True], grads[False])


def test_freeze_model_false_leaves_the_flag_as_the_caller_set_it(make_pci, ingredients, device):
    """``freeze_model=False`` hands the flag back to the caller. Reading it as
    "unfreeze" would revive a model the caller froze deliberately."""
    model = ingredients.model
    model.requires_grad_(True)
    try:
        pci = make_pci(k=2, freeze_model=False, device=device)
        assert all(p.requires_grad for p in pci.llm_sampler.pm._model.parameters())
    finally:
        model.requires_grad_(False)  # shared per module; leaving it live changes later tests


@requires_cuda
def test_pci_lands_where_it_was_told(make_pci):
    pci = make_pci(k=2, device="cuda")
    assert pci.device.type == "cuda"
    assert pci.cand_sampler.logits.device.type == "cuda"
    assert pci.llm_sampler.target_ids.device.type == "cuda"
    assert pci.llm_sampler.clean()["target_logits"].device.type == "cuda"
    assert next(pci.llm_sampler.pm._model.parameters()).device.type == "cuda"


@requires_cuda
def test_the_same_worlds_score_the_same_on_either_device(make_pci):
    """The sweep is the comparison to make. Each device draws Gumbel noise from
    its own RNG stream, so a sampled draw would differ for reasons that have
    nothing to do with the port. Kernel differences move the last few digits,
    which is what the tolerance is for."""
    scored = {}
    for where in ("cpu", "cuda"):
        pci = make_pci(k=1, device=where)
        result = pci.sample(n_worlds=len(pci.candidates), candidate_masks=one_per_world_masks(pci.candidates))
        scored[where] = result.target_logits.cpu()
    torch.testing.assert_close(scored["cuda"], scored["cpu"], atol=1e-4, rtol=1e-3)


@requires_cuda
def test_a_step_trains_on_the_gpu(make_pci):
    """The masks carry a straight-through gradient through a patched forward
    pass. That path is what the port has to keep working."""
    pci = make_pci(k=2, device="cuda")
    before = pci.cand_sampler.logits.detach().cpu().clone()
    record = _learner(pci).step()
    assert record.logit_grad.isfinite().all()
    assert record.logit_grad.abs().sum() > 0
    assert not torch.equal(pci.cand_sampler.logits.detach().cpu(), before)


@requires_cuda
def test_the_trace_comes_back_on_the_cpu(make_pci):
    """A run's records outlive the card they were made on, and 200 steps of
    them would sit in its memory for the whole run."""
    record = _learner(make_pci(k=2, device="cuda")).step()
    assert record.selection_mask.device.type == "cpu"
    assert record.logit_grad.device.type == "cpu"
    assert record.subset_score.device.type == "cpu"

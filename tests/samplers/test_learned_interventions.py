"""Learning which head sites to patch, end to end through the wrapper.

The companion to ``test_soft.py``'s four-node model: same workflow, but the sites
are real per-head slices from :func:`~hydra.utils.wrapper.as_pyro_model` on a
transformer stack.  One mask entry per head site blends that head's clean
activation with its alternative, the loss reads the model output, and the
gradient has to arrive back at the selection logits.

``ToyGPT`` rather than GPT-2: no downloaded weights, and the registry already
carries the head geometry.
"""

from typing import NamedTuple, cast

import pyro
import pyro.poutine as poutine
import pytest
import torch
from chirho.counterfactual.handlers.counterfactual import BatchedAction, BatchedWorldCounterfactual
from chirho.indexed.ops import IndexSet, gather
from chirho.interventional.handlers import do

from hydra.models.toy import ToyGPT
from hydra.samplers.soft import soft_topk
from hydra.utils.wrapper import HookedModel, as_pyro_model

LAYERS, HEADS, EMBED, TOKENS = 2, 4, 32, 5
K = 3


class Setup(NamedTuple):
    """A wrapped ToyGPT and everything the tests patch with.

    ``clean`` holds each head site's activation on ``x`` and ``alternative`` the
    same on a different input — the two values a mask entry blends between.
    ``clean_out`` is the output on ``x`` with nothing patched.
    """

    pm: HookedModel
    sites: list[str]
    clean: dict[str, torch.Tensor]
    alternative: dict[str, torch.Tensor]
    clean_out: torch.Tensor
    x: torch.Tensor


@pytest.fixture(scope="module")
def setup() -> Setup:
    torch.manual_seed(0)
    model = ToyGPT(embed_dim=EMBED, num_heads=HEADS, num_layers=LAYERS).eval()
    paths = [f"blocks.{layer}.attn.c_proj" for layer in range(LAYERS)]
    pm = as_pyro_model(model, input_sites=paths)
    sites = [f"{path}:in:head{head}" for path in paths for head in range(HEADS)]

    x_clean, x_alt = torch.randn(1, TOKENS, EMBED), torch.randn(1, TOKENS, EMBED)

    def harvest(x: torch.Tensor) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        with torch.no_grad(), poutine.trace() as tr:
            out = pm(x)
        return {s: cast(torch.Tensor, tr.trace.nodes[s]["value"]) for s in sites}, out

    clean, clean_out = harvest(x_clean)
    alternative, _ = harvest(x_alt)
    return Setup(pm, sites, clean, alternative, clean_out, x_clean)


def blended(
    mask: torch.Tensor, sites: list[str], clean: dict[str, torch.Tensor], alternative: dict[str, torch.Tensor]
) -> dict[str, torch.Tensor]:
    """Per-site patch value: ``mask`` picks the alternative, ``1 - mask`` the clean."""
    return {s: mask[i] * alternative[s] + (1 - mask[i]) * clean[s] for i, s in enumerate(sites)}


def grad_of_loss(setup: Setup, alternative: dict[str, torch.Tensor], seed: int = 0, tau: float = 0.5) -> torch.Tensor:
    """Draw a mask, patch the heads it selects, backprop the output deviation."""
    pm, sites, clean, _, clean_out, x = setup
    logits = torch.zeros(len(sites), requires_grad=True)
    pyro.set_rng_seed(seed)
    with poutine.block():  # the sampler's own sites are not under test here
        mask = soft_topk("sel", logits, K, tau=tau)
    with do(actions=blended(mask, sites, clean, alternative)):
        out = pm(x)
    (out - clean_out).pow(2).mean().backward()
    assert logits.grad is not None
    return logits.grad.clone()


def single_head_effects(setup: Setup) -> torch.Tensor:
    """How much patching each head alone moves the output — the ground truth."""
    pm, sites, _, alternative, clean_out, x = setup
    with torch.no_grad():
        return torch.tensor([float((do(actions={s: alternative[s]})(pm)(x) - clean_out).pow(2).mean()) for s in sites])


def test_gradient_reaches_the_logits_through_the_head_sites(setup: Setup) -> None:
    grad = grad_of_loss(setup, setup.alternative)
    assert (grad != 0).any()


def test_different_intervened_values_give_different_gradients(setup: Setup) -> None:
    alternative = setup.alternative
    weak = grad_of_loss(setup, alternative)
    strong = grad_of_loss(setup, {s: v * 3.0 for s, v in alternative.items()})
    assert not torch.allclose(weak, strong)
    assert strong.norm() > weak.norm()


def test_a_no_op_intervention_gives_exactly_zero_gradient(setup: Setup) -> None:
    # Patching each head with its own clean value makes the mask causally inert:
    # no signal to learn from, and none may leak in from elsewhere.
    clean = setup.clean
    assert (grad_of_loss(setup, dict(clean)) == 0).all()


def test_the_gradient_ranks_heads_by_their_causal_effect(setup: Setup) -> None:
    effects = single_head_effects(setup)
    mean_grad = sum(grad_of_loss(setup, setup.alternative, seed=seed) for seed in range(60)) / 60
    assert isinstance(mean_grad, torch.Tensor)
    correlation = torch.corrcoef(torch.stack([mean_grad, effects]))[0, 1]
    assert correlation > 0.9
    assert mean_grad.argmax() == effects.argmax()


def test_sgd_recovers_the_most_disruptive_heads(setup: Setup) -> None:
    pm, sites, clean, alternative, clean_out, x = setup
    logits = torch.zeros(len(sites), requires_grad=True)
    opt = torch.optim.Adam([logits], lr=0.15)
    for step in range(120):
        opt.zero_grad()
        losses = []
        for draw in range(4):
            pyro.set_rng_seed(step * 4 + draw)
            with poutine.block():
                mask = soft_topk("sel", logits, K)
            with do(actions=blended(mask, sites, clean, alternative)):
                losses.append((pm(x) - clean_out).pow(2).mean())
        (-torch.stack(losses).mean()).backward()
        opt.step()
    effects = single_head_effects(setup)
    assert set(logits.topk(K).indices.tolist()) == set(effects.topk(K).indices.tolist())


def test_counterfactual_worlds_give_distinct_gradients(setup: Setup) -> None:
    pm, sites, clean, alternative, clean_out, x = setup
    logits = torch.zeros(len(sites), requires_grad=True)
    pyro.set_rng_seed(0)
    with poutine.block():
        mask = soft_topk("sel", logits, K)
    scales = (1.0, 2.0, 4.0)
    actions = {
        s: BatchedAction(
            act=torch.stack([mask[i] * scale * alternative[s] + (1 - mask[i]) * clean[s] for scale in scales]),
            event_dim=clean[s].ndim,
        )
        for i, s in enumerate(sites)
    }
    with BatchedWorldCounterfactual():
        with do(actions=actions):
            out = pm(x)
        worlds = [gather(out, IndexSet(batched_interventions={w}), event_dim=3) for w in range(len(scales) + 1)]

    # World 0 is factual.  gather leaves the world plates as size-1 axes.
    torch.testing.assert_close(worlds[0].reshape(clean_out.shape), clean_out)
    grads: list[torch.Tensor] = []
    for world in worlds[1:]:
        logits.grad = None
        (world - clean_out).pow(2).mean().backward(retain_graph=True)
        assert logits.grad is not None
        grads.append(logits.grad.clone())

    norms = [g.norm().item() for g in grads]
    assert norms == sorted(norms), "a stronger patch must produce a stronger gradient"
    for earlier, later in zip(grads, grads[1:]):
        assert not torch.allclose(earlier, later)

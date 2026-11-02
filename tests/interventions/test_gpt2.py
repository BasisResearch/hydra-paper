"""GPT-2-specific rank-agnostic attention tests on the pretrained ``gpt2`` checkpoint.

The shared contract is in ``test_rank_agnostic_contract.py``. This file covers:

* matching the pretrained checkpoint: weights, logits and greedy generation;
* cross-attention, which only ``GPT2Attention`` has;
* the lifetime of the ``ln_f`` capture hook in GPT-2's world-safe forward.

Marked ``gpt2`` and pinned to one xdist group so the model loads once per session.
"""

from __future__ import annotations

import copy
import gc
import weakref

import pyro.poutine as poutine
import pytest
import torch
from chirho.counterfactual.handlers.counterfactual import BatchedAction, BatchedWorldCounterfactual
from chirho.interventional.handlers import do
from transformers import GPT2TokenizerFast  # type: ignore[attr-defined]
from transformers.models.gpt2.modeling_gpt2 import GPT2Attention, GPT2LMHeadModel

from hydra.models.gpt2 import RankAgnosticGPT2Attention
from hydra.utils.wrapper import as_pyro_model

pytestmark = [pytest.mark.gpt2, pytest.mark.xdist_group(name="gpt2")]

PROMPTS = [
    "The ChiRho causal programming language is awesome, because",
    "My code doesn't work and I have no idea why, but",
]

# ``stock_gpt2``/``rank_agnostic_gpt2`` come from tests/conftest.py.


@pytest.fixture
def tokenizer(gpt2_tokenizer: GPT2TokenizerFast) -> GPT2TokenizerFast:
    return gpt2_tokenizer


@pytest.fixture
def enc(tokenizer: GPT2TokenizerFast):
    return tokenizer(PROMPTS[0], return_tensors="pt")


def _tensor(value: object) -> torch.Tensor:
    """Narrow a traced ``["value"]`` to ``torch.Tensor``, for mypy and as a runtime check."""
    assert isinstance(value, torch.Tensor)
    return value


def _paired_attention(
    config, *, is_cross_attention: bool = False, layer_idx: int = 0
) -> tuple[GPT2Attention, RankAgnosticGPT2Attention]:
    """A (stock, rank-agnostic) ``GPT2Attention`` pair with shared weights and eager attention."""
    cfg = copy.deepcopy(config)
    cfg._attn_implementation = "eager"
    torch.manual_seed(0)
    stock = GPT2Attention(cfg, is_cross_attention=is_cross_attention, layer_idx=layer_idx)
    stock.eval()
    ra = RankAgnosticGPT2Attention(cfg, is_cross_attention=is_cross_attention, layer_idx=layer_idx)
    ra.load_state_dict(stock.state_dict())
    ra.eval()
    return stock, ra


# --------------------------------------------------------------------------- #
# 1. Matching the pretrained checkpoint.
# --------------------------------------------------------------------------- #


def test_preserves_weights_exactly(stock_gpt2: GPT2LMHeadModel, rank_agnostic_gpt2: GPT2LMHeadModel) -> None:
    stock_sd = stock_gpt2.state_dict()
    ra_sd = rank_agnostic_gpt2.state_dict()
    assert stock_sd.keys() == ra_sd.keys()
    for key, value in stock_sd.items():
        torch.testing.assert_close(ra_sd[key], value, atol=0, rtol=0)


def test_logits_match_stock_on_ordinary_input(
    stock_gpt2: GPT2LMHeadModel, rank_agnostic_gpt2: GPT2LMHeadModel, enc
) -> None:
    with torch.no_grad():
        stock_logits = stock_gpt2(**enc).logits
        ra_logits = rank_agnostic_gpt2(**enc).logits
    # eager vs sdpa kernels differ by ~1e-4 (see hydra/models/gpt2.py module docstring).
    torch.testing.assert_close(ra_logits, stock_logits, atol=1e-3, rtol=1e-3)


@pytest.mark.parametrize("prompt", PROMPTS)
def test_greedy_completion_matches_stock(
    stock_gpt2: GPT2LMHeadModel, rank_agnostic_gpt2: GPT2LMHeadModel, tokenizer: GPT2TokenizerFast, prompt: str
) -> None:
    encoded = tokenizer(prompt, return_tensors="pt")
    with torch.no_grad():
        stock_ids = stock_gpt2.generate(  # type: ignore[misc]
            **encoded, max_new_tokens=15, do_sample=False, pad_token_id=tokenizer.eos_token_id
        )
        ra_ids = rank_agnostic_gpt2.generate(  # type: ignore[misc]
            **encoded, max_new_tokens=15, do_sample=False, pad_token_id=tokenizer.eos_token_id
        )
    stock_text = tokenizer.decode(stock_ids[0], skip_special_tokens=True)
    ra_text = tokenizer.decode(ra_ids[0], skip_special_tokens=True)
    assert stock_text == ra_text


# --------------------------------------------------------------------------- #
# 2. Cross-attention.
# --------------------------------------------------------------------------- #


def test_cross_attention_matches_stock(stock_gpt2: GPT2LMHeadModel) -> None:
    stock, ra = _paired_attention(stock_gpt2.config, is_cross_attention=True)
    torch.manual_seed(3)
    decoder_hidden = torch.randn(2, 4, stock.embed_dim)  # query length 4
    encoder_hidden = torch.randn(2, 7, stock.embed_dim)  # kv length 7, unlike the query
    stock_out, _ = stock(decoder_hidden, encoder_hidden_states=encoder_hidden)
    ra_out, _ = ra(decoder_hidden, encoder_hidden_states=encoder_hidden)
    torch.testing.assert_close(ra_out, stock_out)


def test_cross_attention_broadcasts_leading_world_dims(stock_gpt2: GPT2LMHeadModel) -> None:
    _, ra = _paired_attention(stock_gpt2.config, is_cross_attention=True)
    torch.manual_seed(4)
    decoder_hidden = torch.randn(3, 1, 1, 2, 4, ra.embed_dim)  # world dim on the query side only
    encoder_hidden = torch.randn(2, 7, ra.embed_dim)  # no world dim; broadcasts against every world
    batched_out, _ = ra(decoder_hidden, encoder_hidden_states=encoder_hidden)
    for w in range(3):
        single_out, _ = ra(decoder_hidden[w, 0, 0], encoder_hidden_states=encoder_hidden)
        torch.testing.assert_close(batched_out[w, 0, 0], single_out, atol=1e-4, rtol=1e-4)


# --------------------------------------------------------------------------- #
# 3. The ln_f capture hook: registered once, captured value cleared per call.
# --------------------------------------------------------------------------- #


def test_ln_f_hook_captured_value_cleared_after_forward(rank_agnostic_gpt2: GPT2LMHeadModel, enc) -> None:
    """The hook stays registered, since per-call registration breaks candidate-mask
    gradients (see ``_install_world_safe_forward``). Clearing its captured value
    keeps it from pinning an activation between calls.
    """
    gpt2 = rank_agnostic_gpt2.transformer
    assert gpt2._hydra_world_safe is True, "model must be world-safe to run this test"

    with torch.no_grad():
        _ = gpt2(**enc)

    hooks = gpt2.ln_f._forward_hooks
    assert len(hooks) == 1

    # The hook pops its entry once read.
    (hook_fn,) = hooks.values()
    captured = hook_fn.__closure__[0].cell_contents
    assert captured == {}

    with torch.no_grad():
        _ = gpt2(**enc)
    assert captured == {}


def test_ln_f_hook_captured_tensor_is_collectable_after_call(rank_agnostic_gpt2: GPT2LMHeadModel, enc) -> None:
    """The ln_f output the hook captured is freed once the caller drops it.

    On a rank-3 input, ``last_hidden_state`` is a ``.view`` of that output and a
    different object, so a probe hook on ``ln_f`` grabs the object the real hook
    saw, and the test holds weakrefs to it.
    """
    gpt2 = rank_agnostic_gpt2.transformer
    assert gpt2._hydra_world_safe is True

    (hook_fn,) = gpt2.ln_f._forward_hooks.values()
    captured = hook_fn.__closure__[0].cell_contents

    probe: dict[str, torch.Tensor] = {}

    def _probe(_module: object, _inputs: object, out: torch.Tensor) -> None:
        probe["ln_f_out"] = out

    handle = gpt2.ln_f.register_forward_hook(_probe)
    try:
        with torch.no_grad():
            result = gpt2(**enc)
    finally:
        handle.remove()

    assert probe["ln_f_out"] is not result.last_hidden_state, (
        "probe captured the same object as last_hidden_state: this input no longer "
        "exercises the view-aliasing path this test relies on; rewrite the weakref target"
    )
    tensor_ref = weakref.ref(probe["ln_f_out"])
    storage_ref = weakref.ref(probe["ln_f_out"].untyped_storage())
    del probe["ln_f_out"], result
    assert captured == {}  # already popped by forward() before returning
    gc.collect()

    assert tensor_ref() is None, "ln_f_out tensor still alive after call, drop, and gc.collect()."
    assert storage_ref() is None, "ln_f_out tensor's storage still alive after call, drop, and gc.collect()."


def test_world_safe_forward_correctness_unchanged(rank_agnostic_gpt2: GPT2LMHeadModel, enc) -> None:
    """Under a world dim, the world-safe forward still returns ln_f's output as ``last_hidden_state``."""
    gpt2_model = rank_agnostic_gpt2.transformer
    pm = as_pyro_model(gpt2_model, output_sites=["wte", "ln_f"])

    # Rank-3 input, no world dims.
    with poutine.trace() as tr0, torch.no_grad():
        _ = pm(**enc)

    clean_wte = _tensor(tr0.trace.nodes["wte:out"]["value"])
    n_tokens = clean_wte.shape[1]

    acts = clean_wte.unsqueeze(0).repeat(n_tokens, 1, 1, 1).clone()
    for i in range(n_tokens):
        acts[i, :, i, :] = 0.0

    with BatchedWorldCounterfactual(), torch.no_grad():
        with do(actions={"wte:out": BatchedAction(act=acts, event_dim=3)}):
            with poutine.trace() as trb:
                result_world = pm(**enc)
        readout = _tensor(trb.trace.nodes["ln_f:out"]["value"])
        # World dims are prepended, so the batch axis stays 1.
        assert readout.shape[-3] == 1
        return_readout = _tensor(result_world.last_hidden_state)
        assert return_readout.shape[-3] == 1

        # Both come from the one capture per forward call.
        torch.testing.assert_close(readout, return_readout)

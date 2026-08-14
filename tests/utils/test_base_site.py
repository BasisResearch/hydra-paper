"""Tests for the base-site registry in ``hydra/utils/heads.py``.

A model's "base site" is the one pyro site where swapping the traced
activation is equivalent to swapping its entire input context. Registry
mechanics are checked against fake classes; the per-architecture entries are
checked against the real thing -- not just that the registered path resolves
to a real submodule, but that swapping it *actually* reproduces running a
different input through the whole model, which is the property downstream
code (LLMSampler's base-site swap) depends on.
"""

import pyro.poutine as poutine
import pytest
import torch
from chirho.interventional.handlers import do
from transformers import GPT2Config, GPT2LMHeadModel, LlamaConfig, LlamaModel

from hydra.models.toy import ToyGPT
from hydra.utils.heads import BASE_SITE_REGISTRY, register_base_site, resolve_base_site
from hydra.utils.wrapper import as_pyro_model


class _Unregistered:
    pass


def test_register_and_resolve_roundtrip():
    register_base_site("_FakeArch", "some.module:in")
    try:
        assert resolve_base_site(object.__new__(type("_FakeArch", (), {}))) == "some.module:in"
    finally:
        del BASE_SITE_REGISTRY["_FakeArch"]


def test_resolve_unregistered_class_raises():
    with pytest.raises(ValueError, match="_Unregistered"):
        resolve_base_site(_Unregistered())


def _assert_base_site_is_whole_context(model, base_site, input_a, input_b, output_of):
    """Swapping ``base_site`` while running ``input_a`` must reproduce running
    ``input_b`` through the whole model -- the property that makes it a valid
    stand-in for "swap the entire context" rather than just some site."""
    module_path, hook = base_site.rsplit(":", 1)
    assert hook == "in", f"base site must be an :in hook, got {base_site!r}"
    model.eval()
    pm = as_pyro_model(model, input_sites=[module_path])

    with poutine.trace() as tr_b:
        pm(input_b)
    harvested_b = tr_b.trace.nodes[base_site]["value"]

    with do(actions={base_site: harvested_b}):
        swapped = pm(input_a)

    expected = model(input_b)
    torch.testing.assert_close(output_of(swapped), output_of(expected))


def test_toygpt_base_site_is_whole_context():
    torch.manual_seed(0)
    model = ToyGPT(embed_dim=8, num_heads=2, num_layers=2)
    x_a = torch.randn(1, 3, 8)
    x_b = torch.randn(1, 3, 8)

    assert resolve_base_site(model) == "blocks.0:in"
    _assert_base_site_is_whole_context(model, resolve_base_site(model), x_a, x_b, output_of=lambda out: out)


def test_gpt2_base_site_is_whole_context():
    torch.manual_seed(0)
    config = GPT2Config(n_layer=2, n_head=2, n_embd=8, vocab_size=50, bos_token_id=0, eos_token_id=1)
    model = GPT2LMHeadModel(config)
    ids_a = torch.randint(0, 50, (1, 4))
    ids_b = torch.randint(0, 50, (1, 4))

    assert resolve_base_site(model) == "transformer.h.0:in"
    _assert_base_site_is_whole_context(model, resolve_base_site(model), ids_a, ids_b, output_of=lambda out: out.logits)


def test_llama_base_site_is_whole_context():
    torch.manual_seed(0)
    config = LlamaConfig(
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=50,
    )
    model = LlamaModel(config)
    ids_a = torch.randint(0, 50, (1, 4))
    ids_b = torch.randint(0, 50, (1, 4))

    assert resolve_base_site(model) == "layers.0:in"
    _assert_base_site_is_whole_context(
        model, resolve_base_site(model), ids_a, ids_b, output_of=lambda out: out.last_hidden_state
    )

"""Fixtures shared across the whole test tree.

The real pretrained GPT-2 checkpoint is expensive to load (and, once patched,
to deepcopy). ``stock_gpt2``/``gpt2_tokenizer``/``rank_agnostic_gpt2`` are
session-scoped so it happens once per worker process rather than once per
test module. That "once" is only real if every consuming module also pins
itself to the same xdist group, since ``--dist=loadgroup`` (see
pyproject.toml) otherwise lets an unmarked module's tests scatter across
workers, each rebuilding these fixtures from scratch::

    pytestmark = [pytest.mark.gpt2, pytest.mark.xdist_group(name="gpt2")]

``stock_gpt2`` is shared read-only; any test that mutates a model in place
(e.g. ``make_rank_agnostic``, or :class:`~hydra.pci.PCI`'s internal patch)
must ``copy.deepcopy`` it first, the way ``rank_agnostic_gpt2`` below does.
"""

import copy

import pytest
import torch
from transformers import (  # type: ignore[attr-defined]
    AutoTokenizer,
    Gemma2ForCausalLM,
    GPT2LMHeadModel,
    GPT2TokenizerFast,
    LlamaForCausalLM,
    Qwen2ForCausalLM,
    Qwen3ForCausalLM,
)

from hydra.models.gemma2 import make_rank_agnostic as gemma2_make_rank_agnostic
from hydra.models.gpt2 import make_rank_agnostic
from hydra.models.qwen2 import make_rank_agnostic as qwen2_make_rank_agnostic
from hydra.models.qwen3 import make_rank_agnostic as qwen3_make_rank_agnostic
from tests.wrapper.models import TwoLayerModel


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption("--update-goldens", action="store_true", help="rewrite tests/golden/data instead of comparing")


DEVICES = (
    ["cpu"] + (["cuda"] if torch.cuda.is_available() else []) + (["mps"] if torch.backends.mps.is_available() else [])
)

# CI runs on a machine with no card, so this marker skips a GPU test there.
# Anything behind it must also be covered on CPU somewhere: it guards a
# device, never a behaviour.
requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device on this machine")
requires_mps = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="no MPS device on this machine")


@pytest.fixture(params=DEVICES)
def device(request: pytest.FixtureRequest) -> str:
    """Every device this machine has: one param on CI, more on a box with a card."""
    return request.param


@pytest.fixture(scope="session")
def gpt2_tokenizer() -> GPT2TokenizerFast:
    tok = GPT2TokenizerFast.from_pretrained("gpt2")
    tok.pad_token = tok.eos_token
    return tok


@pytest.fixture(scope="session")
def stock_gpt2() -> GPT2LMHeadModel:
    model = GPT2LMHeadModel.from_pretrained("gpt2")
    model.eval()
    return model


@pytest.fixture(scope="session")
def rank_agnostic_gpt2(stock_gpt2: GPT2LMHeadModel) -> GPT2LMHeadModel:
    model = copy.deepcopy(stock_gpt2)
    make_rank_agnostic(model)
    return model


LLAMA_MODEL_NAME = "meta-llama/Llama-3.1-8B"


@pytest.fixture(scope="session")
def llama_tokenizer():
    tok = AutoTokenizer.from_pretrained(LLAMA_MODEL_NAME)
    tok.pad_token = tok.eos_token
    return tok


@pytest.fixture(scope="session")
def stock_llama():
    """The real Llama 3.1 8B, loaded once in float16 on CPU.

    At ~16GB this already fills most of a 24GB card, so it stays on CPU until
    a test or fixture moves it. No deepcopy: PCI's rank-agnostic patch is
    idempotent and the session fixture is shared read-only otherwise.
    """
    model = LlamaForCausalLM.from_pretrained(LLAMA_MODEL_NAME, torch_dtype=torch.float16)
    model.eval()
    return model


QWEN3_MODEL_NAME = "Qwen/Qwen3-1.7B-Base"
#: The Gemma-2 model MIB's circuit track evaluates (gated).
GEMMA2_MODEL_NAME = "google/gemma-2-2b"


@pytest.fixture(scope="session")
def gemma2_tokenizer():
    return AutoTokenizer.from_pretrained(GEMMA2_MODEL_NAME)


@pytest.fixture(scope="session")
def stock_gemma2():
    """The real Gemma-2 2B in float16 (~5GB), small enough to deepcopy."""
    model = Gemma2ForCausalLM.from_pretrained(GEMMA2_MODEL_NAME, torch_dtype=torch.float16)
    model.eval()
    return model


@pytest.fixture(scope="session")
def rank_agnostic_gemma2(stock_gemma2: Gemma2ForCausalLM) -> Gemma2ForCausalLM:
    model = copy.deepcopy(stock_gemma2)
    gemma2_make_rank_agnostic(model)
    return model


#: The Qwen2-architecture model MIB's circuit track evaluates.
QWEN2_MODEL_NAME = "Qwen/Qwen2.5-0.5B"


@pytest.fixture(scope="session")
def qwen2_tokenizer():
    tok = AutoTokenizer.from_pretrained(QWEN2_MODEL_NAME)
    tok.pad_token = tok.eos_token
    return tok


@pytest.fixture(scope="session")
def stock_qwen2():
    """The real Qwen2.5 0.5B in float16 (~1GB), small enough to deepcopy like GPT-2."""
    model = Qwen2ForCausalLM.from_pretrained(QWEN2_MODEL_NAME, torch_dtype=torch.float16)
    model.eval()
    return model


@pytest.fixture(scope="session")
def rank_agnostic_qwen2(stock_qwen2: Qwen2ForCausalLM) -> Qwen2ForCausalLM:
    model = copy.deepcopy(stock_qwen2)
    qwen2_make_rank_agnostic(model)
    return model


@pytest.fixture(scope="session")
def qwen3_tokenizer():
    tok = AutoTokenizer.from_pretrained(QWEN3_MODEL_NAME)
    tok.pad_token = tok.eos_token
    return tok


@pytest.fixture(scope="session")
def stock_qwen3():
    """The real Qwen3 1.7B, loaded once in float16.

    Unlike ``stock_llama``, ~1.7B params (~3.4GB in float16) comfortably
    fits twice in memory, so ``rank_agnostic_qwen3`` below can deepcopy it
    the way ``rank_agnostic_gpt2`` does, rather than Llama's share-in-place
    workaround.
    """
    model = Qwen3ForCausalLM.from_pretrained(QWEN3_MODEL_NAME, torch_dtype=torch.float16)
    model.eval()
    return model


@pytest.fixture(scope="session")
def rank_agnostic_qwen3(stock_qwen3: Qwen3ForCausalLM) -> Qwen3ForCausalLM:
    model = copy.deepcopy(stock_qwen3)
    qwen3_make_rank_agnostic(model)
    return model


@pytest.fixture
def model() -> TwoLayerModel:
    torch.manual_seed(0)
    return TwoLayerModel()


@pytest.fixture
def x() -> torch.Tensor:
    torch.manual_seed(1)
    return torch.randn(2, 4)

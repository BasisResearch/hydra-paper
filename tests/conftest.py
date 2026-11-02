"""Fixtures shared across the whole test tree.

``stock_gpt2``, ``gpt2_tokenizer`` and ``rank_agnostic_gpt2`` are session-scoped,
so GPT-2 loads once per worker. Under ``--dist=loadgroup`` that holds only if
every module using them joins the same xdist group::

    pytestmark = [pytest.mark.gpt2, pytest.mark.xdist_group(name="gpt2")]

``stock_gpt2`` is shared read-only. A test that mutates a model in place, such
as ``make_rank_agnostic`` or :class:`~hydra.pci.PCI`'s patch, must
``copy.deepcopy`` it first, as ``rank_agnostic_gpt2`` does.
"""

import copy

import matplotlib
import pytest
import torch

# no test needs a window; the Tk backend fails when parallel workers start it together
matplotlib.use("Agg")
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
    try:
        parser.addoption("--update-goldens", action="store_true", help="rewrite the goldens instead of comparing")
    except ValueError:
        pass  # registered by another conftest in the same run


DEVICES = (
    ["cpu"] + (["cuda"] if torch.cuda.is_available() else []) + (["mps"] if torch.backends.mps.is_available() else [])
)

# CI has no GPU, so this marker skips a GPU test there. Anything behind it
# must also be covered on CPU.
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
    """The real Llama 3.1 8B in float16, on CPU until a test moves it.

    At ~16GB it fills most of a 24GB card, so it is never deepcopied. PCI's
    rank-agnostic patch is idempotent, and the fixture is otherwise read-only.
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
    """The real Qwen3 1.7B in float16 (~3.4GB), small enough to deepcopy like GPT-2."""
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

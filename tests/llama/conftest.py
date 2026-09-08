"""Fixtures for Llama 3.1 8B smoke tests.

Session-scoped fixtures load the real pretrained checkpoint once per worker.
Mirrors the pattern in ``tests/conftest.py`` for GPT-2 and
``tests/samplers/conftest.py`` for the sampler integration tests.

Every test module in this directory should carry::

    pytestmark = [pytest.mark.llama, pytest.mark.xdist_group(name="llama")]

so xdist groups them and the model loads once.
"""

import copy

import pytest
import torch

from hydra.datasets.ioi_dataset import make_ioi_dataset
from hydra.pci import PCI
from tests.conftest import LLAMA_MODEL_NAME

LLAMA_LAYERS = (30, 31)  # deep layers, same strategy as GPT-2's (9, 10)
N_HEADS = 8  # Llama 3.1 8B has 32 heads; pick a subset for speed
POOL_SIZE = len(LLAMA_LAYERS) * N_HEADS


@pytest.fixture(scope="module")
def llama_ioi_datasets(llama_tokenizer):
    return make_ioi_dataset(N=5, tokenizer=llama_tokenizer, seed=42)


def _llama_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


@pytest.fixture(scope="module")
def llama_pci(llama_tokenizer, stock_llama, llama_ioi_datasets):
    """A PCI instance over the real Llama 3.1 8B on IOI, with a pool of late-layer
    heads. The model is deepcopied so PCI's in-place rank-agnostic patch does not
    mutate the session-scoped fixture.
    """
    model = copy.deepcopy(stock_llama)
    clean, alternative = llama_ioi_datasets
    candidates = [
        f"model.layers.{layer}.self_attn.o_proj:in:head{head}"
        for layer in LLAMA_LAYERS
        for head in range(N_HEADS)
    ]
    target_tokens = [
        llama_tokenizer.convert_ids_to_tokens([token_id])
        for token_id in clean.correct_tokenIDs
    ]
    return PCI(
        model,
        llama_tokenizer,
        i_s=list(clean.sentences),
        i_n=list(alternative.sentences),
        candidates=candidates,
        target_tokens=target_tokens,
        candidate_k=1,
        witness_k=2,
        witness_mode="drop",
        logits_site="lm_head:out:posEND",
        seed=0,
        device=_llama_device(),
    )

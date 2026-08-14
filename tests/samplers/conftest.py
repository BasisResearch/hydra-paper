import pytest
from transformers import GPT2TokenizerFast  # type: ignore[attr-defined]

from hydra.utils.ioi_dataset import make_ioi_dataset
from tests.samplers._support import build_llm_sampler, make_query

LAYER = 9
PRIMARY = 9  # Name Mover Head 9.9
BACKUP = 0  # Backup Name Mover Head 9.0


@pytest.fixture(scope="session")
def tokenizer(gpt2_tokenizer: GPT2TokenizerFast) -> GPT2TokenizerFast:
    return gpt2_tokenizer


@pytest.fixture(scope="session")
def model(rank_agnostic_gpt2):
    return rank_agnostic_gpt2


@pytest.fixture(scope="session")
def datasets(tokenizer):
    star, prime = make_ioi_dataset(N=5, tokenizer=tokenizer, seed=42)
    return star, prime


@pytest.fixture(scope="session")
def sites():
    c_proj = f"transformer.h.{LAYER}.attn.c_proj"
    primary_site = f"{c_proj}:in:head{PRIMARY}:posEND"
    backup_site = f"{c_proj}:in:head{BACKUP}:posEND"
    logits_site = "lm_head:out:posEND"
    base_site = "transformer.h.0:in"
    return {
        "primary": primary_site,
        "backup": backup_site,
        "logits": logits_site,
        "base": base_site,
    }


@pytest.fixture(scope="session")
def query(datasets, sites):
    """``base`` is a candidate rather than a witness: swapping the whole layer-0
    residual stream is the prompt-context intervention, a causal suspect in its
    own right, not a site held fixed to test for compensation.
    """
    return make_query(datasets, candidates=[sites["base"], sites["primary"], sites["backup"]])


@pytest.fixture(scope="session")
def sampler(model, tokenizer, datasets, sites, query):
    return build_llm_sampler(model, tokenizer, datasets, query, sites["logits"])

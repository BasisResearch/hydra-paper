"""Fixtures for hydra.learning tests.

``make_pci`` builds on ``toygpt`` by default. A test marked
``@pytest.mark.backends(...)`` runs once per backend it names, from these four
(``ALL_BACKENDS``):

- ``toygpt``: weight-free :class:`~hydra.models.toy.ToyLM`.
- ``gpt2``: pretrained GPT-2 on a small IOI pool, marked ``gpt2`` and pinned
  to that xdist group to share the session-scoped checkpoint.
- ``qwen3``: a small random ``Qwen3ForCausalLM`` on the toy prompts, with
  grouped-query attention and ``o_proj:in`` head sites. Marked ``qwen3``.
- ``llama``: like ``qwen3``, without ``q_norm``/``k_norm``. Marked ``llama``.

Each gives an 8-candidate pool (2 layers by 4 heads), enough for a ladder
with more than one rung.
"""

import copy
from collections.abc import Callable, Sequence
from typing import Literal, NamedTuple

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM, Qwen3Config, Qwen3ForCausalLM

from hydra.datasets.ioi_dataset import make_ioi_dataset
from hydra.models.toy import ToyLM, ToyTokenizer
from hydra.pci import PCI

NAMES = ["alice", "bob", "carol", "dave", "erin", "frank", "gina", "hank"]
N_LAYERS, N_HEADS = 2, 4
POOL_SIZE = N_LAYERS * N_HEADS
GPT2_LAYERS = (9, 10)  # downstream of most of the stack


class Ingredients(NamedTuple):
    model: torch.nn.Module
    tokenizer: object
    i_s: list[str]
    i_n: list[str]
    candidates: list[str]
    target_tokens: list[list[str]]


def _prompt_pairs(n: int = 6) -> tuple[list[str], list[str]]:
    """Fixed-length pairs, so no padding and no posEND ambiguity."""
    i_s, i_n = [], []
    for i in range(n):
        a, b, c = NAMES[i % len(NAMES)], NAMES[(i + 1) % len(NAMES)], NAMES[(i + 2) % len(NAMES)]
        i_s.append(f"{a} gave the ball to {b}")
        i_n.append(f"{a} gave the ball to {c}")
    return i_s, i_n


def _toygpt_ingredients() -> Ingredients:
    i_s, i_n = _prompt_pairs()
    tokenizer = ToyTokenizer(i_s + i_n)
    # ToyLM's init draws from the ambient RNG, which carries between tests.
    torch.manual_seed(0)
    return Ingredients(
        model=ToyLM(vocab_size=tokenizer.vocab_size),
        tokenizer=tokenizer,
        i_s=i_s,
        i_n=i_n,
        candidates=[
            f"transformer.blocks.{layer}.attn.c_proj:in:head{head}"
            for layer in range(N_LAYERS)
            for head in range(N_HEADS)
        ],
        target_tokens=[["ball"]] * len(i_s),
    )


def _qwen3_ingredients() -> Ingredients:
    """Random Qwen3 over the toy vocabulary: 2 layers of 4 query heads and 2 key/value heads."""
    i_s, i_n = _prompt_pairs()
    tokenizer = ToyTokenizer(i_s + i_n)
    torch.manual_seed(0)
    model = Qwen3ForCausalLM(
        Qwen3Config(
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=N_LAYERS,
            num_attention_heads=N_HEADS,
            num_key_value_heads=2,
            head_dim=4,
            vocab_size=tokenizer.vocab_size,
        )
    )
    model.eval()
    return Ingredients(
        model=model,
        tokenizer=tokenizer,
        i_s=i_s,
        i_n=i_n,
        candidates=[
            f"model.layers.{layer}.self_attn.o_proj:in:head{head}"
            for layer in range(N_LAYERS)
            for head in range(N_HEADS)
        ],
        target_tokens=[["ball"]] * len(i_s),
    )


def _llama_ingredients() -> Ingredients:
    """Random Llama over the toy vocabulary, the Qwen3 shape without ``q_norm``/``k_norm``."""
    i_s, i_n = _prompt_pairs()
    tokenizer = ToyTokenizer(i_s + i_n)
    torch.manual_seed(0)
    model = LlamaForCausalLM(
        LlamaConfig(
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=N_LAYERS,
            num_attention_heads=N_HEADS,
            num_key_value_heads=2,
            head_dim=4,
            vocab_size=tokenizer.vocab_size,
        )
    )
    model.eval()
    return Ingredients(
        model=model,
        tokenizer=tokenizer,
        i_s=i_s,
        i_n=i_n,
        candidates=[
            f"model.layers.{layer}.self_attn.o_proj:in:head{head}"
            for layer in range(N_LAYERS)
            for head in range(N_HEADS)
        ],
        target_tokens=[["ball"]] * len(i_s),
    )


@pytest.fixture(scope="module")
def gpt2_ingredients(request: pytest.FixtureRequest) -> Ingredients:
    """Built once per module; ``getfixturevalue`` loads GPT-2 only when a gpt2 param runs.

    ``model`` is a deepcopy because :class:`~hydra.pci.PCI` patches it in place
    and the shared ``stock_gpt2`` must stay unpatched. This module's PCIs can
    share the copy: the patch is idempotent and sampling hooks are removed per call.
    """
    tokenizer = request.getfixturevalue("gpt2_tokenizer")
    model = copy.deepcopy(request.getfixturevalue("stock_gpt2"))
    star, prime = make_ioi_dataset(N=6, tokenizer=tokenizer, seed=42)
    return Ingredients(
        model=model,
        tokenizer=tokenizer,
        i_s=list(star.sentences),
        i_n=list(prime.sentences),
        candidates=[
            f"transformer.h.{layer}.attn.c_proj:in:head{head}" for layer in GPT2_LAYERS for head in range(N_HEADS)
        ],
        target_tokens=[tokenizer.convert_ids_to_tokens([token_id]) for token_id in star.correct_tokenIDs],
    )


ALL_BACKENDS = ("toygpt", "qwen3", "llama", "gpt2")
_BACKEND_PARAMS = {
    "toygpt": pytest.param("toygpt", id="toygpt"),
    "qwen3": pytest.param("qwen3", marks=pytest.mark.qwen3, id="qwen3"),
    "llama": pytest.param("llama", marks=pytest.mark.llama, id="llama"),
    "gpt2": pytest.param("gpt2", marks=[pytest.mark.gpt2, pytest.mark.xdist_group(name="gpt2")], id="gpt2"),
}


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    marker = metafunc.definition.get_closest_marker("backends")
    if marker is not None and "model_kind" in metafunc.fixturenames:
        metafunc.parametrize("model_kind", [_BACKEND_PARAMS[name] for name in marker.args], scope="module")


@pytest.fixture(scope="module")
def model_kind() -> str:
    """``toygpt`` unless a ``backends`` marker parametrizes it."""
    return "toygpt"


@pytest.fixture
def ingredients(model_kind: str, request: pytest.FixtureRequest) -> Ingredients:
    builders = {"toygpt": _toygpt_ingredients, "qwen3": _qwen3_ingredients, "llama": _llama_ingredients}
    builder = builders.get(model_kind)
    return builder() if builder else request.getfixturevalue("gpt2_ingredients")


@pytest.fixture
def make_pci(ingredients: Ingredients) -> Callable[..., PCI]:
    """Builds a PCI over the 8-candidate pool at ``k``, which the learner's first rung must match.

    ``witnesses`` defaults to ``()``; pass ``None`` for the full reachable pool.
    """

    def build(
        k: int = 1,
        *,
        witnesses: Sequence[str] | None = (),
        witness_k: int | None = None,
        witness_mode: Literal["drop", "keep"] | None = None,
        **kwargs,
    ) -> PCI:
        # PCI's no-witness branch requires both witness arguments to be None.
        if witnesses is None or len(witnesses) > 0:
            witness_k = 0 if witness_k is None else witness_k
            witness_mode = witness_mode or "drop"
        return PCI(
            ingredients.model,
            ingredients.tokenizer,
            i_s=ingredients.i_s,
            i_n=ingredients.i_n,
            candidates=ingredients.candidates,
            target_tokens=ingredients.target_tokens,
            candidate_k=k,
            witness_k=witness_k,
            witness_mode=witness_mode,
            logits_site="lm_head:out:posEND",
            witnesses=witnesses,
            seed=0,
            **kwargs,
        )

    return build

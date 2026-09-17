"""Fixtures for hydra.learning tests.

The PCI behind ``make_pci`` is parametrized over four backends, the first two
the same split as tests/test_pci.py:

- ``toygpt``: :class:`~hydra.models.toy.ToyLM`, weight-free and tokenizer
  compatible. No download, runs every time.
- ``gpt2``: real pretrained GPT-2 on a small IOI pool, marked ``gpt2`` and
  pinned to that xdist group so it shares the session-scoped checkpoint.
  Also marked ``heavy_gpt2``: ``make_pci`` builds a fresh ``PCI`` (a real
  forward pass) per test rather than sharing one, so this backend alone
  accounts for the large majority of make test_fast's wall time despite no
  single test being individually slow -- see ``heavy_gpt2``'s definition in
  pyproject.toml for why it is deferred to make test instead of fixed here.
- ``qwen3``: a small randomly-initialized ``Qwen3ForCausalLM`` over the same
  toy prompts, so the learner runs against grouped-query attention and
  ``o_proj:in`` head sites. No download.
- ``llama``: a small randomly-initialized ``LlamaForCausalLM`` over the same
  toy prompts, same GQA shape as Qwen3 but without ``q_norm``/``k_norm``.
  No download.

All three give an 8-candidate pool (2 layers by 4 heads), enough for a ladder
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
GPT2_LAYERS = (9, 10)  # deep enough to sit downstream of most of the stack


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
    # ToyLM's init draws from the ambient RNG, which carries between tests
    # in one process; seed so a run's candidate ordering is reproducible.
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
    """Real Qwen3 attention over the toy corpus, with a matching toy vocabulary.

    Two layers of four query heads over two key/value heads, so the candidate
    pool is the same size as the other two backends while the head sites come
    from ``o_proj:in`` under grouped-query attention.
    """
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
    """Real Llama attention over the toy corpus, with a matching toy vocabulary.

    Same GQA shape as Qwen3 (4 query heads, 2 key/value heads) but without
    ``q_norm``/``k_norm``.  Exercises the Llama rank-agnostic patch through
    the full JuntaLearner pipeline.
    """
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
    """Built once per module and reused by every ``make_pci`` call in it.

    ``request.getfixturevalue`` fetches tests/conftest.py's session-shared
    stock model/tokenizer on demand, so a run that only asks for the toygpt
    param never forces a real GPT-2 load. ``model`` is a private deepcopy:
    :class:`~hydra.pci.PCI` patches it in place, and the shared ``stock_gpt2``
    must stay unpatched for every other gpt2-marked module. Sharing one
    already-patched copy across this module's PCIs is safe: the patch is
    idempotent and every sampling hook is installed and removed per call.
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


@pytest.fixture(
    scope="module",
    params=[
        pytest.param("toygpt", id="toygpt"),
        pytest.param("qwen3", id="qwen3"),
        pytest.param("llama", id="llama"),
        pytest.param(
            "gpt2",
            marks=[pytest.mark.gpt2, pytest.mark.heavy_gpt2, pytest.mark.xdist_group(name="gpt2")],
            id="gpt2",
        ),
    ],
)
def model_kind(request: pytest.FixtureRequest) -> str:
    return request.param


@pytest.fixture
def ingredients(model_kind: str, request: pytest.FixtureRequest) -> Ingredients:
    builders = {"toygpt": _toygpt_ingredients, "qwen3": _qwen3_ingredients, "llama": _llama_ingredients}
    builder = builders.get(model_kind)
    return builder() if builder else request.getfixturevalue("gpt2_ingredients")


@pytest.fixture
def make_pci(ingredients: Ingredients) -> Callable[..., PCI]:
    """Builds a PCI over the 8-candidate pool at a chosen ``k``. ``k`` is fixed
    at PCI construction, so the learner's first rung has to match it.
    ``witnesses=()`` is the default because most of these tests want the
    learner alone in the picture; pass ``witnesses=None`` for the full
    reachable pool."""

    def build(
        k: int = 1,
        *,
        witnesses: Sequence[str] | None = (),
        witness_k: int | None = None,
        witness_mode: Literal["drop", "keep"] | None = None,
        **kwargs,
    ) -> PCI:
        # witnesses=() takes PCI's no-witness branch, which requires both
        # witness arguments to stay None.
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

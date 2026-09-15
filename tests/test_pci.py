"""End-to-end tests for hydra.pci.PCI: graph, harvest, and sample in one call.

Parametrized over four model classes, the same shape as
tests/samplers/test_graph_candidates_integration.py's real-model integration
tests, now driven entirely through ``PCI`` instead of hand-assembled
``CausalCandidateSampler``/``WitnessSampler``/``LLMSampler``:

- ``toygpt``: :class:`~hydra.models.toy.ToyLM`, a weight-free, tokenizer-
  compatible toy language model (embedding + ToyGPT + LM head), paired with
  :class:`~hydra.models.toy.ToyTokenizer`. Fast, runs every time.
- ``gpt2``: real pretrained GPT-2 on a small IOI pool, same as the rest of
  the suite's ``gpt2``-marked tests. Downloads weights on first run.
- ``llama``: a small randomly-initialized ``LlamaForCausalLM`` over the same
  toy prompts and tokenizer. Grouped-query attention with four separate
  projections (same site layout as Qwen3), but without Qwen3's
  ``q_norm``/``k_norm``. Exercises the Llama rank-agnostic patch end to end.
- ``qwen3``: a small randomly-initialized ``Qwen3ForCausalLM`` over the same
  toy prompts and tokenizer. Grouped-query attention with four separate
  projections, so it exercises a site layout neither of the others has, and
  it needs no network. See ``tests/interventions/test_qwen3.py`` for the
  rank-agnostic patch itself.

``hydra.utils.heads.resolve_rank_agnostic`` resolves the rank-agnostic patch
each model needs, importing the registering module on demand, so nothing
here imports ``hydra.models.*`` for its side effect.
"""

import copy
from collections.abc import Sequence
from typing import Literal, NamedTuple

import pyro
import pyro.poutine as poutine
import pytest
import torch
from chirho.interventional.handlers import do
from transformers import LlamaConfig, LlamaForCausalLM, Qwen3Config, Qwen3ForCausalLM

from hydra.datasets.ioi_dataset import make_ioi_dataset
from hydra.graph import downstream_of
from hydra.models.toy import ToyLM, ToyTokenizer
from hydra.pci import PCI
from hydra.samplers.witnesses import WitnessSampler
from hydra.utils.heads import ARCH_REGISTRY

NAMES = ["alice", "bob", "carol", "dave", "erin", "frank", "gina", "hank"]


class Ingredients(NamedTuple):
    """Everything needed to construct a PCI instance for one model config."""

    model: torch.nn.Module
    tokenizer: object
    i_s: list[str]
    i_n: list[str]
    candidates: list[str]
    target_tokens: list[list[str]]
    logits_site: str
    candidate_k: int
    witness_k: int
    witness_mode: Literal["drop", "keep"]
    base_site: str
    mlp_site: str


def _toy_prompt_pairs(n: int) -> tuple[list[str], list[str]]:
    """Fixed-length (no padding, no posEND ambiguity) paired toy sentences."""
    i_s, i_n = [], []
    for i in range(n):
        a, b, c = NAMES[i % len(NAMES)], NAMES[(i + 1) % len(NAMES)], NAMES[(i + 2) % len(NAMES)]
        i_s.append(f"{a} gave the ball to {b}")
        i_n.append(f"{a} gave the ball to {c}")
    return i_s, i_n


def _toygpt_ingredients() -> Ingredients:
    i_s, i_n = _toy_prompt_pairs(6)
    tokenizer = ToyTokenizer(i_s + i_n)
    # Unseeded, ToyLM's nn.Linear/nn.Embedding init draws from torch's ambient
    # RNG state, which carries over between tests in the same process,
    # occasionally landing on weights where a candidate head's effect on the
    # target logit is exactly zero, flaking the gradient-is-nonzero tests.
    torch.manual_seed(0)
    model = ToyLM(vocab_size=tokenizer.vocab_size)
    c_proj = "transformer.blocks.0.attn.c_proj"
    return Ingredients(
        model=model,
        tokenizer=tokenizer,
        i_s=i_s,
        i_n=i_n,
        candidates=[f"{c_proj}:in:head0", f"{c_proj}:in:head1"],
        target_tokens=[["ball"]] * len(i_s),
        logits_site="lm_head:out:posEND",
        candidate_k=1,
        witness_k=2,
        witness_mode="drop",
        base_site="transformer.blocks.0:in",
        mlp_site="transformer.blocks.0.mlp.c_proj:out",
    )


def _qwen3_ingredients() -> Ingredients:
    """Real Qwen3 attention over the toy corpus.

    ``ToyTokenizer`` fixes its vocabulary from the prompts, and ``Qwen3Config``
    takes that size, so the architecture is genuine while the weights stay
    random and local. What this adds over ``toygpt`` is the site layout:
    ``o_proj:in`` rather than ``c_proj:in``, and four heads sharing two
    key/value heads.
    """
    i_s, i_n = _toy_prompt_pairs(6)
    tokenizer = ToyTokenizer(i_s + i_n)
    torch.manual_seed(0)
    model = Qwen3ForCausalLM(
        Qwen3Config(
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=4,
            vocab_size=tokenizer.vocab_size,
        )
    )
    model.eval()
    o_proj = "model.layers.0.self_attn.o_proj"
    return Ingredients(
        model=model,
        tokenizer=tokenizer,
        i_s=i_s,
        i_n=i_n,
        candidates=[f"{o_proj}:in:head0", f"{o_proj}:in:head1"],
        target_tokens=[["ball"]] * len(i_s),
        logits_site="lm_head:out:posEND",
        candidate_k=1,
        witness_k=2,
        witness_mode="drop",
        base_site="model.layers.0:in",
        mlp_site="model.layers.0.mlp.down_proj:out",
    )


def _llama_ingredients() -> Ingredients:
    """Real Llama attention over the toy corpus.

    Same approach as ``_qwen3_ingredients``: ``ToyTokenizer`` fixes the
    vocabulary, ``LlamaConfig`` takes that size, so the architecture is genuine
    while the weights stay random and local.  Llama uses the same site layout
    as Qwen3 (``o_proj:in`` heads, four separate projections) and grouped-query
    attention, but without Qwen3's ``q_norm``/``k_norm``.
    """
    i_s, i_n = _toy_prompt_pairs(6)
    tokenizer = ToyTokenizer(i_s + i_n)
    torch.manual_seed(0)
    model = LlamaForCausalLM(
        LlamaConfig(
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=4,
            vocab_size=tokenizer.vocab_size,
        )
    )
    model.eval()
    o_proj = "model.layers.0.self_attn.o_proj"
    return Ingredients(
        model=model,
        tokenizer=tokenizer,
        i_s=i_s,
        i_n=i_n,
        candidates=[f"{o_proj}:in:head0", f"{o_proj}:in:head1"],
        target_tokens=[["ball"]] * len(i_s),
        logits_site="lm_head:out:posEND",
        candidate_k=1,
        witness_k=2,
        witness_mode="drop",
        base_site="model.layers.0:in",
        mlp_site="model.layers.0.mlp.down_proj:out",
    )


def _gpt2_ingredients(request: pytest.FixtureRequest) -> Ingredients:
    """``request.getfixturevalue`` fetches tests/conftest.py's session-shared
    stock model/tokenizer on demand, instead of every ``ingredients`` request
    (including the ``toygpt`` ones) paying to resolve them, which would
    force a real GPT-2 load even for a run that never asks for the gpt2 param.

    ``model`` is a private deepcopy: :class:`~hydra.pci.PCI` patches it
    in place (see :func:`test_rank_agnostic_patch_is_applied_when_needed`),
    and the shared ``stock_gpt2`` fixture must stay unpatched for every other
    gpt2-marked module reusing it.
    """
    tokenizer = request.getfixturevalue("gpt2_tokenizer")
    model = copy.deepcopy(request.getfixturevalue("stock_gpt2"))
    clean, alternative = make_ioi_dataset(N=5, tokenizer=tokenizer, seed=42)
    # Row 0's IO token, repeated for every row: preserves this fixture's
    # pre-existing behavior exactly (this migration only changes how
    # target_tokens is built, not what every test below measures).
    target_tokens = [tokenizer.convert_ids_to_tokens([clean.correct_tokenIDs[0]])] * len(clean.sentences)
    c_proj = "transformer.h.9.attn.c_proj"
    return Ingredients(
        model=model,
        tokenizer=tokenizer,
        i_s=list(clean.sentences),
        i_n=list(alternative.sentences),
        candidates=[f"{c_proj}:in:head9", f"{c_proj}:in:head0"],  # Name Mover 9.9, Backup Name Mover 9.0
        target_tokens=target_tokens,
        logits_site="lm_head:out:posEND",
        candidate_k=1,
        witness_k=2,
        witness_mode="drop",
        base_site="transformer.h.0:in",
        mlp_site="transformer.h.9.mlp.c_proj:out",
    )


@pytest.fixture(
    scope="module",
    params=[
        pytest.param("toygpt", id="toygpt"),
        pytest.param("qwen3", id="qwen3"),
        pytest.param("llama", id="llama"),
        pytest.param("gpt2", marks=[pytest.mark.gpt2, pytest.mark.xdist_group(name="gpt2")], id="gpt2"),
    ],
)
def ingredients(request: pytest.FixtureRequest) -> Ingredients:
    builders = {"toygpt": _toygpt_ingredients, "qwen3": _qwen3_ingredients, "llama": _llama_ingredients}
    builder = builders.get(request.param)
    return builder() if builder else _gpt2_ingredients(request)


class _Unset:
    """Sentinel default for ``_build_pci``'s ``witness_k``/``witness_mode``,
    distinguishing "caller passed no override" (fall back to ``ingredients``,
    or to ``None`` when ``witnesses=[]``) from an explicit ``witness_k=None``/
    ``witness_mode=None`` override, which the contradiction tests need to
    reach ``PCI`` unchanged."""


_UNSET = _Unset()


def _build_pci(
    ingredients: Ingredients,
    *,
    witnesses: list[str] | None = None,
    witness_k: int | None | _Unset = _UNSET,
    witness_mode: Literal["drop", "keep"] | None | _Unset = _UNSET,
    witness_fractions: Sequence[float] | None = None,
    candidates: Sequence[str] | None = None,
) -> PCI:
    # witnesses=[] has no pool to configure, so its default is None/None, not
    # ingredients' witness_k/witness_mode, matching PCI's own branching.
    no_pool = witnesses is not None and len(witnesses) == 0
    default_witness_k = None if no_pool else ingredients.witness_k
    default_witness_mode = None if no_pool else ingredients.witness_mode
    return PCI(
        ingredients.model,
        ingredients.tokenizer,
        i_s=ingredients.i_s,
        i_n=ingredients.i_n,
        candidates=list(candidates) if candidates is not None else ingredients.candidates,
        target_tokens=ingredients.target_tokens,
        candidate_k=ingredients.candidate_k,
        witness_k=default_witness_k if isinstance(witness_k, _Unset) else witness_k,
        witness_mode=default_witness_mode if isinstance(witness_mode, _Unset) else witness_mode,
        witness_fractions=witness_fractions,
        logits_site=ingredients.logits_site,
        witnesses=witnesses,
        seed=0,
    )


@pytest.fixture(scope="module")
def pci(ingredients: Ingredients) -> PCI:
    return _build_pci(ingredients)


def test_pci_is_a_pyro_module(pci: PCI) -> None:
    assert isinstance(pci, pyro.nn.PyroModule)
    assert isinstance(pci, torch.nn.Module)


def test_pci_parameters_include_both_samplers_logits(pci: PCI) -> None:
    """The whole reason PCI is a PyroModule: both learnable samplers'
    ``.logits`` must be reachable through ``.parameters()`` with no separate
    bookkeeping by the caller."""
    params = dict(pci.named_parameters())
    assert "cand_sampler.logits" in params
    assert "witness_sampler.logits" in params


def test_sample_returns_expected_shapes(pci: PCI, ingredients: Ingredients) -> None:
    n_worlds = 3
    result = pci.sample(n_worlds)
    assert result.n_worlds == n_worlds
    assert result.batch_size == len(ingredients.i_s)
    assert result.target_logits.shape == (n_worlds, len(ingredients.i_s), len(ingredients.target_tokens[0]))


def test_witnesses_come_from_graph_reachability_not_a_user_list(pci: PCI) -> None:
    """Query.witnesses must be WitnessSampler's own graph-computed pool,
    never something the caller hands in directly (no such parameter exists
    unless ``witnesses=`` is explicitly passed)."""
    assert len(pci.query.witnesses) > 0
    assert set(pci.query.witnesses).isdisjoint(pci.query.candidates)


def test_base_site_is_harvested_but_never_a_candidate_or_witness(pci: PCI, ingredients: Ingredients) -> None:
    assert pci.llm_sampler.base_site == ingredients.base_site
    assert ingredients.base_site not in pci.query.candidates
    assert ingredients.base_site not in pci.query.witnesses
    assert ingredients.base_site in pci.llm_sampler._traced_sites
    assert ingredients.base_site in pci.llm_sampler.clean()
    assert ingredients.base_site in pci.llm_sampler.alternative()


def test_gradient_reaches_both_candidate_and_witness_logits(pci: PCI) -> None:
    """The whole point of chaining a learnable WitnessSampler onto a learnable
    CausalCandidateSampler, exercised through PCI.sample end to end.

    n_worlds=64, not 4: the gpt2 ingredients' two candidates (Name Mover Head
    9.9 and its own Backup Name Mover Head 9.0) have deliberately correlated
    effects on the target logit, so a handful of worlds can land in an
    accidental near-tie where cand_grad is mathematically tiny: order
    1e-7 to 1e-9, indistinguishable from float32 rounding noise, and prone
    to landing on an exact 0.0 depending on backend/thread nondeterminism
    (empirically: 9 of 10 seeds at n_worlds=4 produced a near- or exactly-
    zero gradient here). 64 worlds reliably clears that regime for this
    fixture's seed=0 without meaningfully slowing the toygpt case.
    """
    assert pci.witness_sampler is not None
    result = pci.sample(64, enable_grad=True)
    loss = result.target_logits.sum()
    (cand_grad,) = torch.autograd.grad(loss, pci.cand_sampler.logits, retain_graph=True, allow_unused=True)
    (witness_grad,) = torch.autograd.grad(loss, pci.witness_sampler.logits, allow_unused=True)
    assert cand_grad is not None and bool((cand_grad != 0).any())
    assert witness_grad is not None and bool((witness_grad != 0).any())


def test_seed_reproducibility(pci: PCI) -> None:
    """self.seed reseeds pyro's ambient RNG at the start of every sample()
    call, so two calls with the same seed must draw identical worlds."""
    first = pci.sample(4)
    second = pci.sample(4)
    torch.testing.assert_close(first.logits, second.logits)


def test_reseed_false_lets_the_rng_advance_across_calls(pci: PCI) -> None:
    """reseed=False must skip the per-call pyro.set_rng_seed reset that
    test_seed_reproducibility depends on, so the ambient RNG advances across
    consecutive calls instead of resetting to the same state: the mechanism
    hydra.estimands.mediation relies on to accumulate independent batches
    under a single seeded PCI without mutating pci.seed itself.
    The test checks raw RNG state rather than sample() output: with a
    small (2-site) candidate pool, two draws landing on the same candidate
    by chance would produce identical logits even if the RNG did advance,
    since the forward pass is otherwise deterministic."""
    assert pci.seed is not None
    pyro.set_rng_seed(pci.seed)
    state_before = torch.get_rng_state()
    pci.sample(4, reseed=False)
    state_after_one_call = torch.get_rng_state()
    pci.sample(4, reseed=False)
    state_after_two_calls = torch.get_rng_state()

    assert not torch.equal(state_before, state_after_one_call)
    assert not torch.equal(state_after_one_call, state_after_two_calls)
    assert pci.seed == 0


def test_reseed_false_still_reproducible_if_caller_seeds_up_front(pci: PCI) -> None:
    """The intended usage: a caller seeds the RNG itself once, then makes
    several reseed=False calls. The whole sequence must be reproducible
    across two such runs, matching what natural_indirect_effect/
    pure_indirect_effect rely on."""
    pyro.set_rng_seed(123)
    first_a = pci.sample(4, reseed=False)
    first_b = pci.sample(4, reseed=False)

    pyro.set_rng_seed(123)
    second_a = pci.sample(4, reseed=False)
    second_b = pci.sample(4, reseed=False)

    torch.testing.assert_close(first_a.logits, second_a.logits)
    torch.testing.assert_close(first_b.logits, second_b.logits)


def test_batch_size_is_forwarded_to_llm_sampler(pci: PCI) -> None:
    result = pci.sample(3, batch_size=2)
    assert result.batch_size == 2
    assert result.pair_indices is not None
    assert len(result.pair_indices) == 2


def test_trace_is_forwarded_to_llm_sampler(pci: PCI) -> None:
    result = pci.sample(2, trace=True)
    assert result.trace is not None
    assert result.bwc is not None


def test_witnesses_override_restricts_the_pool(ingredients: Ingredients) -> None:
    full = _build_pci(ingredients)
    subset = list(full.query.witnesses[:1])

    # witness_k=0, witness_mode="drop": the restricted pool is deliberately down to
    # one witness, below ingredients.witness_k. This test checks pool
    # restriction, not dropping.
    restricted = _build_pci(ingredients, witnesses=subset, witness_k=0, witness_mode="drop")
    assert set(restricted.query.witnesses) == set(subset)


def test_witness_fractions_is_forwarded_to_the_sampler(ingredients: Ingredients) -> None:
    pci = _build_pci(ingredients, witness_mode="keep", witness_fractions=(0.5,))
    assert pci.witness_sampler is not None
    assert pci.witness_sampler.fractions == (0.5,)


def test_witness_fractions_pins_the_right_share_of_each_candidates_own_eligible_set(
    ingredients: Ingredients,
) -> None:
    """The integration this refactor's variance-reduction work depends on:
    WitnessSampler.fractions (already covered at the sampler level by
    tests/samplers/test_witnesses.py) actually reaches a world sampled
    through PCI, and pins a share of *that candidate's* own reachable
    witnesses -- not a share of the whole static pool, which would pin
    everything for a candidate whose own reach falls under the target share
    (see hydra/samplers/witnesses.py's own k-vs-fractions docstring)."""
    share = 0.5
    pci = _build_pci(ingredients, witness_mode="keep", witness_fractions=(share,))
    sampler = pci.witness_sampler
    assert sampler is not None
    eligible_counts = sampler.downstream_indicator.sum(dim=-1)
    candidate = next(
        (name for name, count in zip(sampler.candidate_names, eligible_counts.tolist()) if count > 0), None
    )
    assert candidate is not None, "fixture has no candidate with any eligible witness -- test setup is broken"
    n_eligible = int(eligible_counts[sampler.candidate_names.index(candidate)])
    expected = max(1, round(share * n_eligible))  # WitnessSampler's own rescue: a positive share pins >= 1

    pyro.set_rng_seed(0)
    masks = {c: torch.full((6,), float(c == candidate)) for c in sampler.candidate_names}
    witness_masks = sampler.sample(masks)
    held_per_world = torch.stack(list(witness_masks.values()), dim=-1).sum(dim=-1)
    assert torch.equal(held_per_world, torch.full((6,), float(expected)))


def test_witness_force_exclude_is_forwarded_to_the_sampler(pci: PCI) -> None:
    """Plumbing only -- WitnessSampler.sample's own eligibility behavior under
    force_exclude is covered at that level, in tests/samplers/test_witnesses.py.
    This checks PCI.sample -> PCI.witness_masks -> WitnessSampler.sample
    carries the caller's tensor through unchanged, since none of those layers
    should recompute or reshape it along the way."""
    assert pci.witness_sampler is not None
    real_sample = pci.witness_sampler.sample
    seen: list[dict[str, torch.Tensor] | None] = []

    def _spy(
        candidate_mask: dict[str, torch.Tensor], *, force_exclude: dict[str, torch.Tensor] | None = None
    ) -> dict[str, torch.Tensor]:
        seen.append(force_exclude)
        return real_sample(candidate_mask, force_exclude=force_exclude)

    pci.witness_sampler.sample = _spy  # type: ignore[method-assign]
    try:
        forced = {c: torch.zeros(3) for c in pci.candidates}
        pci.sample(3, witness_force_exclude=forced)
    finally:
        del pci.witness_sampler.sample
    assert len(seen) == 1
    received = seen[0]
    assert received is not None
    assert received.keys() == forced.keys()
    for name, tensor in forced.items():
        torch.testing.assert_close(received[name], tensor)


def test_witness_force_exclude_is_rejected_together_with_explicit_witness_masks(
    pci: PCI, ingredients: Ingredients
) -> None:
    witness_masks = {w: torch.zeros(3) for w in pci.query.witnesses}
    forced = {c: torch.zeros(3) for c in pci.candidates}
    with pytest.raises(ValueError, match="witness_force_exclude"):
        pci.sample(3, witness_masks=witness_masks, witness_force_exclude=forced)


def test_rank_agnostic_patch_is_applied_when_needed(ingredients: Ingredients) -> None:
    model = ingredients.model
    if isinstance(model, ToyLM):
        pytest.skip("ToyLM's rank-agnostic patch is a registered no-op by design")
    _build_pci(ingredients)
    # Building PCI must swap every attention module the head registry knows
    # about for its rank-agnostic subclass, whatever the architecture.
    # ARCH_REGISTRY holds both the stock and the RankAgnostic name, so this
    # finds the modules either side of the swap.
    attention = [m for m in model.modules() if type(m).__name__ in ARCH_REGISTRY]
    assert attention, f"no registered attention module in {type(model).__name__}"
    assert all(type(m).__name__.startswith("RankAgnostic") for m in attention)


# ---------------------------------------------------------------------------
# witnesses= override: silent-drop vs. hard-empty-pool contract
# ---------------------------------------------------------------------------


def test_witnesses_override_silently_drops_unknown_names(ingredients: Ingredients) -> None:
    """A name outside the graph-reachable pool (typo, wrong site) cannot
    become a witness. Per PCI's own docstring, the override drops it
    silently, as long as at least one *valid* name survives to keep the
    pool non-empty."""
    full = _build_pci(ingredients)
    valid = full.query.witnesses[0]
    restricted = _build_pci(ingredients, witnesses=[valid, "not_a_real_site"], witness_k=0, witness_mode="drop")
    assert restricted.query.witnesses == (valid,)


def test_witnesses_override_empty_list_means_no_witnesses(ingredients: Ingredients) -> None:
    """``witnesses=[]`` is a deliberate request for zero witnesses, unlike
    every other value that resolves the pool to empty (an unblocked pool
    with no downstream nodes, or an override naming only unknown sites).
    Those stay a hard error. This skips constructing a WitnessSampler
    entirely rather than routing through it with a fully-blocked pool."""
    restricted = _build_pci(ingredients, witnesses=[])
    assert restricted.witness_sampler is None
    assert restricted.query.witnesses == ()

    result = restricted.sample(4)
    assert result.witness_indicators == {}


def test_witnesses_override_empty_tuple_means_no_witnesses(ingredients: Ingredients) -> None:
    """Same as ``witnesses=[]`` above, but via a tuple: the emptiness check
    must not be a literal ``== []`` that only recognizes one particular
    sequence type. Built by calling ``PCI`` directly rather than through
    ``_build_pci``, since that helper's ``witnesses`` param is narrowed to
    ``list[str] | None`` even though ``PCI`` itself accepts any ``Sequence``."""
    restricted = PCI(
        ingredients.model,
        ingredients.tokenizer,
        i_s=ingredients.i_s,
        i_n=ingredients.i_n,
        candidates=ingredients.candidates,
        target_tokens=ingredients.target_tokens,
        candidate_k=ingredients.candidate_k,
        logits_site=ingredients.logits_site,
        witnesses=(),
        seed=0,
    )
    assert restricted.witness_sampler is None
    assert restricted.query.witnesses == ()


def test_witnesses_empty_list_requires_witness_k_and_witness_mode_both_none(ingredients: Ingredients) -> None:
    with pytest.raises(ValueError, match="witness_k must be None"):
        _build_pci(ingredients, witnesses=[], witness_k=1, witness_mode="drop")
    with pytest.raises(ValueError, match="witness_mode must be None"):
        _build_pci(ingredients, witnesses=[], witness_k=None, witness_mode="drop")


def test_witnesses_non_empty_requires_witness_k_and_witness_mode_both_given(ingredients: Ingredients) -> None:
    with pytest.raises(ValueError, match="witness_k is required"):
        _build_pci(ingredients, witness_k=None, witness_mode="drop")
    with pytest.raises(ValueError, match="witness_mode is required"):
        _build_pci(ingredients, witness_k=2, witness_mode=None)


def test_witnesses_override_all_unknown_names_raises(ingredients: Ingredients) -> None:
    """Same as the empty-list case: if every name in the override is unknown,
    nothing survives to keep the pool non-empty."""
    with pytest.raises(ValueError, match="no possible witnesses"):
        _build_pci(ingredients, witnesses=["not_a_real_site"], witness_k=0, witness_mode="drop")


# ---------------------------------------------------------------------------
# Promoted from docs/source/pci_prototype.ipynb's manual "sampling invariants"
# check: both model configs now run it on every test pass, instead of only
# when someone opens the notebook by hand.
# ---------------------------------------------------------------------------


def test_mask_invariants_hold_across_many_worlds(pci: PCI) -> None:
    """No site is ever both an active witness and an active candidate in the
    same world, and every active witness is downstream of some active
    candidate. Those are the two structural guarantees PCI.sample()'s nested
    do() composition depends on."""
    n_worlds = 16
    assert pci.witness_sampler is not None
    candidate_masks = pci.cand_sampler.sample(n_worlds)
    witness_masks_by_node = pci.witness_sampler.sample(candidate_masks)

    for w in range(n_worlds):
        active_candidates = {c for c in pci.candidates if candidate_masks[c][w]}
        active_witnesses = {node for node, mask in witness_masks_by_node.items() if mask[w]}

        overlap = active_witnesses & active_candidates
        assert not overlap, f"world {w}: {overlap} active as both witness and candidate"

        reachable = downstream_of(pci.graph, active_candidates) if active_candidates else set()
        stray = active_witnesses - reachable
        assert not stray, f"world {w}: witness(es) {stray} active but not downstream of any active candidate"


# ---------------------------------------------------------------------------
# Ground truth: PCI's isolated-candidate measurement must match an
# independent, hand-rolled intervention and, for the real IOI circuit,
# recover the literature's known head asymmetry.
# ---------------------------------------------------------------------------


def _isolated_candidate_target_logits(pci: PCI, site: str) -> torch.Tensor:
    """Patch only ``site`` (mask=1), every other candidate and every witness
    off (mask=0), and return the resulting target logits, using PCI's real
    candidate/witness pool rather than a hand-built query."""
    n = 1
    candidate_masks = {c: torch.tensor([1.0]) if c == site else torch.tensor([0.0]) for c in pci.query.candidates}
    witness_masks = {w: torch.zeros(n) for w in pci.query.witnesses}
    result = pci.llm_sampler.sample(candidate_masks, witness_masks=witness_masks)
    return result.target_logits[0]


def _raw_do_patch_target_logits(pci: PCI, site: str) -> torch.Tensor:
    """The same single-site patch, computed independently of LLMSampler.sample's
    masking/gather machinery: a plain chirho ``do()`` swapping ``site`` straight
    to its harvested alternative value, traced directly."""
    alt_val = pci.llm_sampler.alternative()[site]
    with torch.no_grad(), do(actions={site: alt_val}), poutine.trace() as tr:
        pci.llm_sampler.pm(**pci.llm_sampler._enc_s)
    value = tr.trace.nodes[pci.llm_sampler.logits_site]["value"]
    assert isinstance(value, torch.Tensor)
    logits = value.squeeze(1)
    return logits.gather(1, pci.llm_sampler.target_ids)


def test_isolated_candidate_effect_matches_a_raw_do_patch(pci: PCI) -> None:
    """Model-agnostic ground truth (runs for both toygpt and gpt2): PCI's own
    candidate/witness wiring, exercised through the real learnable samplers'
    mask machinery, must reproduce a plain, hand-rolled single-site
    intervention exactly.
    """
    for site in pci.query.candidates:
        via_pci = _isolated_candidate_target_logits(pci, site)
        via_raw_patch = _raw_do_patch_target_logits(pci, site)
        torch.testing.assert_close(via_pci, via_raw_patch, atol=1e-3, rtol=1e-3)


def test_pci_recovers_the_known_ioi_head_asymmetry(pci: PCI, ingredients: Ingredients) -> None:
    """The real-world claim this whole example is built around (Wang et al.
    2022): isolated activation-patching the primary Name Mover Head (9.9)
    moves the IO-token logit more than patching its Backup Name Mover Head
    (9.0). That is the empirical reason one is called "primary" and the
    other "backup" in the first place. ``toygpt``'s two candidate heads
    carry no such literature-established asymmetry, so this only runs for
    ``gpt2``.
    """
    if isinstance(ingredients.model, ToyLM):
        pytest.skip("no literature-established head asymmetry for an arbitrary ToyLM circuit")

    primary, backup = pci.query.candidates
    # logits_site is not itself a candidate/witness here, so harvest() does
    # not pool its full-vocab value in clean(). An independent forward pass
    # serves as ground truth instead, the same approach
    # _raw_do_patch_target_logits above takes.
    with torch.no_grad(), poutine.trace() as tr:
        pci.llm_sampler.pm(**pci.llm_sampler._enc_s)
    clean_value = tr.trace.nodes[pci.llm_sampler.logits_site]["value"]
    assert isinstance(clean_value, torch.Tensor)
    clean = clean_value.squeeze(1).gather(1, pci.llm_sampler.target_ids)

    primary_effect = (clean - _isolated_candidate_target_logits(pci, primary)).abs().mean()
    backup_effect = (clean - _isolated_candidate_target_logits(pci, backup)).abs().mean()

    assert primary_effect > backup_effect, (
        f"primary Name Mover Head's effect ({primary_effect:.3f}) should exceed the backup's "
        f"({backup_effect:.3f}) -- the primary/backup asymmetry this example is named after"
    )


# ---------------------------------------------------------------------------
# Per-row target_tokens: every ``ingredients`` fixture above repeats one
# shared target across all rows (a deliberate simplification, see
# _gpt2_ingredients' docstring), so it can't catch a bug where target
# resolution silently uses the wrong row. These build target_tokens from
# each row's own, different IO name instead.
# ---------------------------------------------------------------------------


@pytest.mark.gpt2
@pytest.mark.xdist_group(name="gpt2")
def test_genuinely_different_per_row_targets_resolve_and_score_correctly(request: pytest.FixtureRequest) -> None:
    """PromptEncoder must build target_ids from real per-row-distinct target
    strings, not a value shared across the batch. PCI.sample()'s
    target_logits must reflect each row's own token, cross-checked against
    an independent manual gather straight off the returned logits."""
    tokenizer = request.getfixturevalue("gpt2_tokenizer")
    model = copy.deepcopy(request.getfixturevalue("stock_gpt2"))
    clean, alternative = make_ioi_dataset(N=6, tokenizer=tokenizer, seed=7)
    io_names_per_row = tokenizer.convert_ids_to_tokens(clean.correct_tokenIDs)
    assert len(set(io_names_per_row)) > 1, (
        "need genuinely different IO names across rows for this test to mean anything"
    )

    pci = PCI(
        model,
        tokenizer,
        i_s=list(clean.sentences),
        i_n=list(alternative.sentences),
        candidates=["transformer.h.9.attn.c_proj:in:head9"],
        target_tokens=[[name] for name in io_names_per_row],
        candidate_k=1,
        witness_k=2,
        witness_mode="drop",
        logits_site="lm_head:out:posEND",
        seed=0,
    )
    result = pci.sample(3)

    resolved = pci.llm_sampler.target_ids.squeeze(1).tolist()
    assert resolved == list(clean.correct_tokenIDs), (
        f"PromptEncoder-resolved target_ids {resolved} do not match each row's real IO token id "
        f"{list(clean.correct_tokenIDs)}"
    )
    for row in range(len(clean.sentences)):
        for w in range(3):
            expected = result.logits[w, row, clean.correct_tokenIDs[row]]
            actual = result.target_logits[w, row, 0]
            assert torch.equal(expected, actual), f"world {w} row {row}: target_logits mismatch"


@pytest.mark.gpt2
@pytest.mark.xdist_group(name="gpt2")
def test_batch_size_subsetting_keeps_each_row_with_its_own_target(request: pytest.FixtureRequest) -> None:
    """batch_size draws a random subset of pair rows; if target_ids indexing
    used the wrong axis, or the full pool's target_ids instead of the
    subsetted one, this would only surface when different rows carry
    different targets and get reordered/dropped by subsetting."""
    tokenizer = request.getfixturevalue("gpt2_tokenizer")
    model = copy.deepcopy(request.getfixturevalue("stock_gpt2"))
    clean, alternative = make_ioi_dataset(N=8, tokenizer=tokenizer, seed=11)
    io_names_per_row = tokenizer.convert_ids_to_tokens(clean.correct_tokenIDs)

    pci = PCI(
        model,
        tokenizer,
        i_s=list(clean.sentences),
        i_n=list(alternative.sentences),
        candidates=["transformer.h.9.attn.c_proj:in:head9"],
        target_tokens=[[name] for name in io_names_per_row],
        candidate_k=1,
        witness_k=2,
        witness_mode="drop",
        logits_site="lm_head:out:posEND",
        seed=0,
    )
    result = pci.sample(2, batch_size=4)
    assert result.pair_indices is not None
    assert len(result.pair_indices) == 4

    for local_row, global_row in enumerate(result.pair_indices):
        for w in range(2):
            expected = result.logits[w, local_row, clean.correct_tokenIDs[global_row]]
            actual = result.target_logits[w, local_row, 0]
            assert torch.equal(expected, actual), (
                f"world {w} local_row {local_row} (global row {global_row}): target_logits does not "
                "match that row's own IO token -- batch_size subsetting may be misaligning target_ids"
            )


# ---------------------------------------------------------------------------
# world_batch_size chunking: bounds peak memory, must never change what's
# computed. Exercised in depth on a dedicated toygpt-only PCI (fast, and its
# 6-pair pool divides evenly by every batch_size below), with a couple of
# light-touch checks at the end against the module's own dual-parametrized
# ``pci``/``ingredients`` fixtures to confirm the same machinery generalizes
# to a real model.
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def chunking_pci() -> PCI:
    return _build_pci(_toygpt_ingredients())


@pytest.mark.parametrize("world_batch_size", [1, 2, 3, 4, 7])
def test_world_batch_size_matches_an_unchunked_call_given_the_same_seed(
    chunking_pci: PCI, world_batch_size: int
) -> None:
    """world_batch_size only bounds peak memory. It must never change which
    worlds get drawn or what they compute. Both calls reseed to pci.seed at
    their own start (the default reseed=True), so they draw from the exact
    same RNG state regardless of how the second call chunks internally, and
    regardless of whether n_worlds divides evenly by world_batch_size."""
    n_worlds = 7
    unchunked = chunking_pci.sample(n_worlds)
    chunked = chunking_pci.sample(n_worlds, world_batch_size=world_batch_size)
    assert chunked.n_worlds == n_worlds
    torch.testing.assert_close(chunked.logits, unchunked.logits, atol=1e-4, rtol=1e-4)
    for site in chunking_pci.candidates:
        torch.testing.assert_close(chunked.candidate_indicators[site], unchunked.candidate_indicators[site])


def test_world_batch_size_base_both_matches_two_unchunked_base_calls(chunking_pci: PCI) -> None:
    """The chunking loop and the base="both" branch are orthogonal features.
    Combining them must still agree with running each base unchunked."""
    n_worlds = 5
    factual, alternative = chunking_pci.sample(n_worlds, world_batch_size=2, base="both")
    unchunked_factual = chunking_pci.sample(n_worlds, base="factual")
    unchunked_alternative = chunking_pci.sample(n_worlds, base="alternative")
    torch.testing.assert_close(factual.logits, unchunked_factual.logits, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(alternative.logits, unchunked_alternative.logits, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize(
    "batch_size,sweep_pairs,drop_last",
    [
        pytest.param(2, True, False, id="sweep-exact-divide"),
        pytest.param(2, False, False, id="independent-redraw"),
        pytest.param(4, True, True, id="sweep-uneven-drop-last"),
        pytest.param(None, True, False, id="pairs-not-chunked"),
    ],
)
def test_world_batch_size_chunking_produces_the_expected_shapes(
    chunking_pci: PCI, batch_size: int | None, sweep_pairs: bool, drop_last: bool
) -> None:
    n_worlds = 9
    result = chunking_pci.sample(
        n_worlds, batch_size=batch_size, world_batch_size=3, sweep_pairs=sweep_pairs, drop_last=drop_last
    )
    expected_batch = batch_size if batch_size is not None else chunking_pci.llm_sampler.n_pairs
    assert result.n_worlds == n_worlds
    assert result.batch_size == expected_batch
    if batch_size is None:
        assert result.pair_indices is None
    else:
        assert result.pair_indices is not None
        assert torch.as_tensor(result.pair_indices).shape == (n_worlds, expected_batch)


def test_sweep_pairs_covers_every_pair_at_least_once_per_full_pass(chunking_pci: PCI) -> None:
    """sweep_pairs=True's whole point: shuffle once, partition into disjoint
    batch_size-sized slices, and cycle through them. A full pass (n_worlds ==
    n_pairs // batch_size chunks) must see every pair exactly once."""
    n_pairs = chunking_pci.llm_sampler.n_pairs
    batch_size = 2
    assert n_pairs % batch_size == 0, "fixture's pool must divide evenly by this test's batch_size"
    n_chunks = n_pairs // batch_size
    result = chunking_pci.sample(n_chunks, batch_size=batch_size, world_batch_size=1, sweep_pairs=True)
    pair_indices = torch.as_tensor(result.pair_indices)
    seen: set[int] = set()
    for row in pair_indices:
        seen.update(row.tolist())
    assert seen == set(range(n_pairs))


def test_sweep_pairs_false_draws_independently_each_chunk(chunking_pci: PCI) -> None:
    """sweep_pairs=False (the pre-chunking default's behavior): every chunk
    independently redraws a fresh random subset. No coverage guarantee,
    but no divisibility requirement either, and no reason two chunks' draws
    should ever coincide."""
    result = chunking_pci.sample(10, batch_size=2, world_batch_size=1, sweep_pairs=False)
    pair_indices = torch.as_tensor(result.pair_indices)
    distinct_draws = {tuple(row.tolist()) for row in pair_indices}
    assert len(distinct_draws) > 1, "every chunk drew the exact same pairs"


def test_sweep_pairs_requires_evenly_divisible_pool_unless_drop_last(chunking_pci: PCI) -> None:
    n_pairs = chunking_pci.llm_sampler.n_pairs
    bad_batch_size = n_pairs - 1  # never evenly divides n_pairs > 1
    assert n_pairs % bad_batch_size != 0
    with pytest.raises(ValueError, match="not evenly divisible"):
        chunking_pci.sample(4, batch_size=bad_batch_size, world_batch_size=2, sweep_pairs=True, drop_last=False)


def test_drop_last_truncates_the_pool_instead_of_raising(chunking_pci: PCI) -> None:
    n_pairs = chunking_pci.llm_sampler.n_pairs
    bad_batch_size = n_pairs - 1
    result = chunking_pci.sample(4, batch_size=bad_batch_size, world_batch_size=2, sweep_pairs=True, drop_last=True)
    assert result.batch_size == bad_batch_size


def test_drop_last_requires_sweeping_to_be_active(chunking_pci: PCI) -> None:
    with pytest.raises(ValueError, match="drop_last only applies"):
        chunking_pci.sample(4, world_batch_size=2, drop_last=True)  # batch_size=None -> sweeping inactive
    with pytest.raises(ValueError, match="drop_last only applies"):
        chunking_pci.sample(4, batch_size=2, drop_last=True)  # world_batch_size=None -> sweeping inactive


def test_pair_permutation_makes_two_separate_calls_sweep_the_same_order(chunking_pci: PCI) -> None:
    """The bug this closes: two independent sample() calls each draw their
    own torch.randperm, so score_paired's included/excluded halves swept the
    harvested pool in different orders and never shared a chunk's prompts.
    Passing the same pair_permutation to both calls must make their
    per-chunk pair_indices agree exactly."""
    n_pairs = chunking_pci.llm_sampler.n_pairs
    batch_size = 2
    n_chunks = n_pairs // batch_size
    permutation = torch.randperm(n_pairs).tolist()
    first = chunking_pci.sample(
        n_chunks, batch_size=batch_size, world_batch_size=1, sweep_pairs=True, pair_permutation=permutation
    )
    second = chunking_pci.sample(
        n_chunks, batch_size=batch_size, world_batch_size=1, sweep_pairs=True, pair_permutation=permutation
    )
    torch.testing.assert_close(torch.as_tensor(first.pair_indices), torch.as_tensor(second.pair_indices))


def test_pair_permutation_is_honored_not_just_coincidentally_matched(chunking_pci: PCI) -> None:
    """Rule out the previous test passing by luck (e.g. a small enough pool
    that any two draws tend to agree): the injected order must actually be
    the one used, not merely reproducible."""
    n_pairs = chunking_pci.llm_sampler.n_pairs
    batch_size = 2
    n_chunks = n_pairs // batch_size
    permutation = list(range(n_pairs))  # identity order, trivially checkable
    result = chunking_pci.sample(
        n_chunks, batch_size=batch_size, world_batch_size=1, sweep_pairs=True, pair_permutation=permutation
    )
    pair_indices = torch.as_tensor(result.pair_indices)
    expected = torch.tensor([permutation[i : i + batch_size] for i in range(0, n_pairs, batch_size)])
    torch.testing.assert_close(pair_indices, expected)


def test_pair_permutation_requires_sweeping_to_be_active(chunking_pci: PCI) -> None:
    permutation = list(range(chunking_pci.llm_sampler.n_pairs))
    with pytest.raises(ValueError, match="pair_permutation only applies"):
        chunking_pci.sample(4, world_batch_size=2, pair_permutation=permutation)  # batch_size=None
    with pytest.raises(ValueError, match="pair_permutation only applies"):
        chunking_pci.sample(4, batch_size=2, pair_permutation=permutation)  # world_batch_size=None


@pytest.mark.parametrize("build", [lambda n: list(range(n - 1)), lambda n: [0] * n, lambda n: list(range(n + 1))])
def test_pair_permutation_must_be_a_permutation_of_the_whole_pool(chunking_pci: PCI, build) -> None:
    """A short, repeated or over-long order would silently give empty or
    duplicated trailing slices, and a caller sharing one across several calls
    (mc_ranking's candidate chunks) would get a different sweep per call
    without noticing."""
    n_pairs = chunking_pci.llm_sampler.n_pairs
    with pytest.raises(ValueError, match="must be a permutation"):
        chunking_pci.sample(2, batch_size=2, world_batch_size=1, pair_permutation=build(n_pairs))


def test_trace_is_rejected_together_with_world_batch_size(chunking_pci: PCI) -> None:
    with pytest.raises(ValueError, match="trace=True is not supported together with world_batch_size"):
        chunking_pci.sample(4, world_batch_size=2, trace=True)


def test_sweep_candidates_cycles_through_every_candidate_in_order(chunking_pci: PCI) -> None:
    n_candidates = len(chunking_pci.candidates)
    result = chunking_pci.sample(2 * n_candidates, world_batch_size=1, sweep_candidates=True)
    stacked = torch.stack([result.candidate_indicators[c] for c in chunking_pci.candidates], dim=-1)
    active_idx = stacked.argmax(dim=-1)
    torch.testing.assert_close(active_idx, torch.arange(2 * n_candidates) % n_candidates)
    assert torch.equal(stacked.sum(dim=-1), torch.ones(2 * n_candidates))


def test_sweep_candidates_requires_k_equal_one(chunking_pci: PCI) -> None:
    """Building a whole second PCI just for this check is unnecessary: the
    validation lives entirely in cand_sampler.k, reachable by mutating the
    existing learnable sampler directly and restoring it afterward."""
    original_k = chunking_pci.cand_sampler.k
    chunking_pci.cand_sampler.k = 2
    try:
        with pytest.raises(ValueError, match="k == 1"):
            chunking_pci.sample(2, sweep_candidates=True)
    finally:
        chunking_pci.cand_sampler.k = original_k


def test_world_batch_size_and_base_both_generalize_beyond_toygpt(pci: PCI) -> None:
    """A light-touch check that the chunking/base="both" machinery validated
    in depth above (on the fast toygpt fixture) also works unchanged against
    this module's own model-parametrized fixture (toygpt and, when enabled,
    real gpt2 alike)."""
    n_worlds = 4
    factual, alternative = pci.sample(n_worlds, world_batch_size=2, base="both")
    assert factual.n_worlds == alternative.n_worlds == n_worlds
    unchunked_factual = pci.sample(n_worlds, base="factual")
    torch.testing.assert_close(factual.logits, unchunked_factual.logits, atol=1e-3, rtol=1e-3)


class TestPairIndices:
    """Naming the pairs lets a caller hold one prompt draw across several
    ``sample()`` calls: a training step split over chunks needs each subset
    scored on identical prompts, or the comparison means nothing."""

    def test_scores_exactly_the_pairs_it_was_given(self, chunking_pci: PCI) -> None:
        wanted = [2, 0, 3]
        result = chunking_pci.sample(2, pair_indices=wanted)
        assert result.batch_size == len(wanted)
        assert torch.as_tensor(result.pair_indices).tolist() == wanted

    def test_refuses_batch_size_alongside(self, chunking_pci: PCI) -> None:
        """One says which pairs, the other says how many to draw at random."""
        with pytest.raises(ValueError, match="at most one of pair_indices"):
            chunking_pci.sample(2, batch_size=2, pair_indices=[0, 1])

    def test_every_chunk_scores_the_same_pairs(self, chunking_pci: PCI) -> None:
        """The reason the argument exists: without it each chunk draws its own
        pairs, and a gradient comparing subsets reads prompt noise instead."""
        wanted = [1, 3]
        result = chunking_pci.sample(6, world_batch_size=2, pair_indices=wanted)
        rows = torch.as_tensor(result.pair_indices)
        assert rows.shape == (6, len(wanted))
        assert rows.eq(torch.tensor(wanted)).all()


class TestEnableGrad:
    """``enable_grad`` is what lets a training step differentiate the objective
    back to ``cand_sampler.logits``. Everything else in this file runs at the
    default, which must stay no-grad."""

    def test_default_builds_no_graph(self, pci: PCI) -> None:
        result = pci.sample(3)
        assert not result.target_logits.requires_grad

    def test_explicit_argument_beats_an_enclosing_no_grad(self, pci: PCI) -> None:
        """A caller wrapping a training loop in no_grad by habit would silently
        get zero gradients, so the argument has to win."""
        with torch.no_grad():
            result = pci.sample(3, enable_grad=True)
        assert result.target_logits.requires_grad

    def test_gradient_reaches_the_candidate_logits(self, ingredients: Ingredients) -> None:
        """The straight-through path through soft_topk is the whole mechanism.
        A detached one would train a parameter nothing reads.

        Built without witnesses, because the shared fixture pins 24 of its 26
        and that severs every path from a candidate to the readout. Moving a
        candidate mask there cannot change the logits, so all that reaches this
        parameter is the witness-eligibility path, which contributes the same
        value for every candidate and cancels exactly against itself: a relaxed
        top-1's weights sum to one, so equal per-candidate terms sum to zero.
        The residue left over is around 1e-9 and rounds to exact zero on some
        platforms, which is what made this assertion fail in CI while passing
        locally. With the path open the gradient is order 1.
        """
        pci = _build_pci(ingredients, witnesses=[])
        pci.cand_sampler.logits.grad = None
        result = pci.sample(4, enable_grad=True)
        result.target_logits.sum().backward()
        grad = pci.cand_sampler.logits.grad
        assert grad is not None
        assert torch.isfinite(grad).all()
        assert grad.abs().max() > 1e-4

    def test_chunking_under_enable_grad_raises(self, pci: PCI) -> None:
        """Chunking cannot bound memory once enable_grad keeps the graph
        alive, so it fails loudly instead of becoming a no-op."""
        with pytest.raises(ValueError, match="once per chunk"):
            pci.sample(4, world_batch_size=2, batch_size=1, enable_grad=True)

    def test_chunking_is_allowed_when_it_is_the_whole_draw(self, pci: PCI) -> None:
        result = pci.sample(4, world_batch_size=4, batch_size=1, enable_grad=True)
        assert result.target_logits.requires_grad

    def test_chunking_still_works_without_grad(self, pci: PCI) -> None:
        result = pci.sample(4, world_batch_size=2, batch_size=1)
        assert not result.target_logits.requires_grad


@pytest.fixture(scope="module")
def keep_pci(ingredients: Ingredients) -> PCI:
    """``mode="keep"``, so a k covering the pool leaves eligibility as the only
    filter and the expected mask is computable from the graph alone."""
    return _build_pci(ingredients, witness_mode="keep", witness_k=1)


def _sampler(pci: PCI) -> WitnessSampler:
    """The sampler the keep fixtures always carry, narrowed from ``None``."""
    assert pci.witness_sampler is not None
    return pci.witness_sampler


class TestWitnessMasks:
    """``PCI.witness_masks``: the witness axis drawn for candidate masks the
    caller built, which ``sample()`` cannot do because it draws both axes.

    ``WitnessSampler`` alone will not serve: it keys its result by graph node
    and accepts only its own ``candidate_names``, so a caller reaching for it
    directly has to redo both translations."""

    @staticmethod
    def _masks(pci: PCI, active: str, n_rows: int = 3) -> dict[str, torch.Tensor]:
        return {name: torch.full((n_rows,), float(name == active)) for name in pci.candidates}

    def test_keys_are_the_query_witness_sites(self, keep_pci: PCI) -> None:
        masks = keep_pci.witness_masks(self._masks(keep_pci, keep_pci.candidates[0]))
        assert set(masks) == set(keep_pci.query.witnesses)
        assert all(mask.shape == (3,) for mask in masks.values())

    def test_values_are_zero_or_one(self, keep_pci: PCI) -> None:
        masks = keep_pci.witness_masks(self._masks(keep_pci, keep_pci.candidates[0]))
        stacked = torch.stack(list(masks.values()))
        assert torch.isin(stacked, torch.tensor([0.0, 1.0])).all()

    def test_k_zero_pins_nothing(self, keep_pci: PCI) -> None:
        masks = keep_pci.witness_masks(self._masks(keep_pci, keep_pci.candidates[0]), k=0)
        assert torch.stack(list(masks.values())).sum() == 0

    def test_k_at_pool_size_pins_every_eligible_witness(self, keep_pci: PCI) -> None:
        """Under ``mode="keep"`` a k covering the pool leaves eligibility as the
        only filter, so the mask must be exactly the active candidate's
        downstream reach with the candidate itself removed."""
        active = keep_pci.candidates[0]
        pool = len(_sampler(keep_pci).witness_names)
        masks = keep_pci.witness_masks(self._masks(keep_pci, active), k=pool)

        reach = downstream_of(keep_pci.graph, active)
        expected = {site for node, site in keep_pci._witness_site_for_node.items() if node in reach and node != active}
        assert {site for site, mask in masks.items() if mask[0] == 1.0} == expected

    def test_k_override_is_restored(self, keep_pci: PCI) -> None:
        before = _sampler(keep_pci).k
        keep_pci.witness_masks(self._masks(keep_pci, keep_pci.candidates[0]), k=0)
        assert _sampler(keep_pci).k == before

    def test_k_override_is_restored_when_the_draw_raises(self, keep_pci: PCI) -> None:
        """The sampler is stateful and shared, so a failed draw must not leak
        its k into whatever the caller does next."""
        before = _sampler(keep_pci).k
        with pytest.raises(ValueError):
            keep_pci.witness_masks({"not-a-candidate": torch.ones(3)}, k=0)
        assert _sampler(keep_pci).k == before

    def test_an_active_candidate_is_never_also_a_witness(self, keep_pci: PCI) -> None:
        """A single draw cannot measure a node it is intervening on."""
        active = keep_pci.candidates[0]
        pool = len(_sampler(keep_pci).witness_names)
        masks = keep_pci.witness_masks(self._masks(keep_pci, active), k=pool)
        if active in masks:
            assert masks[active].sum() == 0

    def test_out_of_range_k_raises(self, keep_pci: PCI) -> None:
        with pytest.raises(ValueError, match="k must satisfy"):
            keep_pci.witness_masks(self._masks(keep_pci, keep_pci.candidates[0]), k=10_000)

    def test_no_witness_pool_gives_an_empty_dict(self, ingredients: Ingredients) -> None:
        pci = _build_pci(ingredients, witnesses=[])
        assert pci.witness_masks(self._masks(pci, pci.candidates[0])) == {}

    def test_masks_feed_straight_into_the_llm_sampler(self, keep_pci: PCI) -> None:
        """The point of the site-keyed return: no further translation before
        the forward pass."""
        candidate_masks = self._masks(keep_pci, keep_pci.candidates[0])
        result = keep_pci.llm_sampler.sample(
            candidate_masks=candidate_masks,
            witness_masks=keep_pci.witness_masks(candidate_masks),
            base="factual",
        )
        assert result.n_worlds == 3

    def test_witness_block_lets_a_caller_build_a_compatible_sampler(self, keep_pci: PCI) -> None:
        """``harvest()`` recorded one pool. A replacement sampler has to cover
        that pool and no more, and ``witness_block`` is what carries the
        restriction back out."""
        replacement = WitnessSampler(
            graph=keep_pci.graph,
            candidate_names=keep_pci.candidates,
            k=1,
            mode="keep",
            block=keep_pci.witness_block,
        )
        assert replacement.witness_names == _sampler(keep_pci).witness_names

    def test_a_sampler_over_an_unharvested_pool_says_so(self, keep_pci: PCI) -> None:
        """Without ``block`` the replacement covers the raw reach, whose extra
        nodes have no harvested value. The old failure was a bare KeyError."""
        wider = WitnessSampler(graph=keep_pci.graph, candidate_names=keep_pci.candidates, k=1, mode="keep")
        if set(wider.witness_names) == set(_sampler(keep_pci).witness_names):
            pytest.skip("this pci was built over the full reach, so there is no wider pool")

        original = keep_pci.witness_sampler
        keep_pci.witness_sampler = wider
        try:
            with pytest.raises(ValueError, match="never harvested"):
                keep_pci.witness_masks(self._masks(keep_pci, keep_pci.candidates[0]))
        finally:
            keep_pci.witness_sampler = original


# ---------------------------------------------------------------------------
# Supplied masks: score a named set through sample(), chunking included,
# instead of dropping to LLMSampler.sample() to get the mask arguments.
# ---------------------------------------------------------------------------


def _named_masks(pool: Sequence[str], active: Sequence[str], n_worlds: int) -> dict[str, torch.Tensor]:
    return {site: torch.full((n_worlds,), float(site in set(active))) for site in pool}


class TestSuppliedMasks:
    def test_supplied_candidates_reach_the_forward_pass(self, chunking_pci: PCI) -> None:
        """The whole point: a named set is what gets patched, world by world."""
        pool = chunking_pci.candidates
        masks = {site: torch.zeros(2) for site in pool}
        masks[pool[0]] = torch.tensor([1.0, 0.0])
        result = chunking_pci.sample(2, candidate_masks=masks)
        assert result.candidate_indicators is not None
        assert torch.equal(result.candidate_indicators[pool[0]].cpu(), torch.tensor([1.0, 0.0]))

    def test_supplied_candidates_are_not_redrawn_between_seeds(self, chunking_pci: PCI) -> None:
        """Drawn masks move with the RNG; supplied ones must not."""
        masks = _named_masks(chunking_pci.candidates, chunking_pci.candidates[:1], 3)
        first = chunking_pci.sample(3, candidate_masks=masks, reseed=False)
        second = chunking_pci.sample(3, candidate_masks=masks, reseed=False)
        assert torch.allclose(first.target_logits, second.target_logits)

    @pytest.mark.parametrize("world_batch_size", [1, 2, 3, 5])
    def test_chunking_a_supplied_set_matches_the_unchunked_call(self, chunking_pci: PCI, world_batch_size: int) -> None:
        """world_batch_size is the reason for this parameter; it must still
        only bound memory."""
        n_worlds = 5
        masks = _named_masks(chunking_pci.candidates, chunking_pci.candidates[:2], n_worlds)
        whole = chunking_pci.sample(n_worlds, candidate_masks=masks)
        chunked = chunking_pci.sample(n_worlds, candidate_masks=masks, world_batch_size=world_batch_size)
        assert torch.allclose(whole.target_logits, chunked.target_logits)

    def test_supplied_witnesses_hold_the_named_sites(self, chunking_pci: PCI) -> None:
        witness_pool = list(chunking_pci.query.witnesses)
        cand = _named_masks(chunking_pci.candidates, chunking_pci.candidates[:1], 2)
        held = _named_masks(witness_pool, witness_pool[:1], 2)
        result = chunking_pci.sample(2, candidate_masks=cand, witness_masks=held)
        assert result.witness_indicators is not None
        assert torch.equal(result.witness_indicators[witness_pool[0]].cpu(), torch.ones(2))

    def test_witnesses_alone_still_draw_the_candidate_axis(self, chunking_pci: PCI) -> None:
        """Each axis resolves on its own, so holding a named set while the
        candidates are drawn stays available."""
        witness_pool = list(chunking_pci.query.witnesses)
        held = _named_masks(witness_pool, witness_pool[:1], 4)
        result = chunking_pci.sample(4, witness_masks=held)
        assert result.witness_indicators is not None
        assert torch.equal(result.witness_indicators[witness_pool[0]].cpu(), torch.ones(4))

    def test_drawn_witnesses_come_from_the_supplied_candidates(self, chunking_pci: PCI) -> None:
        """The witness axis is drawn against the named set, so it matches what
        witness_masks() gives for those same candidates."""
        masks = _named_masks(chunking_pci.candidates, chunking_pci.candidates[:1], 3)
        pyro.set_rng_seed(chunking_pci.seed)
        expected = chunking_pci.witness_masks(masks)
        result = chunking_pci.sample(3, candidate_masks=masks)
        assert expected
        for name, mask in expected.items():
            assert torch.equal(result.witness_indicators[name].cpu(), mask.cpu()), name

    def test_supplied_candidates_contradict_sweep_candidates(self, chunking_pci: PCI) -> None:
        masks = _named_masks(chunking_pci.candidates, chunking_pci.candidates[:1], 2)
        with pytest.raises(ValueError, match="sweep_candidates builds its own"):
            chunking_pci.sample(2, candidate_masks=masks, sweep_candidates=True)

    def test_a_missing_candidate_is_rejected(self, chunking_pci: PCI) -> None:
        masks = _named_masks(chunking_pci.candidates, [], 2)
        masks.pop(chunking_pci.candidates[0])
        with pytest.raises(ValueError, match="candidate_masks must cover exactly"):
            chunking_pci.sample(2, candidate_masks=masks)

    def test_an_unexpected_witness_is_rejected(self, chunking_pci: PCI) -> None:
        witness_pool = list(chunking_pci.query.witnesses)
        held = _named_masks(witness_pool, [], 2)
        held["not-a-site"] = torch.zeros(2)
        with pytest.raises(ValueError, match="witness_masks must cover exactly"):
            chunking_pci.sample(2, witness_masks=held)

    def test_a_width_that_disagrees_with_n_worlds_is_rejected(self, chunking_pci: PCI) -> None:
        masks = _named_masks(chunking_pci.candidates, chunking_pci.candidates[:1], 2)
        with pytest.raises(ValueError, match="last dimension must be n_worlds"):
            chunking_pci.sample(5, candidate_masks=masks)


# ---------------------------------------------------------------------------
# Accessors that spare a caller the graph-node/site translation and the reach
# into llm_sampler.
# ---------------------------------------------------------------------------


class TestEligibleWitnesses:
    def test_a_single_site_and_a_sequence_agree(self, pci: PCI) -> None:
        site = pci.candidates[0]
        assert pci.eligible_witnesses(site) == pci.eligible_witnesses([site])

    def test_the_result_is_a_subset_of_the_witness_pool(self, pci: PCI) -> None:
        assert pci.eligible_witnesses(pci.candidates) <= set(pci.query.witnesses)

    def test_it_matches_the_reach_computed_by_hand(self, pci: PCI) -> None:
        """The point of the method: it does what every caller was doing."""
        sites = pci.candidates[:2]
        reach = downstream_of(pci.graph, list(sites))
        by_hand = {s for node, s in pci._witness_site_for_node.items() if node in reach}
        assert pci.eligible_witnesses(sites) == by_hand

    def test_more_candidates_never_shrink_the_set(self, pci: PCI) -> None:
        first = pci.eligible_witnesses(pci.candidates[0])
        assert first <= pci.eligible_witnesses(pci.candidates)

    def test_a_witness_free_pci_has_none(self, ingredients: Ingredients) -> None:
        bare = _build_pci(ingredients, witnesses=[])
        assert bare.eligible_witnesses(bare.candidates) == set()

    def test_holding_the_eligible_set_agrees_with_witness_masks(self, pci: PCI) -> None:
        """Whatever witness_masks can turn on for a candidate set must be
        exactly what this reports as eligible for it."""
        site = pci.candidates[0]
        masks = {s: torch.full((4,), float(s == site)) for s in pci.candidates}
        drawn = pci.witness_masks(masks, k=len(pci.query.witnesses))
        turned_on = {name for name, mask in drawn.items() if (mask > 0).any()}
        assert turned_on <= pci.eligible_witnesses(site)


def test_clean_targets_is_the_harvested_factual_baseline(pci: PCI, ingredients: Ingredients) -> None:
    baseline = pci.clean_targets
    assert baseline.shape == (len(ingredients.i_s), len(ingredients.target_tokens[0]))
    assert torch.equal(baseline, pci.llm_sampler.clean()["target_logits"])


# ---------------------------------------------------------------------------
# Mixed pools: an MLP write as a candidate, not only as a witness
# ---------------------------------------------------------------------------


def test_an_mlp_write_can_be_a_candidate(ingredients: Ingredients) -> None:
    """A whole-module write reaches PCI as a site name while its graph node is
    the bare module path. Before ``site_to_node`` reconciled the two this raised
    "site name(s) not present in graph", which is what kept
    ``candidate_pool="heads_and_mlp"`` unreachable for the tasks that need it.
    """
    pci = _build_pci(ingredients, candidates=[*ingredients.candidates, ingredients.mlp_site])
    assert ingredients.mlp_site in pci.candidates
    # Harvested like any other candidate, so a world can patch it.
    assert ingredients.mlp_site in pci.llm_sampler.clean()


def test_an_mlp_candidate_is_not_its_own_witness(ingredients: Ingredients) -> None:
    """Every MLP write is in the witness pool as well, so a mixed pool is the
    first case where a candidate and a witness can be the same site."""
    pci = _build_pci(ingredients, candidates=[*ingredients.candidates, ingredients.mlp_site])
    assert ingredients.mlp_site not in pci.eligible_witnesses(ingredients.mlp_site)


def test_a_mixed_pool_samples_and_moves_the_target(ingredients: Ingredients) -> None:
    candidates = [*ingredients.candidates, ingredients.mlp_site]
    pci = _build_pci(ingredients, candidates=candidates)
    result = pci.sample(len(candidates), sweep_candidates=True)
    assert result.target_logits.shape[0] == len(candidates)
    assert torch.isfinite(result.target_logits).all()

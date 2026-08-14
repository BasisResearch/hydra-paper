"""End-to-end tests for hydra.pci.PCI: graph, harvest, sample -- one call.

Parametrized over two model classes, the same shape as
tests/samplers/test_graph_candidates_integration.py's real-model integration
tests but now driven entirely through ``PCI`` rather than by hand-assembling
``CausalCandidateSampler``/``WitnessSampler``/``LLMSampler``:

- ``toygpt`` -- :class:`~hydra.models.toy.ToyLM`, a weight-free, tokenizer-
  compatible toy language model (embedding + ToyGPT + LM head), paired with
  :class:`~hydra.models.toy.ToyTokenizer`. Fast, runs every time.
- ``gpt2`` -- real pretrained GPT-2 on a small IOI pool, same as the rest of
  the suite's ``gpt2``-marked tests. Downloads weights on first run.
"""

import copy
from typing import NamedTuple

import pyro
import pyro.poutine as poutine
import pytest
import torch
from chirho.interventional.handlers import do
from transformers import GPT2LMHeadModel

import hydra.models.gpt2  # noqa: F401 -- registers GPT2LMHeadModel's rank-agnostic patch
from hydra.graph import downstream_of
from hydra.models.toy import ToyLM, ToyTokenizer
from hydra.pci import PCI
from hydra.utils.ioi_dataset import make_ioi_dataset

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
    k: int
    k_drop: int
    base_site: str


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
    # RNG state, which carries over between tests in the same process --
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
        k=1,
        k_drop=2,
        base_site="transformer.blocks.0:in",
    )


def _gpt2_ingredients(request: pytest.FixtureRequest) -> Ingredients:
    """``request.getfixturevalue`` fetches tests/conftest.py's session-shared
    stock model/tokenizer on demand, instead of every ``ingredients`` request
    -- including the ``toygpt`` ones -- paying to resolve them, which would
    force a real GPT-2 load even for a run that never asks for the gpt2 param.

    ``model`` is a private deepcopy: :class:`~hydra.pci.PCI` patches it
    in place (see :func:`test_rank_agnostic_patch_is_applied_when_needed`),
    and the shared ``stock_gpt2`` fixture must stay unpatched for every other
    gpt2-marked module reusing it.
    """
    tokenizer = request.getfixturevalue("gpt2_tokenizer")
    model = copy.deepcopy(request.getfixturevalue("stock_gpt2"))
    star, prime = make_ioi_dataset(N=5, tokenizer=tokenizer, seed=42)
    # Row 0's IO token, repeated for every row: preserves this fixture's
    # pre-existing behavior exactly (this migration is plumbing only, not a
    # switch to genuinely per-row targets, which would change what every
    # test below measures, not just how target_tokens is shaped).
    target_tokens = [tokenizer.convert_ids_to_tokens([star.io_tokenIDs[0]])] * len(star.sentences)
    c_proj = "transformer.h.9.attn.c_proj"
    return Ingredients(
        model=model,
        tokenizer=tokenizer,
        i_s=list(star.sentences),
        i_n=list(prime.sentences),
        candidates=[f"{c_proj}:in:head9", f"{c_proj}:in:head0"],  # Name Mover 9.9, Backup Name Mover 9.0
        target_tokens=target_tokens,
        logits_site="lm_head:out:posEND",
        k=1,
        k_drop=2,
        base_site="transformer.h.0:in",
    )


@pytest.fixture(
    scope="module",
    params=[
        pytest.param("toygpt", id="toygpt"),
        pytest.param("gpt2", marks=[pytest.mark.gpt2, pytest.mark.xdist_group(name="gpt2")], id="gpt2"),
    ],
)
def ingredients(request: pytest.FixtureRequest) -> Ingredients:
    return _toygpt_ingredients() if request.param == "toygpt" else _gpt2_ingredients(request)


def _build_pci(ingredients: Ingredients, *, witnesses: list[str] | None = None, k_drop: int | None = None) -> PCI:
    return PCI(
        ingredients.model,
        ingredients.tokenizer,
        i_s=ingredients.i_s,
        i_n=ingredients.i_n,
        candidates=ingredients.candidates,
        target_tokens=ingredients.target_tokens,
        k=ingredients.k,
        k_drop=ingredients.k_drop if k_drop is None else k_drop,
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
    accidental near-tie where cand_grad is mathematically tiny -- order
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
    consecutive calls instead of resetting to the same state -- the
    mechanism hydra.estimands.mediation relies on to accumulate independent
    batches under a single seeded PCI without mutating pci.seed itself.
    Checked on raw RNG state rather than sample() output: with a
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
    several reseed=False calls -- the whole sequence must be reproducible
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

    # k_drop=0: the restricted pool is deliberately down to one witness, below
    # ingredients.k_drop -- this test checks pool restriction, not dropping.
    restricted = _build_pci(ingredients, witnesses=subset, k_drop=0)
    assert set(restricted.query.witnesses) == set(subset)


def test_rank_agnostic_patch_is_applied_when_needed(ingredients: Ingredients) -> None:
    model = ingredients.model
    if isinstance(model, ToyLM):
        pytest.skip("ToyLM's rank-agnostic patch is a registered no-op by design")
    _build_pci(ingredients)
    assert isinstance(model, GPT2LMHeadModel)
    assert type(model.transformer.h[0].attn).__name__ == "RankAgnosticGPT2Attention"


# ---------------------------------------------------------------------------
# witnesses= override: silent-drop vs. hard-empty-pool contract
# ---------------------------------------------------------------------------


def test_witnesses_override_silently_drops_unknown_names(ingredients: Ingredients) -> None:
    """A name outside the graph-reachable pool (typo, wrong site) cannot be
    manufactured into a witness -- per PCI's own docstring, it is dropped
    without an error, as long as at least one *valid* name survives to keep
    the pool non-empty."""
    full = _build_pci(ingredients)
    valid = full.query.witnesses[0]
    restricted = _build_pci(ingredients, witnesses=[valid, "not_a_real_site"], k_drop=0)
    assert restricted.query.witnesses == (valid,)


def test_witnesses_override_empty_list_means_no_witnesses(ingredients: Ingredients) -> None:
    """``witnesses=[]`` is a deliberate request for zero witnesses, unlike
    every other value that resolves the pool to empty (an unblocked pool
    with no downstream nodes, or an override naming only unknown sites) --
    those stay a hard error. This skips constructing a WitnessSampler
    entirely rather than routing through it with a fully-blocked pool."""
    restricted = _build_pci(ingredients, witnesses=[], k_drop=0)
    assert restricted.witness_sampler is None
    assert restricted.query.witnesses == ()

    result = restricted.sample(4)
    assert result.witness_indicators == {}


def test_witnesses_override_empty_tuple_means_no_witnesses(ingredients: Ingredients) -> None:
    """Same as ``witnesses=[]`` above, but via a tuple -- the emptiness check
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
        k=ingredients.k,
        k_drop=0,
        logits_site=ingredients.logits_site,
        witnesses=(),
        seed=0,
    )
    assert restricted.witness_sampler is None
    assert restricted.query.witnesses == ()


def test_witnesses_override_empty_list_requires_k_drop_zero(ingredients: Ingredients) -> None:
    """k_drop > 0 with witnesses=[] asks to drop witnesses that were just
    declared not to exist -- a contradiction, not a silently-ignored no-op."""
    with pytest.raises(ValueError, match="k_drop must be 0"):
        _build_pci(ingredients, witnesses=[], k_drop=1)


def test_witnesses_override_all_unknown_names_raises(ingredients: Ingredients) -> None:
    """Same as the empty-list case: if every name in the override is unknown,
    nothing survives to keep the pool non-empty."""
    with pytest.raises(ValueError, match="no possible witnesses"):
        _build_pci(ingredients, witnesses=["not_a_real_site"], k_drop=0)


# ---------------------------------------------------------------------------
# Promoted from docs/source/pci_prototype.ipynb's manual "sampling invariants"
# check: automated here so both model configs are covered on every run, not
# just whenever someone happens to execute the notebook by hand.
# ---------------------------------------------------------------------------


def test_mask_invariants_hold_across_many_worlds(pci: PCI) -> None:
    """No site is ever both an active witness and an active candidate in the
    same world, and every active witness is downstream of some active
    candidate -- the two structural guarantees PCI.sample()'s nested do()
    composition depends on."""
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
# Ground truth: does PCI's isolated-candidate measurement match an
# independent, hand-rolled intervention -- and, for the real IOI circuit,
# does it recover the literature's known head asymmetry?
# ---------------------------------------------------------------------------


def _isolated_candidate_target_logits(pci: PCI, site: str) -> torch.Tensor:
    """Patch only ``site`` (mask=1), every other candidate and every witness
    off (mask=0), and return the resulting target logits -- via PCI's real
    candidate/witness pool, not a hand-built query."""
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
    intervention exactly -- not just "some" plausible-looking output.
    """
    for site in pci.query.candidates:
        via_pci = _isolated_candidate_target_logits(pci, site)
        via_raw_patch = _raw_do_patch_target_logits(pci, site)
        torch.testing.assert_close(via_pci, via_raw_patch, atol=1e-3, rtol=1e-3)


def test_pci_recovers_the_known_ioi_head_asymmetry(pci: PCI, ingredients: Ingredients) -> None:
    """The real-world claim this whole example is built around (Wang et al.
    2022): isolated activation-patching the primary Name Mover Head (9.9)
    moves the IO-token logit more than patching its Backup Name Mover Head
    (9.0) -- the empirical reason one is called "primary" and the other
    "backup" in the first place. ``toygpt``'s two candidate heads carry no
    such literature-established asymmetry, so this only runs for ``gpt2``.
    """
    if isinstance(ingredients.model, ToyLM):
        pytest.skip("no literature-established head asymmetry for an arbitrary ToyLM circuit")

    primary, backup = pci.query.candidates
    # logits_site is not itself a candidate/witness here, so harvest() does
    # not pool its full-vocab value in clean() -- an independent forward
    # pass is the ground truth instead, same approach as
    # _raw_do_patch_target_logits above.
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
# shared target across all rows (a deliberate simplification -- see
# _gpt2_ingredients' docstring), so it can't catch a bug where target
# resolution silently uses the wrong row. These build target_tokens from
# each row's own, genuinely different IO name instead.
# ---------------------------------------------------------------------------


@pytest.mark.gpt2
@pytest.mark.xdist_group(name="gpt2")
def test_genuinely_different_per_row_targets_resolve_and_score_correctly(request: pytest.FixtureRequest) -> None:
    """PromptEncoder must build target_ids FROM real per-row-distinct target
    strings, not a value shared across the batch, and PCI.sample()'s
    target_logits must reflect each row's own token -- cross-checked against
    an independent manual gather straight off the returned logits."""
    tokenizer = request.getfixturevalue("gpt2_tokenizer")
    model = copy.deepcopy(request.getfixturevalue("stock_gpt2"))
    star, prime = make_ioi_dataset(N=6, tokenizer=tokenizer, seed=7)
    io_names_per_row = tokenizer.convert_ids_to_tokens(star.io_tokenIDs)
    assert len(set(io_names_per_row)) > 1, (
        "need genuinely different IO names across rows for this test to mean anything"
    )

    pci = PCI(
        model,
        tokenizer,
        i_s=list(star.sentences),
        i_n=list(prime.sentences),
        candidates=["transformer.h.9.attn.c_proj:in:head9"],
        target_tokens=[[name] for name in io_names_per_row],
        k=1,
        k_drop=2,
        logits_site="lm_head:out:posEND",
        seed=0,
    )
    result = pci.sample(3)

    resolved = pci.llm_sampler.target_ids.squeeze(1).tolist()
    assert resolved == list(star.io_tokenIDs), (
        f"PromptEncoder-resolved target_ids {resolved} do not match each row's real IO token id "
        f"{list(star.io_tokenIDs)}"
    )
    for row in range(len(star.sentences)):
        for w in range(3):
            expected = result.logits[w, row, star.io_tokenIDs[row]]
            actual = result.target_logits[w, row, 0]
            assert torch.equal(expected, actual), f"world {w} row {row}: target_logits mismatch"


@pytest.mark.gpt2
@pytest.mark.xdist_group(name="gpt2")
def test_batch_size_subsetting_keeps_each_row_with_its_own_target(request: pytest.FixtureRequest) -> None:
    """batch_size draws a random subset of pair rows; if target_ids indexing
    used the wrong axis, or the full pool's target_ids instead of the
    subsetted one, this would only surface when different rows carry
    genuinely different targets AND get reordered/dropped by subsetting."""
    tokenizer = request.getfixturevalue("gpt2_tokenizer")
    model = copy.deepcopy(request.getfixturevalue("stock_gpt2"))
    star, prime = make_ioi_dataset(N=8, tokenizer=tokenizer, seed=11)
    io_names_per_row = tokenizer.convert_ids_to_tokens(star.io_tokenIDs)

    pci = PCI(
        model,
        tokenizer,
        i_s=list(star.sentences),
        i_n=list(prime.sentences),
        candidates=["transformer.h.9.attn.c_proj:in:head9"],
        target_tokens=[[name] for name in io_names_per_row],
        k=1,
        k_drop=2,
        logits_site="lm_head:out:posEND",
        seed=0,
    )
    result = pci.sample(2, batch_size=4)
    assert result.pair_indices is not None
    assert len(result.pair_indices) == 4

    for local_row, global_row in enumerate(result.pair_indices):
        for w in range(2):
            expected = result.logits[w, local_row, star.io_tokenIDs[global_row]]
            actual = result.target_logits[w, local_row, 0]
            assert torch.equal(expected, actual), (
                f"world {w} local_row {local_row} (global row {global_row}): target_logits does not "
                "match that row's own IO token -- batch_size subsetting may be misaligning target_ids"
            )


# ---------------------------------------------------------------------------
# world_batch_size chunking: bounds peak memory, must never change what's
# computed. Exercised in depth on a dedicated toygpt-only PCI -- fast, and
# its 6-pair pool is chosen to divide evenly by every batch_size below --
# with a couple of light-touch checks at the end against the module's own
# dual-parametrized ``pci``/``ingredients`` fixtures to confirm the same
# machinery generalizes to a real model.
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def chunking_pci() -> PCI:
    return _build_pci(_toygpt_ingredients())


@pytest.mark.parametrize("world_batch_size", [1, 2, 3, 4, 7])
def test_world_batch_size_matches_an_unchunked_call_given_the_same_seed(
    chunking_pci: PCI, world_batch_size: int
) -> None:
    """world_batch_size only bounds peak memory -- it must never change WHICH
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
    """The chunking loop and the base="both" branch are orthogonal features
    -- combining them must still agree with running each base unchunked."""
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
    batch_size-sized slices, cycle through them -- a full pass (n_worlds ==
    n_pairs // batch_size chunks) must see every pair exactly once, not some
    pairs multiple times while others are skipped."""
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
    independently redraws a fresh random subset -- no coverage guarantee,
    but no divisibility requirement, and no reason two chunks' draws should
    ever coincide."""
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
    """Building a whole second PCI just for this check is unnecessary -- the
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
    """Naming the pairs is what lets a caller hold one prompt draw across
    several ``sample()`` calls -- a training step split over chunks, whose
    subsets must be compared on identical prompts to be compared at all."""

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
        pci = _build_pci(ingredients, witnesses=[], k_drop=0)
        pci.cand_sampler.logits.grad = None
        result = pci.sample(4, enable_grad=True)
        result.target_logits.sum().backward()
        grad = pci.cand_sampler.logits.grad
        assert grad is not None
        assert torch.isfinite(grad).all()
        assert grad.abs().max() > 1e-4

    def test_chunking_under_enable_grad_raises(self, pci: PCI) -> None:
        """Chunking cannot bound memory once a graph is retained, so it fails
        loudly instead of becoming a no-op."""
        with pytest.raises(ValueError, match="once per chunk"):
            pci.sample(4, world_batch_size=2, batch_size=1, enable_grad=True)

    def test_chunking_is_allowed_when_it_is_the_whole_draw(self, pci: PCI) -> None:
        result = pci.sample(4, world_batch_size=4, batch_size=1, enable_grad=True)
        assert result.target_logits.requires_grad

    def test_chunking_still_works_without_grad(self, pci: PCI) -> None:
        result = pci.sample(4, world_batch_size=2, batch_size=1)
        assert not result.target_logits.requires_grad

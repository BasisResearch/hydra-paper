"""Integration: graph discovery → CausalCandidateSampler/WitnessSampler → LLMSampler.

End-to-end test that:
1. Builds a causal graph for GPT-2 with head expansion.
2. Picks 20 head-level sites from different layers as a candidate pool.
3. Uses CausalCandidateSampler to draw per-world masks (different k-hot
   subsets per world).
4. Feeds those masks into LLMSampler.sample, which runs all worlds in one
   batched forward pass via BatchedAction.
5. Verifies that outputs actually differ across worlds (different site
   subsets → different logits).

A second section (``witness_*`` fixtures) chains WitnessSampler on top of a
smaller, late-layer candidate pool: one of the two candidates' module is
position-expanded via ``expand_positions``, so the pipeline is exercised with
a ``:posEND``-refined site as well as plain head sites. The pool is
deliberately small (a few late-layer candidates, not the 20-site spread pool
above): witness pools grow with how much a candidate reaches downstream, and
early-layer candidates in GPT-2's dense connectivity reach most of the graph,
which would make every witness test slow for no added coverage.

Chirho silently ignores interventions on sites that don't exist in the
model trace, so we explicitly check that logits differ: a silent no-op
would leave them identical.
"""

import networkx as nx
import pyro
import pyro.poutine as poutine
import pytest
import torch

from hydra.datasets.ioi_dataset import make_ioi_dataset
from hydra.graph import build_causal_graph, candidate_witnesses, drop_sink_nodes, expand_positions, node_to_site
from hydra.samplers.candidates import CausalCandidateSampler
from hydra.samplers.witnesses import WitnessSampler
from tests.samplers._support import build_llm_sampler, make_query

pytestmark = [pytest.mark.gpt2, pytest.mark.xdist_group(name="gpt2")]

K_CANDIDATES = 20  # pool size drawn from the graph
K_SELECT = 2  # how many the sampler picks per world
N_WORLDS = 4  # counterfactual worlds to run
BASE_SITE = "transformer.h.0:in"
LOGITS_SITE = "lm_head:out:posEND"

WITNESS_LAYERS = (9, 10, 11)  # late layers only, to keep the downstream witness pool small

COMPOSITION_K_VALUES = (1, 2)  # of len(WITNESS_LAYERS) == 3 candidates
COMPOSITION_L_FRACTIONS = (0.0, 0.5, 1.0)  # witness_k as a fraction of the full witness pool, mode="drop"
COMPOSITION_N_WORLDS = (1, 4)  # trivial single world, and a batched draw

# tokenizer/model come from tests/samplers/conftest.py: identical fixtures,
# no need to redefine them here.


@pytest.fixture(scope="module")
def datasets(tokenizer):
    return make_ioi_dataset(N=5, tokenizer=tokenizer, seed=0)


@pytest.fixture(scope="module")
def graph(model, datasets):
    clean, _ = datasets
    return build_causal_graph(model, clean.toks[:1], expand_heads=True)


@pytest.fixture(scope="module")
def candidate_sites(graph):
    """Pick K_CANDIDATES head sites spread across layers.

    Takes one c_attn:out and one c_proj:in head per layer so that deeper
    sites have shallower ancestors in the pool, which the upstream-unchanged
    test needs.
    """
    head_nodes = [n for n, d in graph.nodes(data=True) if d.get("kind") == "head"]
    seen: set[tuple[str, str]] = set()
    spread: list[str] = []
    for node in sorted(head_nodes):
        layer = node.split(".")[2]
        proj = "c_proj" if "c_proj" in node else "c_attn"
        key = (layer, proj)
        if key not in seen:
            spread.append(node)
            seen.add(key)
        if len(spread) >= K_CANDIDATES:
            break
    assert len(spread) >= K_CANDIDATES, f"need {K_CANDIDATES} head nodes across layers, got {len(spread)}"
    return spread[:K_CANDIDATES]


@pytest.fixture(scope="module")
def query(datasets, candidate_sites):
    """The graph-discovered pool plus the prompt-context site, paired prompts."""
    return make_query(datasets, candidates=[*candidate_sites, BASE_SITE])


@pytest.fixture(scope="module")
def sampler(model, tokenizer, datasets, query):
    """LLMSampler wired to all candidate sites, harvested and ready."""
    return build_llm_sampler(model, tokenizer, datasets, query, LOGITS_SITE)


def _with_context_off(masks, n_worlds):
    """masks, plus the prompt-context site held factual.

    ``sample`` wants one mask per query site; composing them here is the
    point of that signature: the learned pool and the context site are on
    different schedules.

    The context site stays off deliberately. Swapping the layer-0 residual
    stream replays the whole alternative prompt, so every downstream site
    already carries the alternative's activations and patching one *to* that
    value changes nothing: all worlds collapse to identical logits and the
    gradient vanishes. Activation patching needs the factual context.
    """
    return {**masks, BASE_SITE: torch.zeros(n_worlds)}


def _masks_for(cand_sampler, n_worlds):
    """k-hot masks over the learned pool, with the prompt context held factual."""
    return _with_context_off(dict(cand_sampler.sample(n_worlds)), n_worlds)


def test_graph_sites_exist_in_llmsampler_trace(sampler, candidate_sites, datasets):
    """Every graph-discovered candidate site must appear in the LLMSampler's
    pyro trace (i.e. the site names are real, not silently ignored)."""
    clean, _ = datasets
    enc_s = {"input_ids": clean.toks[:1], "attention_mask": torch.ones_like(clean.toks[:1])}

    with poutine.trace() as tr:
        sampler.pm(**enc_s)

    traced = set(tr.trace.nodes)
    missing = [s for s in candidate_sites if s not in traced]
    assert not missing, f"sites not in trace: {missing}"


def test_candidate_sampler_into_llmsampler(sampler, candidate_sites):
    """CausalCandidateSampler draws per-world masks → LLMSampler runs them
    via sample → different worlds get different site subsets → logits
    differ across worlds."""
    cand_sampler = CausalCandidateSampler(candidate_sites, k=K_SELECT)
    masks = _masks_for(cand_sampler, N_WORLDS)

    # each world should have exactly K_SELECT of the pooled sites active
    stacked = torch.stack([masks[site] for site in candidate_sites], dim=1)
    assert (stacked.sum(dim=1) == K_SELECT).all()

    result = sampler.sample(masks)
    assert result.n_worlds == N_WORLDS
    assert result.batch_size == sampler.n_pairs

    # at least one pair of worlds should have different logits
    any_differ = any(
        not torch.allclose(result.logits[i], result.logits[j], atol=1e-4)
        for i in range(N_WORLDS)
        for j in range(i + 1, N_WORLDS)
    )
    assert any_differ, (
        "all worlds produced identical logits despite different site subsets — interventions may be silently ignored"
    )


def test_select_sites_output_feeds_candidate_sampler_end_to_end(sampler, graph, candidate_sites):
    """select_sites's output needs no adapter to reach CausalCandidateSampler /
    LLMSampler.sample: same assertions as test_candidate_sampler_into_llmsampler,
    with select_sites as the pool source.

    Seeded: the overlap between select_sites's output and candidate_sites is
    small enough (a handful of c_proj heads) that an unseeded draw has a
    real (single-digit percent) chance of landing all N_WORLDS draws on the
    same subset by chance, which would fail this test for a reason that has
    nothing to do with select_sites's output reaching the trace. See
    test_gradient_reaches_candidate_logits_through_sample below for the same
    convention.
    """
    from hydra.graph import select_sites

    pyro.set_rng_seed(0)
    pool = select_sites(graph, "c_proj", at=list(range(3)))
    assert len(pool) >= K_SELECT, f"need at least {K_SELECT} c_proj heads in layers 0-2, got {len(pool)}"
    # sampler is chirhoized for `candidate_sites` (K_CANDIDATES spread pool, see
    # the `candidate_sites` fixture). Restrict select_sites's output to sites
    # that pool actually harvested, so this doesn't need a second LLMSampler.
    pool = [site for site in pool if site in candidate_sites]
    assert len(pool) >= K_SELECT, "no overlap between select_sites's output and the harvested candidate_sites pool"

    cand_sampler = CausalCandidateSampler(pool, k=K_SELECT)
    pool_masks = dict(cand_sampler.sample(N_WORLDS))

    # sample() requires masks for every site in query.candidates. Initialize
    # all of the harvested pool to zero, then overlay select_sites's subset.
    masks = _with_context_off({site: torch.zeros(N_WORLDS) for site in candidate_sites}, N_WORLDS)
    masks.update(pool_masks)

    result = sampler.sample(masks)
    any_differ = any(
        not torch.allclose(result.logits[i], result.logits[j], atol=1e-4)
        for i in range(N_WORLDS)
        for j in range(i + 1, N_WORLDS)
    )
    assert any_differ, "all worlds produced identical logits — select_sites's output may not be reaching the trace"


def test_gradient_reaches_candidate_logits_through_sample(sampler, candidate_sites):
    """The point of a *learnable* candidate sampler: a loss on the counterfactual
    logits has to reach ``CausalCandidateSampler.logits``.

    Without this, the sampler is an expensive random subset generator. The other
    tests in this file all pass with a fully detached mask, because they only
    assert shapes, k-hot counts and that worlds differ.

    Uses ``torch.autograd.grad`` rather than ``.backward()`` so the module-scoped
    GPT-2 fixture does not accumulate ``.grad`` for later tests.

    Seeded: which subset gets drawn decides which sites' activations the loss
    actually moves through, so an unseeded draw makes the gradient's magnitude
    vary run to run.
    """
    pyro.set_rng_seed(0)
    cand_sampler = CausalCandidateSampler(candidate_sites, k=K_SELECT)
    masks = _masks_for(cand_sampler, N_WORLDS)

    result = sampler.sample(masks)
    loss = result.target_logits.sum()

    (grad,) = torch.autograd.grad(loss, cand_sampler.logits, allow_unused=True)
    assert grad is not None, (
        "no gradient path from the counterfactual logits back to the candidate "
        "sampler's logits — the selection mask is detached somewhere"
    )
    assert (grad != 0).any(), "gradient reached the logits but is identically zero"


def test_upstream_unchanged_by_intervention(sampler, candidate_sites, graph):
    """Across multiple worlds, CausalCandidateSampler-selected sites must not
    have their ancestors also selected. The intervened sites must have
    different factual vs alternative activations."""
    # use CausalCandidateSampler with k=1 across N_WORLDS
    cand_sampler = CausalCandidateSampler(candidate_sites, k=1)
    masks = _masks_for(cand_sampler, N_WORLDS)

    result = sampler.sample(masks)
    assert result.n_worlds == N_WORLDS

    clean_vals = sampler.clean()
    alt_vals = sampler.alternative()

    for w in range(N_WORLDS):
        # find which pooled site was selected in this world
        selected = [site for site in candidate_sites if masks[site][w].item() > 0.5]
        assert len(selected) == 1
        target_site = selected[0]

        # The pairing fixes which alternative each row gets, so the factual and
        # alternative activations are compared row-for-row.
        assert not torch.equal(clean_vals[target_site], alt_vals[target_site]), (
            f"world {w}: factual and alternative activations identical at {target_site} — no real intervention possible"
        )

        # ancestors of the selected site must not also be selected
        ancestors = nx.ancestors(graph, target_site)
        for site in candidate_sites:
            if site in ancestors and masks[site][w].item() > 0.5:
                pytest.fail(f"world {w}: upstream site {site} is also selected alongside {target_site}")


# ---------------------------------------------------------------------------
# WitnessSampler chained on top of CausalCandidateSampler
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def raw_witness_candidates(graph):
    """One c_proj:in head from each of WITNESS_LAYERS, on the unexpanded graph."""
    head_nodes = [n for n, d in graph.nodes(data=True) if d.get("kind") == "head"]
    by_layer: dict[int, list[str]] = {}
    for node in sorted(head_nodes):
        if "c_proj" not in node:
            continue
        by_layer.setdefault(int(node.split(".")[2]), []).append(node)
    return [sorted(by_layer[layer])[0] for layer in WITNESS_LAYERS]


@pytest.fixture(scope="module")
def witness_pos_graph(graph, raw_witness_candidates, datasets):
    """graph, with its sink (lm_head, the model's one readout) dropped and the
    deepest witness-candidate's module position-expanded at END.

    Every late-layer candidate here reaches the readout, so without dropping
    it first, lm_head would itself be eligible and sometimes get selected as
    a witness, freezing the model's only output to clean regardless of
    which candidate is active, exactly the pitfall WitnessSampler's docstring
    warns about.

    expand_positions refines the whole subtree reachable from the requested
    module. See the module docstring for why the pool stays small: all
    WITNESS_LAYERS candidates are late layers.
    """
    clean, _ = datasets
    pruned = drop_sink_nodes(graph)
    deepest = max(raw_witness_candidates, key=lambda n: int(n.split(".")[2]))
    module_site = deepest.rsplit(":head", 1)[0]
    end = clean.toks[:1].shape[1] - 1
    return expand_positions(pruned, split_positions={module_site: {"END": end}})


@pytest.fixture(scope="module")
def witness_candidate_names(witness_pos_graph, raw_witness_candidates):
    """raw_witness_candidates, renamed to their :posEND refinement wherever
    expand_positions swept them into the position-expanded graph."""
    return [c if c in witness_pos_graph else f"{c}:posEND" for c in raw_witness_candidates]


@pytest.fixture(scope="module")
def witness_pool_size(witness_pos_graph, witness_candidate_names):
    """Size of the full witness pool (union of every candidate's downstream
    reach): an upper bound on any single world's eligible count, so a
    witness_k equal to this always forces the rescue everywhere under mode="drop"."""
    pool = set().union(*candidate_witnesses(witness_pos_graph, witness_candidate_names).values())
    return len(pool)


@pytest.fixture(scope="module")
def witness_sampler_obj(witness_pos_graph, witness_candidate_names, witness_pool_size):
    """WitnessSampler over witness_candidate_names, with witness_k sized to leave
    only a handful of witnesses active per world (mode="drop" counts exclusions,
    not inclusions; see hydra/samplers/witnesses.py)."""
    witness_k = max(witness_pool_size - 5, 0)
    return WitnessSampler(graph=witness_pos_graph, candidate_names=witness_candidate_names, k=witness_k, mode="drop")


@pytest.fixture(scope="module")
def witness_site_for_node(witness_pos_graph, witness_sampler_obj):
    """{witness node name: pyro site name}, for building witness masks by site.

    node_to_site already returns a head/position node unchanged and only adds
    the ':in'/':out' suffix for a plain module node, so no extra kind check
    is needed here."""
    return {w: node_to_site(witness_pos_graph, w, hook="out") for w in witness_sampler_obj.witness_names}


@pytest.fixture(scope="module")
def witness_sites(witness_site_for_node):
    """witness_site_for_node's values, as a plain list."""
    return list(witness_site_for_node.values())


@pytest.fixture(scope="module")
def witness_query(datasets, witness_candidate_names, witness_sites):
    """The witness-test candidate pool (plus the held-factual prompt context)
    as candidates, the graph-discovered pool as witnesses.

    The two pools may overlap by site name: WitnessSampler's pool is every
    candidate's raw downstream set, which routinely includes *other*
    candidates (a candidate can be downstream of another one). Query allows
    that: which role such a site plays in a given world is a per-row choice
    made by the candidate/witness masks (WitnessSampler's own self-exclusion
    already zeroes a site's witness mask on rows where it is itself the
    active candidate), not something Query itself needs to resolve.
    """
    return make_query(datasets, candidates=[*witness_candidate_names, BASE_SITE], witnesses=witness_sites)


@pytest.fixture(scope="module")
def witness_llm_sampler(model, tokenizer, datasets, witness_query):
    """A second, smaller LLMSampler wired to the witness-test candidate/witness
    pool (separate from `sampler`'s 20-candidate pool: different site set,
    different graph variant)."""
    return build_llm_sampler(model, tokenizer, datasets, witness_query, LOGITS_SITE)


def _draw_masks(witness_candidate_names, witness_sampler_obj, witness_site_for_node, n, seed=1):
    """CausalCandidateSampler -> WitnessSampler -> (candidate_masks,
    witness_masks) as two separate {site: mask} dicts, ready for sample.
    Context site held factual, same rationale as _with_context_off above.

    seed=1, not 0: with only a few candidates in this pool and untrained
    (all-zero) logits, seed 0 happens to draw the same candidate on every one
    of the N_WORLDS rows, which would make the "worlds differ" test vacuous
    through no fault of the implementation. Unlike the pre-dataclass version
    of this test, nothing here randomly toggles the context site as a
    fallback source of variation, so the candidate/witness draw itself has to
    vary.
    """
    pyro.set_rng_seed(seed)
    cand_sampler = CausalCandidateSampler(witness_candidate_names, k=1)
    candidate_masks = dict(cand_sampler.sample(n))
    witness_masks_by_node = witness_sampler_obj.sample(candidate_masks)
    witness_masks = {witness_site_for_node[node]: mask for node, mask in witness_masks_by_node.items()}
    candidate_masks = _with_context_off(candidate_masks, n)
    return cand_sampler, candidate_masks, witness_masks


def test_witness_sites_exist_in_llmsampler_trace(witness_llm_sampler, witness_sites, datasets):
    """Every graph-discovered witness site must appear in the LLMSampler's pyro
    trace, including the position-refined ones. Otherwise chirho would
    silently ignore interventions on them."""
    clean, _ = datasets
    enc_s = {"input_ids": clean.toks[:1], "attention_mask": torch.ones_like(clean.toks[:1])}
    with poutine.trace() as tr:
        witness_llm_sampler.pm(**enc_s)
    traced = set(tr.trace.nodes)
    missing = [s for s in witness_sites if s not in traced]
    assert not missing, f"witness sites not in trace: {missing}"


def test_position_refined_witness_is_reachable_and_present(witness_sites):
    """The position-expansion must reach the witness pool as well as the
    candidate pool, or the positional-site plumbing goes untested."""
    pos_witnesses = [s for s in witness_sites if ":pos" in s]
    assert pos_witnesses, "expected at least one position-refined witness site, got none"


def test_candidate_and_witness_sampler_into_llmsampler(
    witness_llm_sampler, witness_candidate_names, witness_sampler_obj, witness_site_for_node
):
    """CausalCandidateSampler + WitnessSampler draw per-world masks ->
    LLMSampler runs them via sample(witness_masks=...) -> different worlds
    get different candidate/witness activity -> logits differ."""
    _, candidate_masks, witness_masks = _draw_masks(
        witness_candidate_names, witness_sampler_obj, witness_site_for_node, N_WORLDS
    )

    result = witness_llm_sampler.sample(candidate_masks, witness_masks=witness_masks)
    assert result.n_worlds == N_WORLDS

    any_differ = any(
        not torch.allclose(result.logits[i], result.logits[j], atol=1e-4)
        for i in range(N_WORLDS)
        for j in range(i + 1, N_WORLDS)
    )
    assert any_differ, "all worlds produced identical logits despite different candidate/witness activity"


def test_gradient_reaches_both_candidate_and_witness_logits(
    witness_llm_sampler, witness_candidate_names, witness_sampler_obj, witness_site_for_node
):
    """The point of chaining a *learnable* witness sampler onto a *learnable*
    candidate sampler: a loss on the counterfactual logits must reach both
    CausalCandidateSampler.logits and WitnessSampler.logits.

    Uses torch.autograd.grad (not .backward()) so the module-scoped GPT-2
    fixture does not accumulate .grad for later tests.
    """
    cand_sampler, candidate_masks, witness_masks = _draw_masks(
        witness_candidate_names, witness_sampler_obj, witness_site_for_node, N_WORLDS
    )

    result = witness_llm_sampler.sample(candidate_masks, witness_masks=witness_masks)
    loss = result.target_logits.sum()

    (candidate_grad,) = torch.autograd.grad(loss, cand_sampler.logits, retain_graph=True, allow_unused=True)
    assert candidate_grad is not None, "no gradient path back to the candidate sampler's logits"
    assert (candidate_grad != 0).any(), "gradient reached the candidate logits but is identically zero"

    (witness_grad,) = torch.autograd.grad(loss, witness_sampler_obj.logits, allow_unused=True)
    assert witness_grad is not None, "no gradient path back to the witness sampler's logits"
    assert (witness_grad != 0).any(), "gradient reached the witness logits but is identically zero"


# ---------------------------------------------------------------------------
# Composition invariants across (k, witness_k, n): structural contract between
# CausalCandidateSampler and WitnessSampler. (Whether LLMSampler.sample
# actually *realizes* those masks at the traced sites, a selected witness
# reading back as its clean activation and a selected candidate as its
# alternative, is proven separately by tests/samplers/test_llm.py's
# sample(..., trace=True) + site_value() checks. This file verifies mask
# correctness at the CausalCandidateSampler/WitnessSampler level, without
# repeating that per (k, witness_k, n) combination here.)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n", COMPOSITION_N_WORLDS)
@pytest.mark.parametrize("k", COMPOSITION_K_VALUES)
@pytest.mark.parametrize("l_fraction", COMPOSITION_L_FRACTIONS)
def test_candidate_witness_composition(
    l_fraction,
    k,
    n,
    witness_pos_graph,
    witness_candidate_names,
    witness_pool_size,
):
    """For every (k, witness_k, n) combination: exactly k candidates active per
    world; witness survivor counts match eligible-minus-witness_k with the
    rescue floor of 1 (mode="drop"); and every active witness is downstream
    of an active candidate in that same world.

    l_fraction=0.0 exercises the no-drop boundary (every eligible witness
    survives); l_fraction=1.0 sets witness_k to the full pool size, forcing the
    rescue in every world regardless of k. n=1 is the trivial single-world
    case; n=4 is a real batched draw.
    """
    witness_k = round(witness_pool_size * l_fraction)
    pyro.set_rng_seed(0)
    cand_sampler = CausalCandidateSampler(witness_candidate_names, k=k)
    ws = WitnessSampler(graph=witness_pos_graph, candidate_names=witness_candidate_names, k=witness_k, mode="drop")

    candidate_masks = cand_sampler.sample(n)

    with poutine.trace() as tr:
        witness_masks_by_node = ws.sample(candidate_masks)
    eligible = tr.trace.nodes[f"{ws.name}_eligible"]["value"]  # (n, len(ws.witness_names))

    # exactly k candidates active in every world
    stacked_candidates = torch.stack([candidate_masks[c] for c in witness_candidate_names], dim=1)
    assert (stacked_candidates.sum(dim=1) == k).all(), f"not exactly {k} candidates active in some world"

    # survivor counts match eligible - witness_k, with the rescue floor of 1
    eligible_counts = eligible.sum(dim=-1)
    survivor_counts = torch.stack([witness_masks_by_node[w] for w in ws.witness_names], dim=-1).sum(dim=-1)
    expected_counts = torch.where(
        eligible_counts > witness_k,
        eligible_counts - witness_k,
        torch.where(eligible_counts > 0, torch.ones_like(eligible_counts), torch.zeros_like(eligible_counts)),
    )
    assert torch.equal(survivor_counts, expected_counts), (
        f"survivor counts {survivor_counts.tolist()} don't match eligible-witness_k "
        f"(with rescue) {expected_counts.tolist()}"
    )

    # every active witness is downstream of an active candidate, within its own world
    for w in range(n):
        active_candidates = [c for c in witness_candidate_names if candidate_masks[c][w].item() > 0.5]
        downstream_of_active = set().union(*(nx.descendants(witness_pos_graph, c) for c in active_candidates))
        active_witnesses = [node for node, mask in witness_masks_by_node.items() if mask[w].item() > 0.5]
        for wit in active_witnesses:
            assert wit in downstream_of_active, (
                f"world {w}: active witness {wit} is not downstream of any active candidate {active_candidates}"
            )

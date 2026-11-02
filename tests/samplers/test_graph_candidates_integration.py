"""Graph discovery feeding CausalCandidateSampler, WitnessSampler and LLMSampler, on GPT-2.

The first section takes 20 head sites across layers of a head-expanded graph,
draws per-world k-hot masks with CausalCandidateSampler, and runs all worlds in
one batched LLMSampler.sample call.

The second section (``witness_*`` fixtures) chains WitnessSampler on a pool of
three late-layer candidates, one of them position-expanded to ``:posEND``.
Early-layer candidates reach most of GPT-2's graph, so their witness pools
would make every witness test slow.

Chirho silently ignores interventions on sites missing from the trace, so the
tests check that logits differ across worlds.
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

# tokenizer and model come from tests/samplers/conftest.py.


@pytest.fixture(scope="module")
def datasets(tokenizer):
    return make_ioi_dataset(N=5, tokenizer=tokenizer, seed=0)


@pytest.fixture(scope="module")
def graph(model, datasets):
    clean, _ = datasets
    return build_causal_graph(model, clean.toks[:1], expand_heads=True)


@pytest.fixture(scope="module")
def candidate_sites(graph):
    """K_CANDIDATES head sites spread across layers.

    One c_attn:out and one c_proj:in head per layer, so deeper sites have
    shallower ancestors in the pool, as the upstream-unchanged test needs.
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
    """A harvested LLMSampler over every candidate site."""
    return build_llm_sampler(model, tokenizer, datasets, query, LOGITS_SITE)


def _with_context_off(masks, n_worlds):
    """``masks`` plus the prompt-context site held factual.

    Swapping the layer-0 residual stream replays the whole alternative prompt,
    so patching a downstream site to its alternative value would change
    nothing: every world would give the same logits and the gradient would vanish.
    """
    return {**masks, BASE_SITE: torch.zeros(n_worlds)}


def _masks_for(cand_sampler, n_worlds):
    """k-hot masks over the learned pool, with the prompt context held factual."""
    return _with_context_off(dict(cand_sampler.sample(n_worlds)), n_worlds)


def test_graph_sites_exist_in_llmsampler_trace(sampler, candidate_sites, datasets):
    clean, _ = datasets
    enc_s = {"input_ids": clean.toks[:1], "attention_mask": torch.ones_like(clean.toks[:1])}

    with poutine.trace() as tr:
        sampler.pm(**enc_s)

    traced = set(tr.trace.nodes)
    missing = [s for s in candidate_sites if s not in traced]
    assert not missing, f"sites not in trace: {missing}"


def test_candidate_sampler_into_llmsampler(sampler, candidate_sites):
    cand_sampler = CausalCandidateSampler(candidate_sites, k=K_SELECT)
    masks = _masks_for(cand_sampler, N_WORLDS)

    stacked = torch.stack([masks[site] for site in candidate_sites], dim=1)
    assert (stacked.sum(dim=1) == K_SELECT).all()

    result = sampler.sample(masks)
    assert result.n_worlds == N_WORLDS
    assert result.batch_size == sampler.n_pairs

    any_differ = any(
        not torch.allclose(result.logits[i], result.logits[j], atol=1e-4)
        for i in range(N_WORLDS)
        for j in range(i + 1, N_WORLDS)
    )
    assert any_differ, (
        "all worlds produced identical logits despite different site subsets — interventions may be silently ignored"
    )


def test_select_sites_output_feeds_candidate_sampler_end_to_end(sampler, graph, candidate_sites):
    """select_sites's output reaches CausalCandidateSampler and LLMSampler.sample with no adapter.

    Seeded: the overlap with candidate_sites is a handful of c_proj heads, so
    an unseeded run has a single-digit percent chance of drawing the same
    subset in all N_WORLDS worlds.
    """
    from hydra.graph import select_sites

    pyro.set_rng_seed(0)
    pool = select_sites(graph, "c_proj", at=list(range(3)))
    assert len(pool) >= K_SELECT, f"need at least {K_SELECT} c_proj heads in layers 0-2, got {len(pool)}"
    # Keep only sites `sampler` harvested, so no second LLMSampler is needed.
    pool = [site for site in pool if site in candidate_sites]
    assert len(pool) >= K_SELECT, "no overlap between select_sites's output and the harvested candidate_sites pool"

    cand_sampler = CausalCandidateSampler(pool, k=K_SELECT)
    pool_masks = dict(cand_sampler.sample(N_WORLDS))

    # sample() needs a mask for every site in query.candidates.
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
    """The other tests here pass with a detached mask, since they check only
    shapes, k-hot counts and differing worlds.

    ``torch.autograd.grad`` keeps ``.grad`` off the module-scoped GPT-2 fixture.
    Seeded because the drawn subset decides which activations the loss depends
    on, and with it the gradient's magnitude.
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
    """Selected sites must not have selected ancestors, and each intervened
    site's factual and alternative activations must differ."""
    cand_sampler = CausalCandidateSampler(candidate_sites, k=1)
    masks = _masks_for(cand_sampler, N_WORLDS)

    result = sampler.sample(masks)
    assert result.n_worlds == N_WORLDS

    clean_vals = sampler.clean()
    alt_vals = sampler.alternative()

    for w in range(N_WORLDS):
        selected = [site for site in candidate_sites if masks[site][w].item() > 0.5]
        assert len(selected) == 1
        target_site = selected[0]

        # The pairing fixes each row's alternative, so activations compare row for row.
        assert not torch.equal(clean_vals[target_site], alt_vals[target_site]), (
            f"world {w}: factual and alternative activations identical at {target_site} — no real intervention possible"
        )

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
    """``graph`` with its sink (lm_head) dropped and the deepest witness
    candidate's module position-expanded at END.

    Every candidate here reaches the readout, so lm_head would otherwise be an
    eligible witness and could freeze the model's only output to clean.
    expand_positions refines the whole subtree reachable from that module.
    """
    clean, _ = datasets
    pruned = drop_sink_nodes(graph)
    deepest = max(raw_witness_candidates, key=lambda n: int(n.split(".")[2]))
    module_site = deepest.rsplit(":head", 1)[0]
    end = clean.toks[:1].shape[1] - 1
    return expand_positions(pruned, split_positions={module_site: {"END": end}})


@pytest.fixture(scope="module")
def witness_candidate_names(witness_pos_graph, raw_witness_candidates):
    """raw_witness_candidates, renamed to ``:posEND`` where expand_positions refined them."""
    return [c if c in witness_pos_graph else f"{c}:posEND" for c in raw_witness_candidates]


@pytest.fixture(scope="module")
def witness_pool_size(witness_pos_graph, witness_candidate_names):
    """Size of the union of every candidate's downstream reach. No world has more
    eligible witnesses, so witness_k equal to this forces the rescue everywhere
    under mode="drop"."""
    pool = set().union(*candidate_witnesses(witness_pos_graph, witness_candidate_names).values())
    return len(pool)


@pytest.fixture(scope="module")
def witness_sampler_obj(witness_pos_graph, witness_candidate_names, witness_pool_size):
    """WitnessSampler with witness_k set to leave a handful of witnesses active
    per world; mode="drop" counts exclusions."""
    witness_k = max(witness_pool_size - 5, 0)
    return WitnessSampler(graph=witness_pos_graph, candidate_names=witness_candidate_names, k=witness_k, mode="drop")


@pytest.fixture(scope="module")
def witness_site_for_node(witness_pos_graph, witness_sampler_obj):
    """{witness node name: pyro site name}."""
    return {w: node_to_site(witness_pos_graph, w, hook="out") for w in witness_sampler_obj.witness_names}


@pytest.fixture(scope="module")
def witness_sites(witness_site_for_node):
    return list(witness_site_for_node.values())


@pytest.fixture(scope="module")
def witness_query(datasets, witness_candidate_names, witness_sites):
    """Witness-test candidates plus the factual prompt context, with the
    graph-discovered pool as witnesses.

    The two pools can share sites, since a candidate can be downstream of
    another. The masks pick each shared site's role per row; WitnessSampler
    zeroes a site's witness mask on rows where it is the active candidate.
    """
    return make_query(datasets, candidates=[*witness_candidate_names, BASE_SITE], witnesses=witness_sites)


@pytest.fixture(scope="module")
def witness_llm_sampler(model, tokenizer, datasets, witness_query):
    """A second LLMSampler for the witness-test pool, on a different site set and graph variant."""
    return build_llm_sampler(model, tokenizer, datasets, witness_query, LOGITS_SITE)


def _draw_masks(witness_candidate_names, witness_sampler_obj, witness_site_for_node, n, seed=1):
    """Candidate masks, then witness masks drawn from them, as two {site: mask}
    dicts, with the context site held factual.

    seed=1 because with three candidates and all-zero logits, seed 0 draws the
    same candidate in all N_WORLDS rows, which makes the worlds-differ test vacuous.
    """
    pyro.set_rng_seed(seed)
    cand_sampler = CausalCandidateSampler(witness_candidate_names, k=1)
    candidate_masks = dict(cand_sampler.sample(n))
    witness_masks_by_node = witness_sampler_obj.sample(candidate_masks)
    witness_masks = {witness_site_for_node[node]: mask for node, mask in witness_masks_by_node.items()}
    candidate_masks = _with_context_off(candidate_masks, n)
    return cand_sampler, candidate_masks, witness_masks


def test_witness_sites_exist_in_llmsampler_trace(witness_llm_sampler, witness_sites, datasets):
    """Includes the position-refined sites."""
    clean, _ = datasets
    enc_s = {"input_ids": clean.toks[:1], "attention_mask": torch.ones_like(clean.toks[:1])}
    with poutine.trace() as tr:
        witness_llm_sampler.pm(**enc_s)
    traced = set(tr.trace.nodes)
    missing = [s for s in witness_sites if s not in traced]
    assert not missing, f"witness sites not in trace: {missing}"


def test_position_refined_witness_is_reachable_and_present(witness_sites):
    """Without a position-refined witness the positional-site path goes untested."""
    pos_witnesses = [s for s in witness_sites if ":pos" in s]
    assert pos_witnesses, "expected at least one position-refined witness site, got none"


def test_candidate_and_witness_sampler_into_llmsampler(
    witness_llm_sampler, witness_candidate_names, witness_sampler_obj, witness_site_for_node
):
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
    """``torch.autograd.grad`` keeps ``.grad`` off the module-scoped GPT-2 fixture."""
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
# Mask invariants of CausalCandidateSampler and WitnessSampler across
# (k, witness_k, n). test_llm.py's sample(..., trace=True) and site_value()
# checks cover LLMSampler applying the masks at the traced sites.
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
    """Per world: exactly k active candidates, eligible minus witness_k surviving
    witnesses with a rescue floor of 1 (mode="drop"), and every active witness
    downstream of an active candidate.

    l_fraction=0.0 drops nothing; l_fraction=1.0 forces the rescue in every
    world. n=1 is a single world, n=4 a batched draw.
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

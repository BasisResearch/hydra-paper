"""Adversarial coverage for sv-memory-management's harvest()/WitnessSampler fixes.

The unit-level suite (tests/samplers/test_llm.py, tests/samplers/test_witnesses.py)
proves narrow, isolated properties: one clone's storage size, one gradient
bit-identity check, one weakref dying. None of it exercises memory behavior
across a realistic repeated-usage pattern (build/harvest/sample/discard, many
times), or checks that the independent fixes (no_grad+clone harvest, bool
witness buffers, cloned witness masks, logits_site dual-role caching) hold
together correctly in one real run.
"""

import copy
import gc

import psutil
import pytest
import torch

from hydra.datasets.ioi_dataset import make_ioi_dataset
from hydra.graph import build_causal_graph, candidate_witnesses, drop_sink_nodes, node_to_site
from hydra.pci import PCI
from hydra.samplers.candidates import CausalCandidateSampler
from hydra.samplers.llm import LLMSampler
from hydra.samplers.prompts import PromptEncoder
from hydra.samplers.witnesses import WitnessSampler
from hydra.utils.heads import resolve_rank_agnostic
from hydra.utils.io import Query

process = psutil.Process()


def _rss_mb() -> float:
    gc.collect()
    return process.memory_info().rss / 1e6


@pytest.mark.gpt2
@pytest.mark.xdist_group(name="gpt2")
def test_repeated_pci_construct_harvest_sample_does_not_grow_unboundedly(
    request: pytest.FixtureRequest,
) -> None:
    """A realistic loop: build a fresh PCI, harvest, sample, discard, repeat.
    If any harvested tensor from iteration k survives into k+1 (a residual
    view-alias, a module-level dict entry that never clears, a class-level
    cache), RSS should climb roughly linearly with iteration count. A flat
    profile after the first couple of (warmup/allocator-fragmentation)
    iterations is the real bar."""
    tokenizer = request.getfixturevalue("gpt2_tokenizer")
    base_model = request.getfixturevalue("stock_gpt2")

    rss_after_each: list[float] = []
    n_iters = 8
    for i in range(n_iters):
        clean, alternative = make_ioi_dataset(N=10, tokenizer=tokenizer, seed=i)
        model = copy.deepcopy(base_model)
        pci = PCI(
            model,
            tokenizer,
            i_s=list(clean.sentences),
            i_n=list(alternative.sentences),
            candidates=["transformer.h.9.attn.c_proj:in:head9", "transformer.h.9.attn.c_proj:in:head0"],
            target_tokens=[[t] for t in tokenizer.convert_ids_to_tokens(clean.correct_tokenIDs)],
            candidate_k=1,
            witness_k=2,
            witness_mode="drop",
            logits_site="lm_head:out:posEND",
            seed=0,
        )
        result = pci.sample(4)
        _ = result.logits.sum().item()  # force materialization
        del pci, model, result, clean, alternative
        rss_after_each.append(_rss_mb())

    # Compare the back half's average against the front half's (post-warmup):
    # a real per-iteration leak keeps compounding across the whole run, a
    # one-time warmup allocation does not. The 200MB bar is coarse enough
    # that a 3-iteration gap catches the same gross leaks a wider one would.
    warmup = 2
    front = sum(rss_after_each[warmup : warmup + 3]) / 3
    back = sum(rss_after_each[-3:]) / 3
    growth = back - front
    assert growth < 200, (
        f"RSS grew {growth:.1f}MB from the front to the back half of {n_iters} iterations "
        f"({rss_after_each}) -- looks like a per-iteration leak, not one-time warmup"
    )


@pytest.mark.gpt2
@pytest.mark.xdist_group(name="gpt2")
def test_combined_features_dual_role_logits_bool_witnesses_batch_size(
    request: pytest.FixtureRequest,
) -> None:
    """Exercise several independent memory fixes together, in one real
    run: logits_site doubling as a witness (forces the keep_logits_site=True
    path), a real witness pool (bool-buffer WitnessSampler), and batch_size
    subsetting. Each is only unit-tested in isolation upstream."""
    tokenizer = request.getfixturevalue("gpt2_tokenizer")
    stock_model = request.getfixturevalue("stock_gpt2")
    clean, alternative = make_ioi_dataset(N=10, tokenizer=tokenizer, seed=3)
    target_tokens = [[t] for t in tokenizer.convert_ids_to_tokens(clean.correct_tokenIDs)]
    logits_site = "lm_head:out:posEND"

    pci = PCI(
        copy.deepcopy(stock_model),
        tokenizer,
        i_s=list(clean.sentences),
        i_n=list(alternative.sentences),
        candidates=["transformer.h.9.attn.c_proj:in:head9"],
        target_tokens=target_tokens,
        candidate_k=1,
        witness_k=2,
        witness_mode="drop",
        logits_site=logits_site,
        seed=0,
    )
    # PCI never exposes logits_site as a candidate/witness itself, so this
    # confirms the keep_logits_site=False path; the dual-role path (forced
    # below via a hand-built LLMSampler) is what combines with a real
    # (bool-buffer) witness pool and batch_size subsetting.
    assert logits_site not in pci.llm_sampler.clean()

    model = copy.deepcopy(stock_model)
    resolve_rank_agnostic(model)(model)
    prompt_encoder = PromptEncoder(list(clean.sentences), list(alternative.sentences), target_tokens, tokenizer)
    candidates = ["transformer.h.9.attn.c_proj:in:head9", "transformer.h.9.attn.c_proj:in:head0"]
    graph = drop_sink_nodes(build_causal_graph(model, prompt_encoder.enc_s["input_ids"][:1], expand_heads=True))
    pool_nodes = set().union(*candidate_witnesses(graph, candidates).values())
    witness_sampler = WitnessSampler(graph=graph, candidate_names=candidates, k=len(pool_nodes) - 3, mode="drop")
    witness_sites = [node_to_site(graph, w) for w in witness_sampler.witness_names]
    assert witness_sites, "need a nonempty witness pool for this probe"

    # Force the dual-role path: logits_site is also one of the query's
    # witnesses: the real (vocab-wide) logits site, not an arbitrary narrow
    # witness slice standing in for it.
    query = Query(
        i_s=list(clean.sentences),
        i_n=list(alternative.sentences),
        candidates=candidates,
        witnesses=[*witness_sites, logits_site],
        target_tokens=target_tokens,
    )
    sampler = LLMSampler(
        model,
        query,
        logits_site,
        enc_s=prompt_encoder.enc_s,
        enc_n=prompt_encoder.enc_n,
        target_ids=prompt_encoder.target_ids,
        tokenizer=tokenizer,
    )
    sampler.harvest()
    assert logits_site in sampler.clean(), "dual-role site must be pooled when it's also a witness"

    cand_sampler = CausalCandidateSampler(candidates, k=1)
    cand_masks = dict(cand_sampler.sample(3))
    witness_masks_by_node = witness_sampler.sample(cand_masks)
    witness_masks = {node_to_site(graph, node): mask for node, mask in witness_masks_by_node.items()}
    # query.witnesses also includes logits_site (the dual-role site itself),
    # which WitnessSampler's own graph-computed pool knows nothing about. It
    # stays permanently clean here (never an active witness) for this probe.
    witness_masks[logits_site] = torch.zeros(3)

    result = sampler.sample(cand_masks, witness_masks=witness_masks, batch_size=5)
    assert result.batch_size == 5
    assert torch.isfinite(result.logits).all()
    assert torch.isfinite(result.target_logits).all()

    loss = result.target_logits.sum()
    (grad,) = torch.autograd.grad(loss, cand_sampler.logits, allow_unused=True)
    assert grad is not None and torch.isfinite(grad).all() and (grad != 0).any()

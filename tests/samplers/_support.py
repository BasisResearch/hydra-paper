"""Shared scaffolding for hydra.samplers unit tests; the leading underscore keeps
pytest from collecting this module as a test module itself."""

from collections.abc import Sequence

import pyro
import pyro.distributions as dist
import pytest
import torch
from chirho.indexed.ops import IndexSet, gather

from hydra.samplers.llm import LLMSampler
from hydra.utils.io import Query, SampleResult

DEVICES = [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU available")),
]


def pool_model(names: list[str]):
    """Each site is a unit-Normal draw; the output is their sum."""

    def model() -> torch.Tensor:
        parts = [pyro.sample(name, dist.Normal(0.0, 1.0)) for name in names]
        return pyro.deterministic("out", torch.stack(parts).sum(dim=0))

    return model


def make_query(
    datasets,
    candidates: Sequence[str],
    witnesses: Sequence[str] = (),
    n_pairs: int | None = None,
    target_tokens: Sequence[Sequence[str]] | None = None,
) -> Query:
    """Pair each IOI clean sentence with the alternative sentence at the same index.
    ``n_pairs`` defaults to the full dataset. ``sentences``/``toks`` already
    exclude the answer token (``IOIDataset`` strips it at construction), so
    nothing here strips it again. ``target_tokens`` defaults to one
    placeholder target per pair: these tests exercise candidate/witness
    mask machinery, not target-token resolution, so the label's content
    doesn't matter, only that it lines up with ``build_llm_sampler``'s
    ``target_ids`` row for row."""
    clean, alternative = datasets
    n_pairs = alternative.toks.shape[0] if n_pairs is None else n_pairs
    if target_tokens is None:
        target_tokens = [("io",)] * n_pairs
    return Query(
        i_s=list(clean.sentences[:n_pairs]),
        i_n=list(alternative.sentences[:n_pairs]),
        candidates=list(candidates),
        witnesses=list(witnesses),
        target_tokens=target_tokens,
    )


def build_llm_sampler(model, tokenizer, datasets, query: Query, logits_site: str) -> LLMSampler:
    """LLMSampler over query's prompt pairs, harvested and ready."""
    clean, alternative = datasets
    n_pairs = len(query.i_s)
    toks_s = clean.toks[:n_pairs]
    toks_n = alternative.toks[:n_pairs]
    enc_s = {"input_ids": toks_s, "attention_mask": torch.ones_like(toks_s)}
    enc_n = {"input_ids": toks_n, "attention_mask": torch.ones_like(toks_n)}
    target_ids = torch.tensor([[tid] for tid in clean.correct_tokenIDs[:n_pairs]])
    sampler = LLMSampler(
        model, query, logits_site, enc_s=enc_s, enc_n=enc_n, target_ids=target_ids, tokenizer=tokenizer
    )
    sampler.harvest()
    return sampler


def site_value(result: SampleResult, site: str, world: int, shape: torch.Size | tuple[int, ...]) -> torch.Tensor:
    """``site``'s realized activation in ``result``'s world ``world`` (0-indexed,
    matching ``result.logits``'s world axis). Requires ``sample(..., trace=True)``.

    ``shape`` is the site's own harvested shape (``d[site].shape``/``D[site].shape``:
    the two agree, since a candidate's and a witness's action share the
    site's own harvested shape). ``gather()``'s raw output still carries chirho's
    indexing machinery as extra leading singleton dims (the same reason
    ``LLMSampler.sample`` reshapes its own gathered ``logits`` before
    returning them), so this reshapes ``gather()``'s raw output to ``shape``
    before returning it.
    """
    if result.trace is None or result.bwc is None:
        raise RuntimeError("sample(..., trace=True) is required to read a site's value back")
    with result.bwc:
        raw = gather(
            result.trace.nodes[site]["value"],
            IndexSet(batched_interventions={world + 1}),
            event_dim=len(shape),
        )
    return raw.reshape(shape)

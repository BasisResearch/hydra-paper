"""Shared helpers for the hydra.samplers tests; the underscore keeps pytest from collecting the module."""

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
    """Pair each IOI clean sentence with the alternative at the same index.

    ``n_pairs`` defaults to the full dataset. ``IOIDataset`` sentences already
    exclude the answer token. ``target_tokens`` defaults to one placeholder per
    pair: its content is unused, but its rows must line up with
    ``build_llm_sampler``'s ``target_ids``.
    """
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
    """A harvested LLMSampler over ``query``'s prompt pairs."""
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
    """``site``'s activation in world ``world`` of ``result``, 0-indexed as in
    ``result.logits``. Requires ``sample(..., trace=True)``.

    ``shape`` is the site's harvested shape (``d[site].shape``, equal to
    ``D[site].shape``). The output is reshaped to it because ``gather()``
    leaves chirho's extra leading singleton dims.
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

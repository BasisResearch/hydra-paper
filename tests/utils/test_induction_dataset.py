"""Tests for InductionDataset and make_induction_dataset in hydra/datasets/induction_dataset.py."""

from __future__ import annotations

import pytest
from transformers import GPT2TokenizerFast  # type: ignore[attr-defined]

from hydra.datasets.induction_dataset import (
    InductionDataset,
    _gen_records,
    _single_token_words,
    make_induction_dataset,
)

pytestmark = pytest.mark.gpt2


@pytest.fixture(scope="module")
def tokenizer(gpt2_tokenizer: GPT2TokenizerFast) -> GPT2TokenizerFast:
    return gpt2_tokenizer


@pytest.fixture(scope="module")
def pair(tokenizer):
    return make_induction_dataset(n=10, seq_len=8, tokenizer=tokenizer, seed=0)


def test_single_token_words_all_single(tokenizer):
    words = _single_token_words(tokenizer)
    assert words
    assert all(len(tokenizer(" " + w).input_ids) == 1 for w in words)
    assert len(set(words)) == len(words)  # no duplicates


def test_gen_records_raises_when_pool_too_small(tokenizer):
    with pytest.raises(ValueError):
        _gen_records(n=1, seq_len=1000, words=["a", "b"], seed=0)


def test_make_returns_matched_equal_length_pair(pair):
    clean, alt = pair
    assert isinstance(clean, InductionDataset) and isinstance(alt, InductionDataset)
    assert clean.N == alt.N == 10
    assert clean.toks.shape == alt.toks.shape  # same length, so PCI can pair them


def test_pair_differs_only_in_flip_token(pair):
    clean, alt = pair
    for cs, a in zip(clean.sentences, alt.sentences):
        cw, aw = cs.split(), a.split()
        assert len(cw) == len(aw)
        assert sum(x != y for x, y in zip(cw, aw)) == 1  # exactly one differing word


def test_targets_are_single_token_and_flip(pair):
    clean, alt = pair
    # clean's correct answer is alt's incorrect answer, and vice versa
    assert clean.correct_tokenIDs == alt.incorrect_tokenIDs
    assert clean.incorrect_tokenIDs == alt.correct_tokenIDs
    assert clean.correct_tokenIDs != clean.incorrect_tokenIDs


def test_repeated_block_structure(pair):
    clean, _ = pair
    words = clean.sentences[0].split()  # " w0 .. w_{L-2} flip w0 .. w_{L-2}"
    assert len(words) % 2 == 1
    half = len(words) // 2
    assert words[:half] == words[half + 1 :]  # the block repeats around the flip token


def test_getitem_and_len(pair):
    clean, _ = pair
    assert len(clean) == 10
    one = clean[0]
    assert isinstance(one, InductionDataset) and one.N == 1


def test_seed_is_reproducible(tokenizer):
    a, _ = make_induction_dataset(n=5, seq_len=6, tokenizer=tokenizer, seed=42)
    b, _ = make_induction_dataset(n=5, seq_len=6, tokenizer=tokenizer, seed=42)
    assert a.sentences == b.sentences

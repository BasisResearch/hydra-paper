"""Tests for GreaterThanDataset and make_greater_than_dataset in hydra/datasets/greater_than_dataset.py."""

from __future__ import annotations

import pytest
from transformers import GPT2TokenizerFast  # type: ignore[attr-defined]

from hydra.datasets.greater_than_dataset import (
    GreaterThanDataset,
    _load_records,
    make_greater_than_dataset,
)

pytestmark = pytest.mark.gpt2


@pytest.fixture(scope="module")
def tokenizer(gpt2_tokenizer: GPT2TokenizerFast) -> GPT2TokenizerFast:
    return gpt2_tokenizer


@pytest.fixture(scope="module")
def pair(tokenizer):
    return make_greater_than_dataset(n=20, tokenizer=tokenizer, seed=0)


def test_bundled_csv_loads_with_expected_columns():
    records = _load_records()
    assert records
    assert set(records[0]) >= {"clean", "corrupted", "correct_idx"}


def test_make_returns_matched_equal_length_pair(pair):
    clean, alt = pair
    assert isinstance(clean, GreaterThanDataset) and isinstance(alt, GreaterThanDataset)
    assert clean.N == alt.N == 20
    assert clean.toks.shape == alt.toks.shape  # same length, so PCI can pair them


def test_clean_and_alt_sentences_differ(pair):
    clean, alt = pair
    # clean keeps the real start year; alt forces it to XX01, so they differ
    assert all(c != a for c, a in zip(clean.sentences, alt.sentences))
    assert "01 to the year" in alt.sentences[0]


def test_years_yy_shared_and_in_range(pair):
    clean, alt = pair
    assert bool((clean.years_YY == alt.years_YY).all())  # threshold is a pair property
    assert int(clean.years_YY.min()) >= 2 and int(clean.years_YY.max()) <= 98


def test_subsampling_and_seed(tokenizer):
    a, _ = make_greater_than_dataset(n=15, tokenizer=tokenizer, seed=7)
    b, _ = make_greater_than_dataset(n=15, tokenizer=tokenizer, seed=7)
    assert a.N == 15
    assert a.sentences == b.sentences  # reproducible under a fixed seed


def test_getitem_and_len(pair):
    clean, _ = pair
    assert len(clean) == 20
    one = clean[0]
    assert isinstance(one, GreaterThanDataset) and one.N == 1


def test_correct_token_ids_strictly_greater_than_threshold(tokenizer):
    clean, _ = make_greater_than_dataset(n=10, tokenizer=tokenizer, seed=0)
    for i, yy in enumerate(clean.years_YY.tolist()):
        decoded = tokenizer.decode([clean.correct_tokenIDs[i]]).strip()
        assert int(decoded) == yy + 1, f"row {i}: expected {yy + 1}, got {decoded}"


def test_incorrect_token_ids_equal_to_threshold(tokenizer):
    clean, _ = make_greater_than_dataset(n=10, tokenizer=tokenizer, seed=0)
    for i, yy in enumerate(clean.years_YY.tolist()):
        decoded = tokenizer.decode([clean.incorrect_tokenIDs[i]]).strip()
        assert int(decoded) == yy, f"row {i}: expected {yy}, got {decoded}"


def test_correct_and_incorrect_token_ids_length(tokenizer):
    clean, alt = make_greater_than_dataset(n=8, tokenizer=tokenizer, seed=0)
    assert len(clean.correct_tokenIDs) == 8
    assert len(clean.incorrect_tokenIDs) == 8
    assert len(alt.correct_tokenIDs) == 8
    assert len(alt.incorrect_tokenIDs) == 8


def test_is_patch_dataset():
    from hydra.datasets.patch_dataset import PatchDataset

    clean, alt = make_greater_than_dataset(n=4, seed=0)
    assert isinstance(clean, PatchDataset)
    assert isinstance(alt, PatchDataset)

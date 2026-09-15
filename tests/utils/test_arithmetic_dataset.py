"""Tests for ArithmeticDataset and make_arithmetic_dataset."""

from __future__ import annotations

import pytest
import torch
from transformers import GPT2TokenizerFast  # type: ignore[attr-defined]

from hydra.datasets.arithmetic_dataset import (
    _COUNTERFACTUAL_TYPES,
    ArithmeticDataset,
    _first_content_token,
    _is_single_token,
    make_arithmetic_dataset,
)

pytestmark = pytest.mark.gpt2


@pytest.fixture(scope="module")
def tokenizer(gpt2_tokenizer: GPT2TokenizerFast) -> GPT2TokenizerFast:
    return gpt2_tokenizer


@pytest.fixture(scope="module")
def sample_records():
    """Hand-crafted records that don't require loading the data files."""
    return [
        {
            "clean_prefix": "Q: How much is 27 plus 64? A:",
            "patch_prefix": "Q: How much is 72 plus 37? A:",
            "clean_answer": " 91",
            "patch_answer": " 109",
        },
        {
            "clean_prefix": "Q: How much is 10 plus 20? A:",
            "patch_prefix": "Q: How much is 30 plus 40? A:",
            "clean_answer": " 30",
            "patch_answer": " 70",
        },
    ]


@pytest.fixture(scope="module")
def addition_pair(tokenizer):
    return make_arithmetic_dataset("addition", "random", "test", n=10, tokenizer=tokenizer, seed=0)


# ---------------------------------------------------------------------------
# Single-token filter helper
# ---------------------------------------------------------------------------


def test_is_single_token_passes_valid_record(tokenizer, sample_records):
    # " 30" is a single GPT-2 token
    assert _is_single_token(sample_records[1], tokenizer)


def test_is_single_token_rejects_multi_token_answer(tokenizer):
    record = {
        "clean_prefix": "Q: How much is 27 plus 64? A:",
        "patch_prefix": "Q: How much is 72 plus 37? A:",
        "clean_answer": " 1234",
        "patch_answer": " 5678",
    }
    assert not _is_single_token(record, tokenizer)


# ---------------------------------------------------------------------------
# ArithmeticDataset core: sentences and toks
# ---------------------------------------------------------------------------


def test_clean_sentences_are_clean_prefixes(tokenizer, sample_records):
    ds = ArithmeticDataset(sample_records, side="clean", tokenizer=tokenizer)
    assert ds.sentences == [r["clean_prefix"] for r in sample_records]


def test_alternative_sentences_are_patch_prefixes(tokenizer, sample_records):
    ds = ArithmeticDataset(sample_records, side="alternative", tokenizer=tokenizer)
    assert ds.sentences == [r["patch_prefix"] for r in sample_records]


# ---------------------------------------------------------------------------
# Token IDs
# ---------------------------------------------------------------------------


def test_clean_correct_token_ids_match_clean_answer(tokenizer, sample_records):
    ds = ArithmeticDataset(sample_records, side="clean", tokenizer=tokenizer)
    for i, rec in enumerate(sample_records):
        expected = tokenizer.encode(rec["clean_answer"])[0]
        assert ds.correct_tokenIDs[i] == expected


def test_clean_incorrect_token_ids_match_patch_answer(tokenizer, sample_records):
    ds = ArithmeticDataset(sample_records, side="clean", tokenizer=tokenizer)
    for i, rec in enumerate(sample_records):
        expected = tokenizer.encode(rec["patch_answer"])[0]
        assert ds.incorrect_tokenIDs[i] == expected


def test_alternative_correct_token_ids_match_patch_answer(tokenizer, sample_records):
    ds = ArithmeticDataset(sample_records, side="alternative", tokenizer=tokenizer)
    for i, rec in enumerate(sample_records):
        expected = tokenizer.encode(rec["patch_answer"])[0]
        assert ds.correct_tokenIDs[i] == expected


def test_alternative_incorrect_token_ids_match_clean_answer(tokenizer, sample_records):
    ds = ArithmeticDataset(sample_records, side="alternative", tokenizer=tokenizer)
    for i, rec in enumerate(sample_records):
        expected = tokenizer.encode(rec["clean_answer"])[0]
        assert ds.incorrect_tokenIDs[i] == expected


# ---------------------------------------------------------------------------
# word_idx
# ---------------------------------------------------------------------------


def test_word_idx_end_is_last_real_token(tokenizer, sample_records):
    ds = ArithmeticDataset(sample_records, side="clean", tokenizer=tokenizer)
    pad_id = tokenizer.pad_token_id
    for i in range(ds.N):
        row = ds.toks[i]
        end = ds.word_idx["end"][i].item()
        assert row[end].item() != pad_id, f"row {i}: end={end} points to a pad token"
        tail = row[end + 1 :]
        assert all(t.item() == pad_id for t in tail), f"row {i}: tokens after end={end} are not all pad"


def test_word_idx_prepend_bos_shifts_end(tokenizer):
    clean_no, _ = make_arithmetic_dataset("addition", "random", "test", n=5, tokenizer=tokenizer, seed=0)
    clean_bos, _ = make_arithmetic_dataset(
        "addition", "random", "test", n=5, tokenizer=tokenizer, seed=0, prepend_bos=True
    )
    assert clean_bos.toks.shape[1] == clean_no.toks.shape[1] + 1
    assert torch.equal(clean_bos.word_idx["end"], clean_no.word_idx["end"] + 1)


# ---------------------------------------------------------------------------
# __getitem__ / __len__
# ---------------------------------------------------------------------------


def test_getitem_int_returns_single_row(addition_pair):
    clean, _ = addition_pair
    sub = clean[0]
    assert isinstance(sub, ArithmeticDataset)
    assert sub.N == 1
    assert sub.sentences[0] == clean.sentences[0]
    assert sub.correct_tokenIDs[0] == clean.correct_tokenIDs[0]


def test_getitem_slice_returns_subset(addition_pair):
    clean, _ = addition_pair
    sub = clean[:3]
    assert isinstance(sub, ArithmeticDataset)
    assert sub.N == 3
    assert sub.sentences == clean.sentences[:3]


# ---------------------------------------------------------------------------
# make_arithmetic_dataset
# ---------------------------------------------------------------------------


def test_make_arithmetic_dataset_returns_aligned_pair(addition_pair):
    clean, alt = addition_pair
    assert clean.N == alt.N
    for i in range(clean.N):
        assert clean.records[i] is alt.records[i]


def test_make_arithmetic_dataset_n_limit(tokenizer):
    clean, alt = make_arithmetic_dataset("addition", "random", "test", n=5, tokenizer=tokenizer, seed=0)
    assert clean.N == 5
    assert alt.N == 5


def test_make_arithmetic_dataset_seed_reproducibility(tokenizer):
    c1, a1 = make_arithmetic_dataset("addition", "random", "test", n=5, tokenizer=tokenizer, seed=7)
    c2, a2 = make_arithmetic_dataset("addition", "random", "test", n=5, tokenizer=tokenizer, seed=7)
    assert c1.sentences == c2.sentences
    assert a1.sentences == a2.sentences


def test_make_arithmetic_dataset_different_seeds_differ(tokenizer):
    c1, _ = make_arithmetic_dataset("addition", "random", "test", n=10, tokenizer=tokenizer, seed=1)
    c2, _ = make_arithmetic_dataset("addition", "random", "test", n=10, tokenizer=tokenizer, seed=2)
    assert c1.sentences != c2.sentences


def test_make_arithmetic_dataset_invalid_operation(tokenizer):
    with pytest.raises(ValueError, match="operation"):
        make_arithmetic_dataset("multiplication", tokenizer=tokenizer)


def test_make_arithmetic_dataset_invalid_counterfactual(tokenizer):
    with pytest.raises(ValueError, match="counterfactual"):
        make_arithmetic_dataset("addition", counterfactual="invalid", tokenizer=tokenizer)


def test_make_arithmetic_dataset_invalid_split(tokenizer):
    with pytest.raises(ValueError, match="split"):
        make_arithmetic_dataset("addition", split="val", tokenizer=tokenizer)


def test_subtraction_loads(tokenizer):
    clean, alt = make_arithmetic_dataset("subtraction", "random", "test", n=5, tokenizer=tokenizer, seed=0)
    assert clean.N == 5
    assert alt.N == 5


@pytest.mark.parametrize("counterfactual", list(_COUNTERFACTUAL_TYPES))
def test_all_counterfactual_types_load(counterfactual, tokenizer):
    clean, alt = make_arithmetic_dataset("addition", counterfactual, "test", n=3, tokenizer=tokenizer, seed=0)
    assert clean.N == 3


# ---------------------------------------------------------------------------
# Multi-token answers: answer_digits, space_in_prompt, first-content-token IDs
# ---------------------------------------------------------------------------


def test_answer_digits_keeps_only_that_width(tokenizer):
    clean, alt = make_arithmetic_dataset("addition", "random", n=40, tokenizer=tokenizer, answer_digits=2, seed=0)
    for record in clean.records:
        assert len(record["clean_answer"].strip()) == 2
        assert len(record["patch_answer"].strip()) == 2
    assert alt.N == clean.N


def test_answer_digits_none_admits_other_widths(tokenizer):
    clean, _ = make_arithmetic_dataset("addition", "random", n=200, tokenizer=tokenizer, seed=0)
    widths = {len(record["clean_answer"].strip()) for record in clean.records}
    assert widths - {2}, "a run with no answer_digits filter should reach some non-two-digit answer"


def test_space_in_prompt_moves_the_separator(tokenizer):
    """The separator belongs to whichever side the tokenizer spells it on.

    GPT-2 fuses it into the answer token, so it stays in the answer. A
    digit-splitting tokenizer makes it a token of its own, which belongs to the
    prompt; MIB's arithmetic prompts end in ``"A: "`` for the same reason.
    """
    kwargs = dict(operation="addition", counterfactual="random", n=5, tokenizer=tokenizer, answer_digits=2, seed=0)
    attached, _ = make_arithmetic_dataset(**kwargs)
    moved, _ = make_arithmetic_dataset(**kwargs, space_in_prompt=True)

    for prompt, answer, moved_prompt, moved_answer in zip(
        attached.sentences, attached.correct_answers, moved.sentences, moved.correct_answers
    ):
        assert answer.startswith(" ") and not moved_answer.startswith(" ")
        assert moved_prompt == prompt + " "
        assert moved_prompt + moved_answer == prompt + answer  # same string either way


def test_space_in_prompt_survives_slicing(tokenizer):
    clean, _ = make_arithmetic_dataset(
        "addition", "random", n=5, tokenizer=tokenizer, answer_digits=2, space_in_prompt=True, seed=0
    )
    assert clean[1:3].space_in_prompt is True


def test_first_content_token_skips_a_whitespace_token(tokenizer):
    """GPT-2 fuses the space, so this is the whole answer and nothing is skipped."""
    assert _first_content_token(tokenizer, " 91") == tokenizer.encode(" 91", add_special_tokens=False)[0]


def test_first_content_token_on_a_split_answer():
    """A tokenizer that emits the space separately must not have it chosen."""

    class SplittingTokenizer:
        def encode(self, text, add_special_tokens=False):
            return [ord(ch) for ch in text]

        def decode(self, ids):
            return "".join(chr(i) for i in ids)

    tokenizer = SplittingTokenizer()
    assert _first_content_token(tokenizer, " 91") == ord("9")


def test_filter_single_token_that_empties_the_pool_raises():
    """A digit-splitting tokenizer keeps no record, and the message has to say
    what to do about it, catching the problem before an empty dataset fails
    later."""

    class SplittingTokenizer:
        pad_token = "<pad>"
        pad_token_id = 0

        def encode(self, text, add_special_tokens=False):
            return [ord(ch) for ch in text]

        def decode(self, ids):
            return "".join(chr(i) for i in ids)

    with pytest.raises(ValueError, match="filter_single_token dropped all"):
        make_arithmetic_dataset("addition", "random", n=5, tokenizer=SplittingTokenizer(), seed=0)


def test_pairs_whose_two_sides_share_an_answer_are_dropped(tokenizer):
    """Such a record defines no contrast, so its two token IDs would be equal
    and every margin built on it would be zero by construction."""
    clean, alternative = make_arithmetic_dataset(
        "addition", "random", n=400, tokenizer=tokenizer, answer_digits=2, seed=0
    )
    for record in clean.records:
        assert record["clean_answer"].strip() != record["patch_answer"].strip()
    assert all(c != i for c, i in zip(clean.correct_tokenIDs, clean.incorrect_tokenIDs))
    assert all(c != i for c, i in zip(alternative.correct_tokenIDs, alternative.incorrect_tokenIDs))


def test_two_digit_filter_is_symmetric_across_the_pair(tokenizer):
    """Both sides have to match: the contrast scores P(answer) against P(foil),
    and a foil of a different width carries a different probability for its
    length rather than for being wrong."""
    clean, _ = make_arithmetic_dataset("addition", "random", n=200, tokenizer=tokenizer, answer_digits=2, seed=0)
    assert {len(r["patch_answer"].strip()) for r in clean.records} == {2}

"""Tests for SVADataset and make_sva_dataset in hydra/datasets/sva_dataset.py."""

from __future__ import annotations

import pytest
import torch
from transformers import GPT2TokenizerFast  # type: ignore[attr-defined]

from hydra.datasets.sva_dataset import _TEMPLATES, SVADataset, _is_single_token, make_sva_dataset

# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

pytestmark = pytest.mark.gpt2


@pytest.fixture(scope="module")
def tokenizer(gpt2_tokenizer: GPT2TokenizerFast) -> GPT2TokenizerFast:
    return gpt2_tokenizer


@pytest.fixture(scope="module")
def simple_records():
    """Two hand-crafted records that don't require loading the data files."""
    return [
        {
            "clean_prefix": "The friends",
            "patch_prefix": "The friend",
            "clean_answer": " have",
            "patch_answer": " has",
            "case": "plural",
        },
        {
            "clean_prefix": "The aunts",
            "patch_prefix": "The aunt",
            "clean_answer": " are",
            "patch_answer": " is",
            "case": "plural",
        },
    ]


@pytest.fixture(scope="module")
def simple_pair(tokenizer):
    return make_sva_dataset("simple", "train", n=10, tokenizer=tokenizer, seed=0)


@pytest.fixture(scope="module")
def nounpp_pair(tokenizer):
    return make_sva_dataset("nounpp", "train", n=10, tokenizer=tokenizer, seed=0)


# ---------------------------------------------------------------------------
# Single-token filter helper
# ---------------------------------------------------------------------------


def test_is_single_token_passes_valid_record(tokenizer, simple_records):
    assert _is_single_token(simple_records[0], tokenizer)


def test_is_single_token_rejects_multi_token_answer(tokenizer):
    record = {
        "clean_prefix": "The cats",
        "patch_prefix": "The cat",
        "clean_answer": " meow loudly",  # two tokens
        "patch_answer": " meows",
        "case": "plural",
    }
    assert not _is_single_token(record, tokenizer)


def test_make_sva_dataset_filter_drops_multi_token(tokenizer):
    """Every returned record has single-token answers in the given tokenizer."""
    clean, _ = make_sva_dataset("simple", "train", tokenizer=tokenizer, filter_single_token=True, seed=0)
    for rec in clean.records:
        assert len(tokenizer.encode(rec["clean_answer"])) == 1
        assert len(tokenizer.encode(rec["patch_answer"])) == 1


# ---------------------------------------------------------------------------
# SVADataset core: sentences and toks
# ---------------------------------------------------------------------------


def test_clean_sentences_are_clean_prefixes(tokenizer, simple_records):
    ds = SVADataset(simple_records, side="clean", structure="simple", tokenizer=tokenizer)
    assert ds.sentences == [r["clean_prefix"] for r in simple_records]


def test_alternative_sentences_are_patch_prefixes(tokenizer, simple_records):
    ds = SVADataset(simple_records, side="alternative", structure="simple", tokenizer=tokenizer)
    assert ds.sentences == [r["patch_prefix"] for r in simple_records]


# ---------------------------------------------------------------------------
# Token IDs
# ---------------------------------------------------------------------------


def test_clean_correct_token_ids_match_clean_answer(tokenizer, simple_records):
    ds = SVADataset(simple_records, side="clean", structure="simple", tokenizer=tokenizer)
    for i, rec in enumerate(simple_records):
        expected = tokenizer.encode(rec["clean_answer"])[0]
        assert ds.correct_tokenIDs[i] == expected


def test_clean_incorrect_token_ids_match_patch_answer(tokenizer, simple_records):
    ds = SVADataset(simple_records, side="clean", structure="simple", tokenizer=tokenizer)
    for i, rec in enumerate(simple_records):
        expected = tokenizer.encode(rec["patch_answer"])[0]
        assert ds.incorrect_tokenIDs[i] == expected


def test_alternative_correct_token_ids_match_patch_answer(tokenizer, simple_records):
    ds = SVADataset(simple_records, side="alternative", structure="simple", tokenizer=tokenizer)
    for i, rec in enumerate(simple_records):
        expected = tokenizer.encode(rec["patch_answer"])[0]
        assert ds.correct_tokenIDs[i] == expected


def test_alternative_incorrect_token_ids_match_clean_answer(tokenizer, simple_records):
    ds = SVADataset(simple_records, side="alternative", structure="simple", tokenizer=tokenizer)
    for i, rec in enumerate(simple_records):
        expected = tokenizer.encode(rec["clean_answer"])[0]
        assert ds.incorrect_tokenIDs[i] == expected


# ---------------------------------------------------------------------------
# word_idx
# ---------------------------------------------------------------------------


def test_word_idx_end_is_last_real_token(tokenizer, simple_records):
    ds = SVADataset(simple_records, side="clean", structure="simple", tokenizer=tokenizer)
    pad_id = tokenizer.pad_token_id
    for i in range(ds.N):
        row = ds.toks[i]
        end = ds.word_idx["end"][i].item()
        assert row[end].item() != pad_id, f"row {i}: end={end} points to a pad token"
        tail = row[end + 1 :]
        assert all(t.item() == pad_id for t in tail), f"row {i}: tokens after end={end} are not all pad"


def test_word_idx_subj_present_for_all_structures(tokenizer):
    for structure in ("simple", "nounpp", "rc", "within_rc"):
        clean, _ = make_sva_dataset(structure, "train", n=3, tokenizer=tokenizer, seed=0)
        assert "subj" in clean.word_idx, f"'subj' missing for structure={structure!r}"


def test_word_idx_attractor_absent_for_simple(tokenizer, simple_records):
    ds = SVADataset(simple_records, side="clean", structure="simple", tokenizer=tokenizer)
    assert "attractor" not in ds.word_idx


def test_word_idx_verb_dist_present_only_for_rc(tokenizer):
    rc_clean, _ = make_sva_dataset("rc", "train", n=3, tokenizer=tokenizer, seed=0)
    assert "verb_dist" in rc_clean.word_idx

    for structure in ("simple", "nounpp", "within_rc"):
        clean, _ = make_sva_dataset(structure, "train", n=3, tokenizer=tokenizer, seed=0)
        assert "verb_dist" not in clean.word_idx, f"'verb_dist' should be absent for structure={structure!r}"


def test_word_idx_positions_decode_to_correct_words(tokenizer):
    """word_idx positions point at the correct word token in toks.

    Decodes the token at each returned position and compares to the expected
    last subword token of the word that role names in the sentence. Key presence
    alone cannot catch an off-by-one; this test can.
    """
    for structure in ("simple", "nounpp", "rc", "within_rc"):
        clean, _ = make_sva_dataset(structure, "train", n=5, tokenizer=tokenizer, seed=0)
        template = _TEMPLATES[structure]
        for i, sentence in enumerate(clean.sentences):
            words = sentence.split()
            for word_i, role in enumerate(template):
                if role is None:
                    continue
                pos = clean.word_idx[role][i].item()
                expected_tok = tokenizer.encode(" " + words[word_i])[-1]
                actual_tok = clean.toks[i, pos].item()
                assert actual_tok == expected_tok, (
                    f"structure={structure!r}, row={i}, role={role!r}: "
                    f"position {pos} → {tokenizer.decode([actual_tok])!r}, "
                    f"expected last token of {words[word_i]!r}"
                )


def test_word_idx_attractor_follows_subj(tokenizer):
    """attractor appears after subj in the token sequence for all non-simple structures."""
    for structure in ("nounpp", "rc", "within_rc"):
        clean, _ = make_sva_dataset(structure, "train", n=5, tokenizer=tokenizer, seed=0)
        assert (clean.word_idx["attractor"] > clean.word_idx["subj"]).all(), (
            f"attractor not always after subj for structure={structure!r}"
        )


def test_word_idx_prepend_bos_shifts_all_positions(tokenizer):
    """prepend_bos=True shifts every word_idx entry right by one.

    GPT-2 reuses bos_token_id as pad_token_id (both 50256). A scan-from-start
    implementation misidentifies BOS as padding and returns end_pos = -1.
    """
    clean_no, _ = make_sva_dataset("nounpp", "train", n=5, tokenizer=tokenizer, seed=0)
    clean_bos, _ = make_sva_dataset("nounpp", "train", n=5, tokenizer=tokenizer, seed=0, prepend_bos=True)
    assert clean_bos.toks.shape[1] == clean_no.toks.shape[1] + 1
    for role in ("end", "subj", "attractor"):
        assert torch.equal(clean_bos.word_idx[role], clean_no.word_idx[role] + 1), (
            f"word_idx[{role!r}] did not shift by 1 under prepend_bos=True"
        )


# ---------------------------------------------------------------------------
# __getitem__ / __len__
# ---------------------------------------------------------------------------


def test_getitem_int_returns_single_row(simple_pair):
    clean, _ = simple_pair
    sub = clean[0]
    assert isinstance(sub, SVADataset)
    assert sub.N == 1
    assert sub.sentences[0] == clean.sentences[0]
    assert sub.correct_tokenIDs[0] == clean.correct_tokenIDs[0]


def test_getitem_slice_returns_subset(simple_pair):
    clean, _ = simple_pair
    sub = clean[:3]
    assert isinstance(sub, SVADataset)
    assert sub.N == 3
    assert sub.sentences == clean.sentences[:3]


# ---------------------------------------------------------------------------
# make_sva_dataset
# ---------------------------------------------------------------------------


def test_make_sva_dataset_returns_aligned_pair(simple_pair):
    """clean and alternative index the same underlying records."""
    clean, alt = simple_pair
    assert clean.N == alt.N
    for i in range(clean.N):
        assert clean.records[i] is alt.records[i]


def test_make_sva_dataset_n_limit(tokenizer):
    clean, alt = make_sva_dataset("simple", "train", n=5, tokenizer=tokenizer, seed=0)
    assert clean.N == 5
    assert alt.N == 5


def test_make_sva_dataset_seed_reproducibility(tokenizer):
    c1, a1 = make_sva_dataset("simple", "train", n=5, tokenizer=tokenizer, seed=7)
    c2, a2 = make_sva_dataset("simple", "train", n=5, tokenizer=tokenizer, seed=7)
    assert c1.sentences == c2.sentences
    assert a1.sentences == a2.sentences


def test_make_sva_dataset_different_seeds_differ(tokenizer):
    c1, _ = make_sva_dataset("simple", "train", n=10, tokenizer=tokenizer, seed=1)
    c2, _ = make_sva_dataset("simple", "train", n=10, tokenizer=tokenizer, seed=2)
    # Unlikely to be identical under a different shuffle.
    assert c1.sentences != c2.sentences


def test_make_sva_dataset_invalid_structure(tokenizer):
    with pytest.raises(ValueError, match="structure"):
        make_sva_dataset("invalid_structure", tokenizer=tokenizer)


def test_make_sva_dataset_invalid_split(tokenizer):
    with pytest.raises(ValueError, match="split"):
        make_sva_dataset("simple", split="val", tokenizer=tokenizer)


def test_make_sva_dataset_none_n_uses_all(tokenizer):
    """n=None returns all passing examples (480 for simple/train, 100% pass GPT-2 filter)."""
    clean, _ = make_sva_dataset("simple", "train", n=None, tokenizer=tokenizer, seed=0)
    assert clean.N == 480

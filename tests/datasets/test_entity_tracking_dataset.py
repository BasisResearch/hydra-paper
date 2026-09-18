"""Tests for hydra.datasets.entity_tracking_dataset.

Covers record extraction (entity tracking v1 and v2 sentence formats), single-token filter,
and within-box pairing logic.
"""

from __future__ import annotations

from hydra.datasets.entity_tracking_dataset import (
    _extract_entity_tracking_v1_record,
    _extract_entity_tracking_v2_record,
    _is_single_token_entity_tracking,
    _make_entity_tracking_pairs,
)


class _SPTokenizer:
    """SentencePiece stub with default BOS=True."""

    BOS_ID = 1

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        tokens = [hash(w) % 10000 for w in text.strip().split()]
        return ([self.BOS_ID] + tokens) if add_special_tokens else tokens


_V1_SINGLE = (
    "Box 0 contains the fan, Box 1 contains the bag, Box 2 contains the shoe, "
    "Box 3 is empty. Move the shoe from Box 2 to Box 3. Box 3 contains the shoe."
)

_V1_MULTI = (
    "Box 0 contains the fan, Box 1 contains the bag. "
    "Move the bag from Box 1 to Box 0. Box 0 contains the fan and the bag."
)


def test_extract_v1_single_item():
    result = _extract_entity_tracking_v1_record(_V1_SINGLE)
    assert result is not None
    assert result["answer"] == " shoe"
    assert result["queried_box"] == "3"
    assert result["prefix"].endswith("Box 3 contains the ")


def test_extract_v1_multi_item_returns_none():
    assert _extract_entity_tracking_v1_record(_V1_MULTI) is None


def test_extract_v1_full_prefix_includes_operations():
    result = _extract_entity_tracking_v1_record(_V1_SINGLE)
    assert "Move the shoe" in result["prefix"]


_V2_SINGLE = "The document is in Box X, the pot is in Box T, the magnet is in Box A. Box X contains the document."

_V2_MISSING = "No boxes here."


def test_extract_v2_single_item():
    result = _extract_entity_tracking_v2_record(_V2_SINGLE)
    assert result is not None
    assert result["answer"] == " document"
    assert result["queried_box"] == "X"
    assert result["prefix"].endswith("Box X contains the ")


def test_extract_v2_includes_full_context():
    result = _extract_entity_tracking_v2_record(_V2_SINGLE)
    assert "The document is in Box X" in result["prefix"]


def test_extract_v2_no_match_returns_none():
    assert _extract_entity_tracking_v2_record(_V2_MISSING) is None


def test_is_single_token_entity_tracking_sp_single_word():
    tok = _SPTokenizer()
    assert _is_single_token_entity_tracking({"answer": " shoe"}, tok)


def test_is_single_token_entity_tracking_sp_rejects_multiword():
    tok = _SPTokenizer()
    # Two words = two tokens under BPE stub
    assert not _is_single_token_entity_tracking({"answer": " New York"}, tok)


_PAIR_RECORDS = [
    {"queried_box": "X", "prefix": "p1", "answer": " apple"},
    {"queried_box": "X", "prefix": "p2", "answer": " pear"},
    {"queried_box": "Y", "prefix": "p3", "answer": " hat"},
    {"queried_box": "Y", "prefix": "p4", "answer": " shoe"},
]


def test_make_entity_tracking_pairs_count():
    clean, alt = _make_entity_tracking_pairs(_PAIR_RECORDS, seed=0)
    assert len(clean) == len(alt) == 2


def test_make_entity_tracking_pairs_same_queried_box():
    clean, alt = _make_entity_tracking_pairs(_PAIR_RECORDS, seed=0)
    for c, a in zip(clean, alt):
        assert c["queried_box"] == a["queried_box"]


def test_make_entity_tracking_pairs_cross_paired_answer():
    clean, alt = _make_entity_tracking_pairs(_PAIR_RECORDS, seed=0)
    for c, a in zip(clean, alt):
        assert c["paired_answer"] == a["answer"]
        assert a["paired_answer"] == c["answer"]


def test_make_entity_tracking_pairs_skips_identical_answers():
    records = [
        {"queried_box": "X", "prefix": "p1", "answer": " apple"},
        {"queried_box": "X", "prefix": "p2", "answer": " apple"},  # same → skip
    ]
    clean, alt = _make_entity_tracking_pairs(records, seed=0)
    assert len(clean) == 0

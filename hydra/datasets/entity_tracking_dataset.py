"""Entity tracking datasets, in two variants.

**v1** (Kim & Schuster 2023, ``make_entity_tracking_v1_dataset``):
    Numbered boxes, numops ≥ 1. Move, put and remove operations after the
    initial context change the box contents. Context and query both use
    "Box N contains the OBJECT".

**v2** (from the finetuning paper, ``make_entity_tracking_v2_dataset``):
    Letter-labelled boxes (A–Z), numops=0. Context uses
    "The OBJECT is in Box X"; the query uses "Box X contains the".

``clean[i]`` and ``alternative[i]`` query the same box label and have
different objects in it.
"""

from __future__ import annotations

import importlib.resources
import json
import random
import re
from collections import defaultdict

from hydra.datasets.patch_dataset import PatchDataset


def _extract_entity_tracking_v1_record(sentence: str) -> dict | None:
    """Parse a v1 sentence, ``INITIAL_STATE. [Op1. Op2. ...] Box N contains the OBJECT.``

    :returns: ``{prefix, answer, queried_box}``, or ``None`` if parsing fails,
        e.g. if the queried box contains more than one item.
    """
    idx = sentence.rfind(". ")
    if idx == -1:
        return None
    prefix_base = sentence[:idx]
    query_answer = sentence[idx + 2 :].rstrip(".")

    # Single-item: 'Box N contains the WORD' with no 'and'
    match = re.match(r"(Box (\d+) contains the )(\w+)$", query_answer)
    if match is None:
        return None

    return {
        "prefix": prefix_base + ". " + match.group(1),
        "answer": " " + match.group(3),
        "queried_box": match.group(2),
    }


def _extract_entity_tracking_v2_record(sentence: str) -> dict | None:
    """Parse a v2 sentence, ``The OBJECT is in Box X, ..., Box X contains the OBJECT.``

    :returns: ``{prefix, answer, queried_box}``, or ``None`` if parsing fails.
    """
    idx = sentence.rfind(". ")
    if idx == -1:
        return None
    prefix_base = sentence[:idx]
    query_answer = sentence[idx + 2 :].rstrip(".")

    match = re.match(r"(Box ([A-Z]) contains the )(\w+)$", query_answer)
    if match is None:
        return None

    return {
        "prefix": prefix_base + ". " + match.group(1),
        "answer": " " + match.group(3),
        "queried_box": match.group(2),
    }


def _is_single_token_entity_tracking(record: dict, tokenizer) -> bool:
    """True if ``record["answer"]`` is one token."""
    return PatchDataset._is_single_token((record["answer"], record["answer"]), tokenizer)


def _make_entity_tracking_pairs(records: list[dict], seed: int) -> tuple[list[dict], list[dict]]:
    """Pair consecutive records within each ``queried_box`` group after a shuffle.

    Skips pairs with equal answers.

    :returns: ``(clean_records, alt_records)``, matched by index. Each record
        gets a ``"paired_answer"`` key with the answer of the other side.
    """
    by_box: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        by_box[record["queried_box"]].append(record)

    rng = random.Random(seed)
    clean_records: list[dict] = []
    alt_records: list[dict] = []

    for box_records in by_box.values():
        shuffled = list(box_records)
        rng.shuffle(shuffled)
        for i in range(0, len(shuffled) - 1, 2):
            a, b = shuffled[i], shuffled[i + 1]
            if a["answer"] == b["answer"]:
                continue
            clean_records.append({**a, "paired_answer": b["answer"]})
            alt_records.append({**b, "paired_answer": a["answer"]})

    return clean_records, alt_records


class EntityTrackingDataset(PatchDataset):
    """One side, clean or alternative, of a paired entity tracking dataset (v1 or v2).

    ``correct_tokenIDs`` is this side's object in the queried box;
    ``incorrect_tokenIDs`` is the paired side's.

    :param records: Records with keys ``prefix`` (context and partial query),
        ``answer`` (this side's object, with a leading space) and
        ``paired_answer`` (the other side's), e.g. from
        ``_make_entity_tracking_pairs``.
    :param tokenizer: HuggingFace tokenizer; fetches GPT-2 if ``None``.
    :param prepend_bos: Prepend the tokenizer's BOS token.
    """

    def __init__(
        self,
        records: list[dict],
        tokenizer=None,
        prepend_bos: bool = False,
    ) -> None:
        if tokenizer is None:
            tokenizer = PatchDataset.default_tokenizer()
        self.records = list(records)
        self._ctor_kwargs = {"tokenizer": tokenizer, "prepend_bos": prepend_bos}
        self.N = len(records)

        self.sentences = [r["prefix"] for r in records]
        self.toks = PatchDataset._pad_tokenize(self.sentences, tokenizer, prepend_bos)
        self.correct_tokenIDs: list[int] = [PatchDataset._first_content_token(tokenizer, r["answer"]) for r in records]
        self.incorrect_tokenIDs: list[int] = [
            PatchDataset._first_content_token(tokenizer, r["paired_answer"]) for r in records
        ]


def _load_entity_tracking_records(version: str) -> list[dict]:
    """All records in the bundled JSONL for ``version`` ``"v1"`` or ``"v2"``."""
    if version == "v1":
        ref = importlib.resources.files("hydra") / "data" / "entity_tracking_v1" / "test.jsonl"
    elif version == "v2":
        ref = importlib.resources.files("hydra") / "data" / "entity_tracking_v2" / "train.jsonl"
    else:
        raise ValueError(f"version must be 'v1' or 'v2', got {version!r}")
    text = ref.read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def make_entity_tracking_v1_dataset(
    n: int | None = None,
    tokenizer=None,
    prepend_bos: bool = False,
    filter_single_token: bool = True,
    seed: int = 12,
) -> tuple[EntityTrackingDataset, EntityTrackingDataset]:
    """A paired entity tracking v1 dataset as ``(clean, alternative)``.

    All bundled records have numops ≥ 1 and single-item queried boxes.

    :param n: Number of pairs; ``None`` uses all passing pairs.
    :param tokenizer: HuggingFace tokenizer; fetches GPT-2 if ``None``.
    :param prepend_bos: Prepend the tokenizer's BOS token.
    :param filter_single_token: Drop records whose answer is not one token
        under ``tokenizer``.
    :param seed: Shuffle seed for within-box pairing and subsampling.
    """
    if tokenizer is None:
        tokenizer = PatchDataset.default_tokenizer()

    records = _load_entity_tracking_records("v1")

    if filter_single_token:
        records = [r for r in records if _is_single_token_entity_tracking(r, tokenizer)]

    clean_records, alt_records = _make_entity_tracking_pairs(records, seed=seed)

    if n is not None:
        clean_records = clean_records[:n]
        alt_records = alt_records[:n]

    clean = EntityTrackingDataset(clean_records, tokenizer=tokenizer, prepend_bos=prepend_bos)
    alternative = EntityTrackingDataset(alt_records, tokenizer=tokenizer, prepend_bos=prepend_bos)
    return clean, alternative


def make_entity_tracking_v2_dataset(
    n: int | None = None,
    tokenizer=None,
    prepend_bos: bool = False,
    filter_single_token: bool = True,
    seed: int = 12,
) -> tuple[EntityTrackingDataset, EntityTrackingDataset]:
    """A paired entity tracking v2 dataset (numops=0) as ``(clean, alternative)``.

    :param n: Number of pairs; ``None`` uses all passing pairs.
    :param tokenizer: HuggingFace tokenizer; fetches GPT-2 if ``None``.
    :param prepend_bos: Prepend the tokenizer's BOS token.
    :param filter_single_token: Drop records whose answer is not one token
        under ``tokenizer``.
    :param seed: Shuffle seed for within-box pairing and subsampling.
    """
    if tokenizer is None:
        tokenizer = PatchDataset.default_tokenizer()

    records = _load_entity_tracking_records("v2")

    if filter_single_token:
        records = [r for r in records if _is_single_token_entity_tracking(r, tokenizer)]

    clean_records, alt_records = _make_entity_tracking_pairs(records, seed=seed)

    if n is not None:
        clean_records = clean_records[:n]
        alt_records = alt_records[:n]

    clean = EntityTrackingDataset(clean_records, tokenizer=tokenizer, prepend_bos=prepend_bos)
    alternative = EntityTrackingDataset(alt_records, tokenizer=tokenizer, prepend_bos=prepend_bos)
    return clean, alternative

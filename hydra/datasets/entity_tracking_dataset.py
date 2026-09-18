"""Entity tracking datasets for state-change and static-mapping probing.

Two variants are provided, corresponding to two papers:

**Entity tracking v1** (Kim & Schuster 2023 — ``make_entity_tracking_v1_dataset``):
    Numbered boxes, numops ≥ 1 (move/put/remove operations update box
    contents).  The model must track operations through text; the initial
    context alone does not reveal the final state.  Context and query use
    the same sentence structure ("Box N contains the OBJECT"), but the
    intermediate operations break any naive string-matching shortcut.

**Entity tracking v2** (adapted in finetuning paper — ``make_entity_tracking_v2_dataset``):
    Letter-labelled boxes (A–Z), numops=0 (static state).  Context uses
    "The OBJECT is in Box X" while the query uses "Box X contains the",
    so the model cannot copy-paste from context; it must infer the reverse
    mapping.  Easier than v1 but structurally unambiguous.

Both use the paired format: ``clean[i]`` and ``alternative[i]`` query the
same box label but have different objects in context, giving genuinely
different correct answer tokens.  The factory ``_make_entity_tracking_pairs``
groups records by queried box label and pairs consecutive records within each group.
"""

from __future__ import annotations

import importlib.resources
import json
import random
import re
from collections import defaultdict

from hydra.datasets.patch_dataset import PatchDataset


def _extract_entity_tracking_v1_record(sentence: str) -> dict | None:
    """Parse an entity tracking v1 sentence into a normalized record.

    Entity tracking v1 format: ``INITIAL_STATE. [Op1. Op2. ...] Box N contains the OBJECT.``
    The last period-separated segment is the query-answer.

    :returns: ``{prefix, answer, queried_box}`` or ``None`` if the queried box
        contains multiple items (multi-token answer, identified by 'and' in content).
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
    """Parse an entity tracking v2 sentence into a normalized record.

    Entity tracking v2 format: ``The OBJECT is in Box X, ..., Box X contains the OBJECT.``
    The query segment uses 'box contains' while the context uses 'object is in
    box', preventing trivial string-match.

    :returns: ``{prefix, answer, queried_box}`` or ``None`` if parsing fails.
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
    """Return True if the answer field encodes to exactly one subword token."""
    return PatchDataset._is_single_token((record["answer"], record["answer"]), tokenizer)


def _make_entity_tracking_pairs(records: list[dict], seed: int) -> tuple[list[dict], list[dict]]:
    """Group records by queried_box, shuffle, and pair consecutive entries.

    Each pair ``(clean_rec, alt_rec)`` queries the same box label but has a
    different object in context, providing genuinely different correct token IDs.
    Records whose answer is identical to their paired record's answer are skipped
    (same object in both contexts — no meaningful causal contrast).

    :returns: ``(clean_records, alt_records)`` where ``clean_records[i]`` and
        ``alt_records[i]`` are a matched pair.  Each record gains a
        ``"paired_answer"`` key with the other side's answer.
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
                continue  # identical answers give no causal contrast
            clean_records.append({**a, "paired_answer": b["answer"]})
            alt_records.append({**b, "paired_answer": a["answer"]})

    return clean_records, alt_records


class EntityTrackingDataset(PatchDataset):
    """One side of a paired entity-tracking dataset (v1 or v2).

    ``.sentences`` are the prefix strings (context + partial query, answer
    token excluded).  ``.correct_tokenIDs`` is the object in the queried box
    for this side; ``.incorrect_tokenIDs`` is the paired side's object.

    Records must include both ``"answer"`` (this side's correct object,
    space-prepended) and ``"paired_answer"`` (the other side's object),
    which ``_make_entity_tracking_pairs`` provides.

    :param records: Normalized records with ``prefix``, ``answer``,
        ``paired_answer`` keys.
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
    """Load normalized records from the bundled JSONL for entity tracking v1 or v2."""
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
    """Load a paired entity tracking v1 dataset (numops ≥ 1), returning ``(clean, alternative)``.

    All bundled records have numops ≥ 1 and single-item queried boxes.
    The filter at load time additionally checks that the object word is a
    single subword under the passed tokenizer (for non-GPT-2 tokenizers).

    :param n: Number of pairs; ``None`` uses all passing pairs.
    :param tokenizer: HuggingFace tokenizer; fetches GPT-2 if ``None``.
    :param prepend_bos: Prepend the tokenizer's BOS token.
    :param filter_single_token: Drop records whose answer is not a single
        subword token under ``tokenizer``.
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
    """Load a paired entity tracking v2 dataset (numops=0, restructured context), returning ``(clean, alternative)``.

    All bundled records are static (no operations).  Context uses
    "The OBJECT is in Box X" while the query uses "Box X contains the",
    so the model must infer the reverse mapping rather than copy-pasting.

    :param n: Number of pairs; ``None`` uses all passing pairs.
    :param tokenizer: HuggingFace tokenizer; fetches GPT-2 if ``None``.
    :param prepend_bos: Prepend the tokenizer's BOS token.
    :param filter_single_token: Drop records whose answer is not a single
        subword token under ``tokenizer``.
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

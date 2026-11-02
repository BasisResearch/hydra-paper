"""Greater-than dataset (Hanna et al. 2023).

Sentences follow the template ``"The <noun> lasted from the year XXYY to the
year XX"``; the model should put more probability on year completions ``> YY``.
Each record pairs a clean prefix (real start year) with an alternative prefix
whose start year is ``XX01``::

    clean:       "The war lasted from the year 1732 to the year 17"
    alternative: "The war lasted from the year 1701 to the year 17"
    years_YY:    32   (the threshold)

The data is ``data/greater-than/gpt2.csv`` from ``hannamw/eap-ig-faithfulness``,
filtered so every year is two GPT-2 tokens ``[XX][YY]``.

:func:`make_greater_than_dataset` returns ``(clean, alternative)``, which
:class:`~hydra.pci.PCI` takes as ``i_s`` / ``i_n``.
"""

from __future__ import annotations

import csv
import importlib.resources
import io
from typing import Literal

import torch

from hydra.datasets.patch_dataset import PatchDataset


def _load_records() -> list[dict]:
    """All rows of the bundled greater-than CSV."""
    ref = importlib.resources.files("hydra") / "data" / "greater_than" / "gpt2.csv"
    text = ref.read_text(encoding="utf-8")
    return list(csv.DictReader(io.StringIO(text)))


def _is_single_token(record: dict, tokenizer) -> bool:
    """True if ``YY + 1`` and ``YY`` are each one token."""
    yy = int(record["correct_idx"])
    return PatchDataset._is_single_token((f"{yy + 1:02d}", f"{yy:02d}"), tokenizer)


class GreaterThanDataset(PatchDataset):
    """One side, clean or alternative, of a paired greater-than dataset.

    ``years_YY`` is the per-pair threshold, equal on both sides.
    ``correct_tokenIDs[i]`` is the ID of the two-digit string ``YY + 1`` and
    ``incorrect_tokenIDs[i]`` that of ``YY``, both encoded without a leading space.

    :param records: Raw CSV dicts with keys ``clean``, ``corrupted``,
        ``correct_idx``.
    :param side: ``"clean"`` selects the ``clean`` column; ``"alternative"``
        the ``corrupted`` column.
    :param tokenizer: HuggingFace tokenizer; fetches GPT-2 if ``None``.
    :param prepend_bos: Prepend the tokenizer's BOS token to every sentence.
    """

    def __init__(
        self,
        records: list[dict],
        side: Literal["clean", "alternative"],
        tokenizer=None,
        prepend_bos: bool = False,
    ) -> None:
        if tokenizer is None:
            tokenizer = PatchDataset.default_tokenizer()
        self.tokenizer = tokenizer
        self.records = list(records)
        self.side = side
        self.prepend_bos = prepend_bos
        self.N = len(self.records)

        column = "clean" if side == "clean" else "corrupted"
        self.sentences = [r[column] for r in self.records]
        self.years_YY = torch.tensor([int(r["correct_idx"]) for r in self.records], dtype=torch.long)

        self.correct_tokenIDs = [
            PatchDataset._first_content_token(tokenizer, f"{int(yy) + 1:02d}") for yy in self.years_YY.tolist()
        ]
        self.incorrect_tokenIDs = [
            PatchDataset._first_content_token(tokenizer, f"{int(yy):02d}") for yy in self.years_YY.tolist()
        ]

        self.toks = PatchDataset._pad_tokenize(self.sentences, tokenizer, prepend_bos)

        self.word_idx: dict[str, torch.Tensor] = {"end": PatchDataset._end_positions(self.toks, tokenizer)}

        self._ctor_kwargs = {"side": self.side, "tokenizer": self.tokenizer, "prepend_bos": self.prepend_bos}


def make_greater_than_dataset(
    n: int | None = None,
    tokenizer=None,
    prepend_bos: bool = False,
    filter_single_token: bool = True,
    seed: int = 12,
) -> tuple[GreaterThanDataset, GreaterThanDataset]:
    """A paired greater-than dataset as ``(clean, alternative)``, matched by index.

    :param n: Number of examples after shuffling; ``None`` uses all rows.
    :param tokenizer: HuggingFace tokenizer; fetches GPT-2 if ``None``.
    :param prepend_bos: Prepend the tokenizer's BOS token to every sentence.
    :param filter_single_token: If ``True``, drop records where either answer
        (``YY`` or ``YY+1``) is more than one token. A no-op for GPT-2.
    :param seed: Seed for the shuffle applied before subsampling with ``n``.
    :raises ValueError: if ``filter_single_token`` leaves no records.
    """
    if tokenizer is None:
        tokenizer = PatchDataset.default_tokenizer()

    records = _load_records()

    if filter_single_token:
        kept = [r for r in records if _is_single_token(r, tokenizer)]
        if not kept:
            raise ValueError(
                f"filter_single_token dropped all {len(records)} records: {type(tokenizer).__name__} spells no "
                "two-digit year in a single token. Unlike the arithmetic task, dropping the filter does not "
                "rescue this one: the contrast is YY+1 against YY, and under a digit-splitting tokenizer those "
                "two share a leading token whenever they share a tens digit, so the correct answer and the foil "
                "would collide. Scoring this task on such a tokenizer needs a multi-token target."
            )
        records = kept

    records = PatchDataset._shuffle_and_subsample(records, seed, n)

    clean = GreaterThanDataset(records, side="clean", tokenizer=tokenizer, prepend_bos=prepend_bos)
    alternative = GreaterThanDataset(records, side="alternative", tokenizer=tokenizer, prepend_bos=prepend_bos)
    return clean, alternative

"""Greater-than dataset (Hanna et al. 2023) for mechanistic probing.

Sentences follow the template ``"The <noun> lasted from the year XXYY to the
year XX"``; the model should put more probability on year completions ``> YY``.
Each record pairs a clean prefix (real start year) with an alternative prefix
whose start year is forced to ``XX01``, removing the greater-than constraint::

    clean:       "The war lasted from the year 1732 to the year 17"
    alternative: "The war lasted from the year 1701 to the year 17"
    years_YY:    32   (the threshold; the metric compares P(year > 32) vs P(year <= 32))

The data is the GPT-2-pretokenized CSV from ``hannamw/eap-ig-faithfulness``
(``data/greater-than/gpt2.csv``), already filtered so every year tokenizes as
two tokens ``[XX][YY]`` (Hanna et al. exclude single-token years, since the model
would otherwise never emit ``[17][00]`` when ``1700`` is one token).

The factory :func:`make_greater_than_dataset` returns a ``(clean, alternative)``
pair analogous to :func:`~hydra.datasets.sva_dataset.make_sva_dataset`, whose
``.sentences`` feed directly into :class:`~hydra.pci.PCI` as ``i_s`` / ``i_n``.
"""

from __future__ import annotations

import csv
import importlib.resources
import io
from typing import Literal

import torch

from hydra.datasets.patch_dataset import PatchDataset


def _load_records() -> list[dict]:
    """Read all rows from the bundled GPT-2 greater-than CSV."""
    ref = importlib.resources.files("hydra") / "data" / "greater_than" / "gpt2.csv"
    text = ref.read_text(encoding="utf-8")
    return list(csv.DictReader(io.StringIO(text)))


def _is_single_token(record: dict, tokenizer) -> bool:
    """Return True if both answer tokens (YY+1 and YY) are single subwords.

    The bundled CSV was pre-filtered for GPT-2; other tokenizers may split
    two-digit year strings differently.
    """
    yy = int(record["correct_idx"])
    return PatchDataset._is_single_token((f"{yy + 1:02d}", f"{yy:02d}"), tokenizer)


class GreaterThanDataset(PatchDataset):
    """One side of a paired greater-than dataset.

    Holds either the clean (real start year) or alternative (``XX01`` start
    year) half.  ``.sentences`` and ``.toks`` feed :class:`~hydra.pci.PCI` as
    ``i_s`` / ``i_n``; ``.years_YY`` is the per-prompt threshold the task metric
    scores against (shared by both sides, since it is a property of the pair).

    ``correct_tokenIDs[i]`` is the vocab ID of the two-digit string ``YY + 1``
    (the smallest year strictly greater than the threshold).
    ``incorrect_tokenIDs[i]`` is the vocab ID of the two-digit string ``YY``
    (the threshold itself, which is not strictly greater).  Both are encoded
    without a space prefix, as they appear bare after ``"...to the year 13"``.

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
        # The YY threshold is a property of the pair, so it is identical on
        # both sides; the metric reads it to split years into > YY and <= YY.
        self.years_YY = torch.tensor([int(r["correct_idx"]) for r in self.records], dtype=torch.long)

        # Single-token proxy for the ABC contract: YY+1 is the smallest strictly
        # correct year; YY is the boundary year (not strictly greater). This uses
        # _first_content_token, not a plain encode(...)[0], so a digit-splitting
        # tokenizer that also splits off a leading marker token cannot silently
        # score the wrong id (see arithmetic_dataset.py).
        self.correct_tokenIDs = [
            PatchDataset._first_content_token(tokenizer, f"{int(yy) + 1:02d}") for yy in self.years_YY.tolist()
        ]
        self.incorrect_tokenIDs = [
            PatchDataset._first_content_token(tokenizer, f"{int(yy):02d}") for yy in self.years_YY.tolist()
        ]

        self.toks = PatchDataset._pad_tokenize(self.sentences, tokenizer, prepend_bos)

        # word_idx: end position (last real token) for each sequence.
        self.word_idx: dict[str, torch.Tensor] = {"end": PatchDataset._end_positions(self.toks, tokenizer)}

        self._ctor_kwargs = {"side": self.side, "tokenizer": self.tokenizer, "prepend_bos": self.prepend_bos}


def make_greater_than_dataset(
    n: int | None = None,
    tokenizer=None,
    prepend_bos: bool = False,
    filter_single_token: bool = True,
    seed: int = 12,
) -> tuple[GreaterThanDataset, GreaterThanDataset]:
    """Load a paired greater-than dataset, returning ``(clean, alternative)``.

    ``clean.sentences[i]`` and ``alternative.sentences[i]`` come from the same
    source row (a matched pair), and ``clean.years_YY == alternative.years_YY``.

    :param n: Number of examples after shuffling; ``None`` uses all rows.
    :param tokenizer: HuggingFace tokenizer; fetches GPT-2 if ``None``.
    :param prepend_bos: Prepend the tokenizer's BOS token to every sentence.
    :param filter_single_token: If ``True``, drop records where either answer
        token (``YY`` or ``YY+1``) encodes to more than one subword. The
        bundled CSV is pre-filtered for GPT-2; pass this to protect other
        tokenizers such as Llama or Qwen.
    :param seed: Seed for the shuffle applied before subsampling with ``n``.
    :returns: ``(clean, alternative)``: a factual/counterfactual pair whose
        ``.sentences`` feed directly into :class:`~hydra.pci.PCI`.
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

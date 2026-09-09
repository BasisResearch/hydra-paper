"""Induction dataset (repeated random tokens) for mechanistic probing.

A prompt is a random block of single-token words repeated, so the model must use
induction (copying what followed the current token last time it appeared) to
predict the continuation.  Each record pairs a clean prompt with an alternative
that differs only in the single flip token at the block boundary::

    clean:       "oak map bat ... pen rat hat oak map bat ... pen rat"  ->  " hat"
    alternative: "oak map bat ... pen rat cow oak map bat ... pen rat"  ->  " cow"

Both prompts are correct for themselves and identical except that one flip token,
so the induction target flips (hat vs cow) while everything else is held fixed.
Answers are single tokens.

Unlike the file-backed datasets this one is generated (no bundled data), so
:func:`make_induction_dataset` takes ``n``/``seq_len``/``seed`` and mirrors
:func:`~hydra.datasets.ioi_dataset.make_ioi_dataset`'s ``(clean, alternative)``
return, whose ``.sentences`` feed directly into :class:`~hydra.pci.PCI`.
"""

from __future__ import annotations

import random
from typing import Literal

import torch

from hydra.datasets.patch_dataset import PatchDataset

# Short common words, most of which are single GPT-2 tokens with a leading space.
# The generator filters this against whatever tokenizer is passed, so only genuine
# single-token words survive, keeping the target a single token on both sides.
_WORD_POOL = (
    "cat dog sun run red big box car cup pen key hat map bus egg jam owl fox cow pig hen bee ant "
    "rat bat log mud oak elm ash fig yak arm bag bed bell bird boat book bell cake card coat corn "
    "desk doll door drum duck farm fish flag frog gate goat gold hand hill horn king lamp leaf lion "
    "milk moon nest nose page pond rain ring road rope rose seed ship shoe snow star tent tree wall "
    "wind wing wolf yard"
).split()


def _single_token_words(tokenizer) -> list[str]:
    """Words from the pool that encode to one token with a leading space."""
    seen: set[str] = set()
    words = []
    for w in _WORD_POOL:
        if w not in seen and len(tokenizer(" " + w, add_special_tokens=False).input_ids) == 1:
            seen.add(w)
            words.append(w)
    return words


def _gen_records(n: int, seq_len: int, words: list[str], seed: int) -> list[dict]:
    """Generate ``n`` induction records: a shared body plus a clean/alt flip token."""
    if seq_len + 1 > len(words):
        raise ValueError(f"seq_len+1 ({seq_len + 1}) exceeds the {len(words)} available single-token words")
    rng = random.Random(seed)
    records = []
    for _ in range(n):
        sample = rng.sample(words, seq_len + 1)
        body, ts, tn = sample[: seq_len - 1], sample[seq_len - 1], sample[seq_len]
        records.append({"body": body, "clean_answer": ts, "patch_answer": tn})
    return records


class InductionDataset(PatchDataset):
    """One side of a paired induction dataset.

    ``.sentences`` and ``.toks`` feed :class:`~hydra.pci.PCI` as ``i_s`` / ``i_n``;
    ``.correct_tokenIDs`` / ``.incorrect_tokenIDs`` are the induction target and
    its counterpart for this side (mirrors :class:`~hydra.datasets.sva_dataset.SVADataset`).

    Sentences carry a leading space so every word (including the first) is a
    single token, which keeps the two sides token-aligned and equal length.

    :param records: Dicts with keys ``body`` (list of words), ``clean_answer``,
        ``patch_answer``.
    :param side: ``"clean"`` puts ``clean_answer`` at the flip position (target
        ``clean_answer``); ``"alternative"`` puts ``patch_answer`` there.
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

        if side == "clean":
            flip = [r["clean_answer"] for r in self.records]
            correct = [r["clean_answer"] for r in self.records]
            incorrect = [r["patch_answer"] for r in self.records]
        else:
            flip = [r["patch_answer"] for r in self.records]
            correct = [r["patch_answer"] for r in self.records]
            incorrect = [r["clean_answer"] for r in self.records]

        # block + flip token + block[:-1]; leading space so the first word tokenizes
        # the same as the rest. The model predicts the flip token by induction.
        self.sentences = [" " + " ".join(r["body"] + [f] + r["body"]) for r, f in zip(self.records, flip)]

        self.toks = PatchDataset._pad_tokenize(self.sentences, tokenizer, prepend_bos)

        self.correct_tokenIDs: list[int] = [PatchDataset._first_content_token(tokenizer, " " + a) for a in correct]
        self.incorrect_tokenIDs: list[int] = [PatchDataset._first_content_token(tokenizer, " " + a) for a in incorrect]

        # word_idx: end position (last real token) for each sequence.
        self.word_idx: dict[str, torch.Tensor] = {"end": PatchDataset._end_positions(self.toks, tokenizer)}

        self._ctor_kwargs = {"side": self.side, "tokenizer": self.tokenizer, "prepend_bos": self.prepend_bos}


def make_induction_dataset(
    n: int = 100,
    seq_len: int = 12,
    tokenizer=None,
    prepend_bos: bool = False,
    seed: int = 12,
) -> tuple[InductionDataset, InductionDataset]:
    """Generate a paired induction dataset, returning ``(clean, alternative)``.

    ``clean.sentences[i]`` and ``alternative.sentences[i]`` share the same random
    body and differ only in the flip token, so they are a matched pair.

    :param n: Number of prompt pairs to generate.
    :param seq_len: Block length; each prompt uses ``seq_len + 1`` distinct words.
    :param tokenizer: HuggingFace tokenizer; fetches GPT-2 if ``None``.
    :param prepend_bos: Prepend the tokenizer's BOS token to every sentence.
    :param seed: Seed for word sampling.
    :returns: ``(clean, alternative)``: a factual/counterfactual pair whose
        ``.sentences`` feed directly into :class:`~hydra.pci.PCI`.
    """
    if tokenizer is None:
        tokenizer = PatchDataset.default_tokenizer()

    words = _single_token_words(tokenizer)
    records = _gen_records(n, seq_len, words, seed)

    clean = InductionDataset(records, side="clean", tokenizer=tokenizer, prepend_bos=prepend_bos)
    alternative = InductionDataset(records, side="alternative", tokenizer=tokenizer, prepend_bos=prepend_bos)
    return clean, alternative

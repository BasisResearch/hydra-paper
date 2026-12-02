"""Induction dataset of repeated random single-token words.

A prompt is a random block of words, a flip token, and the block again; the
answer is the flip token. Each record pairs a clean prompt with an alternative
that differs only in the flip token::

    clean:       "oak map bat ... pen rat hat oak map bat ... pen rat"  ->  " hat"
    alternative: "oak map bat ... pen rat cow oak map bat ... pen rat"  ->  " cow"

:func:`make_induction_dataset` generates the records and returns
``(clean, alternative)``.
"""

from __future__ import annotations

import random
from typing import Literal

import torch

from hydra.datasets.patch_dataset import PatchDataset

# Short common words; _single_token_words keeps those that are one token.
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
    """``n`` records, each a ``body`` of ``seq_len - 1`` words and two flip tokens."""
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
    """One side, clean or alternative, of a paired induction dataset.

    Sentences start with a space. Every word is then one token, and the two
    sides are token-aligned.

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

        # body + flip token + body
        self.sentences = [" " + " ".join(r["body"] + [f] + r["body"]) for r, f in zip(self.records, flip)]

        self.toks = PatchDataset._pad_tokenize(self.sentences, tokenizer, prepend_bos)

        self.correct_tokenIDs: list[int] = [PatchDataset._first_content_token(tokenizer, " " + a) for a in correct]
        self.incorrect_tokenIDs: list[int] = [PatchDataset._first_content_token(tokenizer, " " + a) for a in incorrect]

        self.word_idx: dict[str, torch.Tensor] = {"end": PatchDataset._end_positions(self.toks, tokenizer)}

        self._ctor_kwargs = {"side": self.side, "tokenizer": self.tokenizer, "prepend_bos": self.prepend_bos}


def make_induction_dataset(
    n: int = 100,
    seq_len: int = 12,
    tokenizer=None,
    prepend_bos: bool = False,
    seed: int = 12,
) -> tuple[InductionDataset, InductionDataset]:
    """A generated paired induction dataset as ``(clean, alternative)``, matched by index.

    :param n: Number of prompt pairs to generate.
    :param seq_len: Block length; each prompt uses ``seq_len + 1`` distinct words.
    :param tokenizer: HuggingFace tokenizer; fetches GPT-2 if ``None``.
    :param prepend_bos: Prepend the tokenizer's BOS token to every sentence.
    :param seed: Seed for word sampling.
    :raises ValueError: if ``seq_len + 1`` exceeds the number of single-token words.
    """
    if tokenizer is None:
        tokenizer = PatchDataset.default_tokenizer()

    words = _single_token_words(tokenizer)
    records = _gen_records(n, seq_len, words, seed)

    clean = InductionDataset(records, side="clean", tokenizer=tokenizer, prepend_bos=prepend_bos)
    alternative = InductionDataset(records, side="alternative", tokenizer=tokenizer, prepend_bos=prepend_bos)
    return clean, alternative

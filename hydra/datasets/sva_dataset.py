"""Subject-verb agreement (SVA) dataset.

Each record pairs a clean prefix with an alternative prefix that differs only
in subject number::

    clean_prefix:   "The friends"  ->  clean_answer:   " have"
    patch_prefix:   "The friend"   ->  patch_answer:   " has"

:func:`make_sva_dataset` returns ``(clean, alternative)``, which
:class:`~hydra.pci.PCI` takes as ``i_s`` / ``i_n``.
"""

from __future__ import annotations

import importlib.resources
import json
from typing import Literal

import torch

from hydra.datasets.patch_dataset import PatchDataset

# Role of each word position per structure. None marks a function word with no
# entry in word_idx.
_TEMPLATES: dict[str, list[str | None]] = {
    "simple": [None, "subj"],
    "nounpp": [None, "subj", None, None, "attractor"],
    "rc": [None, "subj", None, None, "attractor", "verb_dist"],
    "within_rc": [None, "subj", None, None, "attractor"],
}

_STRUCTURES: tuple[str, ...] = tuple(_TEMPLATES)
_SPLITS: tuple[str, ...] = ("train", "test")


def _load_records(structure: str, split: str) -> list[dict]:
    """All records in the bundled JSON-lines file for one structure and split."""
    filename = f"{structure}_{split}.json"
    ref = importlib.resources.files("hydra") / "data" / "sva" / filename
    text = ref.read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def _is_single_token(record: dict, tokenizer) -> bool:
    """:meth:`PatchDataset._is_single_token` on ``record``'s two answers."""
    return PatchDataset._is_single_token((record["clean_answer"], record["patch_answer"]), tokenizer)


def _word_spans(prefix: str, tokenizer, prepend_bos: bool) -> list[tuple[int, int]]:
    """Inclusive ``(start, end)`` token span of each space-delimited word in ``prefix``.

    :param prefix: The prefix string, without BOS or answer token.
    :param prepend_bos: Whether a BOS token occupies position 0.
    """
    words = prefix.split()
    spans: list[tuple[int, int]] = []
    pos = int(prepend_bos)
    for i, word in enumerate(words):
        # GPT-2-style: leading space on every word except the first.
        tok_str = (" " + word) if i > 0 else word
        n = len(tokenizer.encode(tok_str))
        spans.append((pos, pos + n - 1))
        pos += n
    return spans


def _compute_word_idx(
    sentences: list[str],
    structure: str,
    tokenizer,
    toks: torch.Tensor,
    prepend_bos: bool,
) -> dict[str, torch.Tensor]:
    """Token position of each word role, per example.

    :param sentences: Prefix strings for this side of the dataset.
    :param structure: Syntactic structure; selects the template.
    :param toks: Tokenized and padded sentences, shape ``[N, seq]``.
    :param prepend_bos: Whether a BOS token occupies position 0.
    :returns: Role name to ``LongTensor`` of shape ``(N,)`` holding the
        position of the last token of that role's word. Keys: ``"end"``
        (last real token) and ``"subj"`` always; ``"attractor"`` for
        nounpp/rc/within_rc; ``"verb_dist"`` for rc only.
    """
    template = _TEMPLATES[structure]
    role_positions: dict[str, list[int]] = {}

    for sentence in sentences:
        spans = _word_spans(sentence, tokenizer, prepend_bos)
        for role, span in zip(template, spans):
            if role is not None:
                role_positions.setdefault(role, []).append(span[1])

    idx = {role: torch.tensor(positions) for role, positions in role_positions.items()}
    idx["end"] = PatchDataset._end_positions(toks, tokenizer)
    return idx


class SVADataset(PatchDataset):
    """One side, clean or alternative, of a paired SVA dataset.

    :param records: Raw dicts from the SVA JSON files; each must have keys
        ``clean_prefix``, ``patch_prefix``, ``clean_answer``, ``patch_answer``.
    :param side: ``"clean"`` uses ``clean_prefix`` / ``clean_answer`` as the
        correct side; ``"alternative"`` uses ``patch_prefix`` / ``patch_answer``.
    :param structure: Syntactic structure name; controls ``word_idx`` keys.
    :param tokenizer: HuggingFace tokenizer; fetches GPT-2 if ``None``.
    :param prepend_bos: Prepend the tokenizer's BOS token to every sentence.
    """

    def __init__(
        self,
        records: list[dict],
        side: Literal["clean", "alternative"],
        structure: str,
        tokenizer=None,
        prepend_bos: bool = False,
    ) -> None:
        if tokenizer is None:
            tokenizer = PatchDataset.default_tokenizer()
        self.tokenizer = tokenizer
        self.records = list(records)
        self.side = side
        self.structure = structure
        self.prepend_bos = prepend_bos
        self.N = len(records)

        if side == "clean":
            self.sentences = [r["clean_prefix"] for r in records]
            correct_answers = [r["clean_answer"] for r in records]
            incorrect_answers = [r["patch_answer"] for r in records]
        else:
            self.sentences = [r["patch_prefix"] for r in records]
            correct_answers = [r["patch_answer"] for r in records]
            incorrect_answers = [r["clean_answer"] for r in records]

        self.toks = PatchDataset._pad_tokenize(self.sentences, tokenizer, prepend_bos)

        self.correct_tokenIDs: list[int] = [PatchDataset._first_content_token(tokenizer, a) for a in correct_answers]
        self.incorrect_tokenIDs: list[int] = [
            PatchDataset._first_content_token(tokenizer, a) for a in incorrect_answers
        ]
        self.word_idx = _compute_word_idx(self.sentences, structure, tokenizer, self.toks, prepend_bos)

        self._ctor_kwargs = {
            "side": self.side,
            "structure": self.structure,
            "tokenizer": self.tokenizer,
            "prepend_bos": self.prepend_bos,
        }


def make_sva_dataset(
    structure: str,
    split: str = "train",
    n: int | None = None,
    tokenizer=None,
    prepend_bos: bool = False,
    filter_single_token: bool = True,
    seed: int = 12,
) -> tuple[SVADataset, SVADataset]:
    """A paired SVA dataset as ``(clean, alternative)``, matched by index.

    :param structure: Syntactic structure: ``"simple"``, ``"nounpp"``,
        ``"rc"``, or ``"within_rc"``.
    :param split: ``"train"`` or ``"test"``.
    :param n: Number of examples after filtering and shuffling; ``None``
        uses all passing examples.
    :param tokenizer: HuggingFace tokenizer; fetches GPT-2 if ``None``.
    :param prepend_bos: Prepend the tokenizer's BOS token to every sentence.
    :param filter_single_token: If ``True``, drop records where either
        answer string is more than one token in ``tokenizer``. A no-op for
        GPT-2.
    :param seed: Seed for the shuffle applied before subsampling with ``n``.
    :raises ValueError: if ``structure`` or ``split`` is not recognised.
    """
    if structure not in _STRUCTURES:
        raise ValueError(f"structure must be one of {_STRUCTURES}, got {structure!r}")
    if split not in _SPLITS:
        raise ValueError(f"split must be one of {_SPLITS}, got {split!r}")

    if tokenizer is None:
        tokenizer = PatchDataset.default_tokenizer()

    records = _load_records(structure, split)

    if filter_single_token:
        records = [r for r in records if _is_single_token(r, tokenizer)]

    records = PatchDataset._shuffle_and_subsample(records, seed, n)

    clean = SVADataset(
        records,
        side="clean",
        structure=structure,
        tokenizer=tokenizer,
        prepend_bos=prepend_bos,
    )
    alternative = SVADataset(
        records,
        side="alternative",
        structure=structure,
        tokenizer=tokenizer,
        prepend_bos=prepend_bos,
    )
    return clean, alternative

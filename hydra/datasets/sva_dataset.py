"""Subject-verb agreement dataset for grammaticality probing.

Four syntactic structures capture different attractor configurations.
Each record pairs a clean (factual) prefix with an alternative
(counterfactual) prefix that differs only in subject number::

    clean_prefix:   "The friends"  ->  clean_answer:   " have"
    patch_prefix:   "The friend"   ->  patch_answer:   " has"

The factory :func:`make_sva_dataset` returns a ``(clean, alternative)``
pair analogous to :func:`~hydra.datasets.ioi_dataset.make_ioi_dataset`'s
``(clean, alternative)`` return, feeding directly into
:class:`~hydra.pci.PCI` as ``i_s`` / ``i_n``.
"""

from __future__ import annotations

import importlib.resources
import json
from typing import Literal

import torch

from hydra.datasets.patch_dataset import PatchDataset

# Template roles for each word position in a given structure.
# None entries are function words (determiners, prepositions, complementisers)
# that are not assigned a semantic role in word_idx.
_TEMPLATES: dict[str, list[str | None]] = {
    "simple": [None, "subj"],
    "nounpp": [None, "subj", None, None, "attractor"],
    "rc": [None, "subj", None, None, "attractor", "verb_dist"],
    "within_rc": [None, "subj", None, None, "attractor"],
}

_STRUCTURES: tuple[str, ...] = tuple(_TEMPLATES)
_SPLITS: tuple[str, ...] = ("train", "test")


def _load_records(structure: str, split: str) -> list[dict]:
    """Read all JSON records from the bundled data file for one structure/split."""
    filename = f"{structure}_{split}.json"
    ref = importlib.resources.files("hydra") / "data" / "sva" / filename
    text = ref.read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def _is_single_token(record: dict, tokenizer) -> bool:
    """Return True if both answer strings encode to exactly one subword token.

    Adapts ``record``'s two answer fields to :meth:`PatchDataset._is_single_token`.
    """
    return PatchDataset._is_single_token((record["clean_answer"], record["patch_answer"]), tokenizer)


def _word_spans(prefix: str, tokenizer, prepend_bos: bool) -> list[tuple[int, int]]:
    """Token spans (start, end inclusive) for each space-delimited word in prefix.

    :param prefix: The raw prefix string (no BOS, no answer token).
    :param tokenizer: HuggingFace tokenizer.
    :param prepend_bos: Whether a BOS token occupies position 0, shifting
        all word spans right by one.
    :returns: One ``(start, end)`` pair per space-split word, in order.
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
    """Build per-example token-position tensors for each semantic word role.

    :param sentences: Prefix strings for this side of the dataset.
    :param structure: Syntactic structure; selects which template to apply.
    :param tokenizer: Tokenizer used to measure per-word token counts.
    :param toks: Tokenized and padded sentences, shape ``[N, seq]``.
    :param prepend_bos: Whether a BOS token occupies position 0.
    :returns: Dict mapping role name -> ``LongTensor`` of shape ``(N,)``,
        each value being the last-token position of that role's word.
        Always includes ``"end"`` (last real token); includes ``"subj"``
        for all structures; ``"attractor"`` for nounpp/rc/within_rc;
        ``"verb_dist"`` for rc only.
    """
    template = _TEMPLATES[structure]
    role_positions: dict[str, list[int]] = {}

    for sentence in sentences:
        # Map each template role to the last subword of its word.
        spans = _word_spans(sentence, tokenizer, prepend_bos)
        for role, span in zip(template, spans):
            if role is not None:
                role_positions.setdefault(role, []).append(span[1])

    idx = {role: torch.tensor(positions) for role, positions in role_positions.items()}
    # PatchDataset._end_positions takes the last non-pad position in each row
    # directly, so a BOS token that happens to share the pad id (GPT-2:
    # bos == eos == pad) at position 0 can't be mistaken for padding. The
    # search only cares about the tail of the row.
    idx["end"] = PatchDataset._end_positions(toks, tokenizer)
    return idx


class SVADataset(PatchDataset):
    """One side of a paired subject-verb agreement dataset.

    Holds either the clean (factual) or alternative (counterfactual) half of
    a set of SVA records. The interface mirrors
    :class:`~hydra.datasets.ioi_dataset.IOIDataset`: ``.sentences`` and ``.toks``
    feed directly into :class:`~hydra.pci.PCI` as ``i_s`` or ``i_n``.

    :param records: Raw dicts from the SVA JSON files; each must have keys
        ``clean_prefix``, ``patch_prefix``, ``clean_answer``, ``patch_answer``.
    :param side: ``"clean"`` selects ``clean_prefix`` / ``clean_answer`` as
        the factual side; ``"alternative"`` selects ``patch_prefix`` /
        ``patch_answer``.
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

        # Tokenize the prefix strings (the answer token is excluded; the model predicts it).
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
    """Load a paired SVA dataset, returning ``(clean, alternative)``.

    Analogous to :func:`~hydra.datasets.ioi_dataset.make_ioi_dataset`.
    ``clean.sentences[i]`` and ``alternative.sentences[i]`` always come
    from the same source record (i.e., they are a matched pair).

    :param structure: Syntactic structure: ``"simple"``, ``"nounpp"``,
        ``"rc"``, or ``"within_rc"``.
    :param split: ``"train"`` or ``"test"``.
    :param n: Number of examples after filtering and shuffling; ``None``
        uses all passing examples.
    :param tokenizer: HuggingFace tokenizer; fetches GPT-2 if ``None``.
    :param prepend_bos: Prepend the tokenizer's BOS token to every sentence.
    :param filter_single_token: If ``True``, drop records where either
        answer string encodes to more than one subword in ``tokenizer``.
        All eight SVA answer verbs are single GPT-2 tokens, so this is a
        no-op for the default tokenizer but protects other tokenizers.
    :param seed: Seed for the shuffle applied before subsampling with ``n``.
    :raises ValueError: if ``structure`` or ``split`` is not recognised.
    :returns: ``(clean, alternative)``: a factual/counterfactual pair whose
        ``.sentences`` feed directly into :class:`~hydra.pci.PCI` as
        ``i_s`` / ``i_n``.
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

    # Shuffle before subsampling so the seed controls which examples are drawn,
    # not just their internal order in the source file.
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

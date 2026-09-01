"""Arithmetic (addition / subtraction) datasets for mechanistic probing.

Seven counterfactual types isolate specific digit-level mechanisms::

    random       : both operands differ (baseline ablation)
    ones_op1     : ones digit of operand 1 changed
    ones_op2     : ones digit of operand 2 changed
    tens_op1     : tens digit of operand 1 changed
    tens_op2     : tens digit of operand 2 changed
    ones_carry   : ones-place carry/borrow toggled
    tens_carry   : tens-place carry/borrow toggled

Each record pairs a clean (factual) prompt with an alternative
(counterfactual) prompt that differs only in the way the counterfactual
type prescribes::

    clean_prefix:  "Q: How much is 27 plus 64? A:"  ->  clean_answer:  " 91"
    patch_prefix:  "Q: How much is 72 plus 37? A:"  ->  patch_answer:  " 109"

The factory :func:`make_arithmetic_dataset` returns a ``(clean, alternative)``
pair analogous to :func:`~hydra.datasets.sva_dataset.make_sva_dataset`'s return,
feeding directly into :class:`~hydra.pci.PCI` as ``i_s`` / ``i_n``.
"""

from __future__ import annotations

import importlib.resources
import json
from typing import Literal

import torch

from hydra.datasets.patch_dataset import PatchDataset

_OPERATIONS: tuple[str, ...] = ("addition", "subtraction")

_COUNTERFACTUAL_TYPES: tuple[str, ...] = (
    "random",
    "ones_op1",
    "ones_op2",
    "tens_op1",
    "tens_op2",
    "ones_carry",
    "tens_carry",
)

_SPLITS: tuple[str, ...] = ("train", "test")


def _load_records(operation: str, counterfactual: str, split: str) -> list[dict]:
    """Read all JSON records from the bundled data file."""
    filename = f"{counterfactual}_{split}.json"
    ref = importlib.resources.files("hydra") / "data" / f"arithmetic_{operation}" / filename
    text = ref.read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def _is_single_token(record: dict, tokenizer) -> bool:
    """Return True if both answer strings encode to exactly one subword token.

    Adapts ``record``'s two answer fields to :meth:`PatchDataset._is_single_token`.
    """
    return PatchDataset._is_single_token((record["clean_answer"], record["patch_answer"]), tokenizer)


# Re-exported for callers that import it directly from this module. Kept here
# because arithmetic answers (digit strings under a digit-splitting tokenizer)
# are what motivated promoting this to the shared base class.
_first_content_token = PatchDataset._first_content_token


class ArithmeticDataset(PatchDataset):
    """One side of a paired arithmetic dataset.

    Holds either the clean (factual) or alternative (counterfactual) half of
    a set of arithmetic records.  The interface mirrors
    :class:`~hydra.datasets.sva_dataset.SVADataset`: ``.sentences`` and ``.toks``
    feed directly into :class:`~hydra.pci.PCI` as ``i_s`` or ``i_n``.

    :param records: Raw dicts with keys
        ``clean_prefix``, ``patch_prefix``, ``clean_answer``, ``patch_answer``.
    :param side: ``"clean"`` selects ``clean_prefix`` / ``clean_answer``;
        ``"alternative"`` selects ``patch_prefix`` / ``patch_answer``.
    :param tokenizer: HuggingFace tokenizer; fetches GPT-2 if ``None``.
    :param prepend_bos: Prepend the tokenizer's BOS token to every sentence.
    :param space_in_prompt: Move the answer's leading whitespace onto the end of
        the prefix, so the answer is bare digits.  See
        :func:`make_arithmetic_dataset` for which tokenizers want which side.
    """

    def __init__(
        self,
        records: list[dict],
        side: Literal["clean", "alternative"],
        tokenizer=None,
        prepend_bos: bool = False,
        space_in_prompt: bool = False,
    ) -> None:
        if tokenizer is None:
            tokenizer = PatchDataset.default_tokenizer()
        self.tokenizer = tokenizer
        self.records = list(records)
        self.side = side
        self.prepend_bos = prepend_bos
        self.space_in_prompt = space_in_prompt
        self.N = len(records)

        if side == "clean":
            self.sentences = [r["clean_prefix"] for r in records]
            correct_answers = [r["clean_answer"] for r in records]
            incorrect_answers = [r["patch_answer"] for r in records]
        else:
            self.sentences = [r["patch_prefix"] for r in records]
            correct_answers = [r["patch_answer"] for r in records]
            incorrect_answers = [r["clean_answer"] for r in records]

        if space_in_prompt:
            # The separator moves from the answer to the prompt, so the answer is
            # bare digits.  Both answers on a record share the same separator, so
            # taking it from the correct one covers the foil too.
            separators = [a[: len(a) - len(a.lstrip())] for a in correct_answers]
            self.sentences = [prefix + sep for prefix, sep in zip(self.sentences, separators)]
            correct_answers = [a.lstrip() for a in correct_answers]
            incorrect_answers = [a.lstrip() for a in incorrect_answers]

        self.correct_answers = list(correct_answers)
        self.incorrect_answers = list(incorrect_answers)

        # Tokenize the prefix strings (the answer token is excluded; the model predicts it).
        self.toks = PatchDataset._pad_tokenize(self.sentences, tokenizer, prepend_bos)

        # See _first_content_token: this is the answer's leading digit under a
        # digit-splitting tokenizer and the whole answer under GPT-2's.
        self.correct_tokenIDs: list[int] = [_first_content_token(tokenizer, a) for a in correct_answers]
        self.incorrect_tokenIDs: list[int] = [_first_content_token(tokenizer, a) for a in incorrect_answers]

        # word_idx: only "end" is meaningful for arithmetic prompts.
        self.word_idx: dict[str, torch.Tensor] = {"end": PatchDataset._end_positions(self.toks, tokenizer)}

        self._ctor_kwargs = {
            "side": self.side,
            "tokenizer": self.tokenizer,
            "prepend_bos": self.prepend_bos,
            "space_in_prompt": self.space_in_prompt,
        }


def make_arithmetic_dataset(
    operation: str,
    counterfactual: str = "random",
    split: str = "train",
    n: int | None = None,
    tokenizer=None,
    prepend_bos: bool = False,
    filter_single_token: bool = True,
    answer_digits: int | None = None,
    space_in_prompt: bool = False,
    seed: int = 12,
) -> tuple[ArithmeticDataset, ArithmeticDataset]:
    """Load a paired arithmetic dataset, returning ``(clean, alternative)``.

    Analogous to :func:`~hydra.datasets.sva_dataset.make_sva_dataset`.
    ``clean.sentences[i]`` and ``alternative.sentences[i]`` always come
    from the same source record (i.e., they are a matched pair).

    :param operation: ``"addition"`` or ``"subtraction"``.
    :param counterfactual: Counterfactual type: ``"random"``, ``"ones_op1"``,
        ``"ones_op2"``, ``"tens_op1"``, ``"tens_op2"``, ``"ones_carry"``,
        or ``"tens_carry"``.
    :param split: ``"train"`` or ``"test"``.
    :param n: Number of examples after filtering and shuffling; ``None``
        uses all passing examples.
    :param tokenizer: HuggingFace tokenizer; fetches GPT-2 if ``None``.
    :param prepend_bos: Prepend the tokenizer's BOS token to every sentence.
    :param filter_single_token: If ``True``, drop records where either
        answer string encodes to more than one subword in ``tokenizer``.
    :param answer_digits: Keep only records where both answers have exactly
        this many digits.  ``2`` fixes the answer at two digit tokens under a
        digit-splitting tokenizer, which is what a chain-rule score over a
        fixed-width span needs; MIB filters its addition data the same way.
        ``None`` keeps every width.
    :param space_in_prompt: Move the separating space from the answer to the end
        of the prompt, so the answer is bare digits.  Leave it ``False`` for
        GPT-2, whose BPE fuses the space into the answer token (``" 91"`` is one
        token) and which sees a trailing-space prompt as off-distribution.  Set
        it ``True`` for digit-splitting tokenizers (Qwen, Gemma), where the
        space is its own token and belongs to the prompt.
    :param seed: Seed for the shuffle applied before subsampling with ``n``.
    :raises ValueError: if ``operation``, ``counterfactual``, or ``split``
        is not recognised, or if ``filter_single_token`` leaves no records at
        all, which means ``tokenizer`` cannot spell any answer in one token.
    Records whose two sides share an answer are always dropped: they define no
    contrast, so ``correct_tokenIDs`` and ``incorrect_tokenIDs`` would hold the
    same id.

    :returns: ``(clean, alternative)``: a factual/counterfactual pair whose
        ``.sentences`` feed directly into :class:`~hydra.pci.PCI` as
        ``i_s`` / ``i_n``.
    """
    if operation not in _OPERATIONS:
        raise ValueError(f"operation must be one of {_OPERATIONS}, got {operation!r}")
    if counterfactual not in _COUNTERFACTUAL_TYPES:
        raise ValueError(f"counterfactual must be one of {_COUNTERFACTUAL_TYPES}, got {counterfactual!r}")
    if split not in _SPLITS:
        raise ValueError(f"split must be one of {_SPLITS}, got {split!r}")

    if tokenizer is None:
        tokenizer = PatchDataset.default_tokenizer()

    records = _load_records(operation, counterfactual, split)

    # A record whose two sides share an answer has no contrast to measure: its
    # correct and incorrect token IDs are the same id, so the margin is zero by
    # construction and every score built on it is noise. 0.85% of the bundled
    # addition records are like this, and restricting the answer to two digits
    # roughly doubles the rate, since a ninety-value answer space collides more
    # often than a five-hundred-value one.
    records = [r for r in records if r["clean_answer"].strip() != r["patch_answer"].strip()]

    if answer_digits is not None:
        records = [
            r
            for r in records
            if len(r["clean_answer"].strip().lstrip("-")) == answer_digits
            and len(r["patch_answer"].strip().lstrip("-")) == answer_digits
        ]
        if not records:
            raise ValueError(f"no {operation}/{counterfactual} record has {answer_digits}-digit answers on both sides")

    if filter_single_token:
        kept = [r for r in records if _is_single_token(r, tokenizer)]
        if not kept:
            raise ValueError(
                f"filter_single_token dropped all {len(records)} {operation}/{counterfactual} records: "
                f"{type(tokenizer).__name__} splits every answer into more than one token (Qwen tokenizes "
                "digits individually, so a two-digit sum never fits in one). Pass filter_single_token=False "
                "and score the answer's first content token, which is what correct_tokenIDs holds."
            )
        records = kept

    records = PatchDataset._shuffle_and_subsample(records, seed, n)

    clean = ArithmeticDataset(
        records,
        side="clean",
        tokenizer=tokenizer,
        prepend_bos=prepend_bos,
        space_in_prompt=space_in_prompt,
    )
    alternative = ArithmeticDataset(
        records,
        side="alternative",
        tokenizer=tokenizer,
        prepend_bos=prepend_bos,
        space_in_prompt=space_in_prompt,
    )
    return clean, alternative

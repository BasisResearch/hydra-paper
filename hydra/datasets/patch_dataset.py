"""Abstract base class for paired prompt datasets used in causal patching experiments."""

from __future__ import annotations

import random
from abc import ABC, abstractmethod
from typing import Any

import torch
from transformers import AutoTokenizer


class PatchDataset(ABC):
    """Contract shared by all paired prompt datasets.

    Every concrete dataset exposes a clean and an alternative (patch) side.
    Both sides satisfy this contract so that experiment code and PCI samplers
    can swap datasets without modification.

    Concrete subclasses must set these instance attributes in ``__init__``:

    :ivar N: Number of prompt pairs.
    :ivar sentences: Prefix strings with the answer token stripped, one per
        prompt. Passed as ``i_s`` / ``i_n`` to :class:`~hydra.pci.PCI`.
    :ivar toks: Tokenized, padded sentences as ``LongTensor[N, seq]``; the
        answer token is excluded.
    :ivar correct_tokenIDs: Vocabulary ID of the correct answer token for
        each prompt.
    :ivar incorrect_tokenIDs: Vocabulary ID of the incorrect / counterfactual
        answer token for each prompt.
    :ivar records: The list ``__len__`` and ``__getitem__`` slice over. Named
        ``records`` here for the base implementation; a subclass that gives
        this list a more specific public name (:class:`~hydra.datasets.ioi_dataset.IOIDataset`'s
        ``prompts``, say) sets ``records`` as an alias to it.
    :ivar _ctor_kwargs: Every ``__init__`` keyword argument besides the
        records list itself, so :meth:`__getitem__` can rebuild the same
        concrete type over a slice.
    """

    N: int
    sentences: list[str]
    toks: torch.Tensor
    correct_tokenIDs: list[int]
    incorrect_tokenIDs: list[int]
    records: list[Any]
    _ctor_kwargs: dict[str, Any]

    @abstractmethod
    def __init__(self, *args: Any, **kwargs: Any) -> None: ...

    def __len__(self) -> int:
        return self.N

    def __getitem__(self, key: int | slice) -> PatchDataset:
        """Slice ``records`` and rebuild the same concrete type over the subset.

        Relies on every subclass populating ``records`` and ``_ctor_kwargs``
        in ``__init__`` (see the class docstring); the reconstruction itself
        is then identical across subclasses, so it lives here once.
        """
        sliced = self.records[key]
        if isinstance(sliced, dict):
            sliced = [sliced]
        return type(self)(sliced, **self._ctor_kwargs)

    @staticmethod
    def default_tokenizer(name: str = "gpt2"):
        """Fetch a tokenizer with a pad token set, for datasets built without one."""
        tokenizer = AutoTokenizer.from_pretrained(name)
        tokenizer.pad_token = tokenizer.eos_token
        return tokenizer

    @staticmethod
    def _pad_tokenize(sentences: list[str], tokenizer, prepend_bos: bool) -> torch.Tensor:
        """Tokenize ``sentences`` into a padded ``LongTensor``, prepending BOS if asked."""
        bos = tokenizer.bos_token if prepend_bos else ""
        texts = [bos + s for s in sentences]
        return torch.tensor(tokenizer(texts, padding=True).input_ids, dtype=torch.long)

    @staticmethod
    def _end_positions(toks: torch.Tensor, tokenizer) -> torch.Tensor:
        """Index of the last non-pad token in each row of ``toks``.

        Reads off every position that is not the pad id and keeps the last
        one, so it never needs to know whether a BOS token was prepended: a
        BOS that happens to share the tokenizer's pad id (GPT-2, where
        ``bos == eos == pad``) can only produce that collision at position 0,
        and the last non-pad position is unaffected by anything at the head
        of the row.
        """
        pad_id = tokenizer.pad_token_id
        positions = []
        for row in toks:
            real = (row != pad_id).nonzero()
            positions.append(real[-1].item() if real.numel() > 0 else row.shape[0] - 1)
        return torch.tensor(positions)

    @staticmethod
    def _is_single_token(answers: tuple[str, str], tokenizer) -> bool:
        """True if both answer strings encode to exactly one subword token each.

        Uses ``add_special_tokens=False`` to exclude BOS/EOS tokens that some
        tokenizers (e.g. Llama-3, Gemma2's SentencePiece) prepend by default,
        which would otherwise inflate the length and falsely exclude every record.
        """
        first, second = answers
        return (
            len(tokenizer.encode(first, add_special_tokens=False)) == 1
            and len(tokenizer.encode(second, add_special_tokens=False)) == 1
        )

    @staticmethod
    def _first_content_token(tokenizer, answer: str) -> int:
        """The id of ``answer``'s first non-whitespace token.

        Tokenizers disagree about where the answer starts. GPT-2 fuses the
        leading space into one token, so ``" 91"`` is a single id that already
        carries the number. Qwen splits digits, so ``" 91"`` is ``[" ", "9", "1"]``
        and taking ``[0]`` would make every arithmetic score a claim about
        predicting a space. Skipping to the first token with non-whitespace
        content gives GPT-2 the same id as before and Qwen the leading digit,
        which is the carry-sensitive one.

        Falls back to the first id when every token is whitespace, which no
        answer in the bundled data is.
        """
        ids = tokenizer.encode(answer, add_special_tokens=False)
        return next((i for i in ids if tokenizer.decode([i]).strip()), ids[0])

    @staticmethod
    def _shuffle_and_subsample(records: list[Any], seed: int, n: int | None) -> list[Any]:
        """Shuffle ``records`` under ``seed`` and keep the first ``n`` (all of them if ``n`` is ``None``)."""
        shuffled = list(records)
        random.Random(seed).shuffle(shuffled)
        if n is not None:
            shuffled = shuffled[:n]
        return shuffled

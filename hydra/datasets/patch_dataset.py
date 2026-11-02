"""Base class for the paired prompt datasets."""

from __future__ import annotations

import random
from abc import ABC, abstractmethod
from typing import Any

import torch
from transformers import AutoTokenizer


class PatchDataset(ABC):
    """One side, clean or alternative, of a paired prompt dataset.

    Subclasses set these attributes in ``__init__``:

    :ivar N: Number of prompt pairs.
    :ivar sentences: Prefix strings with the answer token stripped, one per
        prompt. Passed as ``i_s`` / ``i_n`` to :class:`~hydra.pci.PCI`.
    :ivar toks: Tokenized, padded sentences as ``LongTensor[N, seq]``; the
        answer token is excluded.
    :ivar correct_tokenIDs: Vocabulary ID of the correct answer token for
        each prompt.
    :ivar incorrect_tokenIDs: Vocabulary ID of the incorrect / counterfactual
        answer token for each prompt.
    :ivar records: The list ``__len__`` and ``__getitem__`` slice over. A
        subclass with its own name for it (``IOIDataset.prompts``) aliases it.
    :ivar _ctor_kwargs: The ``__init__`` keyword arguments other than the
        records, so :meth:`__getitem__` can rebuild the same class over a slice.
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
        """The same dataset class, rebuilt over ``records[key]``."""
        sliced = self.records[key]
        if isinstance(sliced, dict):
            sliced = [sliced]
        return type(self)(sliced, **self._ctor_kwargs)

    @staticmethod
    def default_tokenizer(name: str = "gpt2"):
        """The ``name`` tokenizer, with its pad token set to EOS."""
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

        Correct with or without a prepended BOS, including GPT-2's, whose BOS
        id equals its pad id.
        """
        pad_id = tokenizer.pad_token_id
        positions = []
        for row in toks:
            real = (row != pad_id).nonzero()
            positions.append(real[-1].item() if real.numel() > 0 else row.shape[0] - 1)
        return torch.tensor(positions)

    @staticmethod
    def _is_single_token(answers: tuple[str, str], tokenizer) -> bool:
        """True if each answer string is one token, not counting the BOS that Llama-3 and Gemma-2 prepend."""
        first, second = answers
        return (
            len(tokenizer.encode(first, add_special_tokens=False)) == 1
            and len(tokenizer.encode(second, add_special_tokens=False)) == 1
        )

    @staticmethod
    def _first_content_token(tokenizer, answer: str) -> int:
        """The id of ``answer``'s first token that is not whitespace.

        GPT-2 encodes ``" 91"`` as one token; Qwen encodes it as
        ``[" ", "9", "1"]``, where the first token is a space and the answer
        starts at ``"9"``. If every token is whitespace, the first id.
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

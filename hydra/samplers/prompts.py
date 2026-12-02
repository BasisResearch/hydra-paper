"""Tokenize paired prompts into tensor inputs for LLMSampler."""

from __future__ import annotations

from collections.abc import Sequence

import torch


class PromptEncoder:
    """Tokenize paired factual and alternative prompts for :class:`~hydra.samplers.llm.LLMSampler`.

    The encoder produces ``enc_s``, ``enc_n`` and ``target_ids``. Prompts must
    not include the answer token.

    :param i_s: Factual prompt strings.
    :param i_n: Alternative prompt strings, same length as ``i_s``.
    :param target_tokens: Token strings whose logits are tracked, one row
        per ``i_s``/``i_n`` pair, all rows of equal length.
    :param tokenizer: HuggingFace tokenizer.
    :param device: Device for the encodings, matching the model that reads
        them. ``None`` leaves them on the device the tokenizer used.
    :raises ValueError: if ``target_tokens`` is a flat sequence of strings or
        its rows differ in length.
    """

    def __init__(
        self,
        i_s: Sequence[str],
        i_n: Sequence[str],
        target_tokens: Sequence[Sequence[str]],
        tokenizer,
        device: str | torch.device | None = None,
    ) -> None:
        self.tokenizer = tokenizer
        self.device = torch.device(device) if device is not None else None

        # Tokenize all texts together so padding aligns enc_s and enc_n
        all_texts = list(i_s) + list(i_n)
        encoded = tokenizer(all_texts, padding=True, return_tensors="pt")
        if self.device is not None:
            encoded = {key: value.to(self.device) for key, value in encoded.items()}
        n_s = len(i_s)

        self.enc_s: dict[str, torch.Tensor] = {
            "input_ids": encoded["input_ids"][:n_s],
            "attention_mask": encoded["attention_mask"][:n_s],
        }
        self.enc_n: dict[str, torch.Tensor] = {
            "input_ids": encoded["input_ids"][n_s:],
            "attention_mask": encoded["attention_mask"][n_s:],
        }
        # str is a Sequence[str] of its own characters, so a flat sequence
        # mis-splits silently without this guard.
        if any(isinstance(row, str) for row in target_tokens):
            raise ValueError(
                "target_tokens must be a sequence of per-pair sequences (e.g. [['IO'], ['IO']]), "
                "not a flat sequence of strings"
            )
        # PCI.__init__ builds this class before its own Query, so Query's
        # message for a ragged target_tokens never runs. Without this check
        # the caller gets torch.tensor()'s "expected sequence of length N at
        # dim 1", which never mentions target_tokens.
        row_lengths = {len(row) for row in target_tokens}
        if len(row_lengths) > 1:
            raise ValueError(f"every target_tokens row must be the same length, got lengths {sorted(row_lengths)}")
        self.target_ids = torch.tensor(
            [tokenizer.convert_tokens_to_ids(list(row)) for row in target_tokens],
            dtype=torch.long,
            device=self.device,
        )

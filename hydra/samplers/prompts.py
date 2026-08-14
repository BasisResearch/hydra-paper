"""Tokenize paired prompts into the tensor inputs LLMSampler expects."""

from __future__ import annotations

from collections.abc import Sequence

import torch


class PromptEncoder:
    """Tokenizes paired factual/alternative prompts into ``enc_s``,
    ``enc_n``, and ``target_ids`` for
    :class:`~hydra.samplers.llm.LLMSampler`.

    All input strings must already be stripped of the answer token.

    :param i_s: Factual prompt strings.
    :param i_n: Alternative prompt strings, same length as ``i_s``.
    :param target_tokens: Token strings whose logits are tracked, one row
        per ``i_s``/``i_n`` pair.
    :param tokenizer: HuggingFace tokenizer.
    :param device: Where to put the encodings. Must match the model that
        consumes them; ``None`` leaves them wherever the tokenizer built them.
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
        # str is itself a Sequence[str] of its own characters -- without this
        # guard a flat sequence would silently mis-split instead of raising.
        if any(isinstance(row, str) for row in target_tokens):
            raise ValueError(
                "target_tokens must be a sequence of per-pair sequences (e.g. [['IO'], ['IO']]), "
                "not a flat sequence of strings"
            )
        # Without this, a ragged target_tokens reaches torch.tensor() below
        # and fails with a raw "expected sequence of length N at dim 1" error
        # that never mentions target_tokens -- PCI.__init__ constructs this
        # class before its own Query, whose clearer, purpose-built message
        # for the exact same condition never gets a chance to run.
        row_lengths = {len(row) for row in target_tokens}
        if len(row_lengths) > 1:
            raise ValueError(f"every target_tokens row must be the same length, got lengths {sorted(row_lengths)}")
        self.target_ids = torch.tensor(
            [tokenizer.convert_tokens_to_ids(list(row)) for row in target_tokens],
            dtype=torch.long,
            device=self.device,
        )

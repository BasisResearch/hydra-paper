"""The circuit-track tasks of MIB (Mueller et al., 2025), as clean/alternative prompt pairs.

Each pair is formatted and filtered the way MIB's own ``HFEAPDataset`` does it
(``MIB_circuit_track/dataset.py`` at 582fdbc), with the counterfactual its
evaluator uses by default, so a ranking trained here is scored by MIB on the
same kind of pair it was trained on. MIB tokenizes with a prepended BOS token
(``tokenize_plus``), which TransformerLens takes to be EOS where a tokenizer
has no BOS (Qwen); a tokenizer that does not add it itself gets it written at
the head of every prompt.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

MIB_REPOS = {
    "ioi": "mib-bench/ioi",
    "mcqa": "mib-bench/copycolors_mcqa",
    "arithmetic_addition": "mib-bench/arithmetic_addition",
    "arithmetic_subtraction": "mib-bench/arithmetic_subtraction",
    "arc_easy": "mib-bench/arc_easy",
    "arc_challenge": "mib-bench/arc_challenge",
}


@dataclass
class MIBSide:
    """One side of a batch of pairs: the prompts, and the answer and foil token each one is read against."""

    sentences: list[str]
    correct_tokenIDs: list[int]
    incorrect_tokenIDs: list[int]

    @property
    def N(self) -> int:
        return len(self.sentences)

    def __len__(self) -> int:
        return self.N


def _ids(tokenizer: Any, text: str) -> list[int]:
    return tokenizer(text, add_special_tokens=False).input_ids


def _bos_prefix(tokenizer: Any) -> str:
    """The text to write before each prompt so it starts on BOS, as MIB's evaluator's do."""
    token = tokenizer.bos_token or tokenizer.eos_token
    if token is None:
        return ""
    added = tokenizer("x").input_ids
    return "" if added and added[0] == tokenizer.convert_tokens_to_ids(token) else token


def _load(task: str, split: str):
    from datasets import load_dataset

    if task == "mcqa":
        return load_dataset(MIB_REPOS[task], "4_answer_choices", split=split)
    return load_dataset(MIB_REPOS[task], split=split)


def _pair(task: str, row: dict, tokenizer: Any) -> tuple[str, str, int, int] | None:
    """``(clean, alternative, answer id, foil id)`` for one row, or None where MIB's filter drops it."""
    if task == "ioi":
        meta = row["metadata"]
        widths = {len(_ids(tokenizer, f" {meta[k]}")) for k in ("indirect_object", "subject", "random_c")}
        if len(widths) != 1:
            return None
        return (
            row["prompt"],
            row["s2_io_flip_counterfactual"]["prompt"],
            _ids(tokenizer, f" {meta['indirect_object']}")[0],
            _ids(tokenizer, f" {meta['subject']}")[0],
        )
    if task == "mcqa" or task.startswith("arc"):
        cf = row["symbol_counterfactual"]
        answer = row["choices"]["label"][row["answerKey"]]
        foil = str(cf["choices"]["label"][cf["answerKey"]])
        if len(_ids(tokenizer, answer)) != len(_ids(tokenizer, foil)):
            return None
        return row["prompt"], cf["prompt"], _ids(tokenizer, answer)[0], _ids(tokenizer, foil)[0]
    if task.startswith("arithmetic"):
        operator = "-" if "subtraction" in task else "+"
        cf = row["random_counterfactual"]
        if cf is None or cf["prompt"] is None or row["operator"] != operator:
            return None
        answer_ids, foil_ids = _ids(tokenizer, str(row["label"])), _ids(tokenizer, str(cf["label"]))
        if len(answer_ids) != 1 or len(foil_ids) != 1:
            return None
        return row["prompt"], cf["prompt"], answer_ids[0], foil_ids[0]
    raise ValueError(f"unknown MIB task {task!r}; known: {sorted(MIB_REPOS)}")


def make_mib_dataset(task: str, n: int, tokenizer: Any, seed: int, split: str = "train") -> tuple[MIBSide, MIBSide]:
    """``n`` pairs drawn at random from one MIB split, after MIB's own filter.

    :param task: A key of :data:`MIB_REPOS`.
    :param n: Pairs wanted; fewer come back if the filtered split is smaller.
    :param split: ``train``, ``validation`` or ``test`` (MIB's public test split).
    """
    rows = _load(task, split)
    order = list(range(len(rows)))
    random.Random(seed).shuffle(order)
    prefix = _bos_prefix(tokenizer)
    pairs = []
    for i in order:
        got = _pair(task, rows[i], tokenizer)
        if got is not None:
            pairs.append(got)
        if len(pairs) == n:
            break
    clean = MIBSide([prefix + p[0] for p in pairs], [p[2] for p in pairs], [p[3] for p in pairs])
    alternative = MIBSide([prefix + p[1] for p in pairs], [p[2] for p in pairs], [p[3] for p in pairs])
    return clean, alternative

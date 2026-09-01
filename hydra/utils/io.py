"""Input/output contract for a sampling procedure over paired factual and
alternative inputs.

``Query`` describes one sampling request. ``SampleResult`` holds the tensors a
sampler produces against it. tests/test_io.py works through an example built
directly on ChiRho ``do()``.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence

import torch
from chirho.counterfactual.handlers.counterfactual import BatchedWorldCounterfactual
from pyro.poutine.trace_struct import Trace

__all__ = ["Query", "SampleResult"]


@dataclasses.dataclass(frozen=True)
class Query:
    """One sampling query: paired factual and alternative inputs, plus the site
    pools eligible as candidates (causal suspects) and as witnesses (pinned to
    test for compensation).

    ``candidates`` and ``witnesses`` may overlap, since a site downstream of
    another candidate is a legitimate witness while still being a candidate in
    its own right. Which role it plays in a given world is a per-row choice
    made by the masks handed to a sampler. Mask construction is what keeps a
    site from being witness-active and candidate-active in the same row (see
    ``WitnessSampler``'s self-exclusion); this dataclass does not check it.

    ``i_s[k]`` pairs with ``i_n[k]``, e.g. a factual sentence and its
    counterfactual counterpart.

    ``target_tokens[k]`` is the target-token set for pair ``k``: a dataset's
    IO/S names differ per row, so one shared set would misscore most rows.
    Every row must have the same, nonzero length, which ``PromptEncoder``,
    ``LLMSampler`` and ``SampleResult`` all rely on without re-checking.

    ``__post_init__`` normalizes every sequence field to a tuple, so two
    ``Query``s built from equal-valued lists compare and hash equal, and
    ``frozen=True`` holds for the contents as well as the fields.
    """

    i_s: Sequence[str]
    i_n: Sequence[str]
    candidates: Sequence[str]
    witnesses: Sequence[str]
    target_tokens: Sequence[Sequence[str]]

    def __post_init__(self) -> None:
        object.__setattr__(self, "i_s", tuple(self.i_s))
        object.__setattr__(self, "i_n", tuple(self.i_n))
        object.__setattr__(self, "candidates", tuple(self.candidates))
        object.__setattr__(self, "witnesses", tuple(self.witnesses))
        # str is a Sequence[str] of its own characters, so a flat sequence
        # mis-splits silently without this guard.
        if any(isinstance(row, str) for row in self.target_tokens):
            raise ValueError(
                "target_tokens must be a sequence of per-pair sequences (e.g. [['IO'], ['IO']]), "
                "not a flat sequence of strings"
            )
        object.__setattr__(self, "target_tokens", tuple(tuple(row) for row in self.target_tokens))

        if len(self.i_s) != len(self.i_n) or not self.i_s:
            raise ValueError("i_s and i_n must be equal-length and non-empty")
        if not self.candidates:
            raise ValueError("candidates must be non-empty")
        if len(self.target_tokens) != len(self.i_s):
            raise ValueError(
                f"target_tokens must have one entry per i_s pair ({len(self.i_s)}), got {len(self.target_tokens)}"
            )
        row_lengths = {len(row) for row in self.target_tokens}
        if len(row_lengths) != 1 or not self.target_tokens[0]:
            raise ValueError(f"every target_tokens row must be the same, non-empty length, got lengths {row_lengths}")


@dataclasses.dataclass(frozen=True, eq=False)
class SampleResult:
    """Outcome of sampling ``n_worlds`` counterfactual worlds for a ``Query``.

    Each world picks one global candidate/witness activation pattern and
    applies it to every ``(i_s, i_n)`` pair in the batch, so the indicators
    are ``[n_worlds]`` while both logit tensors carry the batch axis too.

    ``logits`` holds the full next-token logits, ``[n_worlds, batch_size,
    vocab_size]``. ``target_logits`` restricts them to
    ``query.target_tokens``, ``[n_worlds, batch_size, n_targets]``, where
    column ``j`` of row ``i`` is that row's own ``j``-th target token, since
    ``query.target_tokens`` varies per pair. The second is a per-row gather of
    the first, but the token-id lookup belongs to the tokenizer, which this
    module does not import, so the caller supplies both and the producing
    sampler is what keeps them consistent.

    ``logits`` dominates memory: at GPT-2's 50257-token vocabulary,
    ``n_worlds=1000`` with a batch of 2 costs ~400 MB in float32, and more
    while it is still attached to an autograd graph. Keep only what a
    downstream metric reads.

    ``eq=False`` because the generated ``__eq__`` compares fields as a tuple,
    and ``tensor1 == tensor2`` on a multi-element tensor gives an elementwise
    bool tensor that the tuple comparison raises on. Value equality has no
    fallback either, since ``candidate_indicators``/``witness_indicators`` are
    plain ``Mapping``s, so this compares by identity.

    ``trace``/``bwc`` default to ``None``. The trace carries every site's value
    for every world in chirho's indexed representation, which costs far more
    than the candidate/witness summary here and serves debugging (proving a
    site took the value its mask claims) over scoring. A sampler attaches both
    on a ``trace=True`` argument.

    ``bwc`` travels with ``trace`` because it cannot be reconstructed later. A
    site's value under ``BatchedWorldCounterfactual`` only ``gather()``es
    correctly while that same ``bwc`` object is active in a ``with bwc:``
    block, and reading it outside one silently returns a differently shaped,
    wrong result.

    ``pair_indices`` says which rows of ``query``'s pool the batch axis of
    ``logits`` corresponds to, as indices into ``query.i_s``/``query.i_n``,
    for a sampler that ran only part of a larger pool. ``None`` (the default)
    means every pair, so ``batch_size == len(query.i_s)``. One ``Query`` can
    then describe the whole pool across many calls.

    Two shapes work. ``(batch_size,)`` is one shared subsample for every world
    in the result, which is what a single unchunked sampler call produces.
    ``(n_worlds, batch_size)`` is one subsample per world, which is what a
    sampler accumulating several chunks produces when the chunks draw
    different pairs (e.g. ``PCI.sample()``'s ``world_batch_size``). Both
    forbid duplicates within a single world's own row, while different worlds
    routinely reuse the same pairs.

    Under :meth:`LLMSampler.sample`'s ``base="alternative"`` the forward pass
    runs on ``enc_n``, while ``query.i_s``/``query.i_n`` still name the same
    fixed pairing. Nothing here records which encoding drove a given result,
    so a caller mixing both ``base`` values tracks that itself.
    """

    query: Query
    candidate_indicators: Mapping[str, torch.Tensor]
    witness_indicators: Mapping[str, torch.Tensor]
    logits: torch.Tensor
    target_logits: torch.Tensor
    trace: Trace | None = None
    bwc: BatchedWorldCounterfactual | None = None
    pair_indices: Sequence[int] | Sequence[Sequence[int]] | torch.Tensor | None = None

    @property
    def n_worlds(self) -> int:
        return self.logits.shape[0]

    @property
    def batch_size(self) -> int:
        return self.logits.shape[1]

    @property
    def vocab_size(self) -> int:
        return self.logits.shape[2]

    def __post_init__(self) -> None:
        if (self.trace is None) != (self.bwc is None):
            raise ValueError("trace and bwc must both be set or both be None")
        if self.logits.ndim != 3:
            raise ValueError(
                f"logits must be 3-dimensional (n_worlds, batch_size, vocab_size), got shape {tuple(self.logits.shape)}"
            )
        if self.target_logits.ndim != 3:
            raise ValueError(
                f"target_logits must be 3-dimensional (n_worlds, batch_size, n_targets), "
                f"got shape {tuple(self.target_logits.shape)}"
            )
        if set(self.candidate_indicators.keys()) != set(self.query.candidates):
            raise ValueError(
                "candidate_indicators must have exactly one entry per query.candidates site: "
                f"got {sorted(self.candidate_indicators.keys())}, expected {sorted(self.query.candidates)}"
            )
        if set(self.witness_indicators.keys()) != set(self.query.witnesses):
            raise ValueError(
                "witness_indicators must have exactly one entry per query.witnesses site: "
                f"got {sorted(self.witness_indicators.keys())}, expected {sorted(self.query.witnesses)}"
            )

        n_worlds = self.n_worlds
        for site, indicator in {**self.candidate_indicators, **self.witness_indicators}.items():
            if not indicator.is_floating_point():
                raise ValueError(
                    f"indicator for site {site!r} must have a floating dtype (straight-through masks stay "
                    f"differentiable, not detached to bool), got {indicator.dtype}"
                )
            if indicator.shape != (n_worlds,):
                raise ValueError(
                    f"indicator for site {site!r} must have shape (n_worlds,) = ({n_worlds},), "
                    f"got {tuple(indicator.shape)}"
                )

        if self.pair_indices is None:
            n_pairs = len(self.query.i_s)
        else:
            # unsqueeze(0) turns a 1D row into a one-row 2D array, so both
            # shapes share the range and duplicate checks below. They differ
            # in the n_worlds check (2D only) and in what is stored back
            # (a tuple for 1D, the tensor itself for 2D).
            arr = (
                self.pair_indices if isinstance(self.pair_indices, torch.Tensor) else torch.as_tensor(self.pair_indices)
            )
            if arr.ndim not in (1, 2):
                raise ValueError(
                    f"pair_indices must be 1D (shared across worlds) or 2D (per-world), got shape {tuple(arr.shape)}"
                )
            if arr.ndim == 2 and arr.shape[0] != n_worlds:
                raise ValueError(f"2D pair_indices' first dim must match n_worlds ({n_worlds}), got {arr.shape[0]}")
            arr = arr.to(torch.long)
            n_pairs = arr.shape[-1]
            if bool(((arr < 0) | (arr >= len(self.query.i_s))).any()):
                raise ValueError(f"pair_indices out of range for query.i_s (length {len(self.query.i_s)})")
            for row in arr.unsqueeze(0) if arr.ndim == 1 else arr:
                if len(set(row.tolist())) != row.shape[0]:
                    raise ValueError(
                        f"pair_indices must not contain duplicates within a single world's own row, got {row.tolist()}"
                    )
            object.__setattr__(self, "pair_indices", tuple(int(i) for i in arr.tolist()) if arr.ndim == 1 else arr)

        if self.batch_size != n_pairs:
            raise ValueError(f"logits batch axis must match the pair count ({n_pairs}), got {self.batch_size}")
        n_targets = len(self.query.target_tokens[0])
        if self.vocab_size < n_targets:
            raise ValueError(
                f"logits vocabulary axis ({self.vocab_size}) is smaller than the number of target "
                f"tokens ({n_targets}), so target_logits cannot be a slice of it"
            )

        expected_shape = (n_worlds, n_pairs, n_targets)
        if tuple(self.target_logits.shape) != expected_shape:
            raise ValueError(f"target_logits must have shape {expected_shape}, got {tuple(self.target_logits.shape)}")

    @staticmethod
    def concat(results: Sequence[SampleResult]) -> SampleResult:
        """Concatenate consecutive per-chunk results (e.g. ``PCI.sample()``'s
        ``world_batch_size`` chunks) along the world axis, into one result
        covering every chunk's worlds. All must share the same ``query``.

        A chunk's ``pair_indices`` is shared across every world *in that
        chunk*, the shape a single ``LLMSampler.sample()`` call produces, so
        this broadcasts it to one row per world before concatenating. The
        result's ``pair_indices`` is then ``(n_worlds, batch_size)`` even when
        no chunk drew a per-world subset. ``None`` throughout stays ``None``.

        :raises ValueError: if ``results`` is empty, or the chunks disagree on
            ``query``, since concatenating results scored against different
            pools would mislabel rows.
        """
        if not results:
            raise ValueError("concat() requires at least one SampleResult")
        query = results[0].query
        mismatched = [i for i, r in enumerate(results) if r.query != query]
        if mismatched:
            raise ValueError(f"every result must share results[0].query; chunk(s) {mismatched} disagree")
        pair_indices: torch.Tensor | None = None
        if results[0].pair_indices is not None:
            rows = []
            for r in results:
                arr = torch.as_tensor(r.pair_indices)
                # A chunk's pair_indices may already be 2D, when it came from
                # a prior concat(). Only a 1D row, shared across the chunk,
                # needs broadcasting out to one row per world.
                rows.append(arr.unsqueeze(0).expand(r.n_worlds, -1) if arr.ndim == 1 else arr)
            pair_indices = torch.cat(rows, dim=0)
        return SampleResult(
            query=query,
            candidate_indicators={
                s: torch.cat([r.candidate_indicators[s] for r in results], dim=0) for s in query.candidates
            },
            witness_indicators={
                s: torch.cat([r.witness_indicators[s] for r in results], dim=0) for s in query.witnesses
            },
            pair_indices=pair_indices,
            logits=torch.cat([r.logits for r in results], dim=0),
            target_logits=torch.cat([r.target_logits for r in results], dim=0),
        )

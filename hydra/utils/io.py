"""Input/output contract for a sampling procedure over paired factual and
alternative inputs.

``Query`` describes one sampling request; ``SampleResult`` holds the tensors a
sampler produces against it -- see tests/test_io.py for a worked example built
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
    """One sampling query: paired factual/alternative inputs, and the pools of
    sites eligible as candidates (causal suspects) vs. witnesses (pinned to
    test for compensation).

    ``candidates`` and ``witnesses`` may overlap: a site can be downstream of
    another candidate (and so a legitimate witness) while also being a
    candidate in its own right. Which role such a site plays in a given world
    is a per-row choice made by the masks passed to a sampler -- a site cannot
    be witness-active and candidate-active in the same row, but that is
    enforced by mask construction (e.g. ``WitnessSampler``'s self-exclusion),
    not by this dataclass.

    ``i_s[k]`` pairs with ``i_n[k]`` -- e.g. a factual sentence and its
    counterfactual counterpart -- rather than a single factual input tested
    against a pool of alternatives.

    ``target_tokens[k]`` is the target-token set for pair ``k`` -- e.g. a
    dataset's IO/S names differ per row, so one shared set can't score every
    row correctly. Every row must have the same, nonzero length: a
    rectangular guarantee that everything downstream (``PromptEncoder``,
    ``LLMSampler``, ``SampleResult``) relies on without re-checking it.

    Every sequence field is normalized to a tuple in ``__post_init__``, so two
    ``Query``s built from equal-valued lists compare and hash equal --
    ``frozen=True`` promises immutability, and a mutable-typed field
    (``list``) stored as-passed would leave that promise half kept, hashable
    only by accident of what the caller happened to pass in.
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
        # str is itself a Sequence[str] of its own characters -- without this
        # guard a flat sequence would silently mis-split instead of raising.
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

    Each world picks one global candidate/witness activation pattern, applied
    identically across every ``(i_s, i_n)`` pair in the batch: indicators are
    ``[n_worlds]``, while both logit tensors carry the batch axis as well.

    ``logits`` is the full next-token distribution, ``[n_worlds, batch_size,
    vocab_size]``; ``target_logits`` is the restriction to
    ``query.target_tokens``, ``[n_worlds, batch_size, n_targets]`` -- column
    ``j`` of row ``i`` is that row's own ``j``-th target token, since
    ``query.target_tokens`` is per-pair, not a single set shared by every
    row. The second tensor is a per-row gather of the first, but the
    ``target_tokens`` to token-id mapping belongs to the tokenizer, which
    this module deliberately does not depend on -- so both are supplied by
    the caller rather than one derived from the other. Nothing here checks
    that they agree; that is the producing sampler's job.

    ``logits`` is the memory-dominant field: at GPT-2's 50257-token vocabulary,
    ``n_worlds=1000`` with a batch of 2 is ~400 MB in float32, and more if it
    is still attached to an autograd graph. Keep only what a downstream metric
    actually reads.

    ``eq=False``: the dataclass-generated ``__eq__`` compares fields via a
    tuple equality check, and ``tensor1 == tensor2`` on a multi-element
    tensor returns an elementwise bool tensor rather than one bool -- the
    tuple comparison then raises trying to coerce it. There is no sensible
    value-equality to fall back to instead (``torch.equal`` for the tensor
    fields, but ``candidate_indicators``/``witness_indicators`` are plain
    ``Mapping``s with no default deep-equality either), so this compares by
    identity, same as any other object without a custom ``__eq__``.

    ``trace``/``bwc`` default to ``None``: the full trace holds every site's
    value for every world, batched into chirho's indexed representation --
    far more than the candidate/witness sites this dataclass otherwise
    summarizes, heavy, and only useful for debugging/verification (e.g.
    proving a site actually took the value its mask claims), never for
    downstream causal scoring. A producing sampler attaches them only on
    request, via a ``trace=True`` argument.

    ``bwc`` must travel together with ``trace`` -- it cannot be
    reconstructed later. A site's value under
    ``BatchedWorldCounterfactual`` is only correctly ``gather()``-able while
    that *same* ``bwc`` object is active in a ``with bwc:`` block; reading
    it with no ``bwc`` context active silently returns a differently-shaped,
    wrong result. It does not raise.

    ``pair_indices`` names which rows of ``query``'s pool ``logits``'s batch
    axis actually corresponds to, when a sampler only ran a subset of a
    larger pool this call -- indices into ``query.i_s``/``query.i_n``.
    ``None`` (the default) means every pair in ``query`` was used, matching
    ``batch_size == len(query.i_s)`` exactly. This lets ``query`` describe
    the whole pool once, reused across many calls, rather than a producing
    sampler rebuilding a smaller ``Query`` every time it only samples part
    of the pool.

    Two shapes are accepted here. ``(batch_size,)``: one shared pair
    subsample for every world in this result -- today's shape, what a
    single unchunked sampler call produces. ``(n_worlds, batch_size)``: one
    pair subsample per world -- what a sampler that internally accumulates
    several chunks produces, since different chunks may use different pairs
    (e.g. ``PCI.sample()``'s ``world_batch_size``). Either shape forbids
    duplicates within a single world's own row; duplicates across different
    worlds' rows are routine (different worlds commonly reuse the same
    pairs) and allowed.

    Under :meth:`LLMSampler.sample`'s ``base="alternative"``, the forward
    pass actually runs on ``enc_n``, not ``enc_s`` -- but ``query.i_s``/
    ``query.i_n`` still name the same fixed pairing regardless of ``base``,
    so nothing on this dataclass records which encoding drove a given
    result. A caller mixing results from both ``base`` values has to track
    that correspondence itself.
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
            # 1D (shared across worlds) and 2D (per-world) go through the same
            # range/duplicate checks below -- a 1D row is just a 2D array of
            # one row, treated that way via unsqueeze(0) -- and differ only in
            # the extra n_worlds check (2D only) and how the validated array
            # is stored back (a plain tuple vs. the tensor itself).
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
        ``world_batch_size`` chunks) along the world axis into one result
        covering every chunk's worlds -- all must share the same ``query``.

        A chunk's own ``pair_indices`` is shared across every world *in that
        chunk* (the shape a single ``LLMSampler.sample()`` call produces), so
        it is broadcast out to one row per world before concatenating: the
        result's ``pair_indices`` ends up ``(n_worlds, batch_size)``, one row
        per world, even though no individual chunk itself drew a per-world
        subset. ``None`` throughout (no ``batch_size``/``pair_indices`` used
        by any chunk) stays ``None``.

        :raises ValueError: if ``results`` is empty, or the chunks don't all
            share the same ``query`` -- concatenating results scored against
            different pools would silently mislabel rows.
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
                # A chunk's own pair_indices may itself already be 2D (e.g.
                # concat() applied to a mix of chunks, one of which is itself
                # a prior concat() result) -- only a 1D (shared-across-the-
                # chunk) row needs broadcasting out to one row per world.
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

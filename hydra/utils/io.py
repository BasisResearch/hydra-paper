# HUMAN-REFACTORED-AND-APPROVED rfl-urbaniak 2ef92810: future changes need to be made in small steps, and each needs to be approved by a human
"""Input and output types of a sampler over paired factual and alternative inputs.

``Query`` is one sampling request. ``SampleResult`` holds the tensors a sampler
returns for it. tests/test_io.py has an example built on ChiRho ``do()``.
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
    """The inputs of a run: prompt pairs, target tokens, and the sites to patch and to hold.

    :param i_s: Factual prompts.
    :param i_n: Alternative prompts, one per factual prompt: ``i_n[k]`` is
        the alternative of ``i_s[k]``.
    :param candidates: Sites the learner can patch, the possible causes.
    :param witnesses: Sites a world can hold at their factual values, to
        stop backups from taking over. May overlap ``candidates``. The
        witness sampler keeps a site from being both in one world.
    :param target_tokens: The tokens to read the model's logits at, one row
        per pair. Every row must have the same length.

    Example, one IOI pair::

        Query(
            i_s=["When Amber and Lauren went to the store, Amber gave a drink to"],
            i_n=["When Amber and Lauren went to the store, Rose gave a drink to"],
            candidates=["transformer.h.9.attn.c_proj:in:head9", ...],
            witnesses=["transformer.h.10.attn.c_proj:in:head7", ...],
            target_tokens=[[" Lauren", " Amber"]],
        )

    The fields are stored as tuples, so two queries built from equal lists
    are equal.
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
        # A str is a Sequence[str] of its characters.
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

    Each world applies one candidate/witness activation pattern to every
    ``(i_s, i_n)`` pair in the batch. ``candidate_indicators`` and
    ``witness_indicators`` map each site of ``query.candidates`` and
    ``query.witnesses`` to a float tensor of shape ``[n_worlds]``.

    ``logits`` holds the full next-token logits, ``[n_worlds, batch_size,
    vocab_size]``. ``target_logits`` is ``logits`` gathered at
    ``query.target_tokens``, ``[n_worlds, batch_size, n_targets]``: column
    ``j`` of row ``i`` is row ``i``'s ``j``-th target token. The sampler
    supplies both and keeps them consistent.

    ``logits`` dominates memory: with GPT-2's 50257-token vocabulary,
    ``n_worlds=1000`` and a batch of 2 take ~400 MB in float32, more while
    attached to an autograd graph.

    Instances compare by identity (``eq=False``).

    ``trace`` and ``bwc`` are both ``None`` (the default) or both set; a
    sampler sets them on a ``trace=True`` argument. ``trace`` holds every
    site's value for every world in chirho's indexed representation, for
    debugging. ``bwc`` is the ``BatchedWorldCounterfactual`` it was recorded
    under. Site values ``gather()`` correctly only inside ``with bwc:``;
    outside it they silently come back with the wrong shape.

    ``pair_indices`` gives the rows of ``query.i_s``/``query.i_n`` that the
    batch axis covers, for a sampler that ran part of the pool. ``None`` (the
    default) means every pair, so ``batch_size == len(query.i_s)``. Shape
    ``(batch_size,)`` is one subsample shared by every world, as from a single
    sampler call. Shape ``(n_worlds, batch_size)`` is one subsample per world,
    as from chunks that draw different pairs (e.g. ``PCI.sample()``'s
    ``world_batch_size``). Indices are distinct within a world's row; different
    worlds may reuse pairs.

    Under :meth:`LLMSampler.sample`'s ``base="alternative"`` the forward pass
    runs on ``enc_n``. The result does not record which ``base`` produced it.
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
            # 1D is stored back as a tuple, 2D as the tensor.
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
        """Concatenate per-chunk results along the world axis (e.g.
        ``PCI.sample()``'s ``world_batch_size`` chunks).

        A 1D ``pair_indices`` is broadcast to one row per world, so the
        result's ``pair_indices`` is ``(n_worlds, batch_size)``, or ``None`` if
        the chunks' are ``None``.

        :raises ValueError: if ``results`` is empty or the chunks have different
            ``query`` values.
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
                # A chunk from a prior concat() is already 2D.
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

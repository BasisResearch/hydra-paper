"""Exact, non-differentiable sampling of causal-candidate subsets.

Backs the Monte Carlo sweep
(:meth:`~hydra.evaluation.nie_witness_scorer._ScorerMixin._sweep`), never the
learned search. The candidate sampler used for gradient-carrying,
temperature-relaxed selection trained by
:class:`~hydra.learning.junta.JuntaLearner` lives in a separate module; the
sweep has no gradient to carry (every one of its draws sits under
``torch.no_grad()``) and wants the pool's uniform distribution over
k-subsets directly, not something a straight-through estimator happens to
sample exactly at zero logits. Routing the sweep through a plain generator
instead keeps the two paths structurally separate: this module reaches into
no probabilistic-programming or automatic-differentiation machinery at all,
so a change here cannot reach the learned path's gradient, and a change to
the learned sampler cannot perturb what the sweep measures.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from typing import Literal

import torch

__all__ = ["ConfigurationDraw", "ConfigurationSampler"]


@dataclasses.dataclass(frozen=True)
class ConfigurationDraw:
    """One Monte Carlo world's suspect set.

    Urbaniak et al. (2026)'s :math:`\\mathbf C` at one cardinality: a label,
    not a differentiable object, the same role
    :class:`~hydra.estimands.mediation.EffectSample`'s ``active`` field plays
    for an already-sampled result.

    :param active: The sites patched in this world.
    """

    active: frozenset[str]


class ConfigurationSampler:
    r"""Draws exactly-:math:`k`-sized subsets of a pool, uniformly and
    exactly, with optional conditioning on one candidate's membership.

    In the workshop paper's WISE notation (eq. 8-9),
    :math:`\Gamma_k(\cdot \mid i \in \mathbf C)` and
    :math:`\Gamma_k(\cdot \mid i \notin \mathbf C)`: Urbaniak et al. (2026)'s
    variable selection distribution :math:`\Gamma`, restricted to a single
    suspect pool at fixed cardinality, with no witness component (candidate
    witness selection stays on the existing regime machinery in
    :mod:`hydra.evaluation.nie_witness_worldrunner`; nothing here draws one).

    :param pool: The candidate pool to draw from. Non-empty, no duplicates.
    :param k: Subset size, ``0 < k <= len(pool)``.
    :raises ValueError: if ``pool`` is empty, has duplicates, or ``k`` is out
        of range.
    """

    def __init__(self, pool: Sequence[str], k: int) -> None:
        pool = list(pool)
        if not pool:
            raise ValueError("pool must be non-empty")
        if len(set(pool)) != len(pool):
            raise ValueError(f"pool must not contain duplicates: {pool}")
        if not 0 < k <= len(pool):
            raise ValueError(f"k must satisfy 0 < k <= {len(pool)}, got {k}")
        self.pool = pool
        self.k = k

    def sample(
        self,
        n: int,
        *,
        condition: Literal["include", "exclude", "none"] = "none",
        candidate: str | None = None,
        generator: torch.Generator | None = None,
    ) -> list[ConfigurationDraw]:
        r"""Draw ``n`` independent size-``k`` subsets.

        :param n: Number of draws, ``n >= 1``.
        :param condition: ``"none"`` draws uniformly over every size-``k``
            subset of the pool. ``"include"``/``"exclude"`` restrict to
            subsets that do/don't contain ``candidate``, uniform within that
            restriction: :math:`\Gamma_k(\cdot \mid i \in \mathbf C)` and
            :math:`\Gamma_k(\cdot \mid i \notin \mathbf C)` respectively.
        :param candidate: Required, and must be a member of ``pool``, when
            ``condition`` is ``"include"`` or ``"exclude"``. Ignored
            otherwise.
        :param generator: Reused across calls for shared or reproducible
            randomness; the default global generator otherwise, matching
            ``torch.manual_seed``-based seeding elsewhere in this codebase.
        :raises ValueError: if ``n < 1``; if ``candidate`` is missing or not
            in ``pool`` for a conditioned draw; if ``condition="exclude"``
            and ``k`` already claims the whole pool once ``candidate`` is set
            aside (``k > len(pool) - 1``, impossible to satisfy without
            ``candidate``).
        :return: ``n`` draws, each a subset of exactly ``k`` sites.
        """
        if n < 1:
            raise ValueError(f"n must be at least 1, got {n}")
        if condition != "none" and (candidate is None or candidate not in self.pool):
            raise ValueError(f"candidate must be a member of pool for condition={condition!r}, got {candidate!r}")

        if condition == "none":
            rest_pool, forced = self.pool, frozenset[str]()
            draw_size = self.k
        elif condition == "include":
            assert candidate is not None  # narrowed by the check above
            rest_pool = [c for c in self.pool if c != candidate]
            forced = frozenset({candidate})
            draw_size = self.k - 1
        else:  # "exclude"
            assert candidate is not None
            if self.k > len(self.pool) - 1:
                raise ValueError(f"k={self.k} leaves no room to exclude {candidate!r} from a pool of {len(self.pool)}")
            rest_pool = [c for c in self.pool if c != candidate]
            forced = frozenset[str]()
            draw_size = self.k

        if draw_size == 0:
            return [ConfigurationDraw(forced) for _ in range(n)]

        # One (n, len(rest_pool)) key matrix, argsort per row: the standard
        # vectorized equivalent of n independent randperms, so drawing a
        # whole block of worlds costs one sort rather than a Python loop over
        # torch.randperm calls.
        keys = torch.rand(n, len(rest_pool), generator=generator)
        order = keys.argsort(dim=-1)[:, :draw_size].tolist()
        return [ConfigurationDraw(frozenset(rest_pool[i] for i in row) | forced) for row in order]

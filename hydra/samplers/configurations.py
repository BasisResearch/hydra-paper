"""Exact, non-differentiable sampling of size-``k`` candidate subsets.

The Monte Carlo sweep
(:meth:`~hydra.evaluation.nie_witness_scorer._ScorerMixin._sweep`) uses this
module to draw uniformly over the size-``k`` subsets of a pool, without Pyro
or autograd. The learned search of :class:`~hydra.learning.junta.JuntaLearner`
uses a separate, differentiable sampler.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from typing import Literal

import torch

__all__ = ["ConfigurationDraw", "ConfigurationSampler"]


@dataclasses.dataclass(frozen=True)
class ConfigurationDraw:
    r"""The set of sites patched in one Monte Carlo world.

    It is the set :math:`\mathbf C` of Urbaniak et al. (2026) at one
    cardinality, a label with no gradient, like the ``active`` field of
    :class:`~hydra.estimands.mediation.EffectSample`.

    :param active: The sites patched in this world.
    """

    active: frozenset[str]


class ConfigurationSampler:
    r"""Draw size-:math:`k` subsets of a pool uniformly and exactly, optionally conditioned on one candidate.

    Conditioned draws follow :math:`\Gamma_k(\cdot \mid i \in \mathbf C)` or
    :math:`\Gamma_k(\cdot \mid i \notin \mathbf C)`, the variable selection
    distribution :math:`\Gamma` of Urbaniak et al. (2026) restricted to one pool
    at fixed cardinality. The sampler draws no witnesses;
    :mod:`hydra.evaluation.nie_witness_worldrunner` selects those.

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
            subset of the pool. ``"include"`` and ``"exclude"`` draw uniformly over
            the subsets that do or do not contain ``candidate``, following
            :math:`\Gamma_k(\cdot \mid i \in \mathbf C)` and
            :math:`\Gamma_k(\cdot \mid i \notin \mathbf C)` respectively.
        :param candidate: A member of ``pool``. Required if ``condition`` is
            ``"include"`` or ``"exclude"``, ignored otherwise.
        :param generator: Source of randomness. Reuse one across calls for shared
            or reproducible draws. ``None`` uses the global generator, seeded by
            ``torch.manual_seed``.
        :raises ValueError: if ``n < 1``; if ``candidate`` is missing or not
            in ``pool`` for a conditioned draw; or if ``condition="exclude"``
            and ``k > len(pool) - 1``.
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

"""Evaluation curves for :class:`~hydra.evaluation.nie_witness.NieWitnessExperiment`.

Takes the rankings :mod:`~hydra.evaluation.nie_witness_scorer` produced and
walks each one: :meth:`_EvaluatorMixin._walk` patches an ordering's first k
sites over a grid of k, and :meth:`_EvaluatorMixin._faithfulness` keeps an
ordering's top k and patches everything else, over a grid of pool
proportions. Both read their per-set numbers through
:meth:`~hydra.evaluation.nie_witness_worldrunner._WorldRunnerMixin._read`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch
from loguru import logger

from hydra.evaluation.nie_witness import Baseline, FaithfulnessCurve, Prompts, Ranking, WalkCurve, _proportion_grid_for
from hydra.evaluation.nie_witness_worldrunner import _WorldRunnerMixin
from hydra.pci import PCI


class _EvaluatorMixin(_WorldRunnerMixin):
    """``_walk`` and ``_faithfulness``.

    Mixed into :class:`~hydra.evaluation.nie_witness.NieWitnessExperiment`
    alongside the other pieces; reads land through ``self._read``
    (:class:`~hydra.evaluation.nie_witness_worldrunner._WorldRunnerMixin`), and
    caching reads ``self.cache_dir``/``self.config.smoke`` and calls
    ``self._stale`` directly. Not meant to stand alone.
    """

    def _walk(
        self,
        pci: PCI,
        prompts: Prompts,
        reference: Baseline,
        rankings: Mapping[str, Ranking],
        task: str,
    ) -> dict[str, WalkCurve]:
        """Patch each ordering's first k sites, nothing held, over the k grid."""
        grid = self.config.walk_grid(task)
        cache_path = self.cache_dir / f"walk_{task}.pt"
        walks: dict[frozenset, tuple] = {}
        if not self.config.smoke and cache_path.exists() and not self._stale(cache_path.name):
            walks = torch.load(cache_path, weights_only=False)
        curves: dict[str, WalkCurve] = {}
        for label, ranking in rankings.items():
            wanted = [ranking.ordering[:k] for k in grid]
            missing: list[list[str]] = []
            seen: set[frozenset] = set()
            for sites in wanted:
                key = frozenset(sites)
                if key not in walks and key not in seen:
                    seen.add(key)
                    missing.append(sites)
            if missing:
                for sites, row in zip(missing, self._read(pci, prompts, missing, reference)):
                    walks[frozenset(sites)] = row
                if not self.config.smoke:
                    cache_path.parent.mkdir(parents=True, exist_ok=True)
                    torch.save(walks, cache_path)
            rows = [walks[frozenset(sites)] for sites in wanted]
            curves[label] = WalkCurve(
                k=list(grid),
                margin_removed=[row[0] for row in rows],
                margin_removed_clean=[row[1] for row in rows],
                top1=[row[2] for row in rows],
                top5=[row[3] for row in rows],
                answer_over_foil=[row[4] for row in rows],
            )
            logger.info(
                "{}: {!r} walked, top-5 {:.0%} at k={} against {:.0%} unpatched",
                task,
                label,
                curves[label].top5[-1],
                grid[-1],
                reference.top5,
            )
        return curves

    def _proportion_grid(self) -> list[tuple[float, int]]:
        """Each proportion of the pool the curve is read at, with the circuit size it rounds up to.

        Naming no proportions walks every size instead, one rung per candidate.
        """
        return _proportion_grid_for(len(self.candidates), self.config.faithfulness_proportions)

    def _complement(self, circuit: Sequence[str]) -> list[str]:
        """Every candidate outside ``circuit``, in the pool's own order."""
        inside = set(circuit)
        return [site for site in self.candidates if site not in inside]

    def _faithfulness(
        self,
        pci: PCI,
        prompts: Prompts,
        reference: Baseline,
        rankings: Mapping[str, Ranking],
        task: str,
    ) -> dict[str, FaithfulnessCurve]:
        """Keep each ordering's top k and patch every other candidate, over the proportion grid.

        :meth:`~hydra.evaluation.nie_witness_worldrunner._WorldRunnerMixin._read`
        reports what a patched set removes as a share of what patching the whole
        pool removes, so patching a circuit's complement gives ``1 - f``
        directly. Those complements share no key with the walk's cache, which
        is why they get a file of their own.
        """
        grid = self._proportion_grid()
        cache_path = self.cache_dir / f"faithful_{task}.pt"
        rows: dict[frozenset, tuple] = {}
        if not self.config.smoke and cache_path.exists() and not self._stale(cache_path.name):
            rows = torch.load(cache_path, weights_only=False)
        curves: dict[str, FaithfulnessCurve] = {}
        for label, ranking in rankings.items():
            wanted = [self._complement(ranking.ordering[:k]) for _, k in grid]
            missing: list[list[str]] = []
            seen: set[frozenset] = set()
            for sites in wanted:
                key = frozenset(sites)
                if key not in rows and key not in seen:
                    seen.add(key)
                    missing.append(sites)
            if missing:
                for sites, row in zip(missing, self._read(pci, prompts, missing, reference)):
                    rows[frozenset(sites)] = row
                if not self.config.smoke:
                    cache_path.parent.mkdir(parents=True, exist_ok=True)
                    torch.save(rows, cache_path)
            curve = FaithfulnessCurve(
                proportion=[share for share, _ in grid],
                k=[k for _, k in grid],
                f=[1.0 - rows[frozenset(sites)][0] for sites in wanted],
            )
            curves[label] = curve
            middle = len(curve.f) // 2
            logger.info(
                "{}: {!r} keeps f={:.2f} at k={}, CPR {:.3f}, CMD {:.3f}",
                task,
                label,
                curve.f[middle],
                curve.k[middle],
                curve.cpr,
                curve.cmd,
            )
        return curves

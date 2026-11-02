"""Patched-world runs shared by the scorer and evaluator mixins.

:class:`_WorldRunnerMixin` turns a list of candidate sets into ``PCI.sample``
calls, chunked along the world axis and optionally the prompt-pair axis. It
reduces each set to an objective score (:meth:`_WorldRunnerMixin._score`, read
by the rankings) or to walk readings (:meth:`_WorldRunnerMixin._read`, read by
the walk and the faithfulness curve).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Literal

import torch

from hydra.estimands.mediation import natural_indirect_effect, nie_pie_bottleneck, nie_plus_pie, pure_indirect_effect
from hydra.evaluation.nie_witness import Baseline, Prompts, _ExperimentState, _safe_ratio, logit_difference
from hydra.pci import PCI
from hydra.utils.io import SampleResult


def _accuracy(logits: torch.Tensor, correct: torch.Tensor, incorrect: torch.Tensor) -> tuple[float, float, float]:
    """Return the shares of prompts with the correct token at top-1, in the top five, and above the incorrect one."""
    rows = torch.arange(logits.shape[0], device=logits.device)
    top5 = logits.topk(5, dim=-1).indices
    # the pairwise comparison casts to float32, since bf16 can flip a near-tie
    return (
        float((logits.argmax(dim=-1) == correct).float().mean()),
        float((top5 == correct.unsqueeze(1)).any(dim=1).float().mean()),
        float((logits[rows, correct].float() > logits[rows, incorrect].float()).float().mean()),
    )


class _WorldRunnerMixin(_ExperimentState):
    """``_run_sets`` and the methods that reduce its output to a score or a reading.

    Base of the scorer and evaluator mixins of
    :class:`~hydra.evaluation.nie_witness_experiment.NieWitnessExperiment`.
    """

    def _witness_masks(self, pci: PCI, masks: Mapping[str, torch.Tensor], regime: str, n: int) -> dict:
        """Return per-world witness masks for ``regime``.

        ``"free"`` holds nothing and ``"held"`` holds the whole witness pool.
        ``"integrated"`` and ``"integrated full range"`` draw each world's
        witness count from ``config.witness_ladder`` or ``config.full_range_ladder``.
        """
        pool = list(pci.query.witnesses)
        zeros = {site: torch.zeros(n, device=self.device) for site in pool}
        if not pool or regime == "free":
            return zeros
        if regime == "held":
            return pci.witness_masks(masks, k=len(pool))
        ladder = self.config.witness_ladder if regime == "integrated" else self.config.full_range_ladder
        rungs = sorted({min(k, len(pool)) for k in ladder})
        drawn_masks = zeros
        rung = torch.randint(len(rungs), (n,), device=self.device)
        for j, k_w in enumerate(rungs):
            picked = rung == j
            if not picked.any():
                continue
            drawn = pci.witness_masks(masks, k=k_w)
            drawn_masks = {site: torch.where(picked, drawn[site], mask) for site, mask in drawn_masks.items()}
        return drawn_masks

    def _candidate_masks(self, sets: Sequence[Sequence[str]]) -> dict[str, torch.Tensor]:
        """Return a 0/1 mask per candidate over worlds, one world per set."""
        n = len(sets)
        masks = {site: torch.zeros(n) for site in self.candidates}
        for world, sites in enumerate(sets):
            for site in sites:
                masks[site][world] = 1.0
        return masks

    def _run_sets(
        self,
        pci: PCI,
        sets: Sequence[Sequence[str]],
        regime: str = "free",
        base: Literal["factual", "alternative", "both"] = "factual",
    ):
        """Yield one ``SampleResult`` per chunk of ``config.score_chunk`` sets.

        Under ``base="both"`` each item is a ``(factual, alternative)`` pair.
        Chunking bounds peak memory, since ``sample()`` keeps every world's
        full-vocabulary logits.
        """
        chunk = max(1, self.config.score_chunk)
        for start in range(0, len(sets), chunk):
            block = sets[start : start + chunk]
            masks = self._candidate_masks(block)
            witness = self._witness_masks(pci, masks, regime, len(block))
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            yield self._sample_block(pci, len(block), masks, witness, base)

    def _sample_block(
        self,
        pci: PCI,
        n_worlds: int,
        masks: Mapping[str, torch.Tensor],
        witness: Mapping[str, torch.Tensor],
        base: Literal["factual", "alternative", "both"],
    ) -> SampleResult | tuple[SampleResult, SampleResult]:
        """Run ``pci.sample()`` on one block, split into ``config.score_prompt_batch`` pairs if set.

        :meth:`_concat_pairs` joins the chunks, so the result has the shape of
        one unchunked call. ``None`` calls ``sample()`` once over the whole pool.
        """
        pair_batch = self.config.score_prompt_batch
        n_pairs = pci.llm_sampler.n_pairs
        world_batch_size = self.config.world_batch
        if pair_batch is None or pair_batch >= n_pairs:
            return pci.sample(
                n_worlds,
                world_batch_size=world_batch_size,
                candidate_masks=masks,
                witness_masks=witness,
                base=base,
                reseed=False,
            )
        pair_chunks = [list(range(start, min(start + pair_batch, n_pairs))) for start in range(0, n_pairs, pair_batch)]
        # two branches so mypy matches each pci.sample() call to its overload
        if base == "both":
            both_chunks = [
                pci.sample(
                    n_worlds,
                    pair_indices=pair_indices,
                    world_batch_size=world_batch_size,
                    candidate_masks=masks,
                    witness_masks=witness,
                    base=base,
                    reseed=False,
                )
                for pair_indices in pair_chunks
            ]
            factual_chunks, alternative_chunks = zip(*both_chunks)
            return self._concat_pairs(factual_chunks), self._concat_pairs(alternative_chunks)
        single_chunks = [
            pci.sample(
                n_worlds,
                pair_indices=pair_indices,
                world_batch_size=world_batch_size,
                candidate_masks=masks,
                witness_masks=witness,
                base=base,
                reseed=False,
            )
            for pair_indices in pair_chunks
        ]
        return self._concat_pairs(single_chunks)

    @staticmethod
    def _concat_pairs(results: Sequence[SampleResult]) -> SampleResult:
        """Concatenate ``SampleResult``s of the same worlds along the pair axis (dim=1).

        ``SampleResult.concat`` joins along worlds (dim=0). The indicators come
        from the first chunk, since the same masks drove every chunk.
        """
        first = results[0]
        return replace(
            first,
            logits=torch.cat([r.logits for r in results], dim=1),
            target_logits=torch.cat([r.target_logits for r in results], dim=1),
            pair_indices=torch.cat([torch.as_tensor(r.pair_indices) for r in results], dim=1),
        )

    def _nie(self, pci: PCI, sets: Sequence[Sequence[str]], regime: str = "free") -> torch.Tensor:
        """Return each set's natural indirect effect, averaged over the pool's prompts."""
        baseline = pci.clean_targets
        values = [
            natural_indirect_effect(result, baseline, logit_difference).values.mean(dim=-1).detach().cpu()
            for result in self._run_sets(pci, sets, regime)
        ]
        return torch.cat(values) if values else torch.zeros(0)

    def _nie_plus_pie(self, pci: PCI, sets: Sequence[Sequence[str]], regime: str = "free") -> torch.Tensor:
        """Return each set's ``NIE + PIE``, averaged over prompts, from one ``base="both"`` draw per chunk."""
        clean_baseline = pci.clean_targets
        alternative_baseline = pci.llm_sampler.alternative()["target_logits"]
        values = [
            nie_plus_pie(factual, alternative, clean_baseline, alternative_baseline, logit_difference).detach().cpu()
            for factual, alternative in self._run_sets(pci, sets, regime, base="both")
        ]
        return torch.cat(values) if values else torch.zeros(0)

    def _nie_pie_bottleneck(self, pci: PCI, sets: Sequence[Sequence[str]], regime: str = "free") -> torch.Tensor:
        """Return each set's AND objective, from one ``base="both"`` draw per chunk.

        :func:`~hydra.estimands.mediation.nie_pie_bottleneck` combines NIE and
        PIE by a soft minimum, so a set scores high only when both effects are.
        """
        clean_baseline = pci.clean_targets
        alternative_baseline = pci.llm_sampler.alternative()["target_logits"]
        values = [
            nie_pie_bottleneck(factual, alternative, clean_baseline, alternative_baseline, logit_difference)
            .detach()
            .cpu()
            for factual, alternative in self._run_sets(pci, sets, regime, base="both")
        ]
        return torch.cat(values) if values else torch.zeros(0)

    def _pie(self, pci: PCI, sets: Sequence[Sequence[str]], regime: str = "free") -> torch.Tensor:
        """Return each set's pure indirect effect, averaged over the pool's prompts."""
        baseline = pci.llm_sampler.alternative()["target_logits"]
        values = [
            pure_indirect_effect(result, baseline, logit_difference).values.mean(dim=-1).detach().cpu()
            for result in self._run_sets(pci, sets, regime, base="alternative")
        ]
        return torch.cat(values) if values else torch.zeros(0)

    def _score(self, pci: PCI, sets: Sequence[Sequence[str]], regime: str = "free") -> torch.Tensor:
        """Return each set's score under ``config.objective``, shape ``(sets,)``."""
        if self.config.objective == "nie":
            return self._nie(pci, sets, regime)
        if self.config.objective == "pie":
            return self._pie(pci, sets, regime)
        if self.config.objective == "nie_pie_bottleneck":
            return self._nie_pie_bottleneck(pci, sets, regime)
        return self._nie_plus_pie(pci, sets, regime)

    def _read(self, pci: PCI, prompts: Prompts, sets: Sequence[Sequence[str]], reference: Baseline) -> list[tuple]:
        """Return one walk row per set, in :class:`~hydra.evaluation.nie_witness.WalkCurve` field order.

        A row is ``(margin_removed, margin_removed_clean, top1, top5,
        answer_over_foil)``. ``margin_removed`` divides the margin lost by the
        margin lost with every candidate patched; ``margin_removed_clean``
        divides it by the unpatched margin. A zero denominator gives nan.
        """
        correct = torch.tensor(prompts.correct_ids, device=self.device)
        incorrect = torch.tensor(prompts.incorrect_ids, device=self.device)
        rows: list[tuple] = []
        for result in self._run_sets(pci, sets, "free"):
            margins = logit_difference(result.target_logits).mean(dim=-1)
            for world in range(result.logits.shape[0]):
                patched = float(margins[world])
                top1, top5, over = _accuracy(result.logits[world], correct, incorrect)
                rows.append(
                    (
                        _safe_ratio(reference.margin - patched, reference.margin - reference.full_patch_margin),
                        _safe_ratio(reference.margin - patched, reference.margin),
                        top1,
                        top5,
                        over,
                    )
                )
        return rows

    def _baseline(self, pci: PCI, prompts: Prompts) -> Baseline:
        """Measure the unpatched model on ``prompts``, and its margin with every candidate patched."""
        results = list(self._run_sets(pci, [[], list(self.candidates)], "free"))
        margins: list[float] = []
        logits: list[torch.Tensor] = []
        for result in results:
            margins.extend(logit_difference(result.target_logits).mean(dim=-1).tolist())
            logits.extend(result.logits[world] for world in range(result.logits.shape[0]))
        correct = torch.tensor(prompts.correct_ids, device=self.device)
        incorrect = torch.tensor(prompts.incorrect_ids, device=self.device)
        top1, top5, over = _accuracy(logits[0], correct, incorrect)
        return Baseline(
            margin=margins[0],
            full_patch_margin=margins[1],
            top1=top1,
            top5=top5,
            correct_over_incorrect=over,
            n_prompts=len(prompts),
        )

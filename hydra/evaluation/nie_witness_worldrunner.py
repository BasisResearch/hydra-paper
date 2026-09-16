"""Running patched worlds and scoring them, the substrate shared by both the
ranking strategies and the evaluation curves of
:class:`~hydra.evaluation.nie_witness.NieWitnessExperiment`.

Everything here turns a list of candidate sets into ``PCI.sample`` calls,
chunked along the world axis and (optionally) the prompt-pair axis, and reduces
the result to either an objective score (:meth:`_WorldRunnerMixin._score`, what
the ranking strategies read) or a per-set accuracy/margin reading
(:meth:`_WorldRunnerMixin._read`, what the walk and the faithfulness curve
read). Both consumers need the same masks and the same chunking, which is why
this is one piece rather than living inside either of them.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Literal

import torch

from hydra.estimands.mediation import nie_pie_bottleneck, natural_indirect_effect, nie_plus_pie, pure_indirect_effect
from hydra.evaluation.nie_witness import Baseline, Prompts, _ExperimentState, _safe_ratio, logit_difference
from hydra.pci import PCI
from hydra.utils.io import SampleResult


def _accuracy(logits: torch.Tensor, correct: torch.Tensor, incorrect: torch.Tensor) -> tuple[float, float, float]:
    """Share of prompts where the correct token is the argmax, in the top five,
    and ahead of the incorrect one."""
    rows = torch.arange(logits.shape[0], device=logits.device)
    top5 = logits.topk(5, dim=-1).indices
    # The two gathered columns go to float32 before being compared. argmax and
    # topk only rank, so a bf16 checkpoint's logits are fine for them, but this
    # is a magnitude comparison and bf16 resolves to about 0.4% relative, which
    # is enough to flip a near-tie. Two vectors, so the cast is free.
    return (
        float((logits.argmax(dim=-1) == correct).float().mean()),
        float((top5 == correct.unsqueeze(1)).any(dim=1).float().mean()),
        float((logits[rows, correct].float() > logits[rows, incorrect].float()).float().mean()),
    )


class _WorldRunnerMixin(_ExperimentState):
    """``_run_sets`` and everything that reduces its output to a score or a reading.

    Mixed into :class:`~hydra.evaluation.nie_witness.NieWitnessExperiment`
    alongside the other pieces, directly and (through ``_score``/``_read``) via
    the scorer and evaluator mixins; not meant to stand alone.
    """

    def _witness_masks(self, pci: PCI, masks: Mapping[str, torch.Tensor], regime: str, n: int) -> dict:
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
        """Yield one ``SampleResult`` (or, under ``base="both"``, one
        ``(factual, alternative)`` pair) per chunk of worlds, bounding peak
        memory.

        ``sample()`` keeps every world's full-vocabulary logits, which is what
        fills the card. :attr:`~hydra.evaluation.nie_witness.NieWitnessConfig.score_prompt_batch`
        bounds it along the pair axis too, through :meth:`_sample_block`.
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
        """One block's ``pci.sample()``, in
        :attr:`~hydra.evaluation.nie_witness.NieWitnessConfig.score_prompt_batch`
        -sized pair chunks when it is set, reassembled (:meth:`_concat_pairs`)
        into the shape an unchunked call would give. ``None`` (the default)
        skips the extra chunking and calls ``sample()`` once over the whole
        pool, matching every run that does not set it exactly.

        Needed because ``world_batch`` only bounds memory along the world
        axis: this call never passes ``batch_size``/``pair_indices`` of its
        own, so every world already scores the whole pool in one forward
        pass, and ``base="both"`` (which scores both directions in one
        forward pass) roughly doubles what that costs.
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
        # `base` still carries the full three-way Literal here (it is this
        # method's own parameter, not a narrowed local), so branching on it,
        # rather than on the elements of one shared "chunks" list built from
        # a base-typed call, is what lets mypy tie each pci.sample() call to
        # the overload whose return type matches the branch instead of the
        # general union.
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
        """Concatenate same-world, different-pair ``SampleResult``s along the
        pair axis (dim=1), the complement of ``SampleResult.concat``'s world
        axis (dim=0), which :meth:`_sample_block` needs and nothing upstream
        provides. ``candidate_indicators``/``witness_indicators`` are
        identical across the chunks, since the same masks drove every one of
        them, so the first chunk's stand in for all of them."""
        first = results[0]
        return replace(
            first,
            logits=torch.cat([r.logits for r in results], dim=1),
            target_logits=torch.cat([r.target_logits for r in results], dim=1),
            pair_indices=torch.cat([torch.as_tensor(r.pair_indices) for r in results], dim=1),
        )

    def _nie(self, pci: PCI, sets: Sequence[Sequence[str]], regime: str = "free") -> torch.Tensor:
        """Natural indirect effect of each set, averaged over the pool's prompts."""
        baseline = pci.clean_targets
        values = [
            natural_indirect_effect(result, baseline, logit_difference).values.mean(dim=-1).detach().cpu()
            for result in self._run_sets(pci, sets, regime)
        ]
        return torch.cat(values) if values else torch.zeros(0)

    def _nie_plus_pie(self, pci: PCI, sets: Sequence[Sequence[str]], regime: str = "free") -> torch.Tensor:
        """``NIE + PIE`` of each set, averaged over the pool's prompts, on one
        shared ``base="both"`` draw per chunk."""
        clean_baseline = pci.clean_targets
        alternative_baseline = pci.llm_sampler.alternative()["target_logits"]
        values = [
            nie_plus_pie(factual, alternative, clean_baseline, alternative_baseline, logit_difference).detach().cpu()
            for factual, alternative in self._run_sets(pci, sets, regime, base="both")
        ]
        return torch.cat(values) if values else torch.zeros(0)

    def _nie_pie_bottleneck(self, pci: PCI, sets: Sequence[Sequence[str]], regime: str = "free") -> torch.Tensor:
        """The AND objective of each set, on one shared ``base="both"`` draw
        per chunk.

        The same pair of draws NIE+PIE reads, combined by the soft minimum
        rather than the sum, so a set only scores where both effects are
        present instead of where either one is large.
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
        """Pure indirect effect of each set, averaged over the pool's prompts."""
        baseline = pci.llm_sampler.alternative()["target_logits"]
        values = [
            pure_indirect_effect(result, baseline, logit_difference).values.mean(dim=-1).detach().cpu()
            for result in self._run_sets(pci, sets, regime, base="alternative")
        ]
        return torch.cat(values) if values else torch.zeros(0)

    def _score(self, pci: PCI, sets: Sequence[Sequence[str]], regime: str = "free") -> torch.Tensor:
        """Every set's score under :attr:`~hydra.evaluation.nie_witness.NieWitnessConfig.objective`."""
        if self.config.objective == "nie":
            return self._nie(pci, sets, regime)
        if self.config.objective == "pie":
            return self._pie(pci, sets, regime)
        if self.config.objective == "nie_pie_bottleneck":
            return self._nie_pie_bottleneck(pci, sets, regime)
        return self._nie_plus_pie(pci, sets, regime)

    def _read(self, pci: PCI, prompts: Prompts, sets: Sequence[Sequence[str]], reference: Baseline) -> list[tuple]:
        """Margin removed (both denominators), top-1, top-5 and answer over foil for each set."""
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
        """The unpatched model, and the margin left when every candidate is patched."""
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

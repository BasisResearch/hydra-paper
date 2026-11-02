"""Prompts and PCI construction for :class:`~hydra.evaluation.nie_witness_experiment.NieWitnessExperiment`.

:class:`_HarvestMixin` turns a task name into prompt pairs of one token length,
splits them into ranking and evaluation pairs, and wraps either part in the
:class:`~hydra.pci.PCI` every later stage patches through.
"""

from __future__ import annotations

from collections import Counter

from loguru import logger

from hydra.evaluation.nie_witness import TASKS, Prompts, _ExperimentState
from hydra.pci import PCI


class _HarvestMixin(_ExperimentState):
    """``_prompts``, ``_split``, ``_build_pci`` and ``_apply_mean_ablation``."""

    def _prompts(self, task: str) -> Prompts:
        """Return up to ``config.n_pairs`` of a task's pairs, all at the modal token length.

        ``posEND`` reads the last column of the padded batch, so a shorter
        prompt would be read at a pad position.

        :raises ValueError: If no pair's two sides tokenize to the same length.
        """
        asked = self.config.n_pairs * max(1, self.config.oversample)
        clean, alternative = TASKS[task](asked, self.tokenizer, self.config.seed)
        lengths_clean = [len(ids) for ids in self.tokenizer(list(clean.sentences))["input_ids"]]
        lengths_alt = [len(ids) for ids in self.tokenizer(list(alternative.sentences))["input_ids"]]
        matched = [i for i in range(len(lengths_clean)) if lengths_clean[i] == lengths_alt[i]]
        if not matched:
            raise ValueError(f"task {task!r}: no pair whose two sides tokenize to the same length")
        modal = Counter(lengths_clean[i] for i in matched).most_common(1)[0][0]
        keep = [i for i in matched if lengths_clean[i] == modal][: self.config.n_pairs]
        if len(keep) < self.config.n_pairs:
            logger.warning(
                "{}: {} pairs at the modal length of {} tokens, short of the {} asked for; raise oversample or n_pairs",
                task,
                len(keep),
                modal,
                self.config.n_pairs,
            )
        logger.info(
            "{}: {} pairs of {} drawn are {} tokens long, the modal length",
            task,
            len(keep),
            len(lengths_clean),
            modal,
        )
        return Prompts(
            task=task,
            clean=[clean.sentences[i] for i in keep],
            alternative=[alternative.sentences[i] for i in keep],
            correct_ids=[int(clean.correct_tokenIDs[i]) for i in keep],
            incorrect_ids=[int(clean.incorrect_tokenIDs[i]) for i in keep],
        )

    def _split(self, prompts: Prompts) -> tuple[Prompts, Prompts]:
        """Split into (ranking, evaluation) pairs by ``config.train_split``; ``1.0`` returns the pool twice."""
        n_train = max(1, int(round(self.config.train_split * len(prompts))))
        if n_train >= len(prompts):
            return prompts, prompts
        return prompts.subset(range(n_train)), prompts.subset(range(n_train, len(prompts)))

    def _build_pci(self, prompts: Prompts) -> PCI:
        """Build a :class:`~hydra.pci.PCI` over a fresh model on ``prompts``, with this run's pools."""
        target_tokens = [
            self.tokenizer.convert_ids_to_tokens([correct, incorrect])
            for correct, incorrect in zip(prompts.correct_ids, prompts.incorrect_ids)
        ]
        return PCI(
            self._fresh_model(),
            self.tokenizer,
            prompts.clean,
            prompts.alternative,
            candidates=self.candidates,
            target_tokens=target_tokens,
            candidate_k=1,
            witness_k=1,
            witness_mode="keep",
            witnesses=self.witness_pool,
            logits_site=self.sites.logits_site,
            seed=self.config.seed,
            device=self.device,
        )

    def _apply_mean_ablation(self, pci: PCI) -> None:
        """Replace each candidate's alternative activations with its per-position mean over clean prompts.

        Patching then mean-ablates.
        """
        clean, alternative = pci.llm_sampler.clean(), pci.llm_sampler.alternative()
        for site in pci.candidates:
            if site in clean and site in alternative:
                alternative[site] = clean[site].mean(dim=0, keepdim=True).expand_as(clean[site]).clone()

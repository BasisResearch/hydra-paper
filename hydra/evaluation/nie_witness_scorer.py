"""Ranking stages of :class:`~hydra.evaluation.nie_witness_experiment.NieWitnessExperiment`.

:class:`_ScorerMixin` produces the sampled sweeps, the trained junta arms and
the baselines (per-head grid, attribution patching, sliced Wasserstein, the
published IOI circuit, random orders), and :meth:`_ScorerMixin._assemble` turns
each into a :class:`~hydra.evaluation.nie_witness.Ranking`.
:func:`gradient_readout_scores` and :func:`training_readout_scores` read a
ranking off a trained junta's trace.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Literal

import torch
from loguru import logger

from hydra.estimands.mediation import natural_indirect_effect, nie_pie_bottleneck, nie_plus_pie, pure_indirect_effect
from hydra.evaluation.nie_witness import (
    FLAT_LADDER,
    RANDOM_LABEL,
    RISING_LADDER,
    Prompts,
    Ranking,
    _slug,
    logit_difference,
    scaled_ladder,
    shuffle_label,
    sliced_wasserstein,
    top_magnitude,
    top_signed,
    unit_directions,
    wang_ordering,
    within_size_contrast,
)
from hydra.evaluation.nie_witness_worldrunner import _WorldRunnerMixin
from hydra.learning.junta import JuntaLearner, JuntaTrace, MeasurementStage
from hydra.pci import PCI
from hydra.samplers.configurations import ConfigurationSampler

GRADIENT_READOUT_CAP = 3.0


def gradient_readout_scores(trace: JuntaTrace, cap: float = GRADIENT_READOUT_CAP) -> torch.Tensor:
    """Score candidates by their summed per-step gradient, with each step and each spike capped.

    Each step's gradient vector is divided by its L2 norm, floored at a quarter
    of the median step norm, so every step casts one vote however the
    gradient scale changes along the ladder. Each candidate's per-step value is
    then clipped to ``cap`` times its own median ``|gradient|`` over all steps,
    so one spike adds at most ``cap`` medians.

    :param trace: A trained junta's trace; reads ``trace.logit_grad``, shape ``(steps, candidates)``.
    :param cap: Clip per step, in multiples of the candidate's median ``|gradient|``.
    :returns: ``(candidates,)`` scores, higher meaning a stronger effect.
    """
    g = -trace.logit_grad.detach().cpu()
    step_norm = g.norm(dim=1, keepdim=True)
    g = g / step_norm.clamp_min(0.25 * step_norm.median()).clamp_min(1e-12)
    scale = g.abs().median(dim=0, keepdim=True).values.clamp_min(1e-12)
    return g.clamp(-cap * scale, cap * scale).sum(dim=0)


def training_readout_scores(trace: JuntaTrace) -> torch.Tensor:
    """Score candidates by their final-stage measurement where the ladder ends at k=1.

    At k=1 each final-stage subset patches one candidate, so ``trace.objective``
    there is that candidate's own effect. Each candidate drawn in that stage
    scores its mean measurement minus one standard error: the stage's pooled sd
    (over candidates drawn at least twice) divided by the square root of its
    draw count. Measured candidates rank above all others. The others keep
    their :func:`gradient_readout_scores` order.

    On a ladder that does not end at k=1, this returns :func:`gradient_readout_scores`.

    :returns: ``(candidates,)`` scores, higher meaning a stronger effect.
    """
    fallback = gradient_readout_scores(trace)
    stage = trace.stage_index
    final = stage == stage.max()
    if int(trace.k[final][0]) != 1:
        return fallback
    obj = trace.objective[final].detach().cpu().double()
    drawn = ~obj.isnan()
    draws = drawn.sum(dim=0)
    measured = obj.nanmean(dim=0)
    has_measurement = draws > 0

    # Pooled over candidates drawn at least twice. With none, the clamp makes the discount zero.
    repeated = draws >= 2
    residual = torch.where(drawn, obj - measured, torch.zeros_like(obj))
    pooled_variance = (residual[:, repeated] ** 2).sum() / (draws[repeated] - 1).sum().clamp_min(1)
    discount = pooled_variance.sqrt() / draws.double().clamp_min(1).sqrt()

    scores = fallback.double().clone()
    # shift the measured scores above the fallback's maximum
    scores[has_measurement] = fallback.max().double() + 1.0 + measured[has_measurement] - discount[has_measurement]
    return scores


# Ranking label of the per-candidate grid under each objective.
GRID_LABEL = {
    "nie": "per-head NIE",
    "pie": "per-head PIE",
    "nie_plus_pie": "per-head NIE+PIE",
    "nie_pie_bottleneck": "per-head AND",
}


class _ScorerMixin(_WorldRunnerMixin):
    """Ranking stages of :class:`~hydra.evaluation.nie_witness_experiment.NieWitnessExperiment`.

    Provides ``_sweep``, ``_grid``, ``_grid_nie``, ``_wasserstein``, ``_eap``,
    ``_train`` and ``_wang_ranking``, and ``_assemble`` turns their output into
    :class:`~hydra.evaluation.nie_witness.Ranking` objects.
    """

    def _sweep_block(self, pci: PCI, regime: str, k: int, draws: int) -> list[tuple[frozenset, float]]:
        """Draw ``draws`` candidate sets of size ``k`` and score each under ``regime``.

        The draw is seeded on ``config.seed + k``, so every regime scores the
        same sets. :class:`~hydra.samplers.configurations.ConfigurationSampler`
        draws them, leaving the learned sampler untouched.
        """
        torch.manual_seed(self.config.seed + k)
        active = [draw.active for draw in ConfigurationSampler(self.candidates, k=k).sample(draws)]
        values = self._score(pci, [sorted(a) for a in active], regime)
        return list(zip(active, values.tolist()))

    def _head_scores(self, pairs: Sequence[tuple[frozenset, float]]) -> torch.Tensor:
        """Turn (set, score) pairs into per-candidate scores by :func:`within_size_contrast`."""
        member = torch.zeros(len(pairs), len(self.candidates))
        for row, (active, _) in enumerate(pairs):
            for site in active:
                member[row, self.index[site]] = 1.0
        return within_size_contrast(member, torch.tensor([value for _, value in pairs]))

    def _sweep(self, pci: PCI) -> dict[str, torch.Tensor]:
        """Score sets drawn per ``config.draws_per_k`` under each witness regime.

        :returns: Regime name to ``(candidates,)`` per-candidate scores.
        """
        scores: dict[str, torch.Tensor] = {}
        regimes = ("free", "held", "integrated", "integrated full range")
        # A set of the whole pool gives the within-size contrast no split, so skip it.
        rungs = [(min(k, len(self.candidates)), draws) for k, draws in self.config.draws_per_k]
        skipped = [k for k, _ in rungs if k >= len(self.candidates)]
        rungs = [(k, draws) for k, draws in rungs if k < len(self.candidates)]
        if skipped:
            logger.info("sweep: skipping k={}, the whole pool of {} candidates", skipped, len(self.candidates))
        blocks = len(regimes) * len(rungs)
        done = 0
        for regime in regimes:
            pairs: list[tuple[frozenset, float]] = []
            for size, draws in rungs:
                block = self._cached(
                    f"sweep/{_slug(regime)}_k{size}.pt",
                    lambda regime=regime, size=size, draws=draws: self._sweep_block(pci, regime, size, draws),
                )
                pairs.extend(block)
                done += 1
                logger.info(
                    "sweep {}/{}: {} at k={}, {} sets, mean NIE {:+.4f}",
                    done,
                    blocks,
                    regime,
                    size,
                    len(block),
                    sum(value for _, value in block) / max(1, len(block)),
                )
            scores[regime] = self._head_scores(pairs)
        return scores

    def _grid(self, pci: PCI) -> torch.Tensor:
        """Score each candidate patched alone, nothing held, under ``config.objective``."""
        return self._cached("grid.pt", lambda: self._score(pci, [[site] for site in self.candidates], "free"))

    def _grid_nie(self, pci: PCI) -> torch.Tensor:
        """Score each candidate patched alone by NIE, whatever ``config.objective`` is.

        The per-head NIE baseline then means the same in every run. On an
        ``"nie"`` run this returns :meth:`_grid`; otherwise it caches ``grid_nie.pt``.
        """
        if self.config.objective == "nie":
            return self._grid(pci)
        return self._cached("grid_nie.pt", lambda: self._nie(pci, [[site] for site in self.candidates], "free"))

    def _wasserstein(self, pci: PCI) -> dict[str, torch.Tensor]:
        """Score each candidate by how far the prompt swap moves its write.

        For each candidate, :func:`~hydra.evaluation.nie_witness.sliced_wasserstein`
        compares its clean and alternative clouds of position vectors, averaged
        over prompts. The stage reads the PCI's harvests and patches nothing.

        :returns: ``"raw"``, the distance, and ``"scaled"``, the distance
            divided by the mean size of the candidate's clean projections.
            Each is ``(candidates,)``.
        """
        clean, alternative = pci.llm_sampler.clean(), pci.llm_sampler.alternative()
        directions: dict[int, torch.Tensor] = {}
        moved, size = [], []
        for site in self.candidates:
            # bf16 harvests go to fp32 to match the directions and keep precision
            here, there = clean[site].float(), alternative[site].float()
            width = here.shape[-1]  # a head writes 64 dimensions, an MLP 768
            if width not in directions:
                directions[width] = unit_directions(
                    width, self.config.wasserstein_projections, self.config.seed, here.device
                )
            projections = directions[width]
            moved.append(sliced_wasserstein(here, there, projections).mean())
            size.append((here @ projections).abs().mean())
        raw = torch.stack(moved).detach().cpu()
        return {"raw": raw, "scaled": raw / torch.stack(size).detach().cpu().clamp(min=1e-8)}

    def _eap(self, prompts: Prompts, ig_steps: int) -> torch.Tensor:
        """Score each candidate by attribution patching, integrated over ``ig_steps`` points.

        A score is the candidate's clean-to-alternative activation delta dotted
        with the gradient of the logit difference, signed like NIE. The
        gradient is averaged over embeddings at ``alpha = 0, 1/m, ..., (m-1)/m``
        along the clean-to-alternative path, so ``ig_steps=1`` is plain
        attribution patching.

        :returns: ``(candidates,)`` scores, heads first, then MLPs if pooled.
        """
        model = self._fresh_model()
        model.requires_grad_(False)  # only activation gradients are needed
        model.to(self.device)
        ids_clean = self.tokenizer(prompts.clean, return_tensors="pt")["input_ids"].to(self.device)
        ids_alt = self.tokenizer(prompts.alternative, return_tensors="pt")["input_ids"].to(self.device)
        correct = torch.tensor(prompts.correct_ids, device=self.device).unsqueeze(1)
        incorrect = torch.tensor(prompts.incorrect_ids, device=self.device).unsqueeze(1)
        n_pairs = ids_clean.shape[0]

        attention = self.sites.attention_projections(model)
        mlps = self.sites.mlp_projections(model) if self.config.candidate_pool == "heads_and_mlp" else []
        caught: dict[str, torch.Tensor] = {}

        def catch_input(key: str):
            def hook(module, args):
                caught[key] = args[0].detach()

            return hook

        def catch_output(key: str):
            def hook(module, args, output):
                caught[key] = output.detach()

            return hook

        def with_hooks(make_input, make_output, **inputs):
            handles = [module.register_forward_pre_hook(make_input(f"attn{i}")) for i, module in enumerate(attention)]
            handles += [module.register_forward_hook(make_output(f"mlp{i}")) for i, module in enumerate(mlps)]
            try:
                return model(**inputs)
            finally:
                for handle in handles:
                    handle.remove()

        grads: dict[str, torch.Tensor] = {}

        def accumulate_input(key: str):
            def hook(module, args):
                args[0].register_hook(lambda grad: grads[key].add_(grad))
                return (args[0],)

            return hook

        def accumulate_output(key: str):
            def hook(module, args, output):
                output.register_hook(lambda grad: grads[key].add_(grad))
                return output

            return hook

        # The objective sums over prompts, so chunks of score_chunk prompts give
        # the same scores as one batch and bound memory. Each chunk adds into
        # running per-layer totals, so no chunk's tensors outlive it.
        chunk = max(1, self.config.score_chunk)
        attn_totals = {
            f"attn{layer}": torch.zeros(self.sites.heads_per_layer, device=self.device, dtype=torch.float32)
            for layer in range(self.sites.layers)
        }
        mlp_totals = {
            f"mlp{layer}": torch.zeros((), device=self.device, dtype=torch.float32) for layer in range(len(mlps))
        }
        embed = self.sites.token_embedding(model)
        for start in range(0, n_pairs, chunk):
            rows = slice(start, min(start + chunk, n_pairs))
            with torch.no_grad():
                with_hooks(catch_input, catch_output, input_ids=ids_clean[rows])
                clean_acts = {key: value.clone() for key, value in caught.items()}
                with_hooks(catch_input, catch_output, input_ids=ids_alt[rows])
                deltas = {key: caught[key] - clean_acts[key] for key in clean_acts}
                emb_clean = embed(ids_clean[rows])
                emb_delta = embed(ids_alt[rows]) - emb_clean

            grads.clear()
            grads.update({key: torch.zeros_like(delta) for key, delta in deltas.items()})
            correct_rows, incorrect_rows = correct[rows], incorrect[rows]

            for step in range(ig_steps):
                alpha = step / ig_steps
                embeds = (emb_clean + alpha * emb_delta).detach().requires_grad_(True)
                out = with_hooks(accumulate_input, accumulate_output, inputs_embeds=embeds)
                last = out.logits[:, -1]
                targets = torch.cat([last.gather(1, correct_rows), last.gather(1, incorrect_rows)], dim=-1)
                logit_difference(targets).sum().backward()
                del out, last, targets, embeds

            for layer in range(self.sites.layers):
                key = f"attn{layer}"
                product = (deltas[key] * grads[key]).detach()
                pairs, positions, _ = product.shape
                attn_totals[key] += product.view(pairs, positions, self.sites.heads_per_layer, -1).sum(dim=(0, 1, 3))
            for layer in range(len(mlps)):
                key = f"mlp{layer}"
                mlp_totals[key] += (deltas[key] * grads[key]).detach().sum()
            del deltas
            self._release()

        scale = ig_steps * n_pairs
        scores: list[torch.Tensor] = [attn_totals[f"attn{layer}"] / scale for layer in range(self.sites.layers)]
        scores += [(mlp_totals[f"mlp{layer}"] / scale).reshape(1) for layer in range(len(mlps))]
        self._release()
        # The dot product estimates patched minus clean; NIE runs the other way.
        return -torch.cat(scores).detach().cpu()

    def _ladder(self, rungs: Sequence[int] | str | None) -> tuple[int, ...]:
        """Resolve one arm's ladder against the candidate pool.

        ``None`` takes ``config.junta_k_ladder``, or :func:`scaled_ladder` if
        that is unset. :data:`~hydra.evaluation.nie_witness.FLAT_LADDER` gives
        ``(1,)`` and :data:`~hydra.evaluation.nie_witness.RISING_LADDER` the
        base ladder reversed. An explicit tuple is used as given. Rungs are
        capped at the pool size.
        """
        base = self.config.junta_k_ladder or scaled_ladder(len(self.candidates))
        if rungs is None:
            ladder: Sequence[int] = base
        elif rungs == FLAT_LADDER:
            ladder = (1,)
        elif rungs == RISING_LADDER:
            ladder = tuple(reversed(base))
        else:
            ladder = tuple(rungs)  # type: ignore[arg-type]
        return tuple(min(k, len(self.candidates)) for k in ladder)

    def _train_arm(self, pci: PCI, share: float, seed: int, rungs: Sequence[int] | str | None) -> JuntaTrace:
        """Train one junta arm on ``config.objective``, holding ``share`` of the witness pool."""
        pool = len(pci.query.witnesses)
        ladder = self._ladder(rungs)
        pci.cand_sampler.k = ladder[0]
        with torch.no_grad():
            pci.cand_sampler.logits.zero_()  # arms share the sampler, so reset it here
        baseline = pci.clean_targets
        base: Literal["factual", "alternative", "both"]
        if self.config.objective == "nie":
            objective_fn = lambda result: natural_indirect_effect(result, baseline, logit_difference).values.mean(
                dim=-1
            )
            base = "factual"
        elif self.config.objective == "pie":
            alternative_baseline = pci.llm_sampler.alternative()["target_logits"]
            objective_fn = lambda result: pure_indirect_effect(
                result, alternative_baseline, logit_difference
            ).values.mean(dim=-1)
            base = "alternative"
        elif self.config.objective == "nie_pie_bottleneck":
            alternative_baseline = pci.llm_sampler.alternative()["target_logits"]

            def objective_fn(results: tuple) -> torch.Tensor:
                factual, alternative = results
                return nie_pie_bottleneck(factual, alternative, baseline, alternative_baseline, logit_difference)

            base = "both"
        else:
            alternative_baseline = pci.llm_sampler.alternative()["target_logits"]

            def objective_fn(results: tuple) -> torch.Tensor:
                factual, alternative = results
                return nie_plus_pie(factual, alternative, baseline, alternative_baseline, logit_difference)

            base = "both"
        learner = JuntaLearner(
            pci,
            objective_fn,
            total_steps=self.config.junta_steps,
            k_ladder=ladder,
            candidate_subsets_per_step=self.config.junta_subsets_per_step,
            prompts_per_step=self.config.junta_prompts_per_step,
            subset_chunk_size=min(self.config.world_batch, self.config.junta_subsets_per_step),
            witness_k=int(round(share * pool)),
            witness_mode="keep",
            seed=seed,
            base=base,
            measurement=(
                MeasurementStage(min_draws=self.config.junta_measurement_min_draws)
                if self.config.junta_measurement_min_draws is not None
                else None
            ),
        )
        return JuntaTrace.from_records(learner.fit())

    def _train(self, pci: PCI) -> dict[tuple[str, int], JuntaTrace]:
        """Train every arm in ``config.junta_arms`` at every seed, keyed ``(label, seed)``."""
        traces: dict[tuple[str, int], JuntaTrace] = {}
        for label, share, rungs in self.config.junta_arms:
            for seed in self.config.junta_seeds:
                logger.info(
                    "training arm {!r}, seed {}, holding {:.0%} of the witness pool, ladder {}",
                    label,
                    seed,
                    share,
                    self._ladder(rungs),
                )
                traces[label, seed] = self._cached(
                    f"junta/{_slug(label)}_s{seed}.pt",
                    lambda share=share, seed=seed, rungs=rungs: self._train_arm(pci, share, seed, rungs),
                )
        return traces

    def _wang_ranking(self) -> Ranking | None:
        """Return Wang et al. (2022)'s IOI circuit as a ranking, or ``None`` off GPT-2 IOI.

        The ranking is walked on the control tasks too. Its scores are positive
        and descend along the ordering, so both
        :func:`~hydra.evaluation.nie_witness.top_signed` and
        :func:`~hydra.evaluation.nie_witness.top_magnitude` reproduce it.
        """
        if self.config.task != "ioi" or self.sites.top_level_class != "GPT2LMHeadModel":
            return None
        ordering = wang_ordering(self.sites, self.candidates, seed=self.config.seed)
        rank_of = {site: i for i, site in enumerate(ordering)}
        scores = torch.tensor([float(len(ordering) - rank_of[site]) for site in self.candidates])
        return Ranking("Wang et al. (2022)", "baselines", ordering, scores, 0.0)

    def _assemble(
        self,
        swept: Mapping[str, torch.Tensor],
        grid: torch.Tensor,
        grid_nie: torch.Tensor,
        eap: Mapping[int, torch.Tensor],
        wasserstein: Mapping[str, torch.Tensor],
        traces: Mapping[tuple[str, int], JuntaTrace],
    ) -> dict[str, Ranking]:
        """Build every ranking, labelled and assigned to the sampling, training or baselines family."""
        rankings: dict[str, Ranking] = {}
        for regime, scores in swept.items():
            label = f"swept, {regime}"
            seconds = self._seconds(f"sweep/{_slug(regime)}_k")
            rankings[label] = Ranking(label, "sampling", top_signed(scores, self.candidates), scores, seconds)

        # the published circuit, where one exists; it costs no compute
        wang = self._wang_ranking()
        if wang is not None:
            rankings[wang.label] = wang

        first_seed = self.config.junta_seeds[0]
        for arm, _, _ in self.config.junta_arms:
            trace = traces[arm, first_seed]
            scores = training_readout_scores(trace)
            label = f"trained, {arm}"
            seconds = self._seconds(f"junta/{_slug(arm)}_s{first_seed}.pt")
            rankings[label] = Ranking(label, "training", top_signed(scores, self.candidates), scores, seconds)

        # EAP is ordered by magnitude, as in the literature, and by sign, to
        # match the signed set methods.
        for steps, scores in eap.items():
            label = "EAP (m=1)" if steps == 1 else f"EAP-IG (m={steps})"
            seconds = self._seconds(f"eap_m{steps}.pt")
            rankings[label] = Ranking(label, "baselines", top_magnitude(scores, self.candidates), scores, seconds)
            signed = f"{label}, signed"
            rankings[signed] = Ranking(signed, "baselines", top_signed(scores, self.candidates), scores, seconds)
        for variant, scores in wasserstein.items():
            label = "sliced W1" if variant == "raw" else f"sliced W1 ({variant})"
            ordering = top_signed(scores, self.candidates)
            rankings[label] = Ranking(label, "baselines", ordering, scores, self._seconds("wasserstein.pt"))
        grid_seconds = self._seconds("grid.pt")
        # Per-head NIE appears on every objective. A run on another objective
        # also adds its own grid under GRID_LABEL.
        nie_seconds = grid_seconds if self.config.objective == "nie" else self._seconds("grid_nie.pt")
        rankings["per-head NIE"] = Ranking(
            "per-head NIE", "baselines", top_magnitude(grid_nie, self.candidates), grid_nie, nie_seconds
        )
        rankings["per-head NIE, signed"] = Ranking(
            "per-head NIE, signed", "baselines", top_signed(grid_nie, self.candidates), grid_nie, nie_seconds
        )
        grid_name = GRID_LABEL[self.config.objective]
        if grid_name != "per-head NIE":
            rankings[grid_name] = Ranking(
                grid_name, "baselines", top_magnitude(grid, self.candidates), grid, grid_seconds
            )
            grid_signed = f"{grid_name}, signed"
            rankings[grid_signed] = Ranking(
                grid_signed, "baselines", top_signed(grid, self.candidates), grid, grid_seconds
            )
        # The random floor: random_orders shuffles off one generator seeded on
        # config.seed, each at zero cost.
        generator = torch.Generator().manual_seed(self.config.seed)
        for draw in range(1, self.config.random_orders + 1):
            shuffled = torch.randperm(len(self.candidates), generator=generator).tolist()
            label = RANDOM_LABEL if self.config.random_orders == 1 else shuffle_label(draw)
            rankings[label] = Ranking(label, "baselines", [self.candidates[i] for i in shuffled], None, 0.0)
        return rankings

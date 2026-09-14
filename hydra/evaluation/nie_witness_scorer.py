"""Ranking strategies for :class:`~hydra.evaluation.nie_witness.NieWitnessExperiment`.

Three families of orderings, all built on top of
:class:`~hydra.evaluation.nie_witness_worldrunner._WorldRunnerMixin`'s scoring
substrate: the sweep/grid/Wasserstein/attribution-patching baselines, the
trained junta arms, and the published circuit read off a paper.
:meth:`_ScorerMixin._assemble` turns every one of those into a
:class:`~hydra.evaluation.nie_witness.Ranking`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Literal

import torch
from loguru import logger

from hydra.estimands.mediation import natural_indirect_effect, nie_plus_pie, pure_indirect_effect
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
from hydra.learning.junta import JuntaLearner, JuntaTrace
from hydra.pci import PCI
from hydra.samplers.candidates import CausalCandidateSampler


class _ScorerMixin(_WorldRunnerMixin):
    """``_sweep``, ``_grid``, ``_wasserstein``, ``_eap``, ``_train`` and ``_wang_ranking``.

    Mixed into :class:`~hydra.evaluation.nie_witness.NieWitnessExperiment`
    alongside the other pieces; scores go through ``self._score``
    (:class:`_WorldRunnerMixin`), and it reads ``self.candidates``,
    ``self.index``, ``self.sites``, ``self.config`` and the cache methods
    (``self._cached``/``self._seconds``/``self._fresh_model``/``self._release``)
    that class implements directly. Not meant to stand alone.
    """

    def _sweep_block(self, pci: PCI, regime: str, k: int, draws: int) -> list[tuple[frozenset, float]]:
        """Draw ``draws`` candidate sets of size ``k`` and score each under ``regime``.

        Seeded on the size, so every regime scores the same sets and a resumed
        run redraws what it drew before.
        """
        torch.manual_seed(self.config.seed + k)
        with torch.no_grad():
            masks = {
                site: mask.detach() for site, mask in CausalCandidateSampler(self.candidates, k=k).sample(draws).items()
            }
        active = [
            frozenset(site for site, mask in masks.items() if float(mask[world]) == 1.0) for world in range(draws)
        ]
        values = self._score(pci, [sorted(a) for a in active], regime)
        return list(zip(active, values.tolist()))

    def _head_scores(self, pairs: Sequence[tuple[frozenset, float]]) -> torch.Tensor:
        member = torch.zeros(len(pairs), len(self.candidates))
        for row, (active, _) in enumerate(pairs):
            for site in active:
                member[row, self.index[site]] = 1.0
        return within_size_contrast(member, torch.tensor([value for _, value in pairs]))

    def _sweep(self, pci: PCI) -> dict[str, torch.Tensor]:
        scores: dict[str, torch.Tensor] = {}
        regimes = ("free", "held", "integrated", "integrated full range")
        # Every set at the pool size holds every candidate, so the within-size
        # contrast finds no split there and drops the block it just scored.
        # Skipping it leaves each head score identical and saves the sweep's
        # most expensive block, the one that patches everything.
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
        """Each candidate patched on its own, nothing held."""
        return self._cached("grid.pt", lambda: self._score(pci, [[site] for site in self.candidates], "free"))

    def _wasserstein(self, pci: PCI) -> dict[str, torch.Tensor]:
        """How far the prompt swap moved each candidate's own write.

        Every other stage patches something and reads the logits. This one reads
        the two harvests alone: under a prompt pair, a candidate writes one cloud
        of position vectors on the clean side and another on the alternative
        side, and :func:`~hydra.evaluation.nie_witness.sliced_wasserstein` measures
        the gap between them. One distance per prompt, averaged over the pool,
        orders the candidates by how much of their output the swap rewrote.

        ``"scaled"`` divides by the typical size of that candidate's clean write
        on the same projections, so a small head whose whole output changed
        outranks a large one that shifted by the same absolute amount.

        ``cache/timings.json`` gets the projection arithmetic alone. Building the
        PCI paid for the harvest, as it did for the sweep and the grid, so none
        of the three carries the two forward passes underneath it.
        """
        clean, alternative = pci.llm_sampler.clean(), pci.llm_sampler.alternative()
        directions: dict[int, torch.Tensor] = {}
        moved, size = [], []
        for site in self.candidates:
            # A bf16 checkpoint (Qwen3's; GPT-2's is fp32) harvests bf16
            # activations, which neither matmul against fp32 directions nor
            # carry enough mantissa for a distance that is sorted and
            # differenced afterwards. Both clouds go to fp32 once, here.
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
        """Attribution patching, integrated over ``ig_steps`` points on the prompt path.

        Each site's score is its clean-to-alternative activation delta dotted
        with the gradient of the logit difference, in the NIE sign convention.
        """
        model = self._fresh_model()
        model.requires_grad_(False)  # activation gradients are all this needs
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

        # The objective sums over prompts and the hooks accumulate gradients
        # additively, so running the prompts in chunks gives the same scores as
        # running them at once, and chunking is required at Qwen3's size: this
        # stage holds an autograd graph over every layer, and one undivided
        # backward over a hundred 18-token prompts asks for the logits alone
        # at 100 x 18 x 151936 before the graph on top.
        #
        # The final score sums deltas*grads over every pair, so each chunk's
        # contribution accumulates into a running per-layer total instead of
        # concatenating every chunk's delta/grad tensors and summing once at
        # the end: at Llama 8B's size, holding all n_pairs worth of both
        # before that final concat pushed a 32GB card 12MB over its limit,
        # even at score_chunk=1, the smallest chunk this loop supports.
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

            for step in range(ig_steps):  # alpha runs 0, 1/m, ..., (m-1)/m, so m=1 is attribution patching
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
        """One arm's rungs, resolved against the candidate pool.

        ``None`` takes the configured ladder, or the pool-derived one when no
        ladder is configured. :data:`~hydra.evaluation.nie_witness.FLAT_LADDER`
        and :data:`~hydra.evaluation.nie_witness.RISING_LADDER` are tags rather
        than rungs, so that a control arm scales with the pool the same way the
        ladder it controls for does. An explicit tuple is used as given.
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
        pool = len(pci.query.witnesses)
        ladder = self._ladder(rungs)
        pci.cand_sampler.k = ladder[0]
        with torch.no_grad():
            pci.cand_sampler.logits.zero_()  # arms share the sampler and none of them resets it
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
        )
        return JuntaTrace.from_records(learner.fit())

    def _train(self, pci: PCI) -> dict[tuple[str, int], JuntaTrace]:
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
        """Wang et al. (2022)'s IOI circuit as an ordering, or ``None``.

        Only defined for GPT-2 small on indirect object identification: the
        circuit is a claim about that model on that task. It is still walked on
        the control tasks, which is the question of whether an IOI circuit kills
        anything else.

        The scores descend over the ordering so that
        :func:`~hydra.evaluation.nie_witness.top_signed` reproduces it, and stay
        non-negative because a baseline's scores are read as magnitudes.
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
        eap: Mapping[int, torch.Tensor],
        wasserstein: Mapping[str, torch.Tensor],
        traces: Mapping[tuple[str, int], JuntaTrace],
    ) -> dict[str, Ranking]:
        """Every ordering the run establishes, in three families."""
        rankings: dict[str, Ranking] = {}
        for regime, scores in swept.items():
            label = f"swept, {regime}"
            seconds = self._seconds(f"sweep/{_slug(regime)}_k")
            rankings[label] = Ranking(label, "sampling", top_signed(scores, self.candidates), scores, seconds)

        # The published circuit, where one exists for this model and task. It
        # costs nothing to produce (it is read off a paper, not measured), so
        # it carries seconds=0.0 and joins the baselines family.
        wang = self._wang_ranking()
        if wang is not None:
            rankings[wang.label] = wang

        first_seed = self.config.junta_seeds[0]
        for arm, _, _ in self.config.junta_arms:
            trace = traces[arm, first_seed]
            scores = trace.selection_log_prob[-1].detach().cpu()
            label = f"trained, {arm}"
            seconds = self._seconds(f"junta/{_slug(arm)}_s{first_seed}.pt")
            rankings[label] = Ranking(label, "training", top_signed(scores, self.candidates), scores, seconds)

        # Attribution scores are signed, and the literature orders them by
        # magnitude, which puts a head that fights the task at the front. Both
        # readings run, so a figure comparing a signed set method against these
        # is not also comparing two orderings.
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
        rankings["per-head NIE"] = Ranking(
            "per-head NIE", "baselines", top_magnitude(grid, self.candidates), grid, grid_seconds
        )
        rankings["per-head NIE, signed"] = Ranking(
            "per-head NIE, signed", "baselines", top_signed(grid, self.candidates), grid, grid_seconds
        )
        # The floor, drawn several times off one generator so that a run at
        # ``random_orders=1`` gives back the single shuffle the earlier runs
        # used. A shuffle is free, and saying so keeps it on the cost figure.
        generator = torch.Generator().manual_seed(self.config.seed)
        for draw in range(1, self.config.random_orders + 1):
            shuffled = torch.randperm(len(self.candidates), generator=generator).tolist()
            label = RANDOM_LABEL if self.config.random_orders == 1 else shuffle_label(draw)
            rankings[label] = Ranking(label, "baselines", [self.candidates[i] for i in shuffled], None, 0.0)
        return rankings

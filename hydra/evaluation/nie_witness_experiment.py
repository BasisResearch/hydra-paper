"""PLACEHOLDER"""

from __future__ import annotations

import argparse
import json
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch
from loguru import logger
from transformers import AutoModelForCausalLM, AutoTokenizer

from hydra.evaluation.nie_witness import (
    RANDOM_LABEL,
    Baseline,
    FaithfulnessCurve,
    NieWitnessConfig,
    NieWitnessResult,
    WalkCurve,
    _duration,
    _finite,
    _log_baseline,
    circuit_necessity_distance,
    circuit_necessity_ratio,
    collapse_shuffles,
    configure_logging,
    leads,
    mean_faithfulness,
    mean_walk,
    resolve_sites,
)
from hydra.evaluation.nie_witness_evaluator import _EvaluatorMixin
from hydra.evaluation.nie_witness_figures import FigureContext, draw_figures
from hydra.evaluation.nie_witness_harvest import _HarvestMixin
from hydra.evaluation.nie_witness_scorer import _ScorerMixin

__all__ = ["NieWitnessExperiment", "run_cli"]

MODEL_SLUG = {"gpt2": "gpt2", "Qwen/Qwen3-1.7B-Base": "qwen17b"}


class NieWitnessExperiment(_HarvestMixin, _ScorerMixin, _EvaluatorMixin):
    """Rank heads on one task by every method the overview notebook uses, then
    walk each ordering on that task and on the control tasks.

    Each stage caches its artifact under ``<root>/<slug>/cache`` and returns
    early when the file is there, so a killed run resumes at the first
    uncomputed stage. ``config.smoke`` reads and writes no cache.

    The class itself is the orchestrator: ``__init__`` and the cache/model
    plumbing below, then :meth:`run`/:meth:`redraw`. What ranks candidates,
    what runs a patched world, and what walks a ranking into a curve are three
    mixins pulled in from sibling modules:
    :mod:`~hydra.evaluation.nie_witness_harvest`,
    :mod:`~hydra.evaluation.nie_witness_worldrunner` (via
    :mod:`~hydra.evaluation.nie_witness_scorer` and
    :mod:`~hydra.evaluation.nie_witness_evaluator`, both of which build on it),
    and :mod:`~hydra.evaluation.nie_witness_scorer`/:mod:`~hydra.evaluation.nie_witness_evaluator`
    themselves. They compose here as base classes rather than as attributes,
    so that every method they add keeps living at ``self.<name>`` exactly
    where the tests and the scripts that call it as ``experiment._sweep(...)``,
    ``experiment._build_pci(...)`` and so on already expect it, and so that
    monkeypatching one of those names on this class still reaches the callers
    inside another mixin that invoke it as ``self.<name>(...)``. Figure drawing
    is the one piece kept out of this hierarchy: see :meth:`_figures`.
    """

    def __init__(self, config: NieWitnessConfig) -> None:
        self.config = config
        self.sites = resolve_sites(config.model_name)
        self.run_dir = Path(config.root) / config.slug
        self.cache_dir = self.run_dir / "cache"
        self.figure_dir = self.run_dir / "figures"
        # Where a figure came from, read off the run it was written by: the run
        # directory, the model, the task the ranking was built on. Hyphens join
        # the three, so everything before the first underscore is provenance.
        model = MODEL_SLUG.get(config.model_name, _squash(config.model_name))
        self.figure_prefix = f"{_squash(Path(config.root).name)}-{model}-{_squash(config.task)}_"
        self.device = torch.device(config.device) if config.device else _default_device()
        self.tokenizer = AutoTokenizer.from_pretrained(config.model_name)
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.candidates = self.sites.all_heads()
        if config.candidate_pool == "heads_and_mlp":
            self.candidates = self.candidates + self.sites.all_mlps()
        witness_pool = config.witness_pool or config.candidate_pool
        self.witness_pool = self.sites.all_heads()
        if witness_pool == "heads_and_mlp":
            self.witness_pool = self.witness_pool + self.sites.all_mlps()
        self.index = {site: i for i, site in enumerate(self.candidates)}
        self.unit = "heads" if config.candidate_pool == "heads" else "sites"  # what one k step patches

        self.timings_path = self.cache_dir / "timings.json"
        self.timings: dict[str, float] = json.loads(self.timings_path.read_text()) if self.timings_path.exists() else {}

    # -- infrastructure ----------------------------------------------------

    def _stale(self, name: str) -> bool:
        """Whether ``config.refresh`` asks for this artifact to be recomputed."""
        return any(name.startswith(prefix) for prefix in self.config.refresh)

    def _cached(self, name: str, build: Callable[..., Any]) -> Any:
        """Load ``name`` from the cache, or build it and write it there.

        What it cost to build goes to ``cache/timings.json`` beside the artifact,
        so a resumed run reports what each stage took when it ran rather than
        what loading it back cost.
        """
        if self.config.smoke:
            start = time.perf_counter()
            value = build()
            self.timings[name] = time.perf_counter() - start
            return value
        path = self.cache_dir / name
        if path.exists() and not self._stale(name):
            logger.info("{}: cached, {:.1f}s when it ran", name, self.timings.get(name, float("nan")))
            return torch.load(path, weights_only=False)
        path.parent.mkdir(parents=True, exist_ok=True)
        start = time.perf_counter()
        value = build()
        torch.save(value, path)
        self.timings[name] = time.perf_counter() - start
        self.timings_path.write_text(json.dumps(self.timings, indent=2, sort_keys=True))
        logger.info("{}: computed in {:.1f}s", name, self.timings[name])
        return value

    def _seconds(self, *names: str) -> float:
        """What the named cache entries cost, nan if none of them was ever timed.

        A prefix ending in the artifact's stem takes every file under it, which
        is what a sweep regime spread over its k ladder needs.
        """
        known = [seconds for name in names for key, seconds in self.timings.items() if key.startswith(name)]
        return sum(known) if known else float("nan")

    def _fresh_model(self) -> torch.nn.Module:
        kwargs: dict[str, Any] = {}
        if self.config.torch_dtype is not None:
            kwargs["torch_dtype"] = getattr(torch, self.config.torch_dtype)
        model = AutoModelForCausalLM.from_pretrained(self.config.model_name, **kwargs)
        model.eval()
        return model

    def _release(self) -> None:
        """Hand the card's cached blocks back after dropping a PCI or a model."""
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    # -- orchestration -----------------------------------------------------

    def run(self) -> NieWitnessResult:
        """Rank, evaluate, plot and (outside smoke mode) save."""
        started = time.perf_counter()
        logger.info("run {} on {}", self.config.slug, self.device)
        prompts = self._prompts(self.config.task)
        train, test = self._split(prompts)
        kept = {self.config.task: len(prompts)}
        logger.info(
            "{}: {} train pairs, {} test pairs, {} candidates",
            self.config.task,
            len(train),
            len(test),
            len(self.candidates),
        )

        pci = self._build_pci(train)
        logger.info("witness pool: {} sites downstream of some candidate", len(pci.query.witnesses))
        baseline_train = self._baseline(pci, train)
        _log_baseline("train", baseline_train)
        swept = self._sweep(pci)
        grid = self._grid(pci)
        grid_nie = self._grid_nie(pci)
        wasserstein = self._cached("wasserstein.pt", lambda pci=pci: self._wasserstein(pci))
        traces = self._train(pci)
        del pci
        self._release()

        eap = {
            steps: self._cached(f"eap_m{steps}.pt", lambda steps=steps: self._eap(train, steps))
            for steps in self.config.eap_steps
        }
        rankings = self._assemble(swept, grid, grid_nie, eap, wasserstein, traces)
        logger.info("{} orderings over {} candidates", len(rankings), len(self.candidates))

        pci = self._build_pci(test)
        baseline_test = self._baseline(pci, test)
        _log_baseline("test", baseline_test)
        curves = self._walk(pci, test, baseline_test, rankings, self.config.task)
        faithfulness = self._faithfulness(pci, test, baseline_test, rankings, self.config.task)
        del pci
        self._release()

        # Every shuffle is evaluated like any other ordering; what the rest of
        # the run sees under "random order" is their mean.
        shuffle_curves = {self.config.task: collapse_shuffles(curves, mean_walk)}
        shuffle_faithfulness = {self.config.task: collapse_shuffles(faithfulness, mean_faithfulness)}

        control_curves: dict[str, dict[str, WalkCurve]] = {}
        control_faithfulness: dict[str, dict[str, FaithfulnessCurve]] = {}
        control_baselines: dict[str, Baseline] = {}
        for task in self.config.control_tasks():
            logger.info("control task {}", task)
            control_prompts = self._prompts(task)
            kept[task] = len(control_prompts)
            _, control_test = self._split(control_prompts)
            control_pci = self._build_pci(control_test)
            if self.config.transfer_ablation == "mean":
                self._apply_mean_ablation(control_pci)
            control_baselines[task] = self._baseline(control_pci, control_test)
            _log_baseline(task, control_baselines[task])
            control_curves[task] = self._walk(control_pci, control_test, control_baselines[task], rankings, task)
            control_faithfulness[task] = self._faithfulness(
                control_pci, control_test, control_baselines[task], rankings, task
            )
            shuffle_curves[task] = collapse_shuffles(control_curves[task], mean_walk)
            shuffle_faithfulness[task] = collapse_shuffles(control_faithfulness[task], mean_faithfulness)
            del control_pci
            self._release()

        # The orderings collapse last, since the evaluations above needed each
        # shuffle by name. The ensemble keeps the first draw's ordering, which
        # is what the run would have carried had it drawn one.
        shuffle_curves = {task: members for task, members in shuffle_curves.items() if members}
        shuffle_faithfulness = {task: members for task, members in shuffle_faithfulness.items() if members}
        drawn = [label for label in rankings if label.startswith(f"{RANDOM_LABEL} (")]
        if drawn:
            first = rankings[drawn[0]]
            for label in drawn:
                del rankings[label]
            rankings[RANDOM_LABEL] = replace(first, label=RANDOM_LABEL)

        result = NieWitnessResult(
            config=self.config,
            run_dir=self.run_dir,
            baseline_train=baseline_train,
            baseline_test=baseline_test,
            control_baselines=control_baselines,
            rankings=rankings,
            curves=curves,
            control_curves=control_curves,
            faithfulness=faithfulness,
            control_faithfulness=control_faithfulness,
            shuffle_curves=shuffle_curves,
            shuffle_faithfulness=shuffle_faithfulness,
            junta_traces=dict(traces),
            prompts_kept=kept,
        )
        result.figures = self._figures(result)
        result.seconds = time.perf_counter() - started
        if not self.config.smoke:
            result.save()
        logger.info("done in {:.1f}s, results in {}", result.seconds, self.run_dir)
        for family in ("sampling", "training", "baselines"):
            within = {label: curves[label] for label, r in rankings.items() if r.family == family}
            best = leads(within, baseline_test)
            if best is None:
                continue
            logger.info(
                "best {}: {!r}, CNR {:.3f}, CND {:.3f}",
                family,
                best,
                circuit_necessity_ratio(curves[best], baseline_test),
                circuit_necessity_distance(curves[best], baseline_test),
            )
        return result

    # -- figures (see hydra.evaluation.nie_witness_figures) -----------------

    def redraw(self) -> NieWitnessResult:
        """Redraw every figure from the saved result, running no forward pass.

        Fixing a plot after a long run costs nothing: the walks, the rankings
        and the baselines all come off ``result.pt``. A caption names the pool
        the numbers came from, so an edit to the configuration since the run
        draws under the configuration the run saved and says so.
        """
        result = NieWitnessResult.load(self.run_dir)
        drawer = self
        if result.config != self.config:
            logger.warning(
                "{}: the saved run used a different configuration, so the figures are drawn under it; "
                "rerun to pick up the change",
                self.config.slug,
            )
            drawer = NieWitnessExperiment(result.config)
        result.figures = drawer._figures(result)
        result.save()
        return result

    def _figures(self, result: NieWitnessResult) -> dict[str, Path]:
        """Draw every figure a run produces; see :mod:`hydra.evaluation.nie_witness_figures`.

        The drawing code needs only ``self.config``, ``self.sites``,
        ``self.figure_dir``, ``self.figure_prefix`` and ``self.device``, so it
        lives as free functions over a :class:`~hydra.evaluation.nie_witness_figures.FigureContext`
        rather than as bound methods here.
        """
        from hydra.evaluation.nie_witness_figures import FigureContext, draw_figures

        ctx = FigureContext(
            config=self.config,
            sites=self.sites,
            figure_dir=self.figure_dir,
            figure_prefix=self.figure_prefix,
            device=self.device,
        )
        return draw_figures(ctx, result)



def run_cli(config: NieWitnessConfig, argv: Sequence[str] | None = None, description: str | None = None) -> int:
    """Run one configuration from a command line and print what each ordering cost.

    The per-task scripts under ``experiments/rafal/exp_nie`` differ only in the
    configuration they hand here, so a flag or a column added in this function
    reaches all of them.

    :param config: What to run. ``--refresh`` and ``--smoke`` override it.
    :param argv: Arguments to parse, defaulting to the process's.
    :param description: Help text, usually the calling script's ``__doc__``.
    """
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--refresh",
        nargs="*",
        default=[],
        metavar="PREFIX",
        help="cache prefixes to recompute: sweep, grid, eap, wasserstein, junta, walk, faithful",
    )
    parser.add_argument("--redraw", action="store_true", help="redraw figures from the saved result and exit")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="run every stage at toy size in a temporary directory, reading and writing no cache",
    )
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args(argv)

    configure_logging(args.log_level)
    if args.smoke:
        config = config.to_smoke()
    experiment = NieWitnessExperiment(replace(config, refresh=tuple(args.refresh)))
    result = experiment.redraw() if args.redraw else experiment.run()

    # One score across every column, read on the logit difference, which is the
    # one row with headroom on all five tasks.
    def score(task: str, label: str) -> float:
        curves = result.curves if task == result.config.task else result.control_curves[task]
        baseline = result.baseline_test if task == result.config.task else result.control_baselines[task]
        return circuit_necessity_ratio(curves[label], baseline)

    main = result.config.task
    header = f"\n{'ordering':>32s} {'CNR':>8s} {'CND':>8s} {'CPR':>8s} {'CMD':>8s} {'cost':>9s} "
    print(header + "".join(f"{task:>14s}" for task in result.control_curves))
    ranked = sorted(result.curves, key=lambda label: -_finite(score(main, label), -float("inf")))
    for label in ranked:
        control = "".join(f"{score(task, label):>14.3f}" for task in result.control_curves)
        seconds = _duration(result.rankings[label].seconds)
        faith = result.faithfulness.get(label)
        cpr = f"{faith.cpr:>8.3f}" if faith else f"{'-':>8s}"
        cmd = f"{faith.cmd:>8.3f}" if faith else f"{'-':>8s}"
        cnd = circuit_necessity_distance(result.curves[label], result.baseline_test)
        print(f"{label:>32s} {score(main, label):>8.3f} {cnd:>8.3f} {cpr} {cmd} {seconds:>9s} {control}")
    print(
        "\nCNR and CND read the walk over the first "
        f"{max(next(iter(result.curves.values())).k)} {'sites' if result.config.candidate_pool != 'heads' else 'heads'}"
        ", CPR and CMD the faithfulness curve over the whole pool."
    )
    if result.faithfulness:
        read = next(iter(result.faithfulness.values()))
        sizes = sorted(set(read.k))
        span = read.proportion[-1] - read.proportion[0]
        print(
            f"\nCPR and CMD read the faithfulness curve at {len(sizes)} circuit sizes, "
            f"from {sizes[0]} to {sizes[-1]} candidates. A circuit matching the model at "
            f"every size scores CPR {span:.3f} and CMD 0.000."
        )
    print(f"\nresults in {result.run_dir}")
    return 0


def _default_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _squash(text: str) -> str:
    """Lowercase alphanumerics run together, so a prefix slot cannot eat a separator."""
    return "".join(re.findall(r"[a-z0-9]+", text.lower()))

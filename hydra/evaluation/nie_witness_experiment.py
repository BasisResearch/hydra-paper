"""The NIE witness experiment: rank a model's heads on one task, then walk each ranking.

:class:`NieWitnessExperiment` composes the harvest, scorer and evaluator mixins
and draws figures through :mod:`~hydra.evaluation.nie_witness_figures`.
:func:`run_cli` runs one configuration from a command line.

Example::

    from hydra.evaluation import NieWitnessConfig, NieWitnessExperiment

    result = NieWitnessExperiment(NieWitnessConfig.smoke_test("ioi")).run()
"""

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

# Short model names for figure filenames; other models use _squash.
MODEL_SLUG = {"gpt2": "gpt2", "Qwen/Qwen3-1.7B-Base": "qwen17b"}


class NieWitnessExperiment(_HarvestMixin, _ScorerMixin, _EvaluatorMixin):
    """Rank heads on one task by every method, then walk each ordering on that task and the controls.

    Each stage caches its artifact under ``<root>/<slug>/cache`` and loads it
    when present, so a killed run resumes at the first missing stage.
    ``config.smoke`` reads and writes no cache.

    The stages come from mixins:
    :mod:`~hydra.evaluation.nie_witness_harvest` (prompts and PCI),
    :mod:`~hydra.evaluation.nie_witness_scorer` (rankings),
    :mod:`~hydra.evaluation.nie_witness_evaluator` (walks and faithfulness),
    both built on :mod:`~hydra.evaluation.nie_witness_worldrunner`. Every
    stage method is on ``self``, so monkeypatching one on this class reaches
    every caller. Figures are drawn by :meth:`_figures`.
    """

    def __init__(self, config: NieWitnessConfig) -> None:
        self.config = config
        self.sites = resolve_sites(config.model_name)
        self.run_dir = Path(config.root) / config.slug
        self.cache_dir = self.run_dir / "cache"
        self.figure_dir = self.run_dir / "figures"
        # "<root>-<model>-<task>_": everything before the first underscore names the run.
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
        """Return whether a ``config.refresh`` prefix matches cache entry ``name``."""
        return any(name.startswith(prefix) for prefix in self.config.refresh)

    def _cached(self, name: str, build: Callable[..., Any]) -> Any:
        """Load ``name`` from the cache, or build it and write it there.

        The build time goes to ``cache/timings.json``, so a resumed run reports
        each stage's original cost.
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
        """Return the summed build time of every timed entry starting with one of ``names``.

        Returns nan if no entry matches. A prefix such as ``"sweep/free_k"``
        covers every k block of that regime.
        """
        known = [seconds for name in names for key, seconds in self.timings.items() if key.startswith(name)]
        return sum(known) if known else float("nan")

    def _fresh_model(self) -> torch.nn.Module:
        """Load ``config.model_name`` in eval mode, at ``config.torch_dtype`` if set."""
        kwargs: dict[str, Any] = {}
        if self.config.torch_dtype is not None:
            kwargs["torch_dtype"] = getattr(torch, self.config.torch_dtype)
        model = AutoModelForCausalLM.from_pretrained(self.config.model_name, **kwargs)
        model.eval()
        return model

    def _release(self) -> None:
        """Empty the CUDA cache after dropping a PCI or a model."""
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    # -- orchestration -----------------------------------------------------

    def run(self) -> NieWitnessResult:
        """Rank, walk, draw figures and, outside smoke mode, save ``result.pt``."""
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

        # each shuffle was walked on its own; "random order" becomes their mean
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

        # The rankings collapse last, after every walk used each shuffle by name.
        # "random order" keeps the first draw's ordering.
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
        """Redraw every figure from the saved ``result.pt``, with no forward pass.

        If the saved configuration differs from ``self.config``, the figures use
        the saved one and a warning says so.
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
        """Draw every figure with :func:`~hydra.evaluation.nie_witness_figures.draw_figures`.

        :returns: Figure name to file path.
        """
        ctx = FigureContext(
            config=self.config,
            sites=self.sites,
            figure_dir=self.figure_dir,
            figure_prefix=self.figure_prefix,
            device=self.device,
        )
        return draw_figures(ctx, result)


def run_cli(config: NieWitnessConfig, argv: Sequence[str] | None = None, description: str | None = None) -> int:
    """Run one configuration from a command line and print each ordering's scores and cost.

    Flags: ``--refresh PREFIX...``, ``--redraw``, ``--smoke``, ``--log-level``.

    Example: a script ends with ``sys.exit(run_cli(CONFIG, description=__doc__))``.

    :param config: What to run. ``--refresh`` and ``--smoke`` override it.
    :param argv: Arguments to parse. ``None`` reads ``sys.argv``.
    :param description: Help text, usually the calling script's ``__doc__``.
    :returns: The exit code, 0.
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

    # every column reads CNR on margin_removed, which has headroom on every task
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
    """Return CUDA if available, else CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _squash(text: str) -> str:
    """Return the lowercase alphanumerics of ``text`` run together, so it holds no separator."""
    return "".join(re.findall(r"[a-z0-9]+", text.lower()))

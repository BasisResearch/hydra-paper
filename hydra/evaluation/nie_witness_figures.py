"""Every figure :class:`~hydra.evaluation.nie_witness.NieWitnessExperiment` draws.

Each drawing function reads only a :class:`NieWitnessResult` plus a
:class:`FigureContext` (the run's configuration, site layout, output
directory and figure-name prefix), so redrawing needs no forward pass and no
live experiment. :func:`draw_figures` is what
:meth:`~hydra.evaluation.nie_witness.NieWitnessExperiment.run` and
:meth:`~hydra.evaluation.nie_witness.NieWitnessExperiment.redraw` both call.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import matplotlib.pyplot as plt
import torch
from loguru import logger
from matplotlib.ticker import MaxNLocator

from hydra.evaluation.nie_witness import (
    ANNOT,
    DASHES,
    FAMILY_COLOUR,
    GHOST,
    INK,
    KEY,
    KILL_CRITERION,
    KILL_RESIDUAL,
    LABEL,
    NECESSITY_FLOOR,
    PAGE,
    PANEL,
    PAPER_RC,
    SHORT_SCORE,
    TASK_LABEL,
    TICK,
    TITLE,
    WEAK,
    Baseline,
    FaithfulnessCurve,
    NieWitnessConfig,
    NieWitnessResult,
    Ranking,
    TransformerSites,
    WalkCurve,
    _and_list,
    _count_ticks,
    _dash_period,
    _device_name,
    _duration,
    _equal_widths,
    _finite,
    _kill_targets,
    _legend,
    _never_killed,
    _no_baseline,
    _no_effect,
    _position_scores,
    _proportion_grid_for,
    _shade,
    _slug,
    _style,
    circuit_necessity_ratio,
    kill_index,
    share_removed,
    unpatched,
)
from hydra.visualization.visualize_junta import plot_run, spearman, weighted_kendall_tau


@dataclass
class FigureContext:
    """The slice of :class:`~hydra.evaluation.nie_witness.NieWitnessExperiment`
    state a figure needs to draw itself.

    Every drawing function here used to be a bound method reading
    ``self.config``, ``self.sites`` and ``self.figure_prefix`` alone; this is
    that same handful of facts, passed explicitly so the drawing code carries
    no dependency on the experiment that produced its
    :class:`~hydra.evaluation.nie_witness.NieWitnessResult`. ``captions``
    accumulates over one :func:`draw_figures` call and is written to
    ``captions.txt`` at the end.
    """

    config: NieWitnessConfig
    sites: TransformerSites
    figure_dir: Path
    figure_prefix: str
    device: torch.device
    captions: dict[str, str] = field(default_factory=dict)

    @property
    def candidates(self) -> list[str]:
        candidates = self.sites.all_heads()
        if self.config.candidate_pool == "heads_and_mlp":
            candidates = candidates + self.sites.all_mlps()
        return candidates

    @property
    def unit(self) -> str:
        return "heads" if self.config.candidate_pool == "heads" else "sites"


def _walk_stem(config: NieWitnessConfig, task: str) -> str:
    """``main_walk_<task>`` on the task the ranking was built on, ``walk_<task>`` on a control."""
    return f"main_walk_{task}" if task == config.task else f"walk_{task}"


def _faith_stem(config: NieWitnessConfig, task: str) -> str:
    """``main_faith_<task>`` on the task the ranking was built on, ``faith_<task>`` on a control."""
    return f"main_faith_{task}" if task == config.task else f"faith_{task}"


def _stem(ctx: FigureContext, kind: str) -> str:
    """``<run>-<model>-<task>_<kind>``: where the figure came from, then what it shows."""
    return f"{ctx.figure_prefix}{kind}"


def _save(ctx: FigureContext, fig, stem: str) -> Path:
    """Write ``stem`` as both a PDF and a PNG, and close the figure.

    The paper sets the PDF and the PNG is for reading a run at a glance, so
    every figure carries both. The returned path is the PNG.
    """
    for suffix in (".pdf", ".png"):
        fig.savefig(ctx.figure_dir / f"{stem}{suffix}", dpi=ctx.config.figure_dpi, bbox_inches="tight")
    plt.close(fig)
    return ctx.figure_dir / f"{stem}.png"


def _caption(ctx: FigureContext, fig, kind: str, text: str) -> None:
    """Hold ``kind``'s caption for ``captions.txt``, and draw it only if asked.

    :param kind: What the figure shows, as :func:`_stem` takes it. The caption
        file keys on the stem, so it reads beside the ``ls``.
    """
    ctx.captions[_stem(ctx, kind)] = text
    if ctx.config.figure_titles:
        fig.suptitle(text, fontsize=TITLE, color=INK)


def draw_figures(ctx: FigureContext, result: NieWitnessResult) -> dict[str, Path]:
    """Every figure a run produces, written under ``ctx.figure_dir``."""
    ctx.figure_dir.mkdir(parents=True, exist_ok=True)
    ctx.captions = {}
    figures: dict[str, Path] = {}
    panels = [(ctx.config.task, result.curves, result.baseline_test)]
    panels += [(task, result.control_curves[task], result.control_baselines[task]) for task in result.control_curves]
    with plt.rc_context(PAPER_RC):
        for task, curves, baseline in panels:
            figures[_walk_stem(ctx.config, task)] = _figure_walk(ctx, task, curves, result.rankings, baseline)
            faith = _faith_for(result, task)
            if faith:
                figures[_faith_stem(ctx.config, task)] = _figure_faithfulness(
                    ctx, task, faith, result.rankings, baseline
                )
        figures["transfer_summary"] = _figure_summary(ctx, result)
        if result.faithfulness:
            figures["cpr_summary"] = _figure_faithfulness_summary(ctx, result, "cpr")
            figures["cmd_summary"] = _figure_faithfulness_summary(ctx, result, "cmd")
        figures["triptych"] = _figure_triptych(ctx, result)
        figures["kill_k"] = _figure_kill_k(ctx, result)
        figures["ranking_agreement"] = _figure_agreement(ctx, result)
        cost = _figure_cost(ctx, result)
        if cost is not None:
            figures["ranking_cost"] = cost
        figures.update(_figures_junta(ctx, result))
    captions = ctx.figure_dir / "captions.txt"
    captions.write_text("".join(f"{name}\n{ctx.captions[name]}\n\n" for name in sorted(ctx.captions)))
    for name, path in figures.items():
        logger.info("figure {}: {}", name, path)
    logger.info("captions: {}", captions)
    return figures


def _figure_walk(
    ctx: FigureContext, task: str, curves: Mapping[str, WalkCurve], rankings: Mapping[str, Ranking], baseline: Baseline
) -> Path:
    """Four metrics by three families, walked from nothing patched."""
    families = ("sampling", "training", "baselines")
    rows = [
        ("margin removed", "margin_removed", None, None),
        ("top-1", "top1", (-0.03, 1.05), baseline.top1),
        ("top-5", "top5", (-0.03, 1.05), baseline.top5),
        ("answer > foil", "answer_over_foil", (-0.03, 1.05), baseline.correct_over_incorrect),
    ]
    # sharey by row: the three families are only comparable on a common scale
    fig, axes = plt.subplots(
        len(rows), 3, figsize=(PAGE, 1.62 * len(rows)), layout="constrained", sharex=True, sharey="row"
    )
    for row, (ylabel, attribute, ylim, reference) in enumerate(rows):
        for column, family in enumerate(families):
            ax = axes[row][column]
            labels = [label for label in curves if rankings[label].family == family]
            dark, light = FAMILY_COLOUR[family]
            period, shades = _dash_period(len(labels))
            # Every curve is drawn alike, and no CNR is annotated. Naming a
            # winner meant naming it by CNR, and 1.0 does not mean the same
            # thing on all four rows: it is a true minimum for top-1 and
            # top-5, chance for answer-over-foil, and merely what patching
            # every candidate does for margin_removed. Until that is settled
            # the figure states the curves and leaves the ranking out.
            for index, label in enumerate(labels):
                curve = curves[label]
                pale = WEAK if label == "random order" else _shade(light, dark, index // period, shades)
                ax.plot(
                    curve.k,
                    getattr(curve, attribute),
                    color=pale,
                    ls=DASHES[index % period],
                    lw=0.95,
                    ms=2.6,
                    zorder=2,
                    label=label,
                )
            if reference is not None:
                ax.axhline(reference, color=INK, lw=0.7, ls=(0, (3, 3)), zorder=1)
            if attribute == "margin_removed":
                ax.axhline(1.0, color=INK, lw=0.7, ls=(0, (3, 3)), zorder=1)
                ax.axhline(0.0, color=WEAK, lw=0.6, zorder=1)
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            if ylim:
                ax.set(ylim=ylim)
            if row == 0:
                ax.set_title(family.capitalize(), fontsize=PANEL, color=dark)
            if row == len(rows) - 1:
                ax.set_xlabel(f"{ctx.unit} patched", fontsize=LABEL, color=INK)
            if column == 0:
                ax.set_ylabel(ylabel, fontsize=LABEL, color=INK)
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(labelsize=TICK, colors=INK)
            if row == len(rows) - 1:  # one legend per column, under the bottom panel
                legend = ax.legend(
                    frameon=False,
                    fontsize=KEY,
                    loc="upper center",
                    # clears the x-axis label below the bottom panel
                    bbox_to_anchor=(0.5, -0.44),
                    handlelength=2.2,
                    labelspacing=0.3,
                )
                for text in legend.get_texts():
                    text.set_color(dark if text.get_text().endswith(" *") else INK)
    found = TASK_LABEL.get(ctx.config.task, ctx.config.task)
    ranked = "" if task == ctx.config.task else f" Ranked on {found}"
    _caption(
        ctx,
        fig,
        _walk_stem(ctx.config, task),
        f"{TASK_LABEL.get(task, task)}: Patching the Top k {ctx.unit.capitalize()}{ranked}\n"
        f"Unpatched: margin {baseline.margin:+.2f}, top-1 {baseline.top1:.0%}, "
        f"top-5 {baseline.top5:.0%}, answer > foil {baseline.correct_over_incorrect:.0%}.\n"
        f"* marks the highest logit-difference CNR in each family. "
        f"Each panel gives that ordering's CNR on its own row.",
    )
    return _save(ctx, fig, _stem(ctx, _walk_stem(ctx.config, task)))


def _figure_faithfulness(
    ctx: FigureContext,
    task: str,
    curves: Mapping[str, FaithfulnessCurve],
    rankings: Mapping[str, Ranking],
    baseline: Baseline,
) -> Path:
    """One panel per family: what each ordering's top k recover on their own.

    The x axis counts candidates on a log scale: the ladder is log-spaced,
    so a linear axis would crowd most of its rungs against the left edge.
    No curve is emphasised and no family score is titled; naming a best
    meant naming it by a summary whose 1.0 does not mean the same thing on
    every row (see ``NECESSITY_FLOOR``). The per-ordering CPR and CMD are
    still on the result and in ``summary.json``.
    """
    families = ("sampling", "training", "baselines")
    flat = abs(baseline.margin - baseline.full_patch_margin) < 1e-8
    fig, axes = plt.subplots(1, 3, figsize=(PAGE, 4.0), layout="constrained", sharey=True)
    for column, family in enumerate(families):
        ax = axes[column]
        dark, light = FAMILY_COLOUR[family]
        labels = [label for label in curves if rankings[label].family == family]
        best = max(labels, key=lambda label: _finite(curves[label].cpr, -float("inf"))) if labels else None
        period, shades = _dash_period(len(labels))
        # Drawn alike, as in the walk figure.
        for index, label in enumerate(labels):
            curve = curves[label]
            pale = WEAK if label == "random order" else _shade(light, dark, index // period, shades)
            ax.plot(
                curve.k,
                curve.f,
                color=pale,
                ls=DASHES[index % period],
                lw=0.95,
                ms=2.6,
                zorder=2,
                label=label,
            )
        if best is not None and not flat:
            ax.set_title(
                family.capitalize(),
                fontsize=PANEL,
                color=dark,
            )
        else:
            ax.set_title(family.capitalize(), fontsize=PANEL, color=dark)
        ax.axhline(1.0, color=INK, lw=0.7, ls=(0, (3, 3)), zorder=1)
        ax.axhline(0.0, color=WEAK, lw=0.6, zorder=1)
        ax.set(xscale="log")
        ax.set_xticks(*_count_ticks(len(ctx.candidates)))
        ax.minorticks_off()
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        if column == 0:
            ax.set_ylabel("faithfulness f", fontsize=LABEL, color=INK)
        if flat:
            _no_effect(ax)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=TICK, colors=INK)
        legend = ax.legend(
            frameon=False,
            fontsize=KEY,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.16),
            handlelength=2.2,
            labelspacing=0.3,
        )
        for text in legend.get_texts():
            text.set_color(dark if text.get_text().endswith(" *") else INK)
    fig.supxlabel(f"{ctx.unit} left free, of {len(ctx.candidates)} (log scale)", fontsize=LABEL, color=INK)
    found = TASK_LABEL.get(ctx.config.task, ctx.config.task)
    ranked = "" if task == ctx.config.task else f" Ranked on {found}"
    _caption(
        ctx,
        fig,
        _faith_stem(ctx.config, task),
        f"{TASK_LABEL.get(task, task)}: Faithfulness of the Top k {ctx.unit.capitalize()}{ranked}\n"
        f"Those k {ctx.unit} run on the clean prompt. "
        f"The rest take the values they had on the alternative prompt.\n"
        f"f = 1 is the unpatched model and f = 0 is the whole pool patched. "
        f"* marks the highest CPR in each family.",
    )
    return _save(ctx, fig, _stem(ctx, _faith_stem(ctx.config, task)))


def _figure_faithfulness_summary(ctx: FigureContext, result: NieWitnessResult, score: Literal["cpr", "cmd"]) -> Path:
    """One row per ordering, one panel per task, CPR or CMD on the x axis.

    An ordering whose circuits all matched the model would score the dashed
    reference, which is the ladder's width for CPR and zero for CMD. Rows
    keep the order the main task puts them in, so a control panel shows how
    far that order travels.
    """
    tasks = [ctx.config.task] + list(result.control_faithfulness)
    values = {label: {task: _faith_score(result, task, label, score) for task in tasks} for label in result.rankings}
    rungs = _proportion_grid_for(len(ctx.candidates), ctx.config.faithfulness_proportions)
    shares = [share for share, _ in rungs]
    sizes = sorted({k for _, k in rungs})
    reference = shares[-1] - shares[0] if score == "cpr" else 0.0
    worst = -float("inf") if score == "cpr" else float("inf")
    order = sorted(values, key=lambda label: _finite(values[label][ctx.config.task], worst), reverse=score == "cpr")
    scored = [value for row in values.values() for value in row.values() if value is not None] + [reference]
    pad = 0.08 * ((max(scored) - min(scored)) or 1.0)
    span = (min(scored) - pad, max(scored) + pad)
    axis = (
        "CPR, area under the faithfulness curve (higher is better)"
        if score == "cpr"
        else "CMD, area between the curve and f = 1 (zero is best)"
    )

    fig = plt.figure(figsize=(2.05 + 1.05 * len(tasks), 0.235 * len(order) + 2.1), layout="constrained")
    grid = fig.add_gridspec(1, len(tasks))
    panels = []
    for column, task in enumerate(tasks):
        ax = fig.add_subplot(grid[0, column])
        panels.append(ax)
        ax.axvline(reference, color=WEAK, lw=0.8, ls=(0, (3, 3)), zorder=1)
        ax.hlines(range(len(order)), *span, color=GHOST, lw=0.6, zorder=0)
        for y, label in enumerate(order):
            value = values[label][task]
            if value is None:
                continue
            dark, pale, marker, fill = _style(result, label)
            ax.hlines(y, min(value, reference), max(value, reference), color=pale, lw=1.6, zorder=2)
            ax.plot([value], [y], marker=marker, fillstyle=fill, color=dark, ms=6.5, mew=1.1, zorder=3)
        if all(values[label][task] is None for label in order):
            _no_effect(ax)
        found = task == ctx.config.task
        ax.set(xlim=span, ylim=(len(order) - 0.5, -0.5))
        if column == len(tasks) // 2:
            ax.set_xlabel(axis, fontsize=LABEL, color=INK)
        name = TASK_LABEL.get(task, task)
        ax.set_title(f"{name}\n(ranked here)" if found else f"{name}\n", fontsize=PANEL, color=INK if found else WEAK)
        ax.set_yticks(range(len(order)), order if column == 0 else [], fontsize=TICK)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(labelsize=TICK, colors=INK, left=False)

    _equal_widths(fig, grid, panels)
    _legend(fig)
    _caption(
        ctx,
        fig,
        f"{score}_summary",
        f"{ctx.unit.capitalize()} Ranked on {TASK_LABEL.get(ctx.config.task, ctx.config.task)}, "
        f"Scored as Circuits on Every Task\n"
        f"Each score reads one faithfulness curve at {len(sizes)} sizes "
        f"between {sizes[0]} and {sizes[-1]} {ctx.unit}.\n"
        f"The dashed line marks what a circuit that matched the model at every size would score.",
    )
    return _save(ctx, fig, _stem(ctx, score + "_summary"))


def _faith_for(result: NieWitnessResult, task: str) -> dict[str, FaithfulnessCurve]:
    if task == result.config.task:
        return result.faithfulness
    return result.control_faithfulness.get(task, {})


def _faith_score(result: NieWitnessResult, task: str, label: str, score: str) -> float | None:
    """One ordering's CPR or CMD on one task, None where the task has no effect to explain."""
    curve = _faith_for(result, task).get(label)
    if curve is None:
        return None
    value = curve.cpr if score == "cpr" else curve.cmd
    return None if value != value else value


def _figure_summary(ctx: FigureContext, result: NieWitnessResult) -> Path:
    """Whether an ordering kills the task it was found on and spares the rest.

    Every panel reads CNR on the logit difference, which has headroom on
    every task, so a column stays legible where the model gets nothing right
    and the accuracies have nothing to lose.
    """
    tasks = [ctx.config.task] + list(result.control_curves)
    kept = {label: {task: _necessity_of(result, task, label) for task in tasks} for label in result.rankings}
    # Retention is what an ordering left over a constant the whole column
    # shares, so ranking on the score itself puts them in the same order and
    # still reads on a task whose unpatched accuracy is zero.
    order = sorted(kept, key=lambda label: _finite(kept[label][ctx.config.task], -float("inf")), reverse=True)
    scored = [value for row in kept.values() for value in row.values() if value is not None] + [0.0, 1.0]
    pad = 0.08 * (max(scored) - min(scored))
    span = (min(scored) - pad, max(scored) + pad)

    fig = plt.figure(figsize=(2.05 + 1.05 * len(tasks), 0.235 * len(order) + 2.1), layout="constrained")
    grid = fig.add_gridspec(1, len(tasks))
    panels = []
    for column, task in enumerate(tasks):
        ax = fig.add_subplot(grid[0, column])
        panels.append(ax)
        ax.axvline(1.0, color=WEAK, lw=0.8, ls=(0, (3, 3)), zorder=1)
        ax.hlines(range(len(order)), *span, color=GHOST, lw=0.6, zorder=0)
        for y, label in enumerate(order):
            value = kept[label][task]
            if value is None:
                continue
            dark, pale, marker, fill = _style(result, label)
            ax.hlines(y, min(value, 1.0), max(value, 1.0), color=pale, lw=1.6, zorder=2)
            ax.plot([value], [y], marker=marker, fillstyle=fill, color=dark, ms=6.5, mew=1.1, zorder=3)
        if kept[order[0]][task] is None:
            _no_baseline(ax)
        found = task == ctx.config.task
        ax.set(
            xlim=span,
            ylim=(len(order) - 0.5, -0.5),
            xticks=[tick for tick in (0.0, 0.5, 1.0, 1.5, 2.0) if tick <= span[1]],
        )
        if column == len(tasks) // 2:
            ax.set_xlabel(
                "CNR, mean share of the effect the top k remove",
                fontsize=LABEL,
                color=INK,
            )
        name = TASK_LABEL.get(task, task)
        ax.set_title(f"{name}\n(ranked here)" if found else f"{name}\n", fontsize=PANEL, color=INK if found else WEAK)
        ax.set_yticks(range(len(order)), order if column == 0 else [], fontsize=TICK)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(labelsize=TICK, colors=INK, left=False)

    _equal_widths(fig, grid, panels)
    _legend(fig)
    _caption(
        ctx,
        fig,
        "transfer_summary",
        f"{ctx.unit.capitalize()} Ranked on {TASK_LABEL.get(ctx.config.task, ctx.config.task)}, "
        f"Patched on Every Task\n"
        f"Each mark averages the share of the logit difference that patching the top k removes, "
        f"over k up to {max(ctx.config.k_walk)}.\n"
        f"A mark at 1.0 removes as much as patching all {len(ctx.candidates)}, "
        f"and a mark past it removes more.",
    )
    return _save(ctx, fig, _stem(ctx, "transfer_summary"))


def _necessity_of(result: NieWitnessResult, task: str, label: str) -> float | None:
    """One ordering's CNR on one task's logit difference, None where it came back nan."""
    curve = _curve_for(result, task, label)
    baseline = result.baseline_test if task == result.config.task else result.control_baselines[task]
    value = circuit_necessity_ratio(curve, baseline)
    return None if value != value else value


def _curve_for(result: NieWitnessResult, task: str, label: str) -> WalkCurve:
    return result.curves[label] if task == result.config.task else result.control_curves[task][label]


def _kill_criterion(ctx: FigureContext, result: NieWitnessResult) -> tuple[str, str, float, bool, str]:
    """The row whose fall counts as a kill on this run, with its threshold and why.

    Two things displace the task's row in :data:`~hydra.evaluation.nie_witness.KILL_CRITERION`,
    and ``margin_removed`` takes over for both. A score the model already fails
    has nowhere to fall: GPT-2 on arithmetic starts top-1, top-5 and the
    contrast alike on their floor. A score every ordering holds up separates
    none of them, which is what subject-verb agreement does, where the right
    verb stays ahead of its foil however many heads the walk patches.

    :returns: ``(row, name, threshold, rising, note)``. ``note`` is empty
        where the task's own row decided, and otherwise says what displaced
        it, for the caption.
    """
    wanted = ctx.config.kill_criterion or KILL_CRITERION.get(ctx.config.task, "margin_removed")
    if wanted not in NECESSITY_FLOOR:
        raise ValueError(f"unknown kill_criterion {wanted!r}; known rows are {sorted(NECESSITY_FLOOR)}")
    targets = {
        row: (name, threshold, rising, headroom)
        for row, name, threshold, rising, headroom in _kill_targets(result.baseline_test)
    }
    fallback = ("margin_removed", *targets["margin_removed"][:3])
    name, threshold, rising, headroom = targets[wanted]
    if headroom <= 1e-6:
        return *fallback, f"{SHORT_SCORE[wanted]} has no room to fall on this run"
    if wanted != "margin_removed" and not _kill_leaders(result, wanted, threshold, rising):
        return *fallback, f"no ordering moves {SHORT_SCORE[wanted]} off its unpatched value"
    return wanted, name, threshold, rising, ""


def _kill_leaders(result: NieWitnessResult, row: str, threshold: float, rising: bool) -> dict[str, tuple[str, int]]:
    """Each family's ordering that kills ``row`` soonest, with the k it took.

    Ties go to whichever of them took more of the margin at that same k,
    which separates two orderings that cross a coarse accuracy threshold on
    the same rung. A family none of whose orderings ever gets there is left
    out.
    """
    leaders: dict[str, tuple[str, int]] = {}
    for family in FAMILY_COLOUR:
        scored: list[tuple[int, float, str]] = []
        for label, curve in result.curves.items():
            if result.rankings[label].family != family:
                continue
            index = kill_index(curve, row, threshold, rising)
            if index is not None:
                scored.append((curve.k[index], -curve.margin_removed[index], label))
        if scored:
            k, _, label = min(scored)
            leaders[family] = (label, k)
    return leaders


def _triptych_bar(
    ctx: FigureContext, result: NieWitnessResult, task: str, label: str, k: int, attribute: str
) -> tuple[float | None, float | None, float | None, str]:
    """One ordering's top k read on ``task``, as a share of that task's own headroom.

    :returns: ``(share, unpatched, patched, why)``. ``share`` is ``None``
        when there is no bar to draw, and ``why`` then says which of the two
        reasons applies, for the reader who would otherwise read a gap as a
        zero.
    """
    found = task == ctx.config.task
    curve = result.curves[label] if found else result.control_curves[task][label]
    baseline = result.baseline_test if found else result.control_baselines[task]
    if k not in curve.k:
        return None, None, None, f"not walked to k={k}"
    patched = getattr(curve, attribute)[curve.k.index(k)]
    share = share_removed(attribute, patched, baseline)
    if share is None:
        return None, None, None, "no headroom"
    return share, unpatched(baseline, attribute), patched, ""


def _figure_triptych(ctx: FigureContext, result: NieWitnessResult) -> Path:
    """Each family's quickest killer, read at its own k on every task.

    The kill criterion picks one ordering per family, whichever drove that
    score to its threshold in the fewest candidates. Patching those same
    candidates on the control tasks asks what else the circuit was carrying:
    an ordering specific to the task it was ranked on leaves the controls
    standing, while one that reaches across takes them down with it.

    Four rows, one per score, so the criterion that chose the ordering is
    legible beside the three it did not. Every bar is a share of its own
    task's headroom on that row, which puts tasks the model performs
    differently on one scale.
    """
    row, criterion, threshold, rising, note = _kill_criterion(ctx, result)
    leaders = _kill_leaders(result, row, threshold, rising)
    families = list(FAMILY_COLOUR)
    tasks = [ctx.config.task] + list(result.control_curves)
    names = [TASK_LABEL.get(task, task) for task in tasks]
    rows = [
        ("margin removed", "margin_removed"),
        ("top-1", "top1"),
        ("top-5", "top5"),
        ("answer > foil", "answer_over_foil"),
    ]

    fig, axes = plt.subplots(
        len(rows),
        len(families),
        figsize=(PAGE, 0.42 * len(tasks) * len(rows) + 1.5),
        layout="constrained",
        sharex=True,
        sharey=True,
    )
    limit, low = 1.05, 0.0
    for column, family in enumerate(families):
        dark, light = FAMILY_COLOUR[family]
        for index, (ylabel, attribute) in enumerate(rows):
            ax = axes[index][column]
            if index == 0:
                title = f"{family.capitalize()}\nnone reached\n "
                if family in leaders:
                    label, k = leaders[family]
                    title = f"{family.capitalize()}\n{label}\nk = {k} {ctx.unit}"
                ax.set_title(title, fontsize=PANEL, color=dark)
            if family not in leaders:
                # the reason belongs on the column once, not on all four rows
                _never_killed(ax, criterion, max(ctx.config.k_walk), ctx.unit, say=index == 0)
                continue
            label, k = leaders[family]
            for y, task in enumerate(tasks):
                share, start, patched, why = _triptych_bar(ctx, result, task, label, k, attribute)
                if share is None:
                    ax.annotate(why, (0.0, y), xytext=(4, 0), **_TICK_TEXT, color=WEAK)
                    continue
                # the task the ordering came from carries the family's own
                # colour, and the tasks it travelled to a paler one
                ax.barh(
                    y,
                    share,
                    height=0.66,
                    color=dark if task == ctx.config.task else light,
                    edgecolor=dark,
                    linewidth=0.8,
                    zorder=2,
                )
                reading = f"{share:.2f}" if start is None else f"{share:.2f} ({start:.2f}→{patched:.2f})"
                ax.annotate(reading, (max(share, 0.0), y), xytext=(4, 0), **_TICK_TEXT, color=INK, zorder=4)
                limit, low = max(limit, share), min(low, share)
            ax.axvline(1.0 - KILL_RESIDUAL, color=INK, lw=0.7, ls=(0, (3, 3)), zorder=3)
    for index, (ylabel, _) in enumerate(rows):
        axes[index][0].set_ylabel(ylabel, fontsize=LABEL, color=INK)
    for ax in axes.flatten():
        ax.set(yticks=range(len(tasks)), ylim=(len(tasks) - 0.5, -0.5), xlim=(low * 1.1, limit * 1.5))
        ax.set_xticks([0.0, 0.5, 1.0])
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(labelsize=TICK, colors=INK, left=False)
    for index in range(len(rows)):
        axes[index][0].set_yticklabels(names, fontsize=TICK)
    axes[-1][len(families) // 2].set_xlabel("share of the task's own headroom removed", fontsize=LABEL, color=INK)

    found = TASK_LABEL.get(ctx.config.task, ctx.config.task)
    head = (
        f"{found}: Each Family's Quickest Kill, Patched on Every Task\n"
        f"{criterion.lower()} on {found} decides the kill, reached in the fewest {ctx.unit} "
        f"by the ordering each panel names.\n"
        f"Bars give each task its own share of headroom at that k, the solid one the task "
        f"the ordering was ranked on; the rule marks the {1 - KILL_RESIDUAL:.0%} kill threshold."
    )
    if note:
        head += f"\n{note}, so margin removed decides instead."
    _caption(ctx, fig, "triptych", head)
    return _save(ctx, fig, _stem(ctx, "triptych"))


def _figure_kill_k(ctx: FigureContext, result: NieWitnessResult) -> Path:
    """How many heads each ordering needs before the main task is gone.

    One panel per score, one row per ordering, each panel sorted by its own
    count. Colour is the family and the marker is the witness regime, so the
    question the run is about, whether holding the witnesses buys anything,
    is legible without reading the labels. Orderings that never get there
    over the whole k grid keep a row: dropping them would hide the ones that
    did not work, ``random order`` first among them.
    """
    scores = _kill_targets(result.baseline_test)
    targets = [score for score in scores if score[4] > 1e-6]
    floored = [SHORT_SCORE[attribute] for attribute, _, _, _, headroom in scores if headroom <= 1e-6]
    columns = min(2, len(targets))
    rows = -(-len(targets) // columns)
    fig, axes = plt.subplots(
        rows,
        columns,
        # the floor keeps a one-panel figure wider than its own title, which
        # bbox_inches="tight" would otherwise stretch the canvas to fit
        figsize=(PAGE, 1.1 + 0.225 * len(result.curves) * rows),
        layout="constrained",
        sharex=True,
        squeeze=False,
    )
    panels = axes.flatten()
    for ax, (attribute, name, threshold, rising, _) in zip(panels, targets):
        _kill_panel(ctx, ax, result, attribute, threshold, rising)
        ax.set_title(
            f"{name}   (first k {'≥' if rising else '≤'} {threshold:.2f})",
            fontsize=PANEL,
            color=INK,
            loc="left",
        )
    for ax in panels[len(targets) :]:
        ax.set_visible(False)
    for column in range(columns):  # the lowest panel each column actually drew
        last = max(i for i in range(len(targets)) if i % columns == column)
        panels[last].set_xlabel(f"{ctx.unit} patched", fontsize=LABEL, color=INK)
        panels[last].tick_params(labelbottom=True)  # sharex hid these for a row that is not there
    _legend(fig)
    head = (
        f"{TASK_LABEL.get(ctx.config.task, ctx.config.task)}: "
        f"{ctx.unit.capitalize()} Patched Before Each Score Is Gone\n"
        f"a score is gone once it comes within {KILL_RESIDUAL:.0%} of "
        f"what patching every candidate leaves"
    )
    if floored:
        verb = "has" if len(floored) == 1 else "have"
        head += f"\n{_and_list(floored)} {verb} no room to fall: the model scores zero unpatched"
    _caption(ctx, fig, "kill_k", head)
    return _save(ctx, fig, _stem(ctx, "kill_k"))


def _figure_cost(ctx: FigureContext, result: NieWitnessResult) -> Path | None:
    """What each ordering cost to establish, cheapest first.

    The seconds come off ``cache/timings.json``, so they are what the stage
    took when it ran, not what this process spent reloading it. A run whose
    cache predates the timings file has nothing to plot and gets no figure.
    """
    timed = {label: r.seconds for label, r in result.rankings.items() if r.seconds == r.seconds}
    if not timed or max(timed.values()) <= 0.0:  # a cache older than timings.json reads as zero, not as nan
        logger.info("no stage timings on record, skipping the cost figure")
        return None
    rows = sorted(timed.items(), key=lambda row: row[1])
    missing = [label for label in result.rankings if label not in timed]
    for label in missing:
        logger.info("{!r} was never timed, its cache predates timings.json", label)

    fig, ax = plt.subplots(figsize=(0.72 * PAGE, 1.0 + 0.225 * len(rows)), layout="constrained")
    for y, (label, seconds) in enumerate(rows):
        dark, pale, marker, fill = _style(result, label)
        ax.barh(y, seconds, height=0.3, color=pale, zorder=1)
        # clip_on: a free ordering costs nothing and its marker sits on the spine
        ax.plot(
            [seconds],
            [y],
            marker=marker,
            fillstyle=fill,
            color=dark,
            markersize=6,
            mew=1.1,
            zorder=3,
            clip_on=False,
        )
        ax.annotate(_duration(seconds), (seconds, y), xytext=(9, 0), **_TICK_TEXT, color=INK)
    widest = max(seconds for _, seconds in rows) or 1.0
    ax.set(
        yticks=range(len(rows)),
        yticklabels=[label for label, _ in rows],
        ylim=(len(rows) - 0.5, -0.5),
        xlim=(0, widest * 1.25),
        xlabel="seconds to establish the ordering",
    )
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(labelsize=TICK, colors=INK, left=False)
    _legend(fig, regimes=False)
    head = (
        f"{TASK_LABEL.get(ctx.config.task, ctx.config.task)}: "
        f"Wall Clock to Establish Each Ordering\n{_device_name(ctx.device)}"
    )
    if missing:
        head += f", {len(missing)} orderings untimed and not shown"
    _caption(ctx, fig, "ranking_cost", head)
    return _save(ctx, fig, _stem(ctx, "ranking_cost"))


def _figure_agreement(ctx: FigureContext, result: NieWitnessResult) -> Path:
    """How far the orderings agree with one another, in blocks by family.

    Below the diagonal is Spearman over the whole candidate pool, above it
    the same pair read over the top of the two lists alone, as the weighted
    tau, rescaled so that both halves share one axis: 1 is the same
    ordering, 0 is chance, -1 is reversed. A pair that is blue below and
    pale above agrees about the tail and not about the top of the list,
    which is the part the walks patch.
    """
    blocks = [
        sorted(
            (label for label in result.rankings if result.family_of(label) == family),
            key=lambda label: -_finite(_necessity_of(result, ctx.config.task, label), -float("inf")),
        )
        for family in FAMILY_COLOUR
    ]
    order = [label for block in blocks for label in block]
    depth = max(ctx.config.k_walk)
    scores = _position_scores(result, order)
    grid = []
    for row, a in enumerate(order):
        values = []
        for column, b in enumerate(order):
            if row == column:
                values.append(float("nan"))
            elif row > column:
                values.append(spearman(scores[a], scores[b]))
            else:
                values.append(2.0 * weighted_kendall_tau(scores[a], scores[b], depth) - 1.0)
        grid.append(values)

    # bad is the diagonal, which is 1 by construction and carries nothing
    colours = plt.get_cmap("RdBu_r").with_extremes(bad=GHOST)
    side = 0.33 * len(order)
    fig, ax = plt.subplots(figsize=(side + 2.9, side + 2.0), layout="constrained")
    image = ax.imshow(grid, cmap=colours, vmin=-1.0, vmax=1.0)
    for row, values in enumerate(grid):
        for column, value in enumerate(values):
            if value != value:
                continue
            ax.text(
                column,
                row,
                f"{value:+.2f}".replace("0.", "."),
                ha="center",
                va="center",
                fontsize=ANNOT - 1.5,
                color="white" if abs(value) > 0.55 else INK,
            )
    edge = 0
    for block in blocks[:-1]:
        edge += len(block)
        ax.axhline(edge - 0.5, color="white", lw=2.0)
        ax.axvline(edge - 0.5, color="white", lw=2.0)
    start = 0
    for family, block in zip(FAMILY_COLOUR, blocks):
        if not block:  # a smoke run can leave a family empty
            continue
        ax.text(
            start + (len(block) - 1) / 2,
            -0.9,
            family.capitalize(),
            ha="center",
            va="bottom",
            fontsize=PANEL,
            color=FAMILY_COLOUR[family][0],
        )
        start += len(block)

    ax.set_xticks(range(len(order)), order, rotation=40, ha="right", fontsize=TICK)
    ax.set_yticks(range(len(order)), order, fontsize=TICK)
    for tick, label in zip(ax.get_xticklabels() + ax.get_yticklabels(), order + order):
        tick.set_color(FAMILY_COLOUR[result.family_of(label)][0])
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    bar = fig.colorbar(image, ax=ax, shrink=0.55, ticks=[-1.0, -0.5, 0.0, 0.5, 1.0])
    bar.set_label("agreement (0 is chance)", fontsize=LABEL, color=INK)
    bar.ax.tick_params(labelsize=TICK, colors=INK)
    # matplotlib's colorbar.pyi types `Colorbar.outline` as
    # `_ColorbarSpine(mspines.Spines)` (the *container* class), but the
    # real runtime class in colorbar.py is `_ColorbarSpine(mspines.Spine)`
    # (a single spine): a plural/singular typo in the stub. Under the
    # stub's wrong base, `.set_visible` resolves through
    # `Spines.__getattr__`, whose declared return type is `Spine`, so mypy
    # then tries to call that `Spine` instance itself. `bar.outline` is a
    # `Spine` at runtime; the stub is just wrong.
    bar.outline.set_visible(False)  # type: ignore[operator]
    _caption(
        ctx,
        fig,
        "ranking_agreement",
        f"{TASK_LABEL.get(ctx.config.task, ctx.config.task)}: "
        f"Agreement Between the {len(order)} Orderings\n"
        f"Spearman over all {len(scores[order[0]])} {ctx.unit} below the diagonal, "
        f"weighted tau over the top {depth} above it",
    )
    return _save(ctx, fig, _stem(ctx, "ranking_agreement"))


def _kill_panel(
    ctx: FigureContext, ax, result: NieWitnessResult, attribute: str, threshold: float, rising: bool
) -> None:
    """One score's rows, sorted by how few heads it took, non-reachers last."""
    reached: list[tuple[str, int]] = []
    missed: list[str] = []
    for label, curve in result.curves.items():
        index = kill_index(curve, attribute, threshold, rising)
        if index is None:
            missed.append(label)
        else:
            reached.append((label, curve.k[index]))
    reached.sort(key=lambda row: row[1])
    limit = max(ctx.config.k_walk)
    for label in missed:
        logger.info("{!r} never reaches {} {:.2f} within k={}", label, attribute, threshold, limit)

    rows: list[tuple[str, int | None]] = list(reached) + [(label, None) for label in missed]
    for y, (label, k) in enumerate(rows):
        dark, pale, marker, fill = _style(result, label)
        ax.hlines(y, 0, limit if k is None else k, color=pale, lw=1.0, zorder=1)
        if k is None:
            ax.plot([limit], [y], marker=">", color=pale, markersize=5, zorder=2)
            ax.annotate(f"never within {limit}", (limit, y), xytext=(6, 0), **_TICK_TEXT, color=pale)
            continue
        ax.plot([k], [y], marker=marker, fillstyle=fill, color=dark, markersize=6, mew=1.1, zorder=3)
        ax.annotate(str(k), (k, y), xytext=(6, 0), **_TICK_TEXT, color=INK)
    ax.set(
        yticks=range(len(rows)),
        yticklabels=[label for label, _ in rows],
        ylim=(len(rows) - 0.5, -0.5),
        xlim=(0, limit * 1.22),
    )
    ax.set_xticks(range(0, limit + 1, max(1, limit // 5)))  # the grid stops at limit; the headroom is for labels
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(labelsize=TICK, colors=INK, left=False)


def _figures_junta(ctx: FigureContext, result: NieWitnessResult) -> dict[str, Path]:
    """One training figure per junta arm and seed.

    No ``ground_truth``, so no recovery panel and no colour by effect size:
    the run has no reference ordering to score an arm against. The per-head
    grid is another estimator on the same footing, not a truth, and
    colouring by it would read as one. What is left is what the arm did,
    which is the question the figure is for.
    """
    figures: dict[str, Path] = {}
    for (arm, seed), trace in result.junta_traces.items():
        regime, _, ladder = arm.partition(" (")
        figure = plot_run(trace, figsize=(PAGE, 6.6))
        name = f"junta_{_slug(arm)}_s{seed}"
        _caption(
            ctx,
            figure,
            name,
            f"{TASK_LABEL.get(result.config.task, result.config.task)}: "
            f"Training the Junta with {regime.capitalize()} Witnesses "
            f"on the {ladder.rstrip(')') or 'annealed'} ladder, Seed {seed}",
        )
        figures[name] = _save(ctx, figure, _stem(ctx, name))
    return figures


_TICK_TEXT: dict[str, Any] = dict(textcoords="offset points", va="center", fontsize=ANNOT)

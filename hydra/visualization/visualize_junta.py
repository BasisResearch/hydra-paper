"""One figure for a whole junta run.

Stacked panels on a shared step axis: each candidate's selection log prob, the
transition-trigger statistics, and, given a ground truth, recovery against it.
"""

from collections.abc import Mapping, Sequence
from textwrap import fill

import matplotlib.pyplot as plt
import torch
from matplotlib.figure import Figure
from scipy.stats import weightedtau

from hydra.learning.junta import JuntaTrace

# Stage boundary linestyle, by the reason the stage ended.
BOUNDARY_STYLE = {"earned": "-", "ceiling": "--", "budget": ":", "manual": "-."}
# (title, y label) of each recovery panel.
SOURCE_PANEL = {
    "selection logit": ("Learner's Ranking Against True |NIE|", "learner's ranking\nvs true |NIE|"),
    "measured effect": ("Measured NIE Against True |NIE|", "measured NIE\nvs true |NIE|"),
}
SUMMARY_PANEL = {
    "set_overlap": ("Top-k Shared with the Previous Step", "top-k shared with\nthe previous step"),
    "separation_margin": ("Separation of the Top-k from the Rest", "separation margin"),
    "loss": ("Loss  (pale = per step, solid = smoothed)", "loss"),
    "objective_per_member": (
        "Objective per Member of the Drawn Set  (pale = per step, solid = smoothed)",
        "objective / k",
    ),
    "coverage": ("Share of the Pool Drawn at Least Once", "coverage"),
    "logit_grad_norm": ("Logit Gradient Norm", "logit grad norm"),
}
INK, MUTED, GRID = "#52514e", "#8a8985", "#e8e7e1"
ACCENT = "#1f77b4"
TITLE_SIZE, LEGEND_SIZE, LABEL_SIZE, TICK_SIZE = 10.0, 9.0, 9.5, 8.5
# One hue, light to dark, for increasing circuit size.
COLOR_CIRCUIT = ["#9ecae1", "#4292c6", "#08519c"]


def _style(ax, *, first: bool, last: bool) -> None:
    """Despine and mute non-data elements.

    ``first`` hides the top spine, otherwise a hairline divider. ``last`` keeps
    the bottom spine and x tick labels.
    """
    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(not first)
    ax.spines["top"].set_color(GRID)
    ax.spines["bottom"].set_visible(last)
    ax.spines["left"].set_color(GRID)
    ax.tick_params(colors=INK, labelsize=TICK_SIZE, length=3, width=0.8)
    ax.tick_params(axis="x", bottom=last, labelbottom=last)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.yaxis.label.set(color=INK, size=LABEL_SIZE)
    ax.xaxis.label.set(color=INK, size=LABEL_SIZE)


def _title(ax, text: str, width: int | None = None) -> None:
    """Left-aligned panel title, wrapped at ``width`` characters.

    ``width`` defaults to what the panel's width holds at ``TITLE_SIZE``.
    """
    if width is None:
        fraction = ax.get_position().width
        width = max(24, int(fraction * ax.figure.get_size_inches()[0] * 72 / (0.5 * TITLE_SIZE)))
    ax.set_title(fill(text, width), loc="left", fontsize=TITLE_SIZE, color=INK, pad=5)


def _rank(t: torch.Tensor) -> torch.Tensor:
    return t.argsort().argsort().to(torch.float32)


def pearson(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a - a.mean(), b - b.mean()
    return (a @ b / (a.norm() * b.norm())).item()


def spearman(a: torch.Tensor, b: torch.Tensor) -> float:
    return pearson(_rank(a), _rank(b))


def weighted_kendall_tau(scores: torch.Tensor, target: torch.Tensor, depth: int = 20) -> float:
    """Weighted Kendall tau over the union of each ranking's top ``depth``, on ``[0, 1]``.

    A pair has Vigna's additive weight ``1/r_i + 1/r_j``. Tau is rescaled from
    ``[-1, 1]``, so 0.5 is chance.
    """
    depth = min(depth, scores.numel())
    keep = torch.zeros_like(target, dtype=torch.bool)
    keep[target.topk(depth).indices] = True
    keep[scores.topk(depth).indices] = True
    tau = weightedtau(scores[keep].numpy(), target[keep].numpy(), rank=True, additive=True).statistic
    return 0.5 * (1.0 + float(tau))


def top_n_overlap(scores: torch.Tensor, target: torch.Tensor, n: int) -> float:
    """Fraction of the top ``n`` of ``target`` that ``scores`` also puts in its top ``n``."""
    n = min(n, scores.numel())
    return len(set(scores.topk(n).indices.tolist()) & set(target.topk(n).indices.tolist())) / n


def cumulative_objective(trace: JuntaTrace) -> torch.Tensor:
    """Running per-candidate mean of the objective, over every subset the
    candidate has appeared in so far.

    Entries are nan until the candidate is first drawn.
    """
    weights = trace.draws
    totals = (torch.nan_to_num(trace.objective, nan=0.0) * weights).cumsum(0)
    counts = weights.cumsum(0)
    return torch.where(counts > 0, totals / counts, torch.full_like(totals, float("nan")))


def deconfounded_effect(trace: JuntaTrace, ridge: float = 0.3) -> torch.Tensor:
    """Per-candidate effect ``beta`` from a ridge solve of ``score ~= mask @ beta``
    over every subset drawn: the last row of :func:`cumulative_deconfounded`.

    The solve assumes set NIE is additive over its members, which holds only
    approximately: the exhaustive grid's 144 single-head effects sum to about
    half the effect of patching all 144 together. Treat the result as a ranking.
    """
    return cumulative_deconfounded(trace, ridge)[-1]


def cumulative_deconfounded(trace: JuntaTrace, ridge: float = 0.3) -> torch.Tensor:
    """``(n_steps, n_candidates)``: :func:`deconfounded_effect` solved on
    everything drawn up to each step.

    The mask and the scores are centered before the solve.

    :param ridge: Ridge penalty, as a multiple of the mean diagonal of the
        centered Gram matrix.
    """
    mask, score = trace.selection_mask.double(), trace.subset_score.double()
    n_candidates = mask.shape[-1]
    eye = torch.eye(n_candidates, dtype=torch.float64)
    sum_x = torch.zeros(n_candidates, dtype=torch.float64)
    sum_xx = torch.zeros(n_candidates, n_candidates, dtype=torch.float64)
    sum_xy = torch.zeros(n_candidates, dtype=torch.float64)
    sum_y, count = 0.0, 0

    out = []
    for x, y in zip(mask, score):
        sum_x += x.sum(dim=0)
        sum_xx += x.T @ x
        sum_xy += x.T @ y
        sum_y += float(y.sum())
        count += x.shape[0]
        gram = sum_xx - torch.outer(sum_x, sum_x) / count
        penalty = ridge * torch.diagonal(gram).mean().clamp(min=1e-12)
        out.append(torch.linalg.solve(gram + penalty * eye, sum_xy - sum_x * (sum_y / count)))
    return torch.stack(out).to(trace.subset_score.dtype)


def measured_effect(trace: JuntaTrace, ridge: float = 0.3) -> torch.Tensor:
    """``(n_steps, n_candidates)``: what the run measured per candidate.

    :func:`cumulative_objective` if every step has ``k=1``, else
    :func:`cumulative_deconfounded`. The selection logits order candidates by
    signed effect and rank a suppressing candidate last.
    """
    if int(trace.k.max()) == 1:
        return cumulative_objective(trace)
    return cumulative_deconfounded(trace, ridge)


def measured_support(trace: JuntaTrace, k: int, ridge: float = 0.3) -> list[int]:
    """The ``k`` candidates with the largest final measured ``|effect|``, best first.

    :meth:`~hydra.learning.junta.JuntaLearner.support` gives the top set by
    selection logit.
    """
    estimate = torch.nan_to_num(measured_effect(trace, ridge)[-1], nan=0.0)
    return estimate.abs().topk(min(k, estimate.numel())).indices.tolist()


def _agreement(series: torch.Tensor, target: torch.Tensor, top_n: Sequence[int], label: str) -> dict[str, torch.Tensor]:
    """Per-step agreement of an ``(n_steps, n_candidates)`` quantity with ``target``.

    Keys name the metric and both compared quantities. A nan entry is filled
    with its step's mean, so every step scores the whole pool.
    """
    series = torch.where(series.isnan(), series.nanmean(dim=1, keepdim=True).nan_to_num(0.0), series)
    names = [f"Pearson({label}, |NIE|)", f"Spearman({label}, |NIE|)", f"weighted tau'({label}, top-20)"]
    names += [f"top-{n} overlap({label})" for n in top_n]
    out: dict[str, list[float]] = {name: [] for name in names}
    for row in series:
        out[names[0]].append(pearson(row, target))
        out[names[1]].append(spearman(row, target))
        out[names[2]].append(weighted_kendall_tau(row, target))
        for n in top_n:
            out[f"top-{n} overlap({label})"].append(top_n_overlap(row, target, n))
    return {name: torch.tensor(values) for name, values in out.items()}


def recovery_metrics(
    trace: JuntaTrace, ground_truth: torch.Tensor, top_k: Sequence[int] = (10,)
) -> dict[str, dict[str, torch.Tensor]]:
    """Per-step agreement with ``ground_truth.abs()`` of the selection log prob
    (the learner's belief) and of :func:`measured_effect` (what sampling observed).

    :returns: ``{"selection logit": ..., "measured effect": ...}``, each a
        mapping from metric name to an ``(n_steps,)`` tensor.
    """
    target = ground_truth.abs()
    return {
        "selection logit": _agreement(trace.selection_log_prob, target, top_k, "selection log prob"),
        "measured effect": _agreement(measured_effect(trace), target, top_k, "measured NIE"),
    }


def _ema(series: torch.Tensor, span: int = 8) -> torch.Tensor:
    """Exponential moving average of a per-step column, with span ``span``."""
    alpha = 2 / (span + 1)
    out, running = [], float(series[0])
    for value in series.tolist():
        running = alpha * value + (1 - alpha) * running
        out.append(running)
    return torch.tensor(out)


def overlap_curve(scores: torch.Tensor, reference: torch.Tensor, max_n: int = 30) -> torch.Tensor:
    """:func:`top_n_overlap` for every ``n`` from 1 to ``max_n``."""
    max_n = min(max_n, scores.numel())
    return torch.tensor([top_n_overlap(scores, reference, n) for n in range(1, max_n + 1)])


def plot_overlap_curves(
    named_scores: Mapping[str, torch.Tensor | Sequence[torch.Tensor]],
    reference: torch.Tensor,
    *,
    max_n: int = 30,
    colors: Mapping[str, str] | None = None,
    ax=None,
) -> Figure:
    """One overlap curve per method, over ``n = 1..max_n``.

    Several score tensors under one name draw their mean and a min-to-max band.
    The legend gives each curve's mean.
    """
    fig = ax.figure if ax is not None else plt.figure(figsize=(8, 5), layout="constrained")
    ax = ax or fig.add_subplot()
    sizes = range(1, min(max_n, reference.numel()) + 1)

    for index, (name, scores) in enumerate(named_scores.items()):
        runs = [scores] if isinstance(scores, torch.Tensor) else list(scores)
        curves = torch.stack([overlap_curve(run, reference, max_n) for run in runs])
        mean = curves.mean(dim=0)
        color = (colors or {}).get(name) or plt.get_cmap("tab10")(index % 10)
        ax.plot(list(sizes), mean, lw=1.8, color=color, label=f"{name}  (mean {mean.mean():.3f})")
        if len(runs) > 1:
            ax.fill_between(
                list(sizes), curves.min(dim=0).values, curves.max(dim=0).values, color=color, alpha=0.15, lw=0
            )

    ax.plot(list(sizes), [n / reference.numel() for n in sizes], color=MUTED, lw=1, ls=":", label="chance")
    ax.set(xlabel="circuit size n", ylabel="fraction of the true top n recovered", xlim=(1, max(sizes)), ylim=(0, 1.02))
    ax.legend(frameon=False, fontsize=LEGEND_SIZE, loc="lower right", labelcolor=INK)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=TICK_SIZE)
    ax.xaxis.label.set(color=INK, size=LABEL_SIZE)
    ax.yaxis.label.set(color=INK, size=LABEL_SIZE)
    return fig


def plot_estimate_vs_reference(
    estimate: torch.Tensor,
    reference: torch.Tensor,
    *,
    grid_shape: tuple[int, int] | None = None,
    estimate_label: str = "estimate",
    reference_label: str = "reference",
    top_n: Sequence[int] = (5, 10, 20),
    figsize: tuple[float, float] = (10, 8.6),
) -> Figure:
    """Compare a per-candidate estimate with a reference on the same scale.

    The top panels map both as layer by head on ``grid_shape``. The bottom left
    scatters estimate against reference. The bottom right shows
    :func:`top_n_overlap` for each ``n`` in ``top_n``. A ``nan`` estimate marks
    a candidate never drawn: grey in the map and absent from the scatter.
    """
    if grid_shape is None:
        side = int(round(reference.numel() ** 0.5))
        grid_shape = (reference.numel() // side, side)

    fig, axes = plt.subplots(2, 2, figsize=figsize, layout="constrained")
    vmax = reference.abs().max().item()
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad(GRID)

    for ax, grid, title in [
        (axes[0, 0], reference, reference_label),
        (axes[0, 1], estimate, estimate_label),
    ]:
        ax.imshow(grid.reshape(grid_shape), cmap=cmap, vmin=-vmax, vmax=vmax)
        ax.set(xlabel="head", ylabel="layer")
        _title(ax, title, width=48)

    seen = ~estimate.isnan()
    filled = torch.where(seen, estimate, torch.zeros_like(estimate))
    scatter = axes[1, 0]
    lim = [-vmax, vmax]
    scatter.axhline(0, color=GRID, lw=1)
    scatter.axvline(0, color=GRID, lw=1)
    scatter.plot(lim, lim, color=INK, lw=1, ls="--", label="exact")
    scatter.scatter(reference[seen], estimate[seen], s=18, alpha=0.7, color=ACCENT)
    scatter.set(xlabel=reference_label, ylabel=estimate_label, xlim=lim, ylim=lim)
    _title(
        scatter,
        f"Pearson {pearson(reference[seen], estimate[seen]):.3f}   "
        f"Spearman {spearman(reference[seen], estimate[seen]):.3f}   "
        f"tau' {weighted_kendall_tau(filled.abs(), reference.abs()):.3f}",
        width=48,
    )
    scatter.legend(frameon=False, fontsize=LEGEND_SIZE, labelcolor=INK)

    bars = axes[1, 1]
    overlap = {n: top_n_overlap(filled.abs(), reference.abs(), n) for n in top_n}
    sizes = list(overlap)
    bars.bar([str(n) for n in sizes], [overlap[n] for n in sizes], color=COLOR_CIRCUIT[: len(sizes)], width=0.6)
    for i, n in enumerate(sizes):
        bars.text(i, overlap[n] + 0.02, f"{overlap[n]:.2f}", ha="center", color=INK, fontsize=LABEL_SIZE)
    bars.set(
        xlabel="circuit size n",
        ylabel="fraction of the true top n recovered",
        ylim=(0, 1.12),
    )
    _title(bars, "Support Recovery at the Operating Point", width=48)

    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=MUTED, labelsize=TICK_SIZE)
        ax.xaxis.label.set(color=INK, size=LABEL_SIZE)
        ax.yaxis.label.set(color=INK, size=LABEL_SIZE)
    return fig


def _boundaries(trace: JuntaTrace) -> list[tuple[int, str, int]]:
    """Step, why the stage ended, and the ``k`` it ended on."""
    return [
        (int(trace.step_index[i]), reason, int(trace.k[i]))
        for i, reason in enumerate(trace.stage_end_reason)
        if reason is not None
    ]


def plot_run(
    trace: JuntaTrace,
    *,
    ground_truth: torch.Tensor | None = None,
    top_k: Sequence[int] = (5, 10, 20),
    summary_fields: Sequence[str] = ("separation_margin", "loss", "set_overlap"),
    overlap_threshold: float = 0.9,
    figsize: tuple[float, float] | None = None,
) -> Figure:
    """Plot a run.

    :param ground_truth: One effect per candidate, in pool order. Colors the
        trajectories by magnitude and adds the recovery panel.
    :param summary_fields: Scalar :class:`JuntaTrace` columns, one panel each.
    """
    steps = trace.step_index.tolist()
    n_candidates = trace.selection_log_prob.shape[1]

    # The trajectories take the full width; other panels go two to a row.
    recovery = recovery_metrics(trace, ground_truth, top_k) if ground_truth is not None else {}
    paired = ["drawn effect"] if ground_truth is not None else []
    paired += [f"recovery: {source}" for source in recovery]
    paired += list(summary_fields)

    logits_height, pair_height = 5.0, 2.6
    n_pair_rows = -(-len(paired) // 2)
    fig = plt.figure(
        figsize=figsize or (11, logits_height + pair_height * n_pair_rows),
        layout="constrained",  # a colorbar makes tight_layout unreliable
    )
    grid = fig.add_gridspec(1 + n_pair_rows, 2, height_ratios=[logits_height] + [pair_height] * n_pair_rows)

    logits_ax = fig.add_subplot(grid[0, :])
    axes = [logits_ax]
    by_name = {"logits": logits_ax}
    for index, name in enumerate(paired):
        # With an odd count, the last panel takes the whole row.
        span = slice(None) if index == len(paired) - 1 and len(paired) % 2 else index % 2
        ax = fig.add_subplot(grid[1 + index // 2, span], sharex=logits_ax)
        axes.append(ax)
        by_name[name] = ax

    for source, metrics in recovery.items():
        ax = by_name[f"recovery: {source}"]
        title, ylabel = SOURCE_PANEL[source]
        for label, series in metrics.items():
            # The panel title names the compared quantities.
            ax.plot(steps, series, lw=1.8, label=label.split("(")[0].strip())
        ax.set(ylabel=ylabel, ylim=(-1.05, 1.05))
        _title(ax, title)
        ax.axhline(0.0, color=GRID, lw=0.8)

    if recovery:
        # One legend below the figure serves both recovery panels.
        handles, labels = by_name[f"recovery: {next(iter(recovery))}"].get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            loc="outside lower center",
            ncol=len(labels),
            fontsize=LEGEND_SIZE,
            labelcolor=INK,
            frameon=False,
        )

    if ground_truth is not None:
        ax = by_name["drawn effect"]
        magnitudes = ground_truth.abs()
        per_step = (trace.draws * magnitudes).sum(1) / trace.draws.sum(1).clamp(min=1)
        ax.plot(steps, per_step, lw=1.6, color=ACCENT)
        ax.axhline(float(magnitudes.mean()), color=INK, lw=1, ls=":")
        ax.set(ylabel="mean |effect|\nof draws")
        _title(ax, "Mean |Effect| of the Drawn Set  (dotted = pool average)")

    for name in summary_fields:
        ax = by_name[name]
        series = getattr(trace, name)
        if name == "loss" and int(trace.k.max()) != int(trace.k.min()):
            # Raw loss jumps whenever k changes. Dividing by k assumes
            # additivity over the set, which is approximate.
            series, name = trace.objective_mean / trace.k, "objective_per_member"
        title, ylabel = SUMMARY_PANEL.get(name, (name.replace("_", " "), name.replace("_", " ")))
        ax.plot(steps, series, lw=1.0, color=ACCENT, alpha=0.35, solid_capstyle="round")
        ax.plot(steps, _ema(series), lw=1.8, color=ACCENT, solid_capstyle="round")
        ax.set(ylabel=ylabel)
        _title(ax, title)
        if name == "objective_per_member":
            for boundary in (trace.k[1:] != trace.k[:-1]).nonzero().flatten().tolist():
                ax.axvline(float(steps[boundary + 1]), color=GRID, lw=1, zorder=0)
        if name == "set_overlap":
            ax.axhline(overlap_threshold, color=INK, lw=1, ls=":")
            ax.annotate(
                f"stage advances above {overlap_threshold:g}",
                xy=(steps[0], overlap_threshold),
                xytext=(2, 3),
                textcoords="offset points",
                fontsize=LEGEND_SIZE - 1,
                color=INK,
                bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none", alpha=0.8),
            )
            ax.set_ylim(-0.05, 1.18)

    ax = by_name["logits"]
    colors: list[str | tuple[float, float, float, float]]
    if ground_truth is not None:
        magnitude = ground_truth.abs()
        norm = plt.Normalize(0.0, float(magnitude.max()))
        cmap = plt.get_cmap("viridis")
        colors = [cmap(norm(float(m))) for m in magnitude]
    else:
        colors = [ACCENT] * n_candidates

    drawn = trace.draws > 0
    for i in range(n_candidates):
        series = trace.selection_log_prob[:, i]
        ax.plot(steps, series, lw=0.9, color=colors[i], alpha=0.75)
        active = drawn[:, i]
        if bool(active.any()):
            ax.scatter(
                [s for s, on in zip(steps, active.tolist()) if on],
                series[active],
                s=9,
                color=colors[i],
                zorder=3,
            )
    ax.set(ylabel="selection log prob")
    _title(ax, "Inclusion Log Prob per Candidate  (points = drawn that step)", width=110)
    if ground_truth is not None:
        bar = fig.colorbar(
            plt.cm.ScalarMappable(norm=norm, cmap=cmap),
            ax=axes,
            label="|ground truth effect|",
            pad=0.012,
            fraction=0.03,
            aspect=40,
        )
        # matplotlib's stubs mistype outline as callable; it's a Spine instance at runtime.
        bar.outline.set_visible(False)  # type: ignore[operator]
        bar.ax.tick_params(colors=INK, labelsize=TICK_SIZE, length=3, width=0.8)
        bar.set_label("|ground truth effect|", color=INK, size=LABEL_SIZE)

    # The top panel's annotation names each boundary's reason.
    for step, reason, k in _boundaries(trace):
        for panel in axes:
            panel.axvline(step, color=INK, lw=1.1, ls=BOUNDARY_STYLE.get(reason, "-"), alpha=0.8)
        axes[0].annotate(
            f"k={k} ended: {reason}",
            xy=(step, 1.0),
            xycoords=("data", "axes fraction"),
            xytext=(3, -4),
            textcoords="offset points",
            rotation=90,
            va="top",
            ha="left",
            fontsize=TICK_SIZE,
            color=INK,
            # Keeps the label legible over the trajectories.
            bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none", alpha=0.8),
        )

    for index, panel in enumerate(axes):
        _style(panel, first=index == 0, last=index > 0)
        if index:
            panel.set_xlabel("step")
    fig.align_ylabels(axes)
    return fig

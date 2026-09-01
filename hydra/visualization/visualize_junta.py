"""One figure for a whole junta run.

Stacked panels on a shared step axis, read bottom up: what every candidate's
selection log prob did, what the transition trigger saw while it happened, and
if a ground truth is supplied, whether any of it was working.
"""

from collections.abc import Mapping, Sequence
from textwrap import fill

import matplotlib.pyplot as plt
import torch
from matplotlib.figure import Figure
from scipy.stats import weightedtau

from hydra.learning.junta import JuntaTrace

# Linestyle carries why a stage ended, which is the one thing about a boundary
# that cannot be read off the step counts.
BOUNDARY_STYLE = {"earned": "-", "ceiling": "--", "budget": ":", "manual": "-."}
# Both recovery panels plot the same four metrics against the same truth, so
# what separates them has to be said in the title and again on the y axis:
# one is the learner's belief, the other the sampling's measurement.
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
# Circuit size is ordered, so it takes one hue light to dark.
COLOR_CIRCUIT = ["#9ecae1", "#4292c6", "#08519c"]


def _style(ax, *, first: bool, last: bool) -> None:
    """Despine and quiet everything that is not data.

    The bottom spine stays only on the last panel, since the panels share an
    axis and repeating it draws one rule per panel under a single set of
    numbers. The top spine returns as a hairline divider between panels.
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
    """Left-aligned panel title, hard-wrapped to its own panel's width.

    Matplotlib's own ``wrap`` measures against the figure edge, not the axes, so
    a left-hand panel's title runs across its neighbour. ``width`` defaults to
    what the panel's own column span holds at ``TITLE_SIZE``, which is what
    keeps a title inside the panel it belongs to as the grid changes.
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
    """Ordering agreement over the top ``depth`` of each ranking, on ``[0, 1]``.

    Plain rank correlations weight every pair equally, so agreement down the
    long irrelevant tail can carry the score. This restricts to the ranks that
    matter and weights a pair by ``1/r_i + 1/r_j``, so a swap near the top costs
    more than one deep in the list. The weighting is Vigna's additive scheme,
    which has no parameter to tune.

    ``scipy`` returns tau on ``[-1, 1]``; the caller wants it beside the other
    agreement curves, so it is rescaled to ``[0, 1]`` with 0.5 meaning no
    better than a coin.
    """
    depth = min(depth, scores.numel())
    keep = torch.zeros_like(target, dtype=torch.bool)
    keep[target.topk(depth).indices] = True
    keep[scores.topk(depth).indices] = True
    tau = weightedtau(scores[keep].numpy(), target[keep].numpy(), rank=True, additive=True).statistic
    return 0.5 * (1.0 + float(tau))


def top_n_overlap(scores: torch.Tensor, target: torch.Tensor, n: int) -> float:
    """Fraction of the true top ``n`` that the estimate also puts in its top
    ``n``. The support-recovery number, read at the operating point."""
    n = min(n, scores.numel())
    return len(set(scores.topk(n).indices.tolist()) & set(target.topk(n).indices.tolist())) / n


def cumulative_objective(trace: JuntaTrace) -> torch.Tensor:
    """Running per-candidate mean of the objective, over every subset the
    candidate has appeared in so far.

    ``JuntaTrace.objective`` is a single step's mean, and at 8 subsets over 144
    candidates a single step leaves most entries nan. Accumulating gives the
    quantity a correlation can be taken of: what the run has measured about
    each candidate up to now. Entries stay nan until the candidate is first
    drawn.
    """
    weights = trace.draws
    totals = (torch.nan_to_num(trace.objective, nan=0.0) * weights).cumsum(0)
    counts = weights.cumsum(0)
    return torch.where(counts > 0, totals / counts, torch.full_like(totals, float("nan")))


def deconfounded_effect(trace: JuntaTrace, ridge: float = 0.3) -> torch.Tensor:
    """Per-candidate effect solved out of the whole design.

    :func:`cumulative_objective` answers "what scored, on average, when this
    candidate was in the set". At ``k=1`` that is the candidate's own effect. At
    ``k=32`` every subset holds 32 candidates, so each one's average is mostly
    the other 31 and the estimate washes out to the pool mean. That is why the
    broad rungs of a ladder read as noise however long they run.

    Set NIE is close to additive over its members, so the subset scores are a
    linear measurement of the per-candidate effects: ``score ~= mask @ beta``.
    Solving that recovers ``beta``, and a rung at ``k`` then measures ``k``
    candidates per forward pass. The ridge term carries the solve while the
    design is still rank-deficient, which it always is early on.

    Additivity is the assumption doing the work here, and it is only
    approximate: the exhaustive grid's 144 single-head effects sum to about half
    the effect of patching all 144 together. Treat the result as a ranking, not
    as an effect size.
    """
    return cumulative_deconfounded(trace, ridge)[-1]


def cumulative_deconfounded(trace: JuntaTrace, ridge: float = 0.3) -> torch.Tensor:
    """``(n_steps, n_candidates)``. :func:`deconfounded_effect` re-solved on
    everything drawn up to each step, which puts it on the same step axis as
    :func:`cumulative_objective`.

    Both sides of the fit are centered, which is what makes the solve about
    which candidates a subset held, whatever their number. A rung at ``k=72``
    puts the same 0.5 in every column of the design, and left in, that shared
    level is the largest thing in it by two orders of magnitude.

    The running sums carry the centering exactly: ``sum (x - xbar)(x - xbar)' ==
    S2 - S1 S1' / N``, so nothing is recomputed from the whole history each step.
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
    """``(n_steps, n_candidates)``: what the run measured, by whichever
    estimator its widest rung supports.

    At ``k=1`` a subset holds one candidate, so averaging the subsets a
    candidate appeared in measures that candidate. Above it the same average
    carries the other ``k-1`` members along, and the solve is what separates
    them again. Read a run through this rather than through its logits, which
    are ordered by signed effect and so rank a suppressing candidate last.
    """
    if int(trace.k.max()) == 1:
        return cumulative_objective(trace)
    return cumulative_deconfounded(trace, ridge)


def measured_support(trace: JuntaTrace, k: int, ridge: float = 0.3) -> list[int]:
    """The ``k`` candidates with the largest measured ``|effect|``, best first.

    :meth:`~hydra.learning.junta.JuntaLearner.support` reads the same set off
    the logits, which is what the search believes; this is what it measured.
    """
    estimate = torch.nan_to_num(measured_effect(trace, ridge)[-1], nan=0.0)
    return estimate.abs().topk(min(k, estimate.numel())).indices.tolist()


def _agreement(series: torch.Tensor, target: torch.Tensor, top_n: Sequence[int], label: str) -> dict[str, torch.Tensor]:
    """Per step, how one ``(n_steps, n_candidates)`` quantity agrees with the
    reference. Keys name both sides, since a curve labelled "Pearson" leaves
    the reader to guess what was compared with what.

    Undefined entries are filled with the pool's own mean, which is what a
    caller ranking every candidate would do with one it has no evidence about.
    Scoring only the defined entries would change the population from step to
    step: at step 1 that is a correlation over the 8 candidates seen so far, by
    step 50 over 129, and the later arrivals have one or two draws each. That
    trajectory falls as coverage grows and reads as the estimates degrading.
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
    """Per step, how well the run matches the truth, for two quantities that
    answer different questions.

    The selection logit is what the learner believes, so its agreement says
    whether the search is finding the right candidates. The measured effect,
    read through :func:`measured_effect`, is what the sampling observed, so its
    agreement says whether the measurement holds up at this budget. A run
    scoring well on the second and badly on the first has good estimates that
    the optimizer is ignoring.

    Scored on ``ground_truth.abs()``, since the question is which candidates
    carry effect, whichever way they push. The two curves part company on that
    last point: an objective maximizing signed effect trains logits that rank a
    suppressing candidate last, so the logit curve carries a ceiling the
    measured one does not.
    """
    target = ground_truth.abs()
    return {
        "selection logit": _agreement(trace.selection_log_prob, target, top_k, "selection log prob"),
        "measured effect": _agreement(measured_effect(trace), target, top_k, "measured NIE"),
    }


def _ema(series: torch.Tensor, span: int = 8) -> torch.Tensor:
    """Smooth a per-step column.

    A single step's loss is dominated by which candidates its draw happened to
    land on, so the raw series reports the luck of the draw at about four times
    the amplitude of any trend in it.
    """
    alpha = 2 / (span + 1)
    out, running = [], float(series[0])
    for value in series.tolist():
        running = alpha * value + (1 - alpha) * running
        out.append(running)
    return torch.tensor(out)


def overlap_curve(scores: torch.Tensor, reference: torch.Tensor, max_n: int = 30) -> torch.Tensor:
    """Top-n overlap for every n from 1 to ``max_n``.

    One point fixes an operating point and hides how the ranking behaves either
    side of it. The curve shows whether a method finds its first few candidates
    and then stalls, or climbs steadily. Its mean summarises the whole curve as
    a single number.
    """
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

    Pass several score tensors under one name to draw their mean with a band
    covering the seed range. The legend carries each curve's mean, which is the
    area summary at unit spacing.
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
    """Compare one per-candidate estimate against a reference, four ways.

    The two maps show where the effect sits, the scatter shows whether the
    values agree, and the bars show how much of the true top-n the estimate
    also puts in its top n. Works for any per-candidate estimate on the
    reference's scale: a sampled NIE grid, or what a learner has measured.

    ``nan`` in the estimate means the candidate was never drawn, and stays
    grey in the map and out of the scatter.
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
    :param summary_fields: Scalar :class:`JuntaTrace` columns, one thin panel
        each, since their scales are unrelated.
    """
    steps = trace.step_index.tolist()
    n_candidates = trace.selection_log_prob.shape[1]

    # The trajectories need the full width to show 144 lines over time. Every
    # other panel goes two to a row, which makes each one about 1.6:1 instead
    # of the 6:1 a full-width strip gives, so its vertical variation is legible.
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
        # An odd count would leave the last quadrant blank, so its panel takes
        # the whole row. Only the final one ever widens, and it reads flat.
        span = slice(None) if index == len(paired) - 1 and len(paired) % 2 else index % 2
        ax = fig.add_subplot(grid[1 + index // 2, span], sharex=logits_ax)
        axes.append(ax)
        by_name[name] = ax

    for source, metrics in recovery.items():
        ax = by_name[f"recovery: {source}"]
        title, ylabel = SOURCE_PANEL[source]
        for label, series in metrics.items():
            # The keys name both sides for printing; inside a panel whose title
            # already says which side, the second half is noise.
            ax.plot(steps, series, lw=1.8, label=label.split("(")[0].strip())
        ax.set(ylabel=ylabel, ylim=(-1.05, 1.05))
        _title(ax, title)
        ax.axhline(0.0, color=GRID, lw=0.8)

    if recovery:
        # Both panels draw the same four metrics, so one key below the figure
        # serves them both. In-panel legends had four curves, no clear gap to
        # go in, and covered the data wherever they landed.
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
            # Raw loss steps whenever k does, and the jump swamps the trend:
            # a k=72 rung scores 72-head subsets, a k=4 rung 4-head ones.
            # Dividing by k reads the set additively, which is approximate.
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
            # Naming the line on the line: a key in the title makes the reader
            # carry "dotted" across to a rule whose value they still cannot see.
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

    # Linestyle carries the reason across every panel; the trajectories panel
    # spells it out, so the figure needs no key.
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
            # 144 trajectories run under this label, so it carries its own ground
            bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none", alpha=0.8),
        )

    for index, panel in enumerate(axes):
        _style(panel, first=index == 0, last=index > 0)
        if index:
            panel.set_xlabel("step")
    fig.align_ylabels(axes)
    return fig

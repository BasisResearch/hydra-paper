"""Plotting helpers for a :func:`~hydra.graph.build_causal_graph` graph.

A real model's graph is its own transitive closure, so drawing direct
dependencies means running :func:`networkx.transitive_reduction` first.
:func:`draw_graph` therefore takes both the reduced graph (for layout and
edges) and the original, which still carries the node and edge metadata
``transitive_reduction`` drops.
"""

from __future__ import annotations

from collections.abc import Iterable

import matplotlib.pyplot as plt
import networkx as nx

__all__ = ["layered_positions", "short_label", "draw_graph"]


def layered_positions(graph: nx.DiGraph) -> dict[str, tuple[float, float]]:
    """Lay out ``graph``'s nodes by topological generation, top-to-bottom.

    :param graph: A DAG; ties within a generation are broken alphabetically.
    :returns: ``{node: (x, y)}``, centered per generation.
    """
    pos: dict[str, tuple[float, float]] = {}
    for depth, gen in enumerate(nx.topological_generations(graph)):
        gen = sorted(gen)
        for i, n in enumerate(gen):
            pos[n] = (i - (len(gen) - 1) / 2, -depth)
    return pos


def short_label(node: str, full_graph: nx.DiGraph) -> str:
    """Display label for ``node``: its head/position slice, or the module's last path segment.

    :param node: A node in ``full_graph``.
    :param full_graph: The graph ``node`` came from (for its ``kind`` attribute).
    """
    if full_graph.nodes[node].get("kind") in ("head", "position") and ":head" in node:
        return node[node.rindex(":head") + 1 :]  # "attn.c_attn:out:head0:k" -> "head0:k"
    return node.rsplit(".", 1)[-1]


def draw_graph(
    reduced: nx.DiGraph,
    full_graph: nx.DiGraph,
    title: str,
    figsize: tuple[float, float] = (7, 9),
    highlight: Iterable[str] = (),
    ax: plt.Axes | None = None,
) -> plt.Axes:
    """Draw ``reduced``, colored and labeled from ``full_graph``'s metadata.

    :param reduced: The graph to draw, typically ``nx.transitive_reduction(full_graph)``
        or a reduction of an induced subgraph of it.
    :param full_graph: Supplies ``traced``/``approximate``/``kind`` node and edge
        attributes for every node in ``reduced``; ``transitive_reduction`` drops them.
    :param title: Axes title.
    :param figsize: Passed to ``plt.subplots`` when ``ax`` is not given.
    :param highlight: Node names to outline (e.g. a candidate pool).
    :param ax: Draw onto this axes instead of creating a new figure.
    :returns: The axes drawn on.
    """
    highlight = set(highlight)
    edge_colors = ["tab:red" if full_graph.edges[u, v].get("approximate") else "black" for u, v in reduced.edges()]
    # Head/position nodes are virtual and carry no "traced" flag of their own.
    node_colors = ["tab:red" if not full_graph.nodes[n].get("traced", True) else "tab:blue" for n in reduced.nodes()]
    if ax is None:
        _, ax = plt.subplots(figsize=figsize)
    nx.draw(
        reduced,
        layered_positions(reduced),
        ax=ax,
        with_labels=True,
        labels={n: short_label(n, full_graph) for n in reduced.nodes()},
        node_color=node_colors,
        edgecolors=["black" if n in highlight else "none" for n in reduced.nodes()],
        linewidths=[2.5 if n in highlight else 0 for n in reduced.nodes()],
        edge_color=edge_colors,
        node_size=1800,
        font_size=8,
        arrowsize=15,
    )
    ax.set_title(title)
    return ax

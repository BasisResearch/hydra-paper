"""Causal graph over a PyTorch model's named sites.

Builds an ``nx.DiGraph`` over a model's leaf submodules from the autograd graph
of one forward pass. Call order does not show dependency. In the gated MLP of
Llama and Gemma2, ``gate_proj`` runs before ``up_proj``, and neither reads the
other's output.

Quick start::

    from hydra.graph import build_causal_graph
    import networkx as nx

    graph = build_causal_graph(model, example_input=x)
    nx.ancestors(graph, "transformer.h.1.mlp.c_proj")

The result is a plain ``nx.DiGraph`` and works with NetworkX-based causal
packages such as ``causalgraphicalmodels`` or ``pgmpy``.
"""

from __future__ import annotations

import re
import warnings
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Literal

import networkx as nx
import torch
import torch.nn as nn
from transformers.pytorch_utils import Conv1D
from transformers.utils import ModelOutput

from hydra.utils.heads import HeadSpec, parse_site_name, position_entries, resolve_head_sites, resolve_head_spec

__all__ = [
    "build_causal_graph",
    "AmbiguousModuleOrderError",
    "expand_heads",
    "expand_positions",
    "downstream_of",
    "validate_sites",
    "candidate_witnesses",
    "witness_pool",
    "drop_sink_nodes",
    "node_to_site",
    "site_to_node",
    "select_sites",
]


class AmbiguousModuleOrderError(RuntimeError):
    """Raised when a leaf module fires more than once in the example forward pass.

    A module called more than once in a pass (a weight-tied module object, or a
    block applied repeatedly) has no single place in the causal order. Pass an
    ``example_input`` that avoids the reuse.
    """


def _is_leaf(module: nn.Module) -> bool:
    """Return ``True`` if ``module`` has no child submodules."""
    return next(module.children(), None) is None


def _extract_primary_tensor(output: Any) -> torch.Tensor:
    """Return the primary tensor of a leaf module's forward output.

    Does not handle a Hugging Face ``ModelOutput``. Only a top-level model
    returns one (see :func:`_extract_all_tensors`).

    :param output: A leaf module's forward output.
    :returns: ``output`` if it is a tensor, or its first element if it is a
        non-empty tuple starting with a tensor (as GPT-2 and Llama attention
        modules return ``(hidden_state, present_kv)``).
    :raises TypeError: If neither case applies.
    """
    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, tuple) and output and isinstance(output[0], torch.Tensor):
        return output[0]
    raise TypeError(
        f"Cannot extract a primary tensor from output of type '{type(output).__name__}'. "
        "Supported types: torch.Tensor, tuple[torch.Tensor, ...]."
    )


def _extract_all_tensors(output: Any) -> list[torch.Tensor]:
    """Return every tensor in a model's forward output.

    A model can have several outputs that do not reach each other through
    autograd, such as ``logits`` and ``mc_logits`` of ``GPT2DoubleHeadsModel``.

    :param output: A model's forward return value.
    :returns: Every tensor found, recursing into ``ModelOutput.to_tuple()`` and
        nested tuples. Other values (e.g. a ``Cache`` object) are skipped
        without error.
    """
    if isinstance(output, torch.Tensor):
        return [output]
    if isinstance(output, ModelOutput):
        return _extract_all_tensors(output.to_tuple())
    if isinstance(output, tuple):
        tensors: list[torch.Tensor] = []
        for item in output:
            tensors.extend(_extract_all_tensors(item))
        return tensors
    return []


def _infer_example_input(model: nn.Module, seq_len: int = 4) -> torch.Tensor:
    """Make a dummy input from the model's first leaf submodule.

    An ``nn.Embedding`` first leaf gives random token indices in its range. An
    ``nn.Linear``, ``Conv1D`` or ``nn.LayerNorm`` first leaf gives a random
    float tensor of its input width. These cover GPT-2, Llama and
    :class:`~hydra.models.toy.ToyGPT`.

    :param model: The model to make an input for.
    :param seq_len: Sequence length of the returned ``(1, seq_len[, width])`` tensor.
    :returns: A random tensor shaped and typed for the first leaf. Deterministic:
        it uses its own seeded ``torch.Generator`` and leaves the global random
        state untouched.
    :raises ValueError: If the first leaf is none of the types above.
    """
    generator = torch.Generator().manual_seed(0)

    # named_modules() always yields at least the model itself, so this always finds something.
    first_leaf = next(m for _, m in model.named_modules() if _is_leaf(m))
    if isinstance(first_leaf, nn.Embedding):
        return torch.randint(0, first_leaf.num_embeddings, (1, seq_len), generator=generator)

    width: int | None = None
    if isinstance(first_leaf, nn.Linear):
        width = first_leaf.in_features
    elif isinstance(first_leaf, Conv1D):
        width = first_leaf.weight.shape[0]
    elif isinstance(first_leaf, nn.LayerNorm):
        width = first_leaf.normalized_shape[-1]

    if width is None:
        raise ValueError(
            "Could not infer a dummy example_input: the model's first leaf submodule is "
            f"{type(first_leaf).__name__}, not one of nn.Embedding, nn.Linear, Conv1D, or "
            "nn.LayerNorm. Pass example_input explicitly."
        )
    return torch.randn(1, seq_len, width, generator=generator)


def build_causal_graph(
    model: nn.Module,
    example_input: Any = None,
    *,
    expand_heads: bool = False,
    split_heads: (Mapping[str, list[int] | HeadSpec | tuple[HeadSpec, list[int]] | None] | None) = None,
) -> nx.DiGraph:
    """Build a causal DAG over ``model``'s leaf submodules.

    Hooks every leaf submodule, runs one forward pass with gradients enabled,
    and walks the autograd graph. Edges follow dataflow.

    A traced leaf has a ``grad_fn``. A leaf that fires without one (e.g.
    Llama's ``@torch.no_grad()`` ``rotary_emb``) gets exact ancestors and an
    ``approximate=True`` edge to every leaf that fires after it. These edges
    over-approximate. They are safe for ancestor pruning, and precise queries
    should filter them out. A leaf that never fires (e.g. GPT-2's
    ``attn_dropout`` under ``sdpa``) is omitted. So is a leaf whose output is
    autograd-identical to its predecessor's (``nn.Dropout`` in eval mode or
    with ``p=0``, ``nn.Identity``).

    Warns with ``RuntimeWarning`` if no leaf is traced. This usually means the
    parameters had ``requires_grad=False`` at trace time, and then every edge
    is approximate.

    :param model: The model to build a graph over.
    :param example_input: The single positional argument of
        ``model(example_input)``. Weight values do not affect the graph, so a
        ``from_config()`` model works. If omitted,
        :func:`_infer_example_input` makes a dummy from the first leaf
        submodule. The graph follows the control-flow path the input takes;
        pass a real input if that path matters.
    :param expand_heads: If ``True``, return
        ``expand_heads(build_causal_graph(model, example_input), split_heads=split_heads)``.
        ``False`` (the default) returns the module-level graph.
    :param split_heads: Passed to :func:`expand_heads`. Must be ``None`` unless
        ``expand_heads=True``.
    :returns: An ``nx.DiGraph`` keyed by dotted leaf path. Each node has
        ``module_type``; ``width_in`` and ``width_out`` (declared last-dim
        widths, or ``None`` for an unrecognized module type; see
        :func:`_module_width`); ``head_spec_in`` and ``head_spec_out`` (the
        registry-resolved :class:`~hydra.utils.heads.HeadSpec` per side, or
        ``None`` if that side is not head-separable); and ``traced``. The graph
        keeps no reference to ``model`` or its parameters. To drop approximate
        edges, use
        ``[(u, v) for u, v, d in graph.edges(data=True) if not d.get("approximate")]``.
    :raises AmbiguousModuleOrderError: If a leaf module fires more than once
        during the forward pass.
    :raises ValueError: If ``split_heads`` is given without ``expand_heads=True``,
        if ``model`` has no leaf submodules, or if ``example_input`` is omitted
        and no dummy could be inferred (see :func:`_infer_example_input`).
    :raises TypeError: If no tensor can be found anywhere in the model's
        output, or a leaf module's output type isn't supported.
    """
    if split_heads is not None and not expand_heads:
        raise ValueError("split_heads requires expand_heads=True.")
    if example_input is None:
        example_input = _infer_example_input(model)

    by_path = {path: module for path, module in model.named_modules() if path}
    leaves = [(path, module) for path, module in by_path.items() if _is_leaf(module)]

    if not leaves:
        raise ValueError(
            "model has no leaf submodules to build a graph over (named_modules() only "
            "yielded the model itself). Pass a model with at least one child submodule."
        )

    site_grad_fn: dict[str, Any] = {}
    untraced_input_grad_fn: dict[str, Any] = {}
    fired_order: dict[str, int] = {}
    handles = []

    def _first_grad_fn(args: tuple, kwargs: dict) -> Any:
        """Return the ``grad_fn`` of the first positional or keyword tensor that has one, else ``None``.

        Hugging Face blocks often pass the input by keyword.
        """
        for value in (*args, *kwargs.values()):
            if isinstance(value, torch.Tensor) and value.grad_fn is not None:
                return value.grad_fn
        return None

    def _make_hook(path: str):
        def _hook(_module: nn.Module, args: tuple, kwargs: dict, output: Any) -> None:
            if path in fired_order:
                raise AmbiguousModuleOrderError(
                    f"Leaf module '{path}' fired more than once in the example forward pass, "
                    "so it cannot be placed at a single point in the causal order. This happens "
                    "with weight-tied module objects or recurrent/loop reuse of the same block."
                )
            fired_order[path] = len(fired_order)

            tensor = _extract_primary_tensor(output)
            if tensor.grad_fn is not None:
                site_grad_fn[path] = tensor.grad_fn
                return

            # Fired but untraced: capture the input's grad_fn now, while the
            # pre-hook-style args/kwargs are available, for a precise ancestor
            # lookup after the full reachability pass below.
            untraced_input_grad_fn[path] = _first_grad_fn(args, kwargs)

        return _hook

    for path, module in leaves:
        handles.append(module.register_forward_hook(_make_hook(path), with_kwargs=True))

    try:
        with torch.enable_grad():
            output = model(example_input)
    finally:
        for h in handles:
            h.remove()

    output_tensors = _extract_all_tensors(output)
    if not output_tensors:
        raise TypeError(
            f"Cannot extract any tensor from the model's output of type '{type(output).__name__}'. "
            "Supported types: torch.Tensor, tuple[torch.Tensor, ...], transformers ModelOutput."
        )

    # Multiple site paths can share the identical grad_fn object when a leaf
    # module performs no distinguishable computation on this trace, e.g.
    # nn.Dropout in eval mode or with p=0 (both short-circuit to returning
    # the input tensor unchanged), or nn.Identity. Such a leaf's output IS
    # its predecessor's output at the autograd level, so it carries no
    # causal information not already captured by whichever site recorded
    # that grad_fn first (in true forward-pass order, since hooks fire in
    # call order). Keeping the first occurrence and omitting the rest is
    # also correct for in-place ops that reuse the same tensor object (e.g.
    # relu_): those always produce a new grad_fn, so they never collide here
    # and are never mistaken for a pass-through.
    grad_fn_to_site: dict[Any, str] = {}
    passthrough_paths: set[str] = set()
    for path, grad_fn in site_grad_fn.items():
        if grad_fn in grad_fn_to_site:
            passthrough_paths.add(path)
        else:
            grad_fn_to_site[grad_fn] = path

    # Iterative post-order DFS over the autograd graph (not recursive: real
    # models are deep enough to risk Python's recursion limit). `finished`
    # distinguishes fully-processed nodes from `visited`-but-still-on-stack
    # ones, which a correct post-order needs over a DAG: a grad_fn can have
    # multiple parents, unlike a node in a tree.
    visited: set[Any] = set()
    finished: set[Any] = set()
    post_order: list[Any] = []
    # A model can have more than one genuine output tensor: in
    # GPT2DoubleHeadsModel, logits and mc_logits are siblings off the shared
    # hidden states, neither reachable from the other. Seeding the walk from
    # every output tensor's grad_fn finds every leaf feeding any real output;
    # seeding from one arbitrary tensor would find only that one's.
    stack = list({t.grad_fn for t in output_tensors if t.grad_fn is not None})
    while stack:
        node = stack[-1]
        if node is None or node in finished:
            stack.pop()
            continue
        if node in visited:
            finished.add(node)
            post_order.append(node)
            stack.pop()
            continue
        visited.add(node)
        for next_fn, _ in node.next_functions:
            if next_fn is not None and next_fn not in finished:
                stack.append(next_fn)

    # reachable[node] = set of hooked site paths whose grad_fn is `node` or
    # reachable from `node` via next_functions (i.e. that causally precede
    # the tensor `node` represents). Computed bottom-up over the post-order,
    # so each node's children are already resolved when it's processed.
    reachable: dict[Any, frozenset[str]] = {}
    for node in post_order:
        children_union: set[str] = set()
        for next_fn, _ in node.next_functions:
            if next_fn is not None:
                children_union |= reachable.get(next_fn, frozenset())
        if node in grad_fn_to_site:
            children_union.add(grad_fn_to_site[node])
        reachable[node] = frozenset(children_union)

    graph = nx.DiGraph()
    module_by_path = dict(leaves)

    # A node exists iff its leaf fired on this trace (`fired_order`) and is
    # no passthrough. A registered leaf that never gets called, such as
    # GPT-2's attn_dropout under the default sdpa path (which reads its
    # dropout probability and never calls the module), is omitted entirely,
    # never appearing as an isolated node.
    for path in fired_order:
        if path in passthrough_paths:
            continue
        module = module_by_path[path]
        parent_path = path.rsplit(".", 1)[0] if "." in path else ""
        parent_module = by_path.get(parent_path, model)
        proj_name = path.rsplit(".", 1)[-1]
        graph.add_node(
            path,
            module_type=type(module).__name__,
            width_in=_module_width(module, "in"),
            width_out=_module_width(module, "out"),
            head_spec_in=resolve_head_spec(parent_module, proj_name, "in"),
            head_spec_out=resolve_head_spec(parent_module, proj_name, "out"),
            traced=path in site_grad_fn,
        )

    for path, grad_fn in site_grad_fn.items():
        if path in passthrough_paths:
            continue
        for ancestor in reachable.get(grad_fn, frozenset()) - {path}:
            if ancestor not in passthrough_paths:
                graph.add_edge(ancestor, path)

    # Untraced sites: ancestors are found precisely, by looking up the
    # already-computed reachable set for the site's own input grad_fn (its
    # input was necessarily produced by something that already ran, so this
    # can only ever point backward in firing order). Descendants cannot be
    # discovered via autograd at all, since the site's output has no grad_fn
    # for anything downstream to trace back through, so they fall back to
    # firing order and are marked approximate. Both directions respect the
    # same strict firing order, so no cycle can form between them.
    for path, input_grad_fn in untraced_input_grad_fn.items():
        if input_grad_fn is not None:
            for ancestor in reachable.get(input_grad_fn, frozenset()):
                if ancestor != path and ancestor not in passthrough_paths:
                    graph.add_edge(ancestor, path)
        for other_path, other_order in fired_order.items():
            if other_path != path and other_path not in passthrough_paths and other_order > fired_order[path]:
                graph.add_edge(path, other_path, approximate=True)

    if graph.number_of_nodes() > 0 and not any(data["traced"] for _, data in graph.nodes(data=True)):
        warnings.warn(
            "No leaf in this graph carries real gradient history, so every edge is an "
            "approximate, firing-order-based over-approximation rather than a precise "
            "dependency. This usually means the model's parameters have requires_grad=False "
            "(e.g. a model frozen for inference) at trace time; call model.requires_grad_(True) "
            "first if you want precise edges.",
            RuntimeWarning,
            stacklevel=2,
        )

    if not expand_heads:
        return graph
    # "expand_heads" is shadowed by this function's own bool parameter of the
    # same name; reach the module-level function explicitly.
    return globals()["expand_heads"](graph, split_heads=split_heads)


def _module_width(module: nn.Module, side: Literal["in", "out"]) -> int | None:
    """Return a leaf module's declared input or output width.

    Used only to check resolved head geometry against the module's shape. For
    an unrecognized module type the check is skipped.

    :param module: The leaf module.
    :param side: ``"in"`` for input width, ``"out"`` for output width.
    :returns: The width for ``nn.Linear`` and ``Conv1D``, else ``None``.
    """
    if isinstance(module, nn.Linear):
        return module.in_features if side == "in" else module.out_features
    if isinstance(module, Conv1D):
        # Conv1D stores weight as (in_features, out_features), the opposite
        # axis order from nn.Linear's (out_features, in_features).
        return module.weight.shape[0] if side == "in" else module.weight.shape[1]
    return None


def _wire_head_to_head(
    graph: nx.DiGraph,
    expanded: nx.DiGraph,
    head_anchors: Mapping[tuple[str, str], list[str]],
) -> None:
    """Add edges between head nodes to ``expanded``, in place.

    :func:`expand_heads` wires each head node against the base graph, whose
    nodes are all modules. Without this pass no two head nodes are adjacent,
    even if one feeds the other, and ``nx.descendants`` misses the heads
    downstream of a head.

    Each head node has an anchor ``(module, side)``. An ``:in`` head comes just
    before its module and an ``:out`` head just after. Anchor ``(A, sa)``
    precedes ``(B, sb)`` if ``B`` is reachable from ``A``, or if ``A == B``,
    ``sa == "in"`` and ``sb == "out"``. Heads of one anchor are parallel slices
    and stay unconnected.

    The relation is over anchors. An ``:out`` head links to every downstream
    ``:in`` head, including heads whose columns it does not feed. The graph can
    have spurious edges but never misses one.
    """
    reachable = {node: nx.descendants(graph, node) for node in graph.nodes}
    for (a_node, a_side), a_sites in head_anchors.items():
        for (b_node, b_side), b_sites in head_anchors.items():
            precedes = b_node in reachable[a_node] or (a_node == b_node and a_side == "in" and b_side == "out")
            if not precedes:
                continue
            for a_site in a_sites:
                for b_site in b_sites:
                    expanded.add_edge(a_site, b_site)


def expand_heads(
    graph: nx.DiGraph,
    split_heads: (Mapping[str, list[int] | HeadSpec | tuple[HeadSpec, list[int]] | None] | None) = None,
) -> nx.DiGraph:
    """Add a node per attention head for every head-separable site in ``graph``.

    By default every site with known head geometry is expanded, as in
    :class:`~hydra.utils.wrapper.HookedModel`. Geometry comes from the
    architecture registry (:func:`~hydra.utils.heads.resolve_head_spec`) or an
    explicit override.

    ``split_heads`` overrides this per site, with the same forms as the
    ``as_pyro_model`` parameter of that name:

    - ``None`` disables expansion for that site.
    - A list of head indices subsets the registry's geometry.
    - A :class:`~hydra.utils.heads.HeadSpec` gives explicit geometry for an
      unregistered architecture.
    - A ``HeadSpec`` paired with indices does both.

    A head node ID is the pyro site name of that head in a wrapped model (e.g.
    ``"...c_proj:in:head3"``, ``"...c_attn:out:head1:q"``).

    :param graph: A graph from :func:`build_causal_graph`.
    :param split_heads: Per-site override, keyed by full site name (e.g.
        ``"transformer.h.0.attn.c_proj:in"``).
    :returns: A new graph; ``graph`` is not modified. Each head node has
        ``kind="head"`` and ``slice_spec=(start, end)``, inherits the
        predecessors and successors of its site, and has no edge to other
        heads of the same site.
    :raises ValueError: If ``graph`` was already produced by an earlier call to
        :func:`expand_heads`, if ``split_heads`` contains a key matching no
        site in ``graph``, if an explicit override resolves to no
        head-separable geometry or no head sites, or if a geometry's implied
        width doesn't match the module's real width (see :func:`_module_width`).
    """
    if any(data.get("kind") == "head" for _, data in graph.nodes(data=True)):
        raise ValueError(
            "expand_heads has already been called on this graph (it already contains head "
            "nodes). Call it exactly once, on the graph returned by build_causal_graph()."
        )
    split_heads = dict(split_heads or {})
    expanded = graph.copy()
    head_anchors: dict[tuple[str, str], list[str]] = {}

    for node, data in graph.nodes(data=True):
        for side in ("in", "out"):
            base = f"{node}:{side}"
            sites = resolve_head_sites(split_heads, base, lambda: data[f"head_spec_{side}"], data[f"width_{side}"])
            if sites is None:
                continue

            predecessors = set(graph.predecessors(node))
            # An :in-side head slice exists before `node` runs, so it belongs
            # between node's real predecessors and node itself (inclusive).
            # An :out-side head slice only exists after `node` runs, so `node`
            # is one of ITS predecessors, and it feeds only node's real
            # successors, never node itself.
            if side == "in":
                successors = {node} | set(graph.successors(node))
            else:
                predecessors = predecessors | {node}
                successors = set(graph.successors(node))
            for site_name, cols in sites:
                expanded.add_node(site_name, kind="head", slice_spec=(cols.start, cols.stop))
                head_anchors.setdefault((node, side), []).append(site_name)
                for pred in predecessors:
                    expanded.add_edge(pred, site_name)
                for succ in successors:
                    expanded.add_edge(site_name, succ)

    _wire_head_to_head(graph, expanded, head_anchors)

    unmatched = set(split_heads) - {f"{node}:{side}" for node in graph.nodes for side in ("in", "out")}
    if unmatched:
        raise ValueError(
            f"split_heads key(s) {sorted(unmatched)} match no site in the graph. Keys must be "
            f"full site names (e.g. 'transformer.h.0.attn.c_proj:in') for a node present in "
            f"the graph."
        )

    return expanded


def _anchor_of(graph: nx.DiGraph, node: str) -> tuple[str, str | None]:
    """Return the place of ``node`` in the module dataflow, as ``(module_path, side)``.

    A module node gets side ``None``. A head or position node gets the side of
    the module it slices, ``"in"`` (just before the module) or ``"out"`` (just
    after).
    """
    if graph.nodes[node].get("kind") not in ("head", "position"):
        return node, None
    parts = node.split(":")
    return parts[0], parts[1]


def _anchor_precedes(
    reachable: Mapping[str, set[str]],
    a: tuple[str, str | None],
    b: tuple[str, str | None],
) -> bool:
    """Return whether anchor ``a`` strictly precedes anchor ``b`` in the dataflow."""
    (a_module, a_side), (b_module, b_side) = a, b
    if b_module in reachable[a_module]:
        return True
    if a_module != b_module:
        return False
    # Within one module: the :in slice runs before the body, which runs before
    # the :out slice.  Two slices of the same side are parallel, never ordered.
    return (a_side == "in" and b_side in ("out", None)) or (a_side is None and b_side == "out")


def _resolve_positions(
    site: str, spec: Mapping[str, int] | list[int], n_positions: int | None
) -> list[tuple[str, int]]:
    """Turn a ``split_positions`` entry into ``(name_tag, token_index)`` pairs.

    Adds ``n_positions`` to a negative index. A negative index with
    ``n_positions=None`` raises ``ValueError``.
    """
    resolved = []
    for tag, index in position_entries(site, spec):
        if index < 0:
            if n_positions is None:
                raise ValueError(
                    f"split_positions for site '{site}' uses negative index {index}, which cannot be "
                    f"ordered against other positions without knowing the sequence length; pass "
                    f"n_positions=<token count>."
                )
            index += n_positions
        resolved.append((str(tag), index))
    return resolved


def expand_positions(
    graph: nx.DiGraph,
    split_positions: Mapping[str, Mapping[str, int] | list[int]],
    causal: bool = True,
    n_positions: int | None = None,
) -> nx.DiGraph:
    """Add a node per token position, refining sites down to one token.

    Positions subdivide the finest existing granularity. A head-expanded site
    gets ``<site>:head{h}:pos{tag}`` and any other site ``<site>:pos{tag}``.
    These are the site names of :func:`~hydra.utils.wrapper.as_pyro_model` for
    the same ``split_positions``, and each node ID is a valid ``do()`` target.
    Every node reachable from a requested site is also refined, with the
    requested labels, and its coarse node is dropped.

    Under a causal attention mask (``causal=True``), token ``i`` can reach only
    tokens ``j >= i``. An edge between two position nodes then needs ordered
    anchors and ``j >= i``. Reachability in the result shows, for example, that
    patching a head at the last token leaves the logits at earlier tokens
    unchanged. With ``causal=False``, position-to-position edges need
    ``j == i``. This is correct only if no module mixes tokens.

    Position nodes of one site are parallel slices of one tensor and stay
    unconnected.

    :param graph: A graph from :func:`build_causal_graph`, normally already
        head-expanded.
    :param split_positions: Per-site token positions, keyed by full site name
        (e.g. ``"transformer.h.9.attn.c_proj:in"``).  A list of indices is
        named ``:pos{i}``; a ``{label: index}`` mapping is named ``:pos{label}``.
    :param causal: Whether a token can affect later tokens (default ``True``).
    :param n_positions: Sequence length, needed only to resolve negative indices.
    :returns: A new graph; ``graph`` is not modified.
    :raises ValueError: If a key names no site in the graph, if the graph was
        already position-expanded, or if a negative index is given without
        ``n_positions``.
    """
    if any(data.get("kind") == "position" for _, data in graph.nodes(data=True)):
        raise ValueError(
            "This graph has already been position-expanded (it contains nodes with kind='position'). "
            "Call expand_positions once, on a graph that has not been expanded yet."
        )

    reachable = {
        node: nx.descendants(graph, node) for node, data in graph.nodes(data=True) if data.get("kind") != "head"
    }

    requested: dict[str, list[tuple[str, int]]] = {}
    anchors: list[tuple[str, str]] = []
    for site, spec in split_positions.items():
        module, _, side = site.rpartition(":")
        if module not in reachable or side not in ("in", "out"):
            raise ValueError(
                f"split_positions key '{site}' names no site in the graph. Keys must be "
                f"'<module path>:in' or '<module path>:out' for a module present in the graph."
            )
        requested[site] = _resolve_positions(site, spec, n_positions)
        anchors.append((module, side))

    # Labels carried into auto-refinement. The labels come from the requested
    # tokens only, which stays correct since ``j >= i`` holds equally well on a
    # subset, and keeps the node count at (nodes x labels).
    labels = list(dict.fromkeys(pair for pairs in requested.values() for pair in pairs))

    # Every node the requested sites can reach is refined too, and the coarse
    # original is dropped. A surviving coarse node stands for all tokens at
    # once, so a path through it launders the ordering away. No local edge
    # removal fixes that, since every coarse node between the source and
    # target reconnects them.
    replaced: dict[str, tuple[tuple[str, str], list[tuple[str, int]]]] = {}
    for node, data in graph.nodes(data=True):
        node_anchor = _anchor_of(graph, node)
        if not any(_anchor_precedes(reachable, anchor, node_anchor) for anchor in anchors):
            continue
        is_head = data.get("kind") == "head"
        if is_head:
            # kind == "head" means _anchor_of took its head/position branch,
            # so the side is always a real string here, never None.
            assert node_anchor[1] is not None
            prefix, node_side = node, node_anchor[1]
        else:
            prefix, node_side = f"{node}:out", "out"
        replaced[node] = (
            (node_anchor[0], node_side),
            [(f"{prefix}:pos{tag}", i) for tag, i in labels],
        )

    # Explicit requests win over auto-refinement, which may use other labels.
    for site, pairs in requested.items():
        module, _, side = site.rpartition(":")
        heads = sorted(node for node in graph.nodes if node.startswith(f"{site}:head"))
        for parent in heads or [module]:
            prefix = parent if heads else site
            replaced[parent] = (
                (module, side),
                [(f"{prefix}:pos{tag}", i) for tag, i in pairs],
            )

    expanded = nx.DiGraph()
    expanded.graph["position_causal"] = causal
    entries: list[tuple[str, tuple[str, str | None], int | None]] = []
    for node, data in graph.nodes(data=True):
        if node in replaced:
            continue
        expanded.add_node(node, **data)
        entries.append((node, _anchor_of(graph, node), None))
    for node, (anchor, children) in replaced.items():
        for name, index in children:
            expanded.add_node(name, kind="position", token_index=index, parent=node)
            entries.append((name, anchor, index))

    for name, entry_anchor, entry_index in entries:
        for other, other_anchor, other_index in entries:
            if name == other or not _anchor_precedes(reachable, entry_anchor, other_anchor):
                continue
            if entry_index is not None and other_index is not None:
                if not (other_index >= entry_index if causal else other_index == entry_index):
                    continue
            expanded.add_edge(name, other)

    return expanded


def downstream_of(graph: nx.DiGraph, sources: str | Iterable[str]) -> set[str]:
    """Return every node an intervention on ``sources`` can reach.

    Unions :func:`networkx.descendants` over the sources. A graph from
    :func:`expand_positions` already encodes token order.

    :param graph: A graph from :func:`build_causal_graph`, optionally expanded.
    :param sources: One node ID or several.
    :returns: Reachable node IDs. A source appears only when another source
        reaches it.
    :raises ValueError: If any source is not a node in ``graph``.
    """
    names = [sources] if isinstance(sources, str) else list(sources)
    missing = [name for name in names if name not in graph]
    if missing:
        raise ValueError(f"source node(s) {sorted(missing)} are not in the graph.")
    return set().union(*(nx.descendants(graph, name) for name in names)) if names else set()


def validate_sites(graph: nx.DiGraph, names: Iterable[str]) -> None:
    """Raise if any of ``names`` is not a node in ``graph``.

    :param graph: A causal graph from :func:`build_causal_graph`.
    :param names: Site/node names that must all be present.
    :raises ValueError: Listing every name in ``names`` not present in ``graph``.
    """
    missing = [n for n in names if n not in graph]
    if missing:
        raise ValueError(f"site name(s) not present in graph: {sorted(missing)}")


def candidate_witnesses(graph: nx.DiGraph, candidate_names: Sequence[str]) -> dict[str, set[str]]:
    """Return the downstream set of each candidate.

    Candidate ``c`` maps to ``downstream_of(graph, c)``, other candidates
    included. Which nodes count as witnesses depends on the candidates active
    in a world. :class:`~hydra.samplers.witnesses.WitnessSampler` applies that
    filter.

    :param graph: A causal graph from :func:`build_causal_graph`.
    :param candidate_names: Node IDs or site names, each resolved through
        :func:`site_to_node`.
    :returns: ``{candidate: downstream node set}``, keyed by the names as
        given, with one entry per candidate (possibly empty).
    :raises ValueError: If any name in ``candidate_names`` resolves to no node
        in ``graph``.
    """
    nodes = {c: site_to_node(graph, c) for c in candidate_names}
    missing = [c for c, node in nodes.items() if node is None]
    if missing:
        raise ValueError(f"site name(s) not present in graph: {sorted(missing)}")
    return {c: downstream_of(graph, node) for c, node in nodes.items() if node is not None}


def _severing_nodes(graph: nx.DiGraph, candidate_names: Sequence[str]) -> set[str]:
    """Return the nodes on every path from every candidate to every sink.

    Pinning such a node fixes the graph output at its factual value whatever
    the intervention on the candidates, and every candidate scores zero. On a
    full-model graph the readout is one. After :func:`drop_sink_nodes` removes
    the readout, GPT-2's ``transformer.ln_f`` becomes one.

    Uses one dominator pass from a virtual source with an edge to each
    candidate.
    """
    source = "\x00witness_pool_source"
    flow = graph.copy()
    flow.add_edges_from((source, c) for c in candidate_names)
    idom = nx.immediate_dominators(flow, source)
    sinks = [n for n in idom if n != source and flow.out_degree(n) == 0]
    if not sinks:
        return set()

    severing: set[str] | None = None
    for sink in sinks:
        chain, node = set(), sink
        while node != source:
            chain.add(node)
            node = idom[node]
        severing = chain if severing is None else severing & chain
    return severing or set()


def witness_pool(
    graph: nx.DiGraph,
    candidate_names: Sequence[str],
    *,
    exclude_severing: bool = True,
) -> list[str]:
    """Return the downstream reach of the candidates, minus nodes whose pinning zeroes every score.

    Pass the result, through :func:`node_to_site`, as the ``witnesses`` of
    :class:`~hydra.pci.PCI`.

    :param graph: A causal graph. Run :func:`drop_sink_nodes` first to keep the
        readout out of the pool.
    :param candidate_names: The candidate pool, as in :func:`candidate_witnesses`.
    :param exclude_severing: Drop the nodes on every path from every candidate
        to every sink. ``False`` returns the raw reach, the default pool of
        :class:`~hydra.samplers.witnesses.WitnessSampler`. A node that severs
        only some candidates is kept in both cases.
    :returns: Node IDs, sorted.
    :raises ValueError: If any name in ``candidate_names`` resolves to no node
        in ``graph``.
    """
    reach = candidate_witnesses(graph, candidate_names)
    pool = set().union(*reach.values()) if reach else set()
    if exclude_severing:
        pool -= _severing_nodes(graph, candidate_names)
    return sorted(pool)


def drop_sink_nodes(graph: nx.DiGraph) -> nx.DiGraph:
    """Return a copy of ``graph`` without its sinks (nodes with no outgoing edges).

    ``graph`` is not modified.
    """
    pruned = graph.copy()
    sinks = [n for n in pruned.nodes if pruned.out_degree(n) == 0]
    pruned.remove_nodes_from(sinks)
    return pruned


def node_to_site(graph: nx.DiGraph, node: str, hook: Literal["in", "out"] = "out") -> str:
    """Translate a graph node to its ``hydra.utils.wrapper`` pyro site name.

    :param graph: A graph from :func:`build_causal_graph`, optionally passed
        through :func:`expand_heads`.
    :param node: A node in ``graph``.
    :param hook: For a module node, ``"in"`` for the module input or ``"out"``
        for its output. Ignored for head and position nodes, whose ID is
        already the site name.
    :returns: The site name, for ``hydra.utils.wrapper.as_pyro_model`` and
        ``do(actions={...})``.
    """
    data = graph.nodes[node]
    if data.get("kind") in ("head", "position"):
        return node
    return f"{node}:{hook}"


def site_to_node(graph: nx.DiGraph, site: str) -> str | None:
    """Translate a pyro site name back to its graph node; the inverse of :func:`node_to_site`.

    A head or position node ID is already its site name. A module node is the
    bare path (``...mlp.c_proj``), and its sites add ``:in`` or ``:out``.

    :param graph: A causal graph from :func:`build_causal_graph`.
    :param site: A site name, or a node ID.
    :returns: The node, or ``None`` if ``site`` names nothing in ``graph``.
    """
    if site in graph:
        return site
    parsed = parse_site_name(site)
    if parsed is not None and parsed.module_path in graph:
        return parsed.module_path
    return None


def _layer_of(node: str) -> int | None:
    """Return the first numeric segment of a dotted module path (``9`` for ``h.9.``), or ``None``.

    GPT-2 (``transformer.h.<N>``), Llama (``model.layers.<N>``) and
    :class:`~hydra.models.toy.ToyGPT` (``blocks.<N>``) name blocks this way.
    :data:`~hydra.utils.heads.ARCH_REGISTRY` does not record the convention.
    An architecture that names blocks otherwise needs its own layer filter.
    """
    match = re.search(r"\.(\d+)\.", node)
    return int(match.group(1)) if match else None


def select_sites(
    graph: nx.DiGraph,
    name: str | Iterable[str],
    *,
    at: Iterable[int | tuple[int, int]] | None = None,
    positions: Iterable[str] | None = None,
) -> list[str]:
    """Return site names matching ``name``, optionally filtered by layer, head or position.

    :param name: Substring or substrings matched against a node's module path.
        The vocabulary is architecture-specific (GPT-2 and ToyGPT: ``"c_attn"``,
        ``"c_proj"``; Llama: ``"q_proj"``, ``"k_proj"``, ``"v_proj"``,
        ``"o_proj"``). A name that matches any head-separable site selects
        only head-separable sites and their position nodes. Otherwise it
        selects whole-module sites. A bare ``"c_proj"`` thus selects attention
        heads and skips the MLP ``c_proj`` of GPT-2 or ToyGPT.
    :param at: Layer numbers and ``(layer, head)`` coordinates, mixed in one
        iterable. An ``int`` selects every head in that layer, or the whole
        module if ``name`` is not head-separable. A layer with no match adds
        nothing. A tuple selects one head and raises if no site matches it.
        Layer numbers come from :func:`_layer_of`. Coordinates require
        ``name`` to match a head-separable site.
    :param positions: Keep only position nodes (``kind="position"``) whose
        ``:pos<label>`` label is in this set. This never calls
        :func:`expand_positions`. A label absent from the graph matches nothing
        without error. If that leaves a coordinate in ``at`` unmatched, the
        call raises.
    :returns: Sorted, deduplicated site names. Whole-module matches go through
        :func:`node_to_site`.
    :raises ValueError: If ``at`` contains a coordinate that resolves to no
        site, or a coordinate is given for a name that matches no
        head-separable site.
    """
    names = {name} if isinstance(name, str) else set(name)
    position_set = set(positions) if positions is not None else None

    layers: set[int] = set()
    coords: set[tuple[int, int]] = set()
    for item in at or ():
        if isinstance(item, tuple):
            coords.add(item)
        else:
            layers.add(item)

    # Matched by name-parse, not by the graph's "kind" tag: expand_positions
    # strips kind="head" from any head node it refines, replacing it with
    # kind="position" descendants whose name still parses as head-family. A
    # kind-based check would silently go blind for a name once every one of
    # its kind="head" nodes has been consumed by position expansion.
    parsed_by_node = {node: parse_site_name(node) for node in graph.nodes}
    head_family_nodes = [n for n, p in parsed_by_node.items() if p is not None and p.head is not None]
    head_matched_names = {n for n in names if any(n in node for node in head_family_nodes)}

    if coords:
        unmatched_names = names - head_matched_names
        if unmatched_names:
            raise ValueError(
                f"at= coordinate(s) require name(s) {sorted(unmatched_names)} to resolve to a "
                "head-separable site, but they match no head-separable site in this graph."
            )

    selected: set[str] = set()
    found_coords: set[tuple[int, int]] = set()

    for node, data in graph.nodes(data=True):
        matching_names = {n for n in names if n in node}
        if not matching_names:
            continue

        parsed = parsed_by_node[node]
        is_head = parsed is not None and parsed.head is not None
        if (matching_names & head_matched_names) and not is_head:
            continue

        if position_set is not None:
            if data.get("kind") != "position" or parsed is None or parsed.position_label not in position_set:
                continue

        node_layer = _layer_of(node)
        coord = (node_layer, parsed.head) if is_head and parsed is not None and node_layer is not None else None

        if at is not None and not (node_layer in layers or (coord is not None and coord in coords)):
            continue
        if coord is not None and coord in coords:
            found_coords.add(coord)
        selected.add(node_to_site(graph, node))

    if coords:
        missing = sorted(coords - found_coords)
        if missing:
            raise ValueError(
                f"at= coordinate(s) {missing} do not resolve to any real site for name(s) {sorted(names)}."
            )

    return sorted(selected)

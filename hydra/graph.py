"""Causal graph over a PyTorch model's named sites.

Builds an ``nx.DiGraph`` over a model's leaf submodules by tracing the real
autograd dataflow graph produced by one forward pass. Firing order cannot tell
genuine sequential dependency from coincidental call order: Llama and Gemma2's
gated MLP calls ``gate_proj`` before ``up_proj`` in source while neither
depends on the other's output, and only the real ``grad_fn`` graph tells them
apart.

Quick start::

    from hydra.graph import build_causal_graph
    import networkx as nx

    graph = build_causal_graph(model, example_input=x)
    nx.ancestors(graph, "transformer.h.1.mlp.c_proj")

The returned graph is a plain ``nx.DiGraph``, so it interoperates directly
with NetworkX-native causal packages such as ``causalgraphicalmodels`` or
``pgmpy``.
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

from hydra.utils.heads import HeadSpec, parse_site_name, resolve_head_override, resolve_head_spec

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

# Distinguishes "no split_heads entry for this site" (use resolve_head_spec)
# from an explicit ``None`` entry (disable expansion for the site). Same
# sentinel pattern as hydra.utils.wrapper.HookedModel's _MISSING.
_MISSING = object()


class AmbiguousModuleOrderError(RuntimeError):
    """Raised when a leaf module fires more than once in the example forward pass.

    A module reused within a pass (a weight-tied *module* object, or recurrent
    reuse of the same block) cannot be placed at a single point in the causal
    order. Resolution: use a different ``example_input`` that doesn't trigger
    the reuse, or exclude the model architecture from graph construction.
    """


def _is_leaf(module: nn.Module) -> bool:
    """Return ``True`` if ``module`` has no child submodules."""
    return next(module.children(), None) is None


def _extract_primary_tensor(output: Any) -> torch.Tensor:
    """Return the primary tensor from a leaf module's forward-pass output.

    Leaf modules, this function's only caller, never return a HuggingFace
    ``ModelOutput``. Only a top-level model's own forward does, which
    :func:`_extract_all_tensors` handles.

    :param output: A single forward-pass output of a leaf module.
    :returns: ``output`` itself if it is a tensor, or its first element if it
        is a non-empty tuple whose first element is a tensor (e.g. GPT-2/Llama
        attention modules returning ``(hidden_state, present_kv)``).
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
    """Return every tensor in a model's forward-pass output.

    :func:`_extract_primary_tensor` takes one leaf's own output per hook.
    This walks a *model's* full return value instead, since a model can have
    more than one genuine output: ``GPT2DoubleHeadsModel``'s ``logits`` and
    ``mc_logits`` are siblings off the shared hidden states, neither reachable
    from the other via autograd.

    :param output: A model's forward-pass return value.
    :returns: Every tensor found, recursing through ``ModelOutput.to_tuple()``
        and nested tuples. Fields that are neither a tensor, ``ModelOutput``,
        nor tuple (e.g. a ``Cache`` object) are skipped, not raised on.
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
    """Best-effort dummy input, inferred from the model's first leaf submodule.

    An ``nn.Embedding`` first leaf means the model consumes integer indices,
    so this returns random indices in its valid range; an ``nn.Linear``,
    ``Conv1D``, or ``nn.LayerNorm`` first leaf gives the expected last-dim
    width directly, so this returns a random float tensor of that width.
    This covers the leaf types this module's own target architectures
    (GPT-2, Llama, :class:`~hydra.models.toy.ToyGPT`) actually start with.
    It is not a general shape inference for arbitrary ``nn.Module``\\ s.

    :param model: The model to infer a dummy input for.
    :param seq_len: Sequence length of the returned ``(1, seq_len[, width])`` tensor.
    :returns: A random tensor, shaped and typed to match the first leaf's
        declared input. Deterministic: draws from its own ``torch.Generator``,
        so it never perturbs the caller's own random state.
    :raises ValueError: If the first leaf's expected input can't be
        determined from its type.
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

    Hooks every leaf submodule (no children), runs one forward pass with
    gradients enabled, and walks the resulting autograd graph so edges
    reflect true dataflow dependency, not hook-firing order.

    Leaves fall into three categories. Normally traced leaves have a real
    ``grad_fn``. Fired-but-untraced leaves (e.g. ``@torch.no_grad()``-decorated
    ones like Llama's ``rotary_emb``) get precise ancestors but only
    approximate descendants: ``approximate=True`` edges, a coarse
    over-approximation (safe for ancestor-pruning, filter out for precise
    queries). Never-fired leaves (e.g. GPT-2's ``attn_dropout`` under ``sdpa``)
    are omitted entirely. A leaf whose output is autograd-identical to its
    predecessor's (``nn.Dropout`` in eval/``p=0``, ``nn.Identity``) is also
    omitted.

    Warns with ``RuntimeWarning`` if every leaf comes back untraced, which
    almost always means ``model``'s parameters had ``requires_grad=False``
    (frozen for inference, say) at trace time. Every edge in the graph then
    degrades to the approximate, firing-order fallback.

    :param model: The model to build a graph over.
    :param example_input: A single positional argument passed to
        ``model(example_input)``. Graph structure doesn't depend on weight
        values, so an uninitialized/``from_config()`` model works fine.
        If omitted, :func:`_infer_example_input` generates a best-effort
        dummy from the model's first leaf submodule. That covers only the
        leaf types this module's target architectures start with (see that
        function), and the graph reflects whichever control-flow path the
        dummy takes, as it would for any other input. Pass a real
        ``example_input`` when that distinction matters.
    :param expand_heads: If ``True``, passes the graph through
        :func:`expand_heads` before returning it, for the common case of
        always wanting head-level nodes. Equivalent to
        ``expand_heads(build_causal_graph(model, example_input), split_heads=split_heads)``.
        ``False`` (the default) gives the base, module-level graph (e.g. for
        architecture-level visualization, where head nodes are just noise).
    :param split_heads: Forwarded to :func:`expand_heads` when
        ``expand_heads=True``; otherwise must be left as ``None``.
    :returns: An ``nx.DiGraph`` keyed by dotted leaf path, each node carrying
        ``module_type``, ``width_in``, ``width_out`` (declared last-dim widths,
        or ``None`` for an unrecognized module type, see :func:`_module_width`),
        ``head_spec_in``, ``head_spec_out`` (the registry-resolved
        :class:`~hydra.utils.heads.HeadSpec` per side, or ``None`` if not
        head-separable there), and ``traced``. None of these hold a live
        reference back to ``model`` or its parameters, so the returned graph
        does not keep the model alive. Filter approximate edges via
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
        """Return the grad_fn of the first tensor among positional and keyword args.

        Scans every entry, since the real input to an untraced leaf can
        arrive at any position or entirely by keyword, as HuggingFace
        transformer blocks often pass it. Returns None if
        no argument has a grad_fn, correctly giving zero ancestors for a leaf
        disconnected from any traced computation.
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
    """Return a leaf module's declared input or output width, if determinable.

    Used only to validate resolved head geometry against the module's real
    shape; never blocks expansion on its own. An unrecognized module type
    skips validation silently, since geometry itself always comes from
    :func:`~hydra.utils.heads.resolve_head_spec` or an explicit caller-supplied
    override, never from this function.

    :param module: The leaf module to inspect.
    :param side: ``"in"`` for input width, ``"out"`` for output width.
    :returns: The declared width, or ``None`` if ``module``'s type isn't
        recognized (``nn.Linear`` and ``Conv1D`` are the only two the target
        architectures use for attention projections).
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
    """Add the head-to-head edges the per-node pass cannot see, in place.

    Each head node is wired against the *base* graph, whose nodes are all
    regular modules, so two head nodes never become adjacent even when one
    plainly feeds the other: within a block, ``c_attn``'s ``:out`` heads and
    ``c_proj``'s ``:in`` heads both hang off the same regular neighbours and
    end up siblings.  ``nx.descendants`` then reports a head as unreachable
    from a head that measurably moves it, which is the unsafe direction: a
    caller prunes interventions on exactly that answer.

    A head node's position in the dataflow is its anchor ``(module, side)``:
    an ``:in`` head comes immediately before its module, an ``:out`` head
    immediately after.  Anchor ``(A, sa)`` precedes ``(B, sb)`` when ``B`` is
    reachable from ``A`` (then all of ``A`` precedes all of ``B``), or when
    they share a module and ``sa`` is ``"in"`` while ``sb`` is ``"out"``.
    Sibling heads of one anchor stay unconnected, as they are parallel slices.

    The relation is over anchors, not individual heads, so an ``:out`` head
    links to *every* ``:in`` head downstream, not only the one whose columns
    it feeds.  That over-connects (head 1's query cannot really reach head 0's
    slice) but never under-connects, keeping "not downstream" trustworthy at
    the cost of some spurious "downstream" answers.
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
    """Add virtual per-head nodes for every head-separable site in ``graph``.

    Every site whose attention-head geometry is known, from the architecture
    registry (:func:`~hydra.utils.heads.resolve_head_spec`) or from an
    explicit override, is expanded by default, matching
    :class:`~hydra.utils.wrapper.HookedModel`'s own default behavior.

    ``split_heads`` overrides this per site (same forms as
    ``as_pyro_model``'s parameter of the same name):

    - ``None`` disables expansion for that site.
    - A list of head indices subsets the registry's geometry.
    - A :class:`~hydra.utils.heads.HeadSpec` gives explicit geometry for an
      unregistered architecture.
    - A ``HeadSpec`` paired with indices does both.

    Head node IDs are the exact pyro site name a wrapped model would expose
    (e.g. ``"...c_proj:in:head3"``, ``"...c_attn:out:head1:q"``), so
    :func:`node_to_site` needs no separate translation for them.

    :param graph: A graph produced by :func:`build_causal_graph`.
    :param split_heads: Per-site override, keyed by full site name (e.g.
        ``"transformer.h.0.attn.c_proj:in"``).
    :returns: A **new** graph (input not mutated). Each head node carries
        ``kind="head"`` and ``slice_spec=(start, end)``, inherits its
        parent site's predecessors/successors, and has no edge to sibling
        head nodes of the same site.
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
    seen_keys: set[str] = set()
    head_anchors: dict[tuple[str, str], list[str]] = {}

    for node, data in graph.nodes(data=True):
        for side in ("in", "out"):
            base = f"{node}:{side}"
            override = split_heads.get(base, _MISSING)
            if override is not _MISSING:
                seen_keys.add(base)
            if override is None:
                continue

            explicit = override is not _MISSING
            spec, subset = resolve_head_override(override, lambda: data[f"head_spec_{side}"])

            if spec is None:
                if explicit:
                    raise ValueError(
                        f"split_heads key '{base}' does not resolve to a head-separable site "
                        f"(module type '{data['module_type']}' has no registered geometry on "
                        f"the '{side}' side, and no explicit HeadSpec was given). This usually "
                        f"means the wrong side was named: an output projection is often "
                        f"separable on ':in' rather than ':out'."
                    )
                continue

            real_width = data[f"width_{side}"]
            if real_width is not None and spec.width != real_width:
                raise ValueError(
                    f"Head geometry for site '{base}' implies width {spec.width} "
                    f"(n_heads={spec.n_heads} * head_dim={spec.head_dim}"
                    f"{' * 3 for qkv' if spec.layout == 'qkv' else ''}), but the module's "
                    f"real {side} width is {real_width}."
                )

            sites = spec.column_sites(base, heads=subset)
            if not sites and explicit:
                requested = sorted(subset) if subset is not None else "all"
                raise ValueError(
                    f"split_heads override for '{base}' requested head indices {requested}, "
                    f"but the site has {spec.n_heads} heads (valid indices: "
                    f"0..{spec.n_heads - 1}); no head sites were produced."
                )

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

    unmatched = set(split_heads) - seen_keys
    if unmatched:
        raise ValueError(
            f"split_heads key(s) {sorted(unmatched)} match no site in the graph. Keys must be "
            f"full site names (e.g. 'transformer.h.0.attn.c_proj:in') for a node present in "
            f"the graph."
        )

    return expanded


def _anchor_of(graph: nx.DiGraph, node: str) -> tuple[str, str | None]:
    """``node``'s place in the module dataflow, as ``(module_path, side)``.

    A regular node occupies its whole module and gets side ``None``.  A head or
    position node slices one side of a module, so it is anchored immediately
    before it (``"in"``) or immediately after it (``"out"``).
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
    """Whether anchor ``a`` strictly precedes anchor ``b`` in the dataflow."""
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
    """Normalise a ``split_positions`` entry to ``(name_tag, token_index)`` pairs.

    Mirrors ``HookedModel._resolve_positions``: a list of indices is named
    ``:pos{i}`` keeping the index as written, a ``{label: index}`` mapping is
    named ``:pos{label}``.
    """
    pairs = list(spec.items()) if isinstance(spec, Mapping) else [(str(i), i) for i in spec]
    resolved = []
    for tag, index in pairs:
        if ":" in str(tag):
            raise ValueError(f"split_positions label {tag!r} for site '{site}' may not contain ':'.")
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
    """Add virtual per-token-position nodes, refining sites down to one token.

    Positions subdivide the finest granularity already present: a site that
    went through :func:`expand_heads` gets ``<site>:head{h}:pos{tag}``, one that
    did not gets ``<site>:pos{tag}``, the same names
    :func:`~hydra.utils.wrapper.as_pyro_model` emits for the same
    ``split_positions`` argument, so a node ID stays a valid ``do()`` target.

    ``causal`` is what makes these nodes worth adding.  Under a causal
    (autoregressive) attention mask, information at token ``i`` can only reach
    tokens ``j >= i``, so an edge between two position nodes needs both an
    ordered pair of anchors *and* ``j >= i``.  Reachability then answers the
    question the module-level graph cannot: patching one attention head at the
    final token does not affect any earlier token's logits.  Set ``causal=False``
    for a bidirectional model, which restricts position-to-position edges to
    ``j == i`` and is correct only if no module mixes tokens.

    Two position nodes on the same site stay unconnected, as do two heads of
    one site: they are parallel slices of a single tensor, not a sequence.

    :param graph: A graph from :func:`build_causal_graph`, normally already
        head-expanded.
    :param split_positions: Per-site token positions, keyed by full site name
        (e.g. ``"transformer.h.9.attn.c_proj:in"``).  A list of indices is
        named ``:pos{i}``; a ``{label: index}`` mapping is named ``:pos{label}``.
    :param causal: Whether tokens may influence later tokens (default ``True``).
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
    """Every node an intervention on ``sources`` can reach, as a plain union.

    Thin wrapper over :func:`networkx.descendants`: the graph already encodes
    token order, because :func:`expand_positions` refines each reachable node
    and drops the coarse original, leaving no all-tokens stepping stone for a
    path to launder the ordering through.

    :param graph: A graph from :func:`build_causal_graph`, optionally expanded.
    :param sources: One node ID, or several, whose reach is unioned.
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
    """Each candidate's raw downstream set, keyed by candidate name.

    A pure graph query: candidate c's set is exactly downstream_of(graph, c).
    It does not exclude other candidates: whether a node counts as a witness
    depends on which candidates are *active* in a given world, a notion this
    function has no access to. hydra.samplers.witnesses.WitnessSampler applies
    that per-world filtering.

    :param graph: A causal graph from :func:`build_causal_graph`.
    :param candidate_names: The candidate pool, as node IDs or as site names.
        A head write's node ID already is its site name; a whole-module write's
        is not, so each name is resolved through :func:`site_to_node`.
    :returns: ``{candidate: downstream node set}``, keyed by the name as given
        so the caller keeps its own vocabulary. One entry per candidate
        (possibly empty, e.g. a leaf candidate).
    :raises ValueError: if any name in ``candidate_names`` resolves to no node
        in ``graph``.
    """
    nodes = {c: site_to_node(graph, c) for c in candidate_names}
    missing = [c for c, node in nodes.items() if node is None]
    if missing:
        raise ValueError(f"site name(s) not present in graph: {sorted(missing)}")
    return {c: downstream_of(graph, node) for c, node in nodes.items() if node is not None}


def _severing_nodes(graph: nx.DiGraph, candidate_names: Sequence[str]) -> set[str]:
    """Nodes on every path from every candidate to every sink.

    Pinning one of these holds the graph's whole output at its factual value
    however the candidates are intervened on, so every candidate measures zero.
    On a full-model graph the readout is such a node, which
    :func:`drop_sink_nodes` removes. A graph pruned that way can still have
    another: GPT-2's ``transformer.ln_f`` becomes one.

    One dominator pass answers this for the whole pool. A virtual source with
    an edge to each candidate turns "on every path from every candidate" into
    "dominates", since a path out of that source is a path out of one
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
    """The candidates' downstream reach, minus the nodes whose pinning would
    flatten every score.

    Feed the result to :class:`~hydra.pci.PCI`'s ``witnesses`` (after
    :func:`node_to_site`) to spend the witness budget where a draw can change
    an answer.

    :param graph: A causal graph, already through :func:`drop_sink_nodes` if
        the readout should not be a witness.
    :param candidate_names: The candidate pool. Every name must be a node in
        ``graph``.
    :param exclude_severing: Drop the nodes on every path from every candidate
        to every sink. ``False`` returns the raw reach, which is what
        :class:`~hydra.samplers.witnesses.WitnessSampler` builds by default. A
        node severing only *some* candidates stays either way, being an
        ordinary mediator: a draw pinning it measures those candidates at zero
        and the rest at their own value.
    :returns: Node IDs, sorted.
    :raises ValueError: if any name in ``candidate_names`` is not a node in
        ``graph``.
    """
    reach = candidate_witnesses(graph, candidate_names)
    pool = set().union(*reach.values()) if reach else set()
    if exclude_severing:
        pool -= _severing_nodes(graph, candidate_names)
    return sorted(pool)


def drop_sink_nodes(graph: nx.DiGraph) -> nx.DiGraph:
    """A copy of ``graph`` with every sink (no outgoing edges) removed.

    :param graph: A causal graph from :func:`build_causal_graph`.
    :returns: A new graph with every sink removed; ``graph`` is unchanged.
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
    :param hook: For a regular node, whether to target the module's input
        (``"in"``) or output (``"out"``); ignored for head nodes, whose ID
        already is the full site name (see :func:`expand_heads`).
    :returns: The site string for use with ``hydra.utils.wrapper.as_pyro_model``
        / ``do(actions={...})``.
    """
    data = graph.nodes[node]
    if data.get("kind") in ("head", "position"):
        return node
    return f"{node}:{hook}"


def site_to_node(graph: nx.DiGraph, site: str) -> str | None:
    """Translate a pyro site name back to the graph node it refers to.

    The inverse of :func:`node_to_site`, and needed because the two vocabularies
    coincide for some sites and not others. :func:`expand_heads` gives a head
    write a node whose ID *is* its full site name, so a head candidate is
    already a node. A whole-module write is not: the node is the bare module
    path ``...mlp.c_proj`` while the site that patches it is
    ``...mlp.c_proj:out``. Without this translation an MLP write can serve as a
    witness (which PCI translates first) but not as a candidate.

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
    """The module path's first dotted numeral segment (e.g. ``h.9.`` -> 9), or None.

    A path-shape convention, not something :data:`~hydra.utils.heads.ARCH_REGISTRY`
    encodes: it holds for GPT-2 (``transformer.h.<N>``), Llama
    (``model.layers.<N>``) and :class:`~hydra.models.toy.ToyGPT`
    (``blocks.<N>``), which all name blocks with a ``ModuleList``-style numeric
    path segment. An architecture that names them otherwise needs its own layer
    filter.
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
    """Site names matching ``name``, optionally narrowed by layer/head coordinate or position.

    :param name: Literal substring(s) matched against a node's module path,
        architecture-specific vocabulary the caller supplies (GPT-2/ToyGPT:
        ``"c_attn"``/``"c_proj"``; Llama: ``"q_proj"``/``"k_proj"``/``"v_proj"``/
        ``"o_proj"``). If ``name`` matches any head-separable site's path, only
        head-separable sites (and their position-refined descendants) are
        considered for it; only when it matches none does matching fall back to
        whole-module sites. That is what keeps a bare ``"c_proj"`` resolving
        to attention heads, leaving out an unrelated module that shares the
        substring (a toy or GPT-2 MLP's own ``c_proj``, which is never
        head-separable).
    :param at: Layer numbers and/or exact ``(layer, head)`` coordinates, freely
        mixed in one iterable. A bare ``int`` means "every head in this
        layer", or the whole module for a non-head-separable ``name``. A
        ``(layer, head)`` tuple means "exactly this head". A layer number with
        no match contributes nothing. An explicit coordinate claims existence,
        usually from a prior finding, so one that resolves to no real site
        raises. Layer numbers come
        from a node's module path's first dotted numeral segment (see
        :func:`_layer_of`); coordinates require ``name`` to resolve to a
        head-separable site.
    :param positions: Restrict to position-refined nodes (``kind="position"``)
        whose ``:pos<label>`` label is in this set. A requested label nothing
        was refined to yields no matches for it and no error, since
        ``positions`` reveals refinement :func:`expand_positions` already
        produced and never calls it. Combined with a coordinate in ``at``, a
        position that was never refined leaves that coordinate unmatched,
        which raises.
    :returns: Sorted, deduplicated pyro site-name strings, already translated
        via :func:`node_to_site` for whole-module matches.
    :raises ValueError: If ``at`` contains a coordinate that resolves to no
        real site.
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

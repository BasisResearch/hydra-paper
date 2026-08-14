"""Pyro/ChiRho wrapper for PyTorch modules.

Registers forward hooks on named submodules so that each emits a
``pyro.sample`` site on every forward pass.  ChiRho and Pyro effect handlers
active at call time can then intercept those sites.

Quick start::

    from hydra.utils.wrapper import as_pyro_model
    import pyro.poutine as poutine

    pyro_model = as_pyro_model(model, output_sites=["layer_a"], input_sites=["layer_b"])
    with poutine.trace() as tr:
        pyro_model(x)
    print(tr.trace.nodes["layer_a:out"]["value"])   # layer_a output
    print(tr.trace.nodes["layer_b:in"]["value"])    # layer_b input

Site name convention
--------------------
Pass module paths to ``output_sites`` (post-hook, module output) or
``input_sites`` (pre-hook, module input).  The wrapper appends ``:out`` or
``:in`` to form the Pyro site name::

    output_sites=["layer_a"]   →  site "layer_a:out"
    input_sites=["layer_b"]    →  site "layer_b:in"

Use those full strings in ``do(actions={...})`` and ``poutine.trace()``.
"""

from __future__ import annotations

import dataclasses
import warnings
from collections.abc import Callable, Mapping
from typing import Any

import pyro
import pyro.distributions as dist
import torch
import torch.nn as nn
from torch._subclasses.fake_tensor import FakeTensorMode

from hydra.utils.heads import HeadSpec, resolve_head_override, resolve_head_spec

__all__ = [
    "as_pyro_model",
    "HookedModel",
    "UnsupportedOutputTypeError",
    "UnsupportedModuleReuseError",
]


def _clone(tensor: torch.Tensor) -> torch.Tensor:
    """Clone ``tensor``; extracted so tests can count allocations via mock.patch."""
    return tensor.clone()


# Sentinel distinguishing "no split_heads entry for this path" (use the registry)
# from an explicit ``None`` entry (disable head-splitting for the site).
_MISSING = object()


@dataclasses.dataclass(frozen=True)
class _SliceSite:
    """One sub-site of a hooked activation: a named trailing-axis slice.

    A head site slices the feature axis (``index = (Ellipsis, col_slice)``); a
    position site slices the token axis one slot wide, keeping the feature axis
    (``index = (Ellipsis, slice(p, p + 1), slice(None))``).  ``children`` are
    finer sub-sites that refine *this* slice — position sites nested under a head
    site — giving the whole → head → position refinement hierarchy.  Both axes are
    addressed from the right, so the same index works under ``BatchedWorldCounter``
    ``factual``'s left-prepended world dims.
    """

    name: str
    index: tuple
    children: tuple[_SliceSite, ...] = ()


class UnsupportedOutputTypeError(TypeError):
    """Raised when a hooked module has an activation type the wrapper cannot handle.

    For modules in ``output_sites``: supported output types are ``torch.Tensor``
    and ``tuple[torch.Tensor, ...]``.
    For modules in ``input_sites``: the primary input must be a ``torch.Tensor``
    passed either positionally or by keyword.
    Resolution: exclude the offending module from ``input_sites``/``output_sites``.
    """


class UnsupportedModuleReuseError(RuntimeError):
    """Raised when a hooked module fires more than once in one forward pass.

    A module reused within a pass — a weight-tied *module* object, or recurrent
    reuse of the same block — emits its ``pyro.sample`` site name twice, which
    collides.  ``poutine.trace`` rejects this only with an opaque error and
    interventional handlers miss it entirely, so the wrapper raises here instead.
    Resolution: exclude the module from ``output_sites`` or ``input_sites``.
    """


def _parse_site(name: str) -> tuple[str, str]:
    """Return ``(module_path, hook_type)`` from a site name.

    A bare name defaults to ``"out"``::

        "layer_a"      -> ("layer_a", "out")
        "layer_a:out"  -> ("layer_a", "out")
        "layer_a:in"   -> ("layer_a", "in")

    :param name: Site name string, e.g. ``"layer_a:in"``.
    :returns: A ``(module_path, hook_type)`` pair where ``hook_type`` is
        ``"in"`` or ``"out"``.
    :raises ValueError: If the suffix after ``:`` is not ``"in"`` or ``"out"``.
    """
    if ":" in name:
        module_path, hook_type = name.rsplit(":", 1)
        if hook_type not in ("in", "out"):
            raise ValueError(
                f"Unknown hook type '{hook_type}' in site '{name}'. "
                "Use ':in' for the module input (pre-hook) or ':out' for the "
                "module output (post-hook). A bare name defaults to ':out'."
            )
        return module_path, hook_type
    return name, "out"


def _infer_output_io(path: str, output: object) -> tuple[Callable, Callable]:
    """Return ``(extract_fn, reconstruct_fn)`` for a module's output.

    ``extract_fn(out)`` pulls the primary activation tensor.
    ``reconstruct_fn(out, new_tensor)`` returns a new output with the primary
    tensor replaced, preserving any secondary tensors (e.g. KV-cache entries).

    :param path: Site name, used only for error messages.
    :param output: A single forward-pass output of the module.
    :returns: A pair of functions, ``(extract_fn, reconstruct_fn)``.
    :raises UnsupportedOutputTypeError: If ``output`` is neither a tensor nor a
        tuple whose first element is a tensor.
    """
    if isinstance(output, torch.Tensor):
        return (lambda o: o), (lambda _o, v: v)

    if isinstance(output, tuple) and output and isinstance(output[0], torch.Tensor):
        # GPT-2/Llama attention modules return (hidden_state, present_kv, ...).
        return (lambda o: o[0]), (lambda o, v: (v,) + o[1:])

    raise UnsupportedOutputTypeError(
        f"Site '{path}' (post-hook) returned unsupported output type "
        f"'{type(output).__name__}'. "
        "Supported types: torch.Tensor, tuple[torch.Tensor, ...]. "
        "Exclude this module from 'output_sites'."
    )


def _infer_input_io(path: str, args: tuple, kwargs: dict) -> tuple[Callable, Callable]:
    """Return ``(extract_fn, reconstruct_fn)`` for a module's ``(args, kwargs)`` input.

    The primary tensor is ``args[0]`` when the module is called positionally, or
    the first tensor-valued keyword argument when the input is passed by keyword
    (as HuggingFace transformer blocks do, e.g.
    ``block(hidden_states=..., attention_mask=...)``).  Remaining positional and
    keyword arguments pass through unchanged.

    ``extract_fn(args, kwargs)`` returns the primary tensor.
    ``reconstruct_fn(args, kwargs, v)`` returns ``(new_args, new_kwargs)`` with the
    primary tensor replaced by ``v``.

    :param path: Site name, used only for error messages.
    :param args: The positional arguments received by the pre-hook.
    :param kwargs: The keyword arguments received by the pre-hook.
    :returns: A pair of functions, ``(extract_fn, reconstruct_fn)``.
    :raises UnsupportedOutputTypeError: If neither ``args`` nor ``kwargs`` carries a tensor.
    """
    if args and isinstance(args[0], torch.Tensor):
        return (lambda a, _kw: a[0]), (lambda a, kw, v: ((v,) + a[1:], kw))

    for name, value in kwargs.items():
        if isinstance(value, torch.Tensor):
            return (
                (lambda a, kw, _name=name: kw[_name]),
                (lambda a, kw, v, _name=name: (a, {**kw, _name: v})),
            )

    raise UnsupportedOutputTypeError(
        f"Site '{path}' (pre-hook) received no tensor input to hook "
        f"(positional types {[type(a).__name__ for a in args]}, keyword keys {list(kwargs)}). "
        "The primary input must be a torch.Tensor passed positionally or by keyword."
    )


class HookedModel:
    """An ``nn.Module`` instrumented to emit Pyro sample sites.

    Each site samples from ``dist.Delta(activation, event_dim=n)`` — zero
    log-prob, but visible to ChiRho effect handlers.  Prefer :func:`as_pyro_model`
    over constructing this directly.

    * **Hook lifetime.** ``remove=True`` (default) installs hooks per call and
      removes them in a ``finally``; ``remove=False`` installs once and leaves the
      model mutated, so any forward pass fires the sites until :meth:`remove_hooks`.
    * **Probe pass.** The first call runs a FakeTensor probe to order sites by
      execution order and cache each ``event_dim``, so ``site_names`` is
      execution-ordered and ``BatchedWorldCounterfactual`` spawns no extra world
      axes.
    * **Autograd.** A ``do()`` value is substituted into the graph: a
      graph-connected replacement differentiates through the intervention, a
      detached one cuts the gradient to upstream parameters.
    * **Slice sites.** ``<site>:head{h}`` and ``<site>:pos{p}`` are emitted per
      ``split_heads`` / ``split_positions``; see :func:`as_pyro_model`.

    :param model: Module to instrument.
    :param sites: ``(site_name, module)`` pairs in any order (the probe pass sorts
        them); ``:in`` names install pre-hooks, ``:out`` names post-hooks.
    :param remove: If ``True``, remove hooks after each call; else keep them until
        :meth:`remove_hooks`.
    :param split_heads: Per-site head-split control; see :func:`as_pyro_model`.
    :param split_positions: Per-site position control; see :func:`as_pyro_model`.
    """

    def __init__(
        self,
        model: nn.Module,
        sites: list[tuple[str, nn.Module]],
        remove: bool = True,
        split_heads: Mapping[str, list[int] | HeadSpec | tuple[HeadSpec, list[int]] | None] | None = None,
        split_positions: Mapping[str, list[int] | dict[str, int] | None] | None = None,
    ) -> None:
        self._model = model
        self._sites = sites
        self._remove = remove
        # Maps (id(module), hook_type) → (extract_fn, reconstruct_fn, event_dim).
        # hook_type is 'in' (pre-hook) or 'out' (post-hook), derived from the site name.
        # Populated by the FakeTensor probe on first call; reused across subsequent calls.
        # event_dim is cached before any counterfactual handler can world-expand the tensor,
        # ensuring BWC reuses the existing world axis instead of spawning a new one.
        self._hook_cache: dict[tuple[int, str], tuple[Callable, Callable, int]] = {}
        self._handles: list[Any] = []
        # Site names emitted so far in the current pass; a repeat means a reused
        # module (see _install_hooks).  Reset each __call__.
        self._fired_names: set[str] = set()
        # Head-splitting: per-site override keyed by full site name (e.g.
        # "…c_proj:in"), and the resolved per-head column sites keyed like
        # _hook_cache.  Absent → registry geometry (all heads); None → whole-
        # matrix site only; list[int] → that head subset; HeadSpec → explicit
        # geometry (all heads); (HeadSpec, list[int]) → explicit geometry + subset.
        self._split_heads = dict(split_heads or {})
        # Per-site token-position override, keyed by full site name (e.g.
        # "…c_proj:in").  Absent → no position sites; list[int] → those token
        # indices (negatives allowed) named ":pos{i}"; {label: index} → named
        # ":pos{label}".  Positions subdivide the finest head granularity present
        # (each head if the site is head-split, else the whole matrix).
        self._split_positions = dict(split_positions or {})
        # Last-dim width per site, captured by the probe to validate head geometry.
        self._width_cache: dict[tuple[int, str], int] = {}
        # Token-axis (dim -2) length per site, captured by the probe to validate
        # and normalise position indices.
        self._seqlen_cache: dict[tuple[int, str], int] = {}
        # (id(module), hook_type) → the site's slice tree: head sites, each
        # carrying its nested position sites (see _SliceSite).  Absent → the
        # whole-matrix site only.
        self._slice_tree: dict[tuple[int, str], tuple[_SliceSite, ...]] = {}

    @property
    def site_names(self) -> list[str]:
        """Site names in forward-pass execution order (set after first call).

        :returns: The site name strings as given in ``sites``, sorted by the
            order in which their hooks fire during a forward pass.
        """
        return [name for name, _ in self._sites]

    def _guard_reuse(self, site_name: str, source: str) -> None:
        """Raise if ``site_name`` already fired this pass (a reused module).

        A site firing twice would emit a duplicate sample-site name.  Pyro only
        rejects that under a trace; under ``do()``/counterfactuals it silently
        intervenes on every firing, so it is caught here for a clear, uniform
        failure.

        :param site_name: The site about to fire.
        :param source: ``"input_sites"`` or ``"output_sites"``, named in the error.
        :raises UnsupportedModuleReuseError: If the site already fired this pass.
        """
        if site_name in self._fired_names:
            raise UnsupportedModuleReuseError(
                f"Hooked module '{site_name}' fired more than once in a single forward "
                f"pass, so its sample site name would collide.  This happens with "
                f"weight-tied module objects or recurrent/loop reuse of the same block.  "
                f"Exclude it from '{source}'."
            )
        self._fired_names.add(site_name)

    def _emit(self, site_name, key, activation, event_dim, rebuild):
        """Sample the whole site and its head sites, rebuilding only on change.

        ``dist.Delta.rsample()`` aliases ``activation`` when no handler
        intervenes, so an unchanged pointer means the module output/input is
        left untouched (``None``); otherwise ``rebuild`` splices the new tensor
        back into the payload.

        :param site_name: The whole-matrix site name.
        :param key: ``(id(module), hook_type)`` cache/head-site key.
        :param activation: The extracted primary tensor.
        :param event_dim: Cached activation rank.
        :param rebuild: Maps a replacement tensor to the module's return value.
        :returns: ``rebuild(result)`` if anything changed, else ``None``.
        """
        full = pyro.sample(site_name, dist.Delta(activation, event_dim=event_dim))
        result = self._sample_tree(full, self._slice_tree.get(key, ()), event_dim)
        if result.data_ptr() != activation.data_ptr():
            return rebuild(result)
        return None

    def _install_hooks(self) -> None:
        """Register a forward hook on each site module, recording the handles."""
        cache = self._hook_cache

        for site_name, module in self._sites:
            _, hook_type = _parse_site(site_name)
            key = (id(module), hook_type)

            if hook_type == "in":

                def _hook_pre(_module, args, kwargs, site_name=site_name, key=key):
                    self._guard_reuse(site_name, "input_sites")
                    # Probe may not have reached this module (e.g. model raised).
                    if key not in cache:
                        extract_fn, reconstruct_fn = _infer_input_io(site_name, args, kwargs)
                        cache[key] = (extract_fn, reconstruct_fn, extract_fn(args, kwargs).ndim)
                    extract_fn, reconstruct_fn, event_dim = cache[key]
                    activation = extract_fn(args, kwargs)
                    return self._emit(
                        site_name, key, activation, event_dim, lambda new: reconstruct_fn(args, kwargs, new)
                    )

                self._handles.append(module.register_forward_pre_hook(_hook_pre, with_kwargs=True))

            else:

                def _hook_post(_module, _inputs, out, site_name=site_name, key=key):
                    self._guard_reuse(site_name, "output_sites")
                    if key not in cache:
                        extract_fn, reconstruct_fn = _infer_output_io(site_name, out)
                        cache[key] = (extract_fn, reconstruct_fn, extract_fn(out).ndim)
                    extract_fn, reconstruct_fn, event_dim = cache[key]
                    activation = extract_fn(out)
                    return self._emit(site_name, key, activation, event_dim, lambda new: reconstruct_fn(out, new))

                self._handles.append(module.register_forward_hook(_hook_post))

    def _sample_tree(self, tensor: torch.Tensor, nodes: tuple[_SliceSite, ...], event_dim: int) -> torch.Tensor:
        """Sample each slice sub-site over ``tensor`` and scatter patches back in.

        Runs after ``tensor`` was itself sampled, so a sub-site refines the
        (possibly already intervened) parent activation.  Each node's slice is
        sampled from ``tensor`` and recursively refined by its ``children``
        (position sites under a head), then all patched slices are written into a
        single clone.  Sibling slices never overlap — heads partition the feature
        axis, positions pick distinct token slots — so sampling each from
        ``tensor`` rather than from a progressively-patched result is equivalent,
        and the one-clone scatter cannot clobber an earlier patch.

        The whole → head → position hierarchy falls out of the recursion:
        ``_emit`` calls this with the head-level nodes over the whole matrix; each
        head node recurses with its position nodes over that head's slice.

        :param tensor: The parent activation (a view unless it was intervened).
        :param nodes: The sub-sites to sample over ``tensor``.
        :param event_dim: Cached activation rank (unchanged by slicing: a head
            keeps the token axis, a position keeps a size-1 token axis).
        :returns: ``tensor`` unchanged, or a new tensor with sub-site patches applied.
        """
        if not nodes:
            return tensor
        patches: list[tuple[tuple, torch.Tensor]] = []
        for node in nodes:
            sub = tensor[node.index]
            sampled = pyro.sample(node.name, dist.Delta(sub, event_dim=event_dim))
            refined = self._sample_tree(sampled, node.children, event_dim)
            if refined.data_ptr() != sub.data_ptr():
                patches.append((node.index, refined))
        if not patches:
            return tensor
        # Expand to the world shape induced by the first patch, then clone once.
        world_dims = patches[0][1].shape[: patches[0][1].ndim - event_dim]
        result = _clone(tensor.expand(world_dims + tuple(tensor.shape))) if tensor.ndim == event_dim else _clone(tensor)
        for index, patched in patches:
            result[index] = patched
        return result

    def _resolve_slice_sites(self) -> None:
        """Resolve each hooked site's slice tree (heads, then positions) once, after probe.

        For every site: resolve head geometry from ``split_heads`` + the registry,
        resolve token positions from ``split_positions``, and assemble the
        whole → head → position tree consumed by :meth:`_sample_tree`.  A site with
        neither head splitting nor positions gets no tree entry (whole-matrix site
        only), so behaviour is unchanged when neither is requested.

        :raises ValueError: If a ``split_heads``/``split_positions`` key matches no
            hooked site; if head geometry's width mismatches the activation; or if a
            position index is out of range or collides with another.
        """
        by_path = {p: m for p, m in self._model.named_modules() if p}
        seen_head_keys: set[str] = set()
        seen_pos_keys: set[str] = set()
        for site_name, module in self._sites:
            module_path, hook_type = _parse_site(site_name)
            key = (id(module), hook_type)
            base = f"{module_path}:{hook_type}"

            head_leaves = self._resolve_head_leaves(base, module_path, hook_type, by_path, key, seen_head_keys)

            pos_override = self._split_positions.get(base, _MISSING)
            if pos_override is not _MISSING:
                seen_pos_keys.add(base)
            positions = self._resolve_positions(base, pos_override, key) if pos_override is not _MISSING else []

            tree = self._build_slice_tree(base, head_leaves, positions)
            if tree:
                self._slice_tree[key] = tree

        # A key that matched no hooked site is almost always a typo; surface it
        # rather than silently splitting nothing.
        for label, seen, given in (
            ("split_heads", seen_head_keys, self._split_heads),
            ("split_positions", seen_pos_keys, self._split_positions),
        ):
            unmatched = set(given) - seen
            if unmatched:
                raise ValueError(
                    f"{label} key(s) {sorted(unmatched)} match no hooked site. Keys must be "
                    f"full site names (e.g. 'transformer.h.0.attn.c_proj:in') among the hooked "
                    f"input_sites/output_sites. Hooked sites: "
                    f"{sorted(f'{_parse_site(n)[0]}:{_parse_site(n)[1]}' for n, _ in self._sites)}."
                )

    def _resolve_head_leaves(
        self,
        base: str,
        module_path: str,
        hook_type: str,
        by_path: dict[str, nn.Module],
        key: tuple[int, str],
        seen_head_keys: set[str],
    ) -> list[tuple[str, slice]] | None:
        """Resolve a site's head sites, or ``None`` when it is whole-matrix only.

        Consults ``split_heads`` then the architecture registry; validates the
        resolved geometry against the probe-captured width and checks the head
        slices do not overlap.

        :returns: ``(head_site_name, column_slice)`` pairs, or ``None`` if the
            site is not head-split (disabled, or not head-separable).
        """
        override = self._split_heads.get(base, _MISSING)
        if override is not _MISSING:
            seen_head_keys.add(base)
        if override is None:
            return None  # explicitly disabled → whole-matrix site only

        def _default_spec() -> HeadSpec | None:
            if "." in module_path:
                parent_path, proj_name = module_path.rsplit(".", 1)
                parent = by_path.get(parent_path)
            else:
                proj_name, parent = module_path, self._model
            return resolve_head_spec(parent, proj_name, hook_type) if parent is not None else None

        explicit = override is not _MISSING
        spec, subset = resolve_head_override(override, _default_spec)

        if spec is None:
            if explicit:
                raise ValueError(
                    f"split_heads key '{base}' does not resolve to a head-separable site (no "
                    f"registered geometry for '{module_path}' on the '{hook_type}' side, and no "
                    f"explicit HeadSpec was given). This usually means the wrong side was named "
                    f"-- e.g. an output projection is often separable on ':in', not ':out'."
                )
            return None

        width = self._width_cache.get(key)
        if width is not None and spec.width != width:
            raise ValueError(
                f"Head geometry for site '{base}' expects last-dim width {spec.width} "
                f"(n_heads={spec.n_heads} x head_dim={spec.head_dim}"
                f"{' x 3 for qkv' if spec.layout == 'qkv' else ''}), but the activation's "
                f"last dimension is {width}. This site is likely not head-separable on "
                f"this hook side (e.g. an output-projection ':out' rather than ':in'), or "
                f"the registered/explicit geometry is wrong."
            )
        sites = spec.column_sites(base, heads=subset)
        if not sites and explicit:
            requested = sorted(subset) if subset is not None else "all"
            raise ValueError(
                f"split_heads override for '{base}' requested head indices {requested}, but "
                f"the site has {spec.n_heads} heads (valid indices: 0..{spec.n_heads - 1}); no "
                "head sites were produced."
            )
        # _sample_tree reads every head from the parent tensor and writes all
        # patches into a single clone, so overlapping slices would silently
        # clobber an earlier patch with a later one.
        ordered = sorted(sites, key=lambda s: s[1].start)
        for (_, a), (_, b) in zip(ordered, ordered[1:]):
            if a.stop > b.start:
                raise ValueError(
                    f"Head geometry for site '{base}' produced overlapping slices "
                    f"{a} and {b}. Check the registered or explicit HeadSpec."
                )
        return sites

    def _resolve_positions(self, base: str, pos_spec: object, key: tuple[int, str]) -> list[tuple[object, int]]:
        """Normalise a ``split_positions`` entry to ``(name_tag, token_index)`` pairs.

        Accepts a list of token indices (each named ``:pos{i}``) or a
        ``{label: index}`` dict (named ``:pos{label}``).  Negative indices are
        resolved against the probe-captured token-axis length; the name keeps the
        index/label as written.

        :raises ValueError: On a bad type, a label containing ``':'``, an index out
            of range, two entries resolving to the same token, or an unknown token
            length (activation rank < 2 or probe miss).
        """
        if pos_spec is None:
            return []
        if isinstance(pos_spec, dict):
            items: list[tuple[object, object]] = list(pos_spec.items())
        elif isinstance(pos_spec, (list, tuple, set)):
            items = [(p, p) for p in pos_spec]
        else:
            raise ValueError(
                f"split_positions[{base!r}] must be a list of token indices or a "
                f"{{label: index}} dict, got {type(pos_spec).__name__}."
            )
        seq_len = self._seqlen_cache.get(key)
        if seq_len is None:
            raise ValueError(
                f"Cannot position-split site '{base}': its token-axis length was not captured "
                f"(activation rank < 2, or the FakeTensor probe did not reach it). Position "
                f"splitting slices the token axis at dim -2."
            )
        resolved: list[tuple[object, int]] = []
        by_index: dict[int, object] = {}
        for tag, idx in items:
            if isinstance(tag, str) and ":" in tag:
                raise ValueError(f"split_positions label {tag!r} for site '{base}' may not contain ':'.")
            if not isinstance(idx, int) or isinstance(idx, bool):
                raise ValueError(f"split_positions index {idx!r} for site '{base}' must be an int.")
            if not -seq_len <= idx < seq_len:
                raise ValueError(
                    f"split_positions index {idx} for site '{base}' is out of range for a token "
                    f"axis of length {seq_len} (valid: -{seq_len}..{seq_len - 1})."
                )
            norm = idx % seq_len
            if norm in by_index:
                raise ValueError(
                    f"split_positions entries {by_index[norm]!r} and {tag!r} for site '{base}' "
                    f"both resolve to token index {norm}; their slices would overlap."
                )
            by_index[norm] = tag
            resolved.append((tag, norm))
        return resolved

    @staticmethod
    def _build_slice_tree(
        base: str, head_leaves: list[tuple[str, slice]] | None, positions: list[tuple[object, int]]
    ) -> tuple[_SliceSite, ...]:
        """Assemble a site's slice tree from resolved head leaves and positions.

        Positions subdivide the finest head granularity present: each head when
        the site is head-split, else the whole matrix.  A position site keeps a
        size-1 token axis and the full feature axis of its parent.
        """

        def _pos_children(prefix: str) -> tuple[_SliceSite, ...]:
            return tuple(
                _SliceSite(f"{prefix}:pos{tag}", (Ellipsis, slice(i, i + 1), slice(None))) for tag, i in positions
            )

        if head_leaves is not None:
            return tuple(_SliceSite(name, (Ellipsis, cols), _pos_children(name)) for name, cols in head_leaves)
        if positions:
            return _pos_children(base)
        return ()

    def remove_hooks(self) -> None:
        """Remove all forward hooks this wrapper installed.

        Safe when none are installed; needed to clean up after ``remove=False``.
        """
        for h in self._handles:
            h.remove()
        self._handles = []

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Run the wrapped model with sample sites installed for this call.

        :param args: Positional arguments forwarded to the wrapped model.
        :param kwargs: Keyword arguments forwarded to the wrapped model.
        :returns: Whatever the wrapped model returns.
        """
        cache = self._hook_cache
        # Fresh forward pass: no site has fired yet.  A site that fires twice
        # before the next reset is a reused module (see _install_hooks).
        self._fired_names = set()

        # On first call, run a FakeTensor probe to populate the cache and
        # determine true forward-pass execution order.  Probe hooks do not call
        # pyro.sample, so counterfactual handlers have nothing to intercept —
        # activation shapes remain at their original ndim regardless of context.
        # (With no sites there is nothing to probe; skip the fake forward, which
        # would otherwise re-run every call since cache never fills.)
        if self._sites and not cache:
            probe_handles = []
            firing_order: dict[tuple[int, str], int] = {}
            counter = [0]

            for site_name, module in self._sites:
                mod_id = id(module)
                _, hook_type = _parse_site(site_name)
                key = (mod_id, hook_type)

                if hook_type == "in":

                    def _probe_pre(
                        _module: nn.Module,
                        probe_args: tuple,
                        probe_kwargs: dict,
                        key: tuple = key,
                        site_name: str = site_name,
                    ) -> None:
                        if key not in cache:
                            try:
                                extract_fn, reconstruct_fn = _infer_input_io(site_name, probe_args, probe_kwargs)
                            except UnsupportedOutputTypeError:
                                # No hookable tensor here; leave uncached so the
                                # completeness check warns and the real hook raises.
                                pass
                            else:
                                activation = extract_fn(probe_args, probe_kwargs)
                                cache[key] = (extract_fn, reconstruct_fn, activation.ndim)
                                self._width_cache[key] = activation.shape[-1]
                                if activation.ndim >= 2:
                                    self._seqlen_cache[key] = activation.shape[-2]
                        if key not in firing_order:
                            firing_order[key] = counter[0]
                            counter[0] += 1

                    probe_handles.append(module.register_forward_pre_hook(_probe_pre, with_kwargs=True))

                else:

                    def _probe_post(
                        _module: nn.Module,
                        _inputs: Any,
                        out: Any,
                        key: tuple = key,
                        site_name: str = site_name,
                    ) -> None:
                        if key not in cache:
                            extract_fn, reconstruct_fn = _infer_output_io(site_name, out)
                            activation = extract_fn(out)
                            cache[key] = (extract_fn, reconstruct_fn, activation.ndim)
                            self._width_cache[key] = activation.shape[-1]
                            if activation.ndim >= 2:
                                self._seqlen_cache[key] = activation.shape[-2]
                        if key not in firing_order:
                            firing_order[key] = counter[0]
                            counter[0] += 1

                    probe_handles.append(module.register_forward_hook(_probe_post))

            probe_error: Exception | None = None
            try:
                # FakeTensorMode runs the forward pass without real computation
                # or memory allocation.  allow_non_fake_inputs=True lets us pass
                # the caller's real tensors directly.
                with FakeTensorMode(allow_non_fake_inputs=True):
                    self._model(*args, **kwargs)
            except Exception as exc:  # noqa: BLE001
                # Fake-unsafe ops (.item(), .tolist(), data-dependent control flow,
                # some custom kernels) raise a wide, unenumerable set of exception
                # types under FakeTensorMode.  We cannot narrow this usefully; the
                # completeness check below is what turns a swallowed failure into a
                # visible warning.
                probe_error = exc
            finally:
                for h in probe_handles:
                    h.remove()

            # Reorder _sites into true forward-pass execution order so that
            # site_names reflects the order activations are actually produced.
            self._sites.sort(key=lambda s: firing_order.get((id(s[1]), _parse_site(s[0])[1]), float("inf")))

            # If the probe did not capture every site, event_dim will be inferred
            # lazily in the real hook from the live activation.  That is fine for the
            # first site, but for a downstream site under an active counterfactual the
            # real activation is already world-expanded, so the lazily inferred
            # event_dim is too large and silently corrupts the world axis — the exact
            # failure the probe exists to prevent.  Warn instead of hiding it.
            missing = [name for name, module in self._sites if (id(module), _parse_site(name)[1]) not in cache]
            if missing:
                detail = (
                    f" (probe raised {type(probe_error).__name__}: {probe_error})" if probe_error is not None else ""
                )
                warnings.warn(
                    f"FakeTensor probe did not capture event_dim for site(s) {missing}"
                    f"{detail}. Falling back to lazy event_dim inference; results may "
                    "be incorrect for a downstream site under a counterfactual handler.",
                    RuntimeWarning,
                    stacklevel=2,
                )

            # Resolve the per-site slice tree (heads, then positions) now that
            # widths, token lengths and firing order are known; runs once, on the
            # same first call as the probe.
            self._resolve_slice_sites()

        # Install only when not already present: first call, or after removal.
        if not self._handles:
            self._install_hooks()

        try:
            return self._model(*args, **kwargs)
        finally:
            if self._remove:
                self.remove_hooks()
            # Scope the reuse guard to exactly this forward pass.  With
            # remove=False the hooks stay live, so a later direct submodule
            # call (bypassing this wrapper) must not see this pass's fired names.
            self._fired_names = set()


def _resolve_sites(
    model: nn.Module,
    *,
    input_sites: list[str],
    output_sites: list[str],
) -> list[tuple[str, nn.Module]]:
    """Map module path lists to ``(site_name, module)`` pairs.

    ``input_sites`` entries get a ``:in`` suffix; ``output_sites`` entries get
    a ``:out`` suffix.  Input entries are listed before output entries; the
    FakeTensor probe in :class:`HookedModel` will reorder them into true
    forward-pass execution order on first call.

    :param model: The module whose submodules are resolved.
    :param input_sites: Module paths to hook as pre-hooks (module inputs).
    :param output_sites: Module paths to hook as post-hooks (module outputs).
    :returns: ``(site_name, module)`` pairs.
    :raises KeyError: If any module path does not match a submodule.
    :raises ValueError: If ``input_sites`` or ``output_sites`` contains a
        duplicate path (it would emit a colliding sample-site name).
    """
    for lst, label in [(input_sites, "input_sites"), (output_sites, "output_sites")]:
        duplicates = {name for name in lst if lst.count(name) > 1}
        if duplicates:
            raise ValueError(f"Duplicate path(s) {sorted(duplicates)} in '{label}'; each path must be unique.")
    by_path = {path: m for path, m in model.named_modules() if path}
    resolved = []
    for module_path in input_sites:
        if module_path not in by_path:
            raise KeyError(f"No submodule found at path '{module_path}'. Available paths: {sorted(by_path)}")
        resolved.append((f"{module_path}:in", by_path[module_path]))
    for module_path in output_sites:
        if module_path not in by_path:
            raise KeyError(f"No submodule found at path '{module_path}'. Available paths: {sorted(by_path)}")
        resolved.append((f"{module_path}:out", by_path[module_path]))
    return resolved


def as_pyro_model(
    model: nn.Module,
    *,
    input_sites: list[str] | None = None,
    output_sites: list[str] | None = None,
    remove: bool = True,
    split_heads: Mapping[str, list[int] | HeadSpec | tuple[HeadSpec, list[int]] | None] | None = None,
    split_positions: Mapping[str, list[int] | dict[str, int] | None] | None = None,
) -> HookedModel:
    """Wrap ``model`` so each named site emits a ``pyro.sample`` call.

    Paths in ``output_sites`` are hooked post-forward and named ``<path>:out``;
    paths in ``input_sites`` are hooked pre-forward and named ``<path>:in``.  Pass
    those full names to ``do(actions=...)`` and read them from ``poutine.trace()``.

    A hooked activation is sliced along up to two trailing axes, composing
    whole → head → position; each level refines the previous, and patching a finer
    level never requires patching a coarser one.  Keys matching no hooked site,
    out-of-range indices, and two indices resolving to the same token are validated
    on the first forward pass.  See ``docs/source/sliced_interventions.ipynb`` for
    the full walkthrough.

    * ``<site>`` — always emitted; aliases the activation at no cost when unpatched.
    * ``<site>:head{h}`` (``:head{h}:{q,k,v}`` for fused qkv) — when head-split; on
      by default for head-separable sites, controlled by ``split_heads``.
    * ``<site>:pos{p}`` / ``<site>:head{h}:pos{p}`` — only when ``split_positions``
      names the site; slices the token axis (dim ``-2``) one slot wide.

    Example::

        pm = as_pyro_model(model, input_sites=["blocks.0.attn.c_proj"])
        with do(actions={"blocks.0.attn.c_proj:in:head2": torch.zeros(2, 5, 8)}):
            patched = pm(x)  # head 2 ablated, other heads and downstream intact

    :param model: Module to wrap.
    :param input_sites: Module paths to expose as pre-hook (input) sites.
    :param output_sites: Module paths to expose as post-hook (output) sites.
    :param remove: If ``True`` (default) remove hooks after each call; if
        ``False`` keep them until :meth:`HookedModel.remove_hooks`.
    :param split_heads: Head-split control, keyed by full site name.  Per site:
        absent = registry geometry, all heads; ``None`` = whole site only; a list
        of indices = keep those heads; a :class:`~hydra.utils.heads.HeadSpec` =
        explicit geometry for an unregistered architecture; ``(HeadSpec, [i, ...])``
        = both.
    :param split_positions: Token-position control, keyed by full site name.  Per
        site: a list of indices (named ``:pos{i}``) or a ``{label: index}`` dict
        (named ``:pos{label}``); negative indices count from the end.  Subdivides
        each head site, or the whole site when not head-split.
    :returns: A :class:`HookedModel` wrapping ``model``.
    :raises KeyError: If a module path matches no submodule.
    :raises ValueError: If ``input_sites`` or ``output_sites`` has a duplicate path.
    """
    resolved = _resolve_sites(
        model,
        input_sites=input_sites or [],
        output_sites=output_sites or [],
    )
    return HookedModel(model, resolved, remove=remove, split_heads=split_heads, split_positions=split_positions)

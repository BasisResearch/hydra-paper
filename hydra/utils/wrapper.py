"""Pyro/ChiRho wrapper for PyTorch modules.

The wrapper registers forward hooks on named submodules. Each hook emits a
``pyro.sample`` site on every forward pass, so ChiRho and Pyro effect handlers
active at call time can intercept it.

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
A path in ``output_sites`` hooks the module output and gets the site name
``<path>:out``. A path in ``input_sites`` hooks the module input and gets
``<path>:in``. For example, ``input_sites=["transformer.h.3.attn.c_proj"]``
emits the site ``"transformer.h.3.attn.c_proj:in"``. Use these full names in
``do(actions={...})`` and ``poutine.trace()``.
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
    """Clone ``tensor``. Tests patch this function to count allocations."""
    return tensor.clone()


# Marks a site with no split_heads entry, which means "use the registry".
# An explicit None entry turns head splitting off for the site.
_MISSING = object()


@dataclasses.dataclass(frozen=True)
class _SliceSite:
    """A named slice of a hooked activation along a trailing axis.

    A head site slices the feature axis with ``index = (Ellipsis, col_slice)``.
    A position site slices one token from the token axis and keeps all features,
    with ``index = (Ellipsis, slice(p, p + 1), slice(None))``. ``children`` holds
    finer sites inside this slice, such as the position sites under a head site.
    The index counts axes from the right, so it still works after
    ``BatchedWorldCounterfactual`` prepends world dims on the left.
    """

    name: str
    index: tuple
    children: tuple[_SliceSite, ...] = ()


class UnsupportedOutputTypeError(TypeError):
    """A hooked module has an activation type the wrapper cannot handle.

    A module in ``output_sites`` must return a ``torch.Tensor`` or a
    ``tuple[torch.Tensor, ...]``. A module in ``input_sites`` must receive a
    ``torch.Tensor`` as its primary input, positionally or by keyword. To fix it,
    remove the module from ``input_sites`` or ``output_sites``.
    """


class UnsupportedModuleReuseError(RuntimeError):
    """A hooked module ran more than once in one forward pass.

    A weight-tied module object or a block called in a loop emits the same
    ``pyro.sample`` site name twice. ``poutine.trace`` fails on this with an
    unclear error, and ``do()`` does not detect it at all. To fix it, remove the
    module from ``output_sites`` or ``input_sites``.
    """


def _parse_site(name: str) -> tuple[str, str]:
    """Split a site name into ``(module_path, hook_type)``.

    A name without a suffix means ``"out"``::

        "layer_a"      -> ("layer_a", "out")
        "layer_a:out"  -> ("layer_a", "out")
        "layer_a:in"   -> ("layer_a", "in")

    :param name: Site name, e.g. ``"transformer.h.3.attn.c_proj:in"``.
    :returns: ``(module_path, hook_type)``, with ``hook_type`` equal to ``"in"``
        or ``"out"``.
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

    ``extract_fn(out)`` returns the primary activation tensor.
    ``reconstruct_fn(out, new_tensor)`` returns a copy of the output with
    ``new_tensor`` as the primary tensor. It keeps the other tuple entries, such
    as KV-cache tensors.

    :param path: Site name for error messages.
    :param output: One forward-pass output of the module.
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

    The primary tensor is ``args[0]`` if it is a tensor. Otherwise it is the first
    tensor-valued keyword argument, as in HuggingFace blocks called with
    ``block(hidden_states=..., attention_mask=...)``. The other arguments pass
    through unchanged.

    ``extract_fn(args, kwargs)`` returns the primary tensor.
    ``reconstruct_fn(args, kwargs, v)`` returns ``(new_args, new_kwargs)`` with
    ``v`` as the primary tensor.

    :param path: Site name for error messages.
    :param args: Positional arguments the pre-hook received.
    :param kwargs: Keyword arguments the pre-hook received.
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
    """An ``nn.Module`` wrapped so its hooked activations become Pyro sample sites.

    Each site samples from ``dist.Delta(activation, event_dim=n)``. The sample
    has zero log-prob, and ChiRho effect handlers can intercept it. Build one
    with :func:`as_pyro_model`.

    With ``remove=True`` (the default) each call installs the hooks and removes
    them in a ``finally``. With ``remove=False`` the hooks stay on the model, and
    every forward pass fires the sites until :meth:`remove_hooks`.

    The first call runs a FakeTensor probe. The probe sorts the sites into
    execution order and caches each site's ``event_dim``. The cached
    ``event_dim`` stops ``BatchedWorldCounterfactual`` from adding extra world
    axes.

    A ``do()`` value enters the autograd graph. A replacement connected to the
    graph passes gradients through the intervention. A detached replacement
    blocks gradients to upstream parameters.

    ``split_heads`` and ``split_positions`` add ``<site>:head{h}`` and
    ``<site>:pos{p}`` sites, as :func:`as_pyro_model` describes.

    :param model: Module to wrap.
    :param sites: ``(site_name, module)`` pairs in any order, since the probe
        sorts them. A ``:in`` name installs a pre-hook and a ``:out`` name a
        post-hook.
    :param remove: If ``True``, remove the hooks after each call. If ``False``,
        keep them until :meth:`remove_hooks`.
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
        # Keyed by (id(module), hook_type), with hook_type "in" or "out". Holds
        # (extract_fn, reconstruct_fn, event_dim). The probe fills it on the first
        # call. The probe records event_dim before any counterfactual handler adds
        # world dims, so BatchedWorldCounterfactual reuses the existing world axis.
        self._hook_cache: dict[tuple[int, str], tuple[Callable, Callable, int]] = {}
        self._handles: list[Any] = []
        # Site names fired in the current pass. A repeat means a reused module.
        self._fired_names: set[str] = set()
        # Keyed by full site name, e.g. "transformer.h.3.attn.c_proj:in".
        # No entry means all heads from the registry. None means the whole site
        # only. A list[int] keeps those heads. A HeadSpec gives the head count and
        # width explicitly, and (HeadSpec, list[int]) also picks heads.
        self._split_heads = dict(split_heads or {})
        # Keyed by full site name. No entry means no position sites. A list[int]
        # names each site ":pos{i}", and negative indices count from the end. A
        # {label: index} dict names each site ":pos{label}". Position sites split
        # each head site, or the whole site if it has no head sites.
        self._split_positions = dict(split_positions or {})
        # Last-dim width per site from the probe. Used to check the head count and width.
        self._width_cache: dict[tuple[int, str], int] = {}
        # Token-axis (dim -2) length per site from the probe. Used to check and
        # normalise position indices.
        self._seqlen_cache: dict[tuple[int, str], int] = {}
        # Keyed like _hook_cache. Holds the site's head sites, each with its
        # position sites (see _SliceSite). No entry means the whole site only.
        self._slice_tree: dict[tuple[int, str], tuple[_SliceSite, ...]] = {}

    @property
    def site_names(self) -> list[str]:
        """Site names, in the order their hooks fire once the first call has run."""
        return [name for name, _ in self._sites]

    def _guard_reuse(self, site_name: str, source: str) -> None:
        """Raise if ``site_name`` already fired in this pass.

        Pyro rejects a duplicate site name only under a trace. Under ``do()`` or a
        counterfactual handler it intervenes on every firing without an error.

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
        """Sample the whole site and its slice sites, and rebuild the payload if any changed.

        With no intervention ``dist.Delta.rsample()`` returns ``activation``
        itself. The hook compares data pointers and returns ``None`` to leave the
        module input or output as it was.

        :param site_name: The whole-site name.
        :param key: ``(id(module), hook_type)``.
        :param activation: The primary tensor.
        :param event_dim: Cached activation rank.
        :param rebuild: Turns a replacement tensor into the hook's return value.
        :returns: ``rebuild(result)`` if any site changed, else ``None``.
        """
        full = pyro.sample(site_name, dist.Delta(activation, event_dim=event_dim))
        result = self._sample_tree(full, self._slice_tree.get(key, ()), event_dim)
        if result.data_ptr() != activation.data_ptr():
            return rebuild(result)
        return None

    def _install_hooks(self) -> None:
        """Register a forward hook on each site module and keep the handles."""
        cache = self._hook_cache

        for site_name, module in self._sites:
            _, hook_type = _parse_site(site_name)
            key = (id(module), hook_type)

            if hook_type == "in":

                def _hook_pre(_module, args, kwargs, site_name=site_name, key=key):
                    self._guard_reuse(site_name, "input_sites")
                    # The probe may have missed this module, e.g. if the model raised.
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
        """Sample each slice site of ``tensor`` and write the changed slices into one clone.

        ``tensor`` is the parent activation after its own sample, so an
        intervention on the parent applies before any slice site. Each node
        samples its slice of ``tensor``, then recurses into its ``children``.
        ``_emit`` passes the head sites over the whole activation, and each head
        site recurses into its position sites.

        The single clone is safe only because sibling slices never overlap. Heads
        split the feature axis, and positions pick distinct tokens.

        :param tensor: The parent activation. It is a view unless an intervention
            replaced it.
        :param nodes: The slice sites to sample from ``tensor``.
        :param event_dim: Cached activation rank. Slicing keeps the rank, because
            a position site keeps a size-1 token axis.
        :returns: ``tensor`` itself, or a new tensor with the changed slices written in.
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
        # Expand to the world shape of the first patch, then clone once.
        world_dims = patches[0][1].shape[: patches[0][1].ndim - event_dim]
        result = _clone(tensor.expand(world_dims + tuple(tensor.shape))) if tensor.ndim == event_dim else _clone(tensor)
        for index, patched in patches:
            result[index] = patched
        return result

    def _resolve_slice_sites(self) -> None:
        """Build each hooked site's head and position sites once, after the probe.

        Head sites come from ``split_heads`` and the registry. Position sites come
        from ``split_positions``. A site with neither gets no entry and emits only
        the whole site.

        :raises ValueError: If a ``split_heads`` or ``split_positions`` key matches
            no hooked site. Also if the head count and width do not match the
            activation, or if a position index is out of range or repeats another.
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

        # A key that matches no hooked site is usually a typo.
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
        """Return a site's head sites, or ``None`` if the site has none.

        The head count and width come from ``split_heads``, else from the
        architecture registry. This method checks them against the width the probe
        recorded, and checks that no two head slices overlap.

        :returns: ``(head_site_name, column_slice)`` pairs, or ``None`` if head
            splitting is off or the site has no head structure.
        """
        override = self._split_heads.get(base, _MISSING)
        if override is not _MISSING:
            seen_head_keys.add(base)
        if override is None:
            return None  # head splitting turned off for this site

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
                    f"explicit HeadSpec was given). This usually means the wrong side was named: "
                    f"an output projection is often separable on ':in' rather than ':out'."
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
        # _sample_tree writes all head patches into one clone, so a later patch
        # would overwrite an earlier one where slices overlap.
        ordered = sorted(sites, key=lambda s: s[1].start)
        for (_, a), (_, b) in zip(ordered, ordered[1:]):
            if a.stop > b.start:
                raise ValueError(
                    f"Head geometry for site '{base}' produced overlapping slices "
                    f"{a} and {b}. Check the registered or explicit HeadSpec."
                )
        return sites

    def _resolve_positions(self, base: str, pos_spec: object, key: tuple[int, str]) -> list[tuple[object, int]]:
        """Turn a ``split_positions`` entry into ``(name_tag, token_index)`` pairs.

        The entry is a list of token indices, named ``:pos{i}``, or a
        ``{label: index}`` dict, named ``:pos{label}``. The token length from the
        probe turns a negative index into a positive one. The site name keeps the
        index or label as the caller wrote it, so ``[-1]`` gives ``:pos-1``.

        :raises ValueError: If the entry has the wrong type, a label contains
            ``':'``, an index is out of range, or two entries give the same token.
            Also if the token length is unknown, because the activation has rank
            below 2 or the probe missed the site.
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
        """Build a site's slice sites from its head sites and positions.

        Position sites go under each head site, or under the whole site if it has
        no head sites. A position site keeps a size-1 token axis and all of its
        parent's features.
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

        Call it to clean up after ``remove=False``. It does nothing if no hooks are
        installed.
        """
        for h in self._handles:
            h.remove()
        self._handles = []

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Run the wrapped model with its sample sites active.

        :param args: Positional arguments for the wrapped model.
        :param kwargs: Keyword arguments for the wrapped model.
        :returns: The wrapped model's output.
        """
        cache = self._hook_cache
        self._fired_names = set()

        # The first call runs a FakeTensor probe to fill the cache and record the
        # order the sites fire in. Probe hooks do not call pyro.sample, so no
        # counterfactual handler can add world dims to the shapes they record.
        # With no sites the cache never fills, so the check on self._sites stops
        # the probe from running on every call.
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
                                # Leave the site out of the cache. The check after
                                # the probe then warns, and the real hook raises.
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
                # FakeTensorMode runs the forward pass without computing values or
                # allocating memory. allow_non_fake_inputs=True accepts the caller's
                # real tensors.
                with FakeTensorMode(allow_non_fake_inputs=True):
                    self._model(*args, **kwargs)
            except Exception as exc:  # noqa: BLE001
                # Ops such as .item(), .tolist(), data-dependent control flow and
                # some custom kernels raise many exception types under
                # FakeTensorMode. The check for missing sites below reports the
                # failure as a warning.
                probe_error = exc
            finally:
                for h in probe_handles:
                    h.remove()

            # Sort _sites into the order the hooks fired.
            self._sites.sort(key=lambda s: firing_order.get((id(s[1]), _parse_site(s[0])[1]), float("inf")))

            # For a site the probe missed, the real hook reads event_dim from the
            # live activation. Under a counterfactual handler a downstream
            # activation already has world dims, so that event_dim is too large and
            # breaks the world axis. The wrapper warns about these sites.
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

            # Head and position sites need the widths and token lengths from the probe.
            self._resolve_slice_sites()

        # Install hooks on the first call, or after they were removed.
        if not self._handles:
            self._install_hooks()

        try:
            return self._model(*args, **kwargs)
        finally:
            if self._remove:
                self.remove_hooks()
            # With remove=False the hooks stay on the model. A later direct
            # submodule call must not see the names fired in this pass.
            self._fired_names = set()


def _resolve_sites(
    model: nn.Module,
    *,
    input_sites: list[str],
    output_sites: list[str],
) -> list[tuple[str, nn.Module]]:
    """Map module paths to ``(site_name, module)`` pairs.

    Paths in ``input_sites`` get a ``:in`` suffix and paths in ``output_sites``
    a ``:out`` suffix. The input sites come first. The probe in
    :class:`HookedModel` sorts them into execution order on the first call.

    :param model: The module that owns the submodules.
    :param input_sites: Module paths whose inputs to hook.
    :param output_sites: Module paths whose outputs to hook.
    :returns: ``(site_name, module)`` pairs.
    :raises KeyError: If a module path matches no submodule.
    :raises ValueError: If ``input_sites`` or ``output_sites`` repeats a path.
        A repeated path would emit the same site name twice.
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
    """Wrap ``model`` so each hooked module emits a ``pyro.sample`` site.

    A path in ``output_sites`` hooks the module output and names the site
    ``<path>:out``. A path in ``input_sites`` hooks the module input and names it
    ``<path>:in``. Pass these full names to ``do(actions=...)`` and read them from
    ``poutine.trace()``.

    Each hooked activation can also emit sites for single heads and single
    tokens. Each level is a slice of the one above it, and an intervention on a
    head or token site needs none on the whole site. For the site
    ``transformer.h.3.attn.c_proj:in`` the names are:

    * ``transformer.h.3.attn.c_proj:in``, the whole activation. It is always
      emitted and costs nothing when no handler changes it.
    * ``transformer.h.3.attn.c_proj:in:head5``, one head's columns. A fused qkv
      site emits ``:head{h}:q``, ``:head{h}:k`` and ``:head{h}:v``. Head sites
      appear by default for sites in the head registry, and ``split_heads``
      controls them.
    * ``transformer.h.3.attn.c_proj:in:pos{p}`` and
      ``transformer.h.3.attn.c_proj:in:head5:pos{p}``, one token along dim
      ``-2``. They appear only for sites named in ``split_positions``.

    The first forward pass rejects keys that match no hooked site, out-of-range
    indices, and two indices that give the same token.
    ``docs/source/sliced_interventions.ipynb`` walks through an example.

    Example::

        pm = as_pyro_model(model, input_sites=["blocks.0.attn.c_proj"])
        with do(actions={"blocks.0.attn.c_proj:in:head2": torch.zeros(2, 5, 8)}):
            patched = pm(x)  # zeroes head 2 and leaves the other heads as they were

    :param model: Module to wrap.
    :param input_sites: Module paths whose inputs become ``:in`` sites.
    :param output_sites: Module paths whose outputs become ``:out`` sites.
    :param remove: If ``True`` (default), remove the hooks after each call. If
        ``False``, keep them until :meth:`HookedModel.remove_hooks`.
    :param split_heads: Head sites per full site name. With no entry a
        registered site gets all its heads. ``None`` emits the whole site only. A
        list of indices keeps those heads. A :class:`~hydra.utils.heads.HeadSpec`
        gives the head count and width for an unregistered architecture, and
        ``(HeadSpec, [i, ...])`` also picks heads.
    :param split_positions: Position sites per full site name. A list of indices
        names each site ``:pos{i}``, and a ``{label: index}`` dict names it
        ``:pos{label}``. Negative indices count from the end. Position sites split
        each head site, or the whole site if it has no head sites.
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

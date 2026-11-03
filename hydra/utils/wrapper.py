# HUMAN-REFACTORED-AND-APPROVED rfl-urbaniak ae51d52a: future changes need to be made in small steps, and each needs to be approved by a human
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

from hydra.utils.heads import HeadSpec, position_entries, resolve_head_sites, resolve_head_spec

__all__ = [
    "as_pyro_model",
    "HookedModel",
    "UnsupportedOutputTypeError",
    "UnsupportedModuleReuseError",
]


@dataclasses.dataclass(frozen=True)
class _SliceSite:
    """A slice of a hooked activation that gets its own sample site.

    Slices nest. Take ``c_proj:in`` of shape ``(batch, seq, 768)``, with 12 heads
    of 64 features each:

    * ``c_proj:in`` is the whole activation, shape ``(batch, seq, 768)``.
    * ``c_proj:in:head2`` is head 2 at every token: columns 128 to 191, shape
      ``(batch, seq, 64)``.
    * ``c_proj:in:head2:pos4`` is head 2 at token 4 only, shape ``(batch, 1, 64)``.
      It is a slice of the head slice, so it is a child of the head site.

    The wrapper samples a parent before its children. An intervention on
    ``head2`` applies first, and one on ``head2:pos4`` then replaces that token
    only. With no head sites, position sites are children of the whole site:
    ``c_proj:in:pos4`` is every head at token 4.

    The head and position sites above as ``_SliceSite`` values::

        _SliceSite(
            "c_proj:in:head2",
            (..., slice(128, 192)),
            children=(_SliceSite("c_proj:in:head2:pos4", (..., slice(4, 5), slice(None))),),
        )
    """

    name: str
    # Indexes the parent tensor from the right, so world dims that a
    # counterfactual handler adds on the left do not shift it.
    index: tuple
    # Slice sites inside this one, indexed into this slice.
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
    """Return ``(extract_fn, reconstruct_fn)``, which an ``:out`` hook uses to read and patch ``output``.

    A module returns a tensor, or a tuple such as GPT-2 attention's
    ``(hidden_states, present_kv)``. The sample site holds the tensor, or the
    tuple's first entry.

    * ``extract_fn(output)`` returns that tensor.
    * ``reconstruct_fn(output, new)`` returns ``output`` with ``new`` in place of
      that tensor. The other tuple entries stay.

    :param path: Site name, for the error message.
    :param output: One output of the module.
    :raises UnsupportedOutputTypeError: If ``output`` is neither a tensor nor a
        tuple whose first entry is a tensor.
    """
    if isinstance(output, torch.Tensor):
        return (lambda o: o), (lambda _o, v: v)

    if isinstance(output, tuple) and output and isinstance(output[0], torch.Tensor):
        return (lambda o: o[0]), (lambda o, v: (v,) + o[1:])

    raise UnsupportedOutputTypeError(
        f"Site '{path}' (post-hook) returned unsupported output type "
        f"'{type(output).__name__}'. "
        "Supported types: torch.Tensor, tuple[torch.Tensor, ...]. "
        "Exclude this module from 'output_sites'."
    )


def _infer_input_io(path: str, inputs: tuple[tuple, dict]) -> tuple[Callable, Callable]:
    """Return ``(extract_fn, reconstruct_fn)``, which an ``:in`` hook uses to read and patch ``inputs``.

    ``inputs`` is the ``(args, kwargs)`` a module is called with. The sample
    site holds ``args[0]`` if it is a tensor, else the first tensor keyword
    argument, such as ``hidden_states`` in a HuggingFace block called as
    ``block(hidden_states=..., attention_mask=...)``.

    * ``extract_fn(inputs)`` returns that tensor.
    * ``reconstruct_fn(inputs, new)`` returns ``(args, kwargs)`` with ``new`` in
      place of that tensor. The other arguments stay.

    :param path: Site name, for the error message.
    :param inputs: The ``(args, kwargs)`` the pre-hook received.
    :raises UnsupportedOutputTypeError: If neither ``args[0]`` nor any keyword
        argument is a tensor.
    """
    args, kwargs = inputs
    if args and isinstance(args[0], torch.Tensor):
        return (lambda i: i[0][0]), (lambda i, v: ((v,) + i[0][1:], i[1]))

    for name, value in kwargs.items():
        if isinstance(value, torch.Tensor):
            return (
                (lambda i, _name=name: i[1][_name]),
                (lambda i, v, _name=name: (i[0], {**i[1], _name: v})),
            )

    raise UnsupportedOutputTypeError(
        f"Site '{path}' (pre-hook) received no tensor input to hook "
        f"(positional types {[type(a).__name__ for a in args]}, keyword keys {list(kwargs)}). "
        "The primary input must be a torch.Tensor passed positionally or by keyword."
    )


def _register_hook(module: nn.Module, hook_type: str, fn: Callable[[Any], Any]) -> Any:
    """Hook ``fn`` onto the input (``hook_type="in"``) or output (``"out"``) of ``module``.

    PyTorch's input and output hooks take different arguments. This helper
    gives both one form, so the wrapper writes each of its hooks once.

    ``fn`` takes one argument: ``(args, kwargs)`` for an input hook, the module
    output for an output hook. It returns a replacement of the same form, or
    ``None`` to keep the original.

    :returns: A handle. ``handle.remove()`` removes the hook.
    """
    if hook_type == "in":
        return module.register_forward_pre_hook(lambda _m, args, kwargs: fn((args, kwargs)), with_kwargs=True)
    return module.register_forward_hook(lambda _m, _inputs, out: fn(out))


class HookedModel:
    """A model whose chosen module inputs and outputs are Pyro sample sites, so ChiRho can intervene on them.

    Build one with :func:`as_pyro_model`. Calling it runs the model. During the
    call each hooked activation is sampled from ``dist.Delta(activation)``. With
    no handler the sample is the activation itself, and ``do()`` can replace
    it. The wrapper adds its hooks to the model at the start of each call and
    removes them at the end. Calling the model directly, without the wrapper,
    runs it unchanged and emits no sites.

    Each site can also have head and position sites; see :func:`as_pyro_model`.

    The first call also runs a probe: one pass of the model on fake tensors,
    which have shapes but no values. The probe records each site's shape and
    the order the sites run in. Counterfactual handlers need the recorded
    rank to place their world axis.

    A ``do()`` value takes part in autograd like any tensor. Gradients flow
    through a replacement computed from parameters and stop at a detached one.

    :param model: Module to wrap.
    :param sites: ``(site_name, module)`` pairs, in any order. A ``:in`` name
        hooks the module's input, a ``:out`` name its output.
    :param split_heads: Head sites per site; see :func:`as_pyro_model`.
    :param split_positions: Position sites per site; see :func:`as_pyro_model`.
    """

    def __init__(
        self,
        model: nn.Module,
        sites: list[tuple[str, nn.Module]],
        split_heads: Mapping[str, list[int] | HeadSpec | tuple[HeadSpec, list[int]] | None] | None = None,
        split_positions: Mapping[str, list[int] | dict[str, int] | None] | None = None,
    ) -> None:
        self._model = model
        self._sites = sites
        # Keyed by (id(module), hook_type), with hook_type "in" or "out". Holds
        # (extract_fn, reconstruct_fn, event_dim). The probe fills it on the first
        # call. The probe records event_dim before any counterfactual handler adds
        # world dims, so BatchedWorldCounterfactual reuses the existing world axis.
        self._hook_cache: dict[tuple[int, str], tuple[Callable, Callable, int]] = {}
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
        """Turn one hooked activation into sample sites, and return what the hook gives back to the model.

        This is where an activation becomes a Pyro site, and where ``do()`` can
        replace it. The method samples the whole site, then its head and position
        sites through :meth:`_sample_tree`.

        If no handler replaced anything, every sample is ``activation`` itself,
        and the method returns ``None``. PyTorch then keeps the module's input or
        output. If any site was replaced, the method returns
        ``rebuild(new_activation)``, the module's input or output with the new
        activation in it.

        :param site_name: Name of the whole site, e.g. ``"c_proj:in"``.
        :param key: ``(id(module), hook_type)``, which looks up the site's head
            and position sites.
        :param activation: The tensor the hook took from the module's input or output.
        :param event_dim: Rank of ``activation``, recorded by the probe.
        :param rebuild: Puts a new activation back into the module's input or output.
        """
        full = pyro.sample(site_name, dist.Delta(activation, event_dim=event_dim))
        result = self._sample_tree(full, self._slice_tree.get(key, ()), event_dim)
        if result.data_ptr() != activation.data_ptr():
            return rebuild(result)
        return None

    def _record_io(self, site_name: str, key: tuple[int, str], payload: Any) -> None:
        """Store what later passes need to know about a site, the first time the site fires.

        The probe calls this for every site. The real hook calls it only for a
        site the probe missed. It stores, under ``key``:

        * how to take the activation out of the module's input or output and put a
          new one back (``extract_fn``, ``reconstruct_fn``; see :func:`_infer_output_io`);
        * the activation's rank, which ``dist.Delta`` needs as ``event_dim``;
        * its last-dim width, to check head layouts against;
        * its token-axis length (dim -2), to check ``split_positions`` indices against.

        :param site_name: Name of the whole site, for the error message.
        :param key: ``(id(module), hook_type)``.
        :param payload: The module's ``(args, kwargs)`` for an input site, or its
            output for an output site.
        :raises UnsupportedOutputTypeError: If the payload has no tensor to hook.
        """
        infer = _infer_input_io if key[1] == "in" else _infer_output_io
        extract_fn, reconstruct_fn = infer(site_name, payload)
        activation = extract_fn(payload)
        self._hook_cache[key] = (extract_fn, reconstruct_fn, activation.ndim)
        if activation.ndim >= 1:
            self._width_cache[key] = activation.shape[-1]
        if activation.ndim >= 2:
            self._seqlen_cache[key] = activation.shape[-2]

    def _install_hooks(self) -> list[Any]:
        """Hook the module of every site, so the next forward pass emits the sample sites.

        :meth:`__call__` installs the hooks before it runs the model and removes
        them afterwards. When a site's module runs, its hook:

        1. raises :class:`UnsupportedModuleReuseError` if the site already fired
           in this pass (see :meth:`_guard_reuse`);
        2. gets the activation: for an ``:out`` site the module's output, or its
           first entry if the output is a tuple; for an ``:in`` site the module's
           first tensor argument;
        3. passes it to :meth:`_emit`, which emits the sample sites, and returns
           the result to PyTorch: ``None`` keeps the module's input or output,
           anything else replaces it.

        :returns: The hook handles, which :meth:`__call__` uses to remove the hooks.
        """
        handles = []
        for site_name, module in self._sites:
            key = (id(module), _parse_site(site_name)[1])

            # The defaults bind this iteration's site_name and key; a closure
            # would see only the last ones.
            def _hook(payload: Any, site_name: str = site_name, key: tuple[int, str] = key) -> Any:
                """Emit this site's samples when its module runs; see :meth:`_install_hooks`."""
                self._guard_reuse(site_name, "input_sites" if key[1] == "in" else "output_sites")
                # The probe may have missed this module, e.g. if the model raised.
                if key not in self._hook_cache:
                    self._record_io(site_name, key, payload)
                extract_fn, reconstruct_fn, event_dim = self._hook_cache[key]
                return self._emit(
                    site_name, key, extract_fn(payload), event_dim, lambda new: reconstruct_fn(payload, new)
                )

            handles.append(_register_hook(module, key[1], _hook))
        return handles

    def _sample_tree(self, tensor: torch.Tensor, nodes: tuple[_SliceSite, ...], event_dim: int) -> torch.Tensor:
        """Sample the head and position sites inside ``tensor``, and write any replaced slice back into it.

        To the model, an activation such as ``c_proj:in`` is one tensor of shape
        ``(batch, seq, 768)``. Heads and tokens are not objects in it: head 2 is
        only a convention that columns 128 to 191 belong together, and token 4
        is row 4 of the token axis. ChiRho has no notion of one site being part
        of another either. Each ``pyro.sample`` site is an independent tensor,
        and ``do()`` replaces the value of the one site it names.

        The wrapper imposes the part-of structure on top. It emits each head and
        each position as its own sample site, a slice of its parent tensor, so
        ``do()`` can target one head or one token. An intervention on
        ``c_proj:in:head2`` then returns a new tensor for that site only, and
        ``c_proj:in`` keeps its old value. The model reads ``c_proj:in``, so
        this method writes the new slice back into columns 128 to 191 of it.
        Without this write-back an intervention on a part would have no effect.

        The sites form a tree: the whole site at the root, its heads below it,
        each head's positions below that (see :class:`_SliceSite`). ``nodes`` are
        the children of ``tensor``. Each node samples its slice, then recurses
        into its own children, so a head is sampled before its positions.

        With no intervention every sample returns a view of ``tensor``, and
        ``tensor`` itself comes back. Otherwise the replaced slices go into one
        copy of ``tensor``. One copy is enough because sibling slices do not
        overlap.

        :param tensor: The parent activation, already sampled as its own site.
        :param nodes: The slice sites to sample from ``tensor``.
        :param event_dim: Rank of the activation. Every slice has the same rank,
            since a position slice keeps its token axis at size 1.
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
        # A replaced slice can carry world dims the parent lacks. Expand the
        # parent to them before copying.
        world_dims = patches[0][1].shape[: patches[0][1].ndim - event_dim]
        result = (tensor.expand(world_dims + tuple(tensor.shape)) if tensor.ndim == event_dim else tensor).clone()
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
        bases = set()
        for site_name, module in self._sites:
            module_path, hook_type = _parse_site(site_name)
            key = (id(module), hook_type)
            base = f"{module_path}:{hook_type}"
            bases.add(base)

            head_leaves = self._resolve_head_leaves(base, module_path, hook_type, by_path, key)
            positions = (
                self._resolve_positions(base, self._split_positions[base], key) if base in self._split_positions else []
            )

            tree = self._build_slice_tree(base, head_leaves, positions)
            if tree:
                self._slice_tree[key] = tree

        # A key that matches no hooked site is usually a typo.
        for label, given in (("split_heads", self._split_heads), ("split_positions", self._split_positions)):
            unmatched = set(given) - bases
            if unmatched:
                raise ValueError(
                    f"{label} key(s) {sorted(unmatched)} match no hooked site. Keys must be "
                    f"full site names (e.g. 'transformer.h.0.attn.c_proj:in') among the hooked "
                    f"input_sites/output_sites. Hooked sites: {sorted(bases)}."
                )

    def _resolve_head_leaves(
        self,
        base: str,
        module_path: str,
        hook_type: str,
        by_path: dict[str, nn.Module],
        key: tuple[int, str],
    ) -> list[tuple[str, slice]] | None:
        """Return a site's head sites, or ``None`` if the site has none.

        The head count and width come from ``split_heads``, else from the
        architecture registry. :func:`~hydra.utils.heads.resolve_head_sites`
        checks them against the width the probe recorded.

        :returns: ``(head_site_name, column_slice)`` pairs, or ``None`` if head
            splitting is off or the site has no head structure.
        """

        def _default_spec() -> HeadSpec | None:
            """Look up the site's head layout in the architecture registry.

            The registry is keyed by the class of the attention module and the
            name of the projection inside it. For
            ``transformer.h.3.attn.c_proj``, the attention module is
            ``transformer.h.3.attn`` (a ``GPT2Attention``) and the projection
            is ``c_proj``. The registry says that ``c_proj:in`` splits into 12
            heads of 64 features. It returns ``None`` for a site with no heads,
            such as an MLP layer or ``c_proj:out``.

            Runs only when ``split_heads`` gives no ``HeadSpec`` for the site.
            """
            if "." in module_path:
                parent_path, proj_name = module_path.rsplit(".", 1)
                parent = by_path.get(parent_path)
            else:
                proj_name, parent = module_path, self._model
            return resolve_head_spec(parent, proj_name, hook_type) if parent is not None else None

        return resolve_head_sites(self._split_heads, base, _default_spec, self._width_cache.get(key))

    def _resolve_positions(self, base: str, pos_spec: object, key: tuple[int, str]) -> list[tuple[object, int]]:
        """Turn a ``split_positions`` entry into ``(name_tag, token_index)`` pairs.

        :func:`~hydra.utils.heads.position_entries` reads the entry. The token
        length from the probe turns a negative index into a positive one, while
        the site name keeps the index as written.

        :raises ValueError: If :func:`~hydra.utils.heads.position_entries`
            rejects the entry, an index is out of range, or two entries give the
            same token. Also if the token length is unknown, because the
            activation has rank below 2 or the probe missed the site.
        """
        if pos_spec is None:
            return []
        items = position_entries(base, pos_spec)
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

    def _probe(self, args: tuple, kwargs: dict) -> None:
        """Run the model once under FakeTensorMode to fill the caches and sort the sites.

        The probe hooks record each site's extract and rebuild functions, rank,
        width and token length, and the order the sites fire in. They do not call
        ``pyro.sample``, so no counterfactual handler can add world dims to the
        shapes they record. The head and position sites, which need those widths
        and token lengths, are built afterwards.
        """
        firing_order: dict[tuple[int, str], int] = {}
        handles = []
        for site_name, module in self._sites:
            key = (id(module), _parse_site(site_name)[1])

            def _probe_hook(payload: Any, site_name: str = site_name, key: tuple[int, str] = key) -> None:
                if key not in self._hook_cache:
                    try:
                        self._record_io(site_name, key, payload)
                    except UnsupportedOutputTypeError:
                        # Leave the site out of the cache. The check after the
                        # probe then warns, and the real hook raises.
                        pass
                firing_order.setdefault(key, len(firing_order))

            handles.append(_register_hook(module, key[1], _probe_hook))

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
            for handle in handles:
                handle.remove()

        # Sort _sites into the order the hooks fired.
        self._sites.sort(key=lambda s: firing_order.get((id(s[1]), _parse_site(s[0])[1]), float("inf")))

        # For a site the probe missed, the real hook reads event_dim from the
        # live activation. Under a counterfactual handler a downstream
        # activation already has world dims, so that event_dim is too large and
        # breaks the world axis. The wrapper warns about these sites.
        missing = [name for name, module in self._sites if (id(module), _parse_site(name)[1]) not in self._hook_cache]
        if missing:
            detail = f" (probe raised {type(probe_error).__name__}: {probe_error})" if probe_error is not None else ""
            warnings.warn(
                f"FakeTensor probe did not capture event_dim for site(s) {missing}"
                f"{detail}. Falling back to lazy event_dim inference; results may "
                "be incorrect for a downstream site under a counterfactual handler.",
                RuntimeWarning,
                stacklevel=3,
            )

        self._resolve_slice_sites()

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Run the wrapped model with its sample sites active.

        The first call runs :meth:`_probe`. With no sites the cache never fills,
        so the check on ``self._sites`` stops the probe from running on every call.

        :param args: Positional arguments for the wrapped model.
        :param kwargs: Keyword arguments for the wrapped model.
        :returns: The wrapped model's output.
        """
        if self._sites and not self._hook_cache:
            self._probe(args, kwargs)
        self._fired_names = set()
        handles = self._install_hooks()
        try:
            return self._model(*args, **kwargs)
        finally:
            for handle in handles:
                handle.remove()


def _resolve_sites(
    model: nn.Module,
    *,
    input_sites: list[str],
    output_sites: list[str],
) -> list[tuple[str, nn.Module]]:
    """Find the submodule for each requested path, and name its site.

    For example, ``input_sites=["transformer.h.3.attn.c_proj"]`` gives
    ``[("transformer.h.3.attn.c_proj:in", <the c_proj Linear>)]``. A path in
    ``output_sites`` gets ``:out`` in place of ``:in``. The order of the list
    does not matter: the first call of :class:`HookedModel` sorts the sites
    into the order the model runs them.

    :param model: The model that contains the submodules.
    :param input_sites: Paths of the submodules whose inputs become sites.
    :param output_sites: Paths of the submodules whose outputs become sites.
    :raises KeyError: If a path names no submodule of ``model``.
    :raises ValueError: If a path appears twice in ``input_sites`` or twice in
        ``output_sites``, which would give two sites the same name.
    """
    by_path = {path: m for path, m in model.named_modules() if path}
    resolved = []
    for paths, hook_type, label in ((input_sites, "in", "input_sites"), (output_sites, "out", "output_sites")):
        duplicates = {path for path in paths if paths.count(path) > 1}
        if duplicates:
            raise ValueError(f"Duplicate path(s) {sorted(duplicates)} in '{label}'; each path must be unique.")
        for module_path in paths:
            if module_path not in by_path:
                raise KeyError(f"No submodule found at path '{module_path}'. Available paths: {sorted(by_path)}")
            resolved.append((f"{module_path}:{hook_type}", by_path[module_path]))
    return resolved


def as_pyro_model(
    model: nn.Module,
    *,
    input_sites: list[str] | None = None,
    output_sites: list[str] | None = None,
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
    return HookedModel(model, resolved, split_heads=split_heads, split_positions=split_positions)

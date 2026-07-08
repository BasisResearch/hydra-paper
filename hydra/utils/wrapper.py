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

import warnings
from collections.abc import Callable
from typing import Any

import pyro
import pyro.distributions as dist
import torch
import torch.nn as nn
from torch._subclasses.fake_tensor import FakeTensorMode

__all__ = [
    "as_pyro_model",
    "HookedModel",
    "UnsupportedOutputTypeError",
    "UnsupportedModuleReuseError",
]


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

    Each site is named by its site string (e.g. ``"layer_a:out"`` or
    ``"layer_a:in"``) and sampled from
    ``dist.Delta(activation, event_dim=n)``, giving it zero log-prob
    contribution and making it visible to ChiRho effect handlers.

    When ``remove`` is ``True`` (the default) hooks are installed at the start
    of each ``__call__`` and removed in the ``finally`` block, so no hooks
    persist on the underlying model between calls.  When ``remove`` is
    ``False`` the hooks are installed once (on the first call) and left in
    place across subsequent calls, saving the per-call register/remove cost;
    the trade-off is that the underlying model stays mutated, so *any* forward
    pass — including a direct ``model(x)`` that bypasses this wrapper — will
    fire the sites until :meth:`remove_hooks` is called.

    On first call a FakeTensor probe pass determines the true forward-pass
    execution order of all requested sites and caches ``event_dim`` per site.
    This ensures ``site_names`` reflects execution order regardless of the
    order the user listed the sites, and prevents
    ``BatchedWorldCounterfactual`` from spawning extra world axes.

    Autograd: a ``do()`` value is substituted into the graph, so gradients flow
    through the replacement.  A detached constant thus cuts the gradient to
    parameters upstream of the site, while a graph-connected replacement lets it
    differentiate through the intervention.

    :param model: The module to instrument.
    :param sites: ``(site_name, module)`` pairs to hook, in any order; the
        probe pass will sort them into forward-pass execution order.  Site
        names ending in ``:in`` install pre-hooks; those ending in ``:out``
        install post-hooks.  Prefer :func:`as_pyro_model` over constructing
        this directly.
    :param remove: If ``True``, remove hooks after every call; if ``False``,
        install once and keep them until :meth:`remove_hooks`.
    """

    def __init__(
        self,
        model: nn.Module,
        sites: list[tuple[str, nn.Module]],
        remove: bool = True,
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

    @property
    def site_names(self) -> list[str]:
        """Site names in forward-pass execution order (set after first call).

        :returns: The site name strings as given in ``sites``, sorted by the
            order in which their hooks fire during a forward pass.
        """
        return [name for name, _ in self._sites]

    def _install_hooks(self) -> None:
        """Register a forward hook on each site module, recording the handles."""
        cache = self._hook_cache

        for site_name, module in self._sites:
            mod_id = id(module)
            _, hook_type = _parse_site(site_name)
            key = (mod_id, hook_type)

            if hook_type == "in":

                def _hook_pre(
                    _module: nn.Module,
                    args: tuple,
                    kwargs: dict,
                    site_name: str = site_name,
                    key: tuple = key,
                ) -> tuple | None:
                    # A site that fires twice in one pass would emit a duplicate
                    # sample-site name.  Pyro only rejects that under a trace; under
                    # do()/counterfactuals it silently intervenes on every firing.
                    # Catch it here so the failure is clear and uniform.
                    if site_name in self._fired_names:
                        raise UnsupportedModuleReuseError(
                            f"Hooked module '{site_name}' fired more than once in a "
                            f"single forward pass, so its sample site name would "
                            f"collide.  This happens with weight-tied module objects "
                            f"or recurrent/loop reuse of the same block.  Exclude it "
                            f"from 'input_sites'."
                        )
                    self._fired_names.add(site_name)

                    # Probe may not have reached this module (e.g. model raised).
                    if key not in cache:
                        extract_fn, reconstruct_fn = _infer_input_io(site_name, args, kwargs)
                        cache[key] = (extract_fn, reconstruct_fn, extract_fn(args, kwargs).ndim)
                    extract_fn, reconstruct_fn, event_dim = cache[key]
                    activation = extract_fn(args, kwargs)
                    sampled = pyro.sample(site_name, dist.Delta(activation, event_dim=event_dim))
                    # Return (new_args, new_kwargs) only when a handler replaced the
                    # activation; None leaves the module inputs untouched.
                    if sampled.data_ptr() != activation.data_ptr():
                        return reconstruct_fn(args, kwargs, sampled)
                    return None

                self._handles.append(module.register_forward_pre_hook(_hook_pre, with_kwargs=True))

            else:

                def _hook_post(
                    _module: nn.Module,
                    _inputs: Any,
                    out: Any,
                    site_name: str = site_name,
                    key: tuple = key,
                ) -> Any:
                    # Same reuse guard as the pre-hook above.
                    if site_name in self._fired_names:
                        raise UnsupportedModuleReuseError(
                            f"Hooked module '{site_name}' fired more than once in a "
                            f"single forward pass, so its sample site name would "
                            f"collide.  This happens with weight-tied module objects "
                            f"or recurrent/loop reuse of the same block.  Exclude it "
                            f"from 'output_sites'."
                        )
                    self._fired_names.add(site_name)

                    # Probe may not have reached this module (e.g. model raised).
                    if key not in cache:
                        extract_fn_new, reconstruct_fn_new = _infer_output_io(site_name, out)
                        cache[key] = (extract_fn_new, reconstruct_fn_new, extract_fn_new(out).ndim)
                    extract_fn, reconstruct_fn, event_dim = cache[key]

                    activation = extract_fn(out)
                    sampled = pyro.sample(site_name, dist.Delta(activation, event_dim=event_dim))
                    # dist.Delta.rsample() returns an expand-view sharing the same
                    # storage as activation when no handler intervenes.  Only call
                    # reconstruct_fn when sampled is a genuinely different tensor.
                    if sampled.data_ptr() != activation.data_ptr():
                        return reconstruct_fn(out, sampled)
                    return None

                self._handles.append(module.register_forward_hook(_hook_post))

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
                                cache[key] = (extract_fn, reconstruct_fn, extract_fn(probe_args, probe_kwargs).ndim)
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
                            cache[key] = (extract_fn, reconstruct_fn, extract_fn(out).ndim)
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
) -> HookedModel:
    """Wrap ``model`` so that each named site emits a ``pyro.sample`` call.

    Module paths in ``output_sites`` are hooked at their output (post-hook);
    paths in ``input_sites`` are hooked at their input (pre-hook).  The wrapper
    appends ``:out`` or ``:in`` to form the Pyro site name::

        output_sites=["layer_a"]   →  site "layer_a:out"
        input_sites=["layer_b"]    →  site "layer_b:in"

    Use those full strings in ``do(actions={...})`` and ``poutine.trace()``.

    :param model: The module to wrap.
    :param input_sites: Module paths to expose as pre-hook (input) sample sites.
    :param output_sites: Module paths to expose as post-hook (output) sample sites.
    :param remove: If ``True`` (the default), hooks are removed after every
        call.  If ``False``, hooks persist until :meth:`HookedModel.remove_hooks`.
    :returns: A :class:`HookedModel` wrapping ``model``.
    :raises KeyError: If any module path does not match a submodule.
    :raises ValueError: If ``input_sites`` or ``output_sites`` contains a duplicate path.
    """
    resolved = _resolve_sites(
        model,
        input_sites=input_sites or [],
        output_sites=output_sites or [],
    )
    return HookedModel(model, resolved, remove=remove)

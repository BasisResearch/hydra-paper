"""Pyro/ChiRho wrapper for PyTorch modules.

Registers forward hooks on named submodules so that each emits a
``pyro.sample`` site on every forward pass.  ChiRho and Pyro effect handlers
active at call time can then intercept those sites.

Quick start::

    from hydra.utils.wrapper import as_pyro_model
    import pyro.poutine as poutine

    pyro_model = as_pyro_model(model, sites=["layer_a", "layer_b"])
    with poutine.trace() as tr:
        pyro_model(x)
    print(tr.trace.nodes["layer_a"]["value"])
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
    """Raised when a hooked module returns a type the wrapper cannot handle.

    Supported: ``torch.Tensor``, ``tuple[torch.Tensor, ...]``.
    Resolution: pass a ``sites`` list that excludes the offending module.
    """


class UnsupportedModuleReuseError(RuntimeError):
    """Raised when a hooked module fires more than once in one forward pass.

    A module reused within a pass — a weight-tied *module* object, or recurrent
    reuse of the same block — emits its ``pyro.sample`` site name twice, which
    collides.  ``poutine.trace`` rejects this only with an opaque error and
    interventional handlers miss it entirely, so the wrapper raises here instead.
    Resolution: exclude the module from ``sites``.
    """


def _infer_output_io(path: str, output: object) -> tuple[Callable, Callable]:
    """Return ``(extract_fn, reconstruct_fn)`` for a module's output.

    ``extract_fn(out)`` pulls the primary activation; ``reconstruct_fn(out, v)``
    rebuilds the output with that activation replaced, preserving any secondary
    tensors (e.g. a KV cache).

    :param path: Module path, used only in the error message.
    :param output: One forward-pass output of the module.
    :returns: The ``(extract_fn, reconstruct_fn)`` pair.
    :raises UnsupportedOutputTypeError: If ``output`` is not a tensor or a tuple
        whose first element is a tensor.
    """
    if isinstance(output, torch.Tensor):
        return (lambda o: o), (lambda _o, v: v)

    if isinstance(output, tuple) and output and isinstance(output[0], torch.Tensor):
        # GPT-2/Llama attention modules return (hidden_state, present_kv, ...).
        return (lambda o: o[0]), (lambda o, v: (v,) + o[1:])

    raise UnsupportedOutputTypeError(
        f"Module at '{path}' returned unsupported output type "
        f"'{type(output).__name__}'. "
        "Supported types: torch.Tensor, tuple[torch.Tensor, ...]. "
        "Pass a 'sites' list that excludes this module."
    )


class HookedModel:
    """An ``nn.Module`` instrumented to emit Pyro sample sites.

    Each hooked submodule's output becomes a ``dist.Delta`` sample site named by
    its module path, giving it zero log-prob and exposing it to ChiRho/Pyro
    effect handlers.

    With ``remove=True`` (the default) hooks are installed per call and removed
    afterwards.  With ``remove=False`` they are installed once and left in place,
    so any forward pass — including a direct ``model(x)`` that bypasses the
    wrapper — keeps firing the sites until :meth:`remove_hooks`.  The first call
    runs a FakeTensor probe that records each site's output type and native
    ``event_dim`` — before any counterfactual world-expansion — for reuse on
    later calls.

    Autograd: a ``do()`` value is substituted into the graph, so gradients flow
    through the replacement.  A detached constant thus cuts the gradient to
    parameters upstream of the site, while a graph-connected replacement lets it
    differentiate through the intervention.

    :param model: The module to instrument.
    :param sites: ``(name, module)`` pairs to hook, in forward-pass order.
    :param remove: Remove hooks after each call, else install once and keep them
        until :meth:`remove_hooks`.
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
        # id(module) → (extract_fn, reconstruct_fn, event_dim), filled by the
        # probe on first call.  Caching event_dim from probe time (native rank)
        # keeps BWC reusing the existing world axis instead of spawning a new one.
        self._output_fns: dict[int, tuple[Callable, Callable, int]] = {}
        self._handles: list[Any] = []
        # Site names emitted so far in the current pass; a repeat means a reused
        # module (see _install_hooks).  Reset each __call__.
        self._fired_names: set[str] = set()

    @property
    def site_names(self) -> list[str]:
        """Hooked site paths, in forward-pass order."""
        return [name for name, _ in self._sites]

    def _install_hooks(self) -> None:
        """Register a forward hook on each site module, recording the handles.

        Each hook emits a ``pyro.sample`` site from the module's activation and
        splices in a handler's replacement tensor when one intervened.
        """
        io_cache = self._output_fns

        for site_name, module in self._sites:
            mod_id = id(module)

            def _hook(
                _module: nn.Module,
                _inputs: Any,
                out: Any,
                site_name: str = site_name,
                module_id: int = mod_id,
            ) -> Any:
                # A module that fires twice in one pass would emit a duplicate
                # sample-site name.  Pyro only rejects that under a trace; under
                # do()/counterfactuals it silently intervenes on every firing.
                # Catch it here so the failure is clear and uniform.
                if site_name in self._fired_names:
                    raise UnsupportedModuleReuseError(
                        f"Hooked module '{site_name}' fired more than once in a "
                        f"single forward pass, so its sample site name would "
                        f"collide.  This happens with weight-tied module objects "
                        f"or recurrent/loop reuse of the same block.  Exclude it "
                        f"from the 'sites' list."
                    )
                self._fired_names.add(site_name)

                # Probe may not have reached this module (e.g. model raised before it).
                if module_id not in io_cache:
                    extract_fn_new, reconstruct_fn_new = _infer_output_io(site_name, out)
                    io_cache[module_id] = (extract_fn_new, reconstruct_fn_new, extract_fn_new(out).ndim)
                extract_fn, reconstruct_fn, event_dim = io_cache[module_id]

                activation = extract_fn(out)
                sampled = pyro.sample(site_name, dist.Delta(activation, event_dim=event_dim))

                # dist.Delta.rsample() returns an expand-view sharing the same
                # storage as activation when no handler intervenes.  Only call
                # reconstruct_fn when a handler actually replaced the tensor.
                if sampled.data_ptr() != activation.data_ptr():
                    return reconstruct_fn(out, sampled)
                return None

            self._handles.append(module.register_forward_hook(_hook))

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
        io_cache = self._output_fns
        # Fresh forward pass: no site has fired yet.  A site that fires twice
        # before the next reset is a reused module (see _install_hooks).
        self._fired_names = set()

        # On first call, probe the model to capture extract/reconstruct functions
        # and event_dim for each site.  Probe hooks do not call pyro.sample, so
        # counterfactual handlers (e.g. BatchedWorldCounterfactual) have nothing
        # to intercept — activation shapes reflect the original module outputs,
        # giving the correct event_dim regardless of the calling context.
        # (With no sites there is nothing to probe; skip the fake forward, which
        # would otherwise re-run every call since io_cache never fills.)
        if self._sites and not io_cache:
            probe_handles = []
            for site_name, module in self._sites:
                mod_id = id(module)

                def _probe(
                    _module: nn.Module,
                    _inputs: Any,
                    out: Any,
                    site_name: str = site_name,
                    module_id: int = mod_id,
                ) -> None:
                    if module_id not in io_cache:
                        extract_fn, reconstruct_fn = _infer_output_io(site_name, out)
                        io_cache[module_id] = (extract_fn, reconstruct_fn, extract_fn(out).ndim)

                probe_handles.append(module.register_forward_hook(_probe))
            probe_error: Exception | None = None
            try:
                # FakeTensorMode runs the forward pass without allocating memory or
                # performing real computation.  allow_non_fake_inputs=True lets us
                # pass the caller's real tensors directly; FakeTensorMode converts
                # them internally.  Counterfactual handlers have nothing to intercept
                # (no pyro.sample calls in probe hooks), so activations retain their
                # original shapes regardless of the calling context.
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

            # If the probe did not capture every site, event_dim will be inferred
            # lazily in _hook from the real activation.  That is fine for the first
            # site, but for a downstream site under an active counterfactual the
            # real activation is already world-expanded, so the lazily inferred
            # event_dim is too large and silently corrupts the world axis — the
            # exact failure the probe exists to prevent.  Warn instead of hiding it.
            missing = [name for name, module in self._sites if id(module) not in io_cache]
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


def _resolve_sites(model: nn.Module, sites: list[str]) -> list[tuple[str, nn.Module]]:
    """Map explicit module-path strings to ``(name, module)`` pairs.

    :param model: The module whose submodules are resolved.
    :param sites: Exact module-path strings as returned by ``named_modules()``.
    :returns: ``(name, module)`` pairs in the order given by ``sites``.
    :raises KeyError: If any path does not match a submodule.
    :raises ValueError: If ``sites`` contains a duplicate path (it would emit a
        colliding sample-site name).
    """
    duplicates = {name for name in sites if sites.count(name) > 1}
    if duplicates:
        raise ValueError(f"Duplicate site name(s) {sorted(duplicates)} in 'sites'; each path must be unique.")
    by_path = {path: m for path, m in model.named_modules() if path}
    resolved = []
    for name in sites:
        if name not in by_path:
            raise KeyError(f"No submodule found at path '{name}'. Available paths: {sorted(by_path)}")
        resolved.append((name, by_path[name]))
    return resolved


def as_pyro_model(model: nn.Module, *, sites: list[str], remove: bool = True) -> HookedModel:
    """Wrap ``model`` so that each named submodule emits a ``pyro.sample`` site.

    ``sites`` is a list of exact module-path strings as returned by
    ``model.named_modules()``; order is preserved.

    :param model: The module to wrap.
    :param sites: Exact module-path strings to expose as sample sites.
    :param remove: If ``True`` (the default), hooks are removed after every
        call.  If ``False``, hooks are installed once and left in place until
        :meth:`HookedModel.remove_hooks` is called; see :class:`HookedModel`.
    :returns: A :class:`HookedModel` wrapping ``model``.
    :raises KeyError: If any path in ``sites`` does not match a submodule.
    :raises ValueError: If ``sites`` contains a duplicate path.
    """
    resolved = _resolve_sites(model, sites)
    return HookedModel(model, resolved, remove=remove)

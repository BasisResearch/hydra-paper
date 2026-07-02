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

from collections.abc import Callable
from typing import Any

import pyro
import pyro.distributions as dist
import torch
import torch.nn as nn

__all__ = ["as_pyro_model", "HookedModel", "UnsupportedOutputTypeError"]


class UnsupportedOutputTypeError(TypeError):
    """Raised when a hooked module returns a type the wrapper cannot handle.

    Supported: ``torch.Tensor``, ``tuple[torch.Tensor, ...]``.
    Resolution: pass a ``sites`` list that excludes the offending module.
    """


def _infer_output_io(path: str, output: object) -> tuple[Callable, Callable]:
    """Return ``(extract_fn, reconstruct_fn)`` for a module's output.

    ``extract_fn(out)`` pulls the primary activation tensor.
    ``reconstruct_fn(out, new_tensor)`` returns a new output with the primary
    tensor replaced, preserving any secondary tensors (e.g. KV-cache entries).

    :param path: Module path of the site, used only for error messages.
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
        f"Module at '{path}' returned unsupported output type "
        f"'{type(output).__name__}'. "
        "Supported types: torch.Tensor, tuple[torch.Tensor, ...]. "
        "Pass a 'sites' list that excludes this module."
    )


class HookedModel:
    """An ``nn.Module`` instrumented to emit Pyro sample sites.

    Each site is named by its module path and sampled from
    ``dist.Delta(activation, event_dim=n)``, giving it zero log-prob
    contribution and making it visible to ChiRho effect handlers.

    When ``remove`` is ``True`` (the default) hooks are installed at the start
    of each ``__call__`` and removed in the ``finally`` block, so no hooks
    persist on the underlying model between calls.  When ``remove`` is
    ``False`` the hooks are installed once (on the first call) and left in
    place across subsequent calls, saving the per-call register/remove cost;
    the trade-off is that the underlying model stays mutated, so *any* forward
    pass — including a direct ``model(x)`` that bypasses this wrapper — will
    fire the sites until :meth:`remove_hooks` is called.  Output types (tensor
    vs. tuple) are inferred on first firing and cached across calls.

    Autograd note: when a ``do()`` handler replaces an activation with a
    constant tensor, gradients through that site are zeroed.  To differentiate
    through an intervention, pass a tensor that is connected to the computation
    graph rather than a detached constant.

    :param model: The module to instrument.
    :param sites: ``(name, module)`` pairs to hook, in forward-pass order.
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
        # Maps id(module) → (extract_fn, reconstruct_fn) for each site.
        # Populated on first hook firing; reused across subsequent calls.
        self._output_fns: dict[int, tuple[Callable, Callable]] = {}
        # Handles of currently-installed hooks; empty when none are installed.
        self._handles: list[Any] = []

    @property
    def site_names(self) -> list[str]:
        """Module paths of all hooked sites, in forward-pass order.

        :returns: The site names in the order they were resolved.
        """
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
                _module,
                _inputs,
                out,
                site_name=site_name,
                module_id=mod_id,
            ):
                # Infer extract/reconstruct on first firing; cache for reuse.
                if module_id not in io_cache:
                    io_cache[module_id] = _infer_output_io(site_name, out)
                extract_fn, reconstruct_fn = io_cache[module_id]

                activation = extract_fn(out)
                sampled = pyro.sample(site_name, dist.Delta(activation, event_dim=activation.ndim))

                # dist.Delta.rsample() returns an expand-view sharing the same
                # storage as activation when no handler intervenes.  Only call
                # reconstruct_fn when a handler actually replaced the tensor.
                if sampled.data_ptr() != activation.data_ptr():
                    return reconstruct_fn(out, sampled)
                return None

            self._handles.append(module.register_forward_hook(_hook))

    def remove_hooks(self) -> None:
        """Remove any forward hooks this wrapper installed on the model.

        Safe to call when no hooks are installed.  Needed to clean up when the
        wrapper was constructed with ``remove=False``.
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
        # Install only when not already present: first call, or after removal.
        if not self._handles:
            self._install_hooks()

        try:
            return self._model(*args, **kwargs)
        finally:
            if self._remove:
                self.remove_hooks()


def _resolve_sites(model: nn.Module, sites: list[str]) -> list[tuple[str, nn.Module]]:
    """Map explicit module-path strings to ``(name, module)`` pairs.

    :param model: The module whose submodules are resolved.
    :param sites: Exact module-path strings as returned by ``named_modules()``.
    :returns: ``(name, module)`` pairs in the order given by ``sites``.
    :raises KeyError: If any path does not match a submodule.
    """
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
    """
    resolved = _resolve_sites(model, sites)
    return HookedModel(model, resolved, remove=remove)

"""Architecture-keyed head geometry for per-head activation sites.

The :class:`HookedModel` wrapper splits a head-separable activation into one
:func:`pyro.sample` site per head, layered on top of the whole-matrix site.
Deciding *which* activations are head-separable — and with what geometry — cannot
be done from tensor shape alone:

* ``c_proj:in`` (concatenated per-head outputs) and ``c_proj:out`` (mixed across
  heads) have the *same* width but only the former is separable.
* GQA models (Llama) give ``k_proj``/``v_proj`` *fewer* heads than ``q_proj``.
* ``head_dim`` is not always ``hidden // num_heads`` (Llama sets it in config).

So separability is a property of **role × side**, resolved from a cached,
architecture-keyed registry rather than inferred.  Each entry maps an attention
module's class name to how its child projections expose heads.  Lookups are by
``type(module).__name__`` so importing the model libraries is never required.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable

__all__ = [
    "HeadSpec",
    "ProjRole",
    "ArchSpec",
    "register_arch",
    "resolve_head_spec",
    "ARCH_REGISTRY",
]


@dataclasses.dataclass(frozen=True)
class HeadSpec:
    """Resolved head geometry for one head-separable site.

    Example::

        HeadSpec(4, 8).column_sites("c_proj:in")
        # [("c_proj:in:head0", slice(0, 8)), ..., ("c_proj:in:head3", slice(24, 32))]

    :param n_heads: Number of heads to split the activation into.
    :param head_dim: Width of each head's column block.
    :param layout: ``"contiguous"`` (heads laid out back-to-back, e.g.
        ``c_proj:in``) or ``"qkv"`` (three equal ``n_heads*head_dim`` blocks for
        query, key, value, e.g. a fused ``c_attn:out``).
    """

    n_heads: int
    head_dim: int
    layout: str = "contiguous"

    @property
    def width(self) -> int:
        """Expected width of the activation's last dimension."""
        blocks = 3 if self.layout == "qkv" else 1
        return blocks * self.n_heads * self.head_dim

    def column_sites(self, base_name: str, heads: set[int] | None = None) -> list[tuple[str, slice]]:
        """Return ``(subsite_name, column_slice)`` for each head site.

        Contiguous → ``base:head{h}``.  QKV → ``base:head{h}:{q,k,v}``, one per
        head per block.  The returned slices are non-overlapping and partition the
        activation's columns cleanly.

        :param base_name: The whole-matrix site name, e.g. ``"…c_proj:in"``.
        :param heads: If given, restrict to these head indices; ``None`` emits all.
        :returns: Pairs of head-site name and the column slice it patches.
        :raises ValueError: If ``layout`` is neither ``"contiguous"`` nor ``"qkv"``.
        """
        d = self.head_dim
        if self.layout == "contiguous":
            return [
                (f"{base_name}:head{h}", slice(h * d, (h + 1) * d))
                for h in range(self.n_heads)
                if heads is None or h in heads
            ]
        if self.layout == "qkv":
            block = self.n_heads * d
            sites: list[tuple[str, slice]] = []
            for bi, tag in enumerate(("q", "k", "v")):
                for h in range(self.n_heads):
                    if heads is not None and h not in heads:
                        continue
                    start = bi * block + h * d
                    sites.append((f"{base_name}:head{h}:{tag}", slice(start, start + d)))
            return sites
        raise ValueError(f"Unknown head layout {self.layout!r}; expected 'contiguous' or 'qkv'.")


@dataclasses.dataclass(frozen=True)
class ProjRole:
    """How one child projection of an attention module exposes heads.

    :param side: ``"in"`` or ``"out"`` — the hook side on which the projection's
        activation is head-separable.
    :param layout: ``"contiguous"`` or ``"qkv"`` (see :class:`HeadSpec`).
    :param heads: ``"q"`` to use the query-head count, ``"kv"`` for the
        key/value-head count (GQA).
    """

    side: str
    layout: str
    heads: str  # "q" | "kv"


@dataclasses.dataclass(frozen=True)
class ArchSpec:
    """Head geometry for one attention-module class.

    The first three read a count off an attention module instance (attribute or
    ``.config``), so architectures that name things differently still resolve.

    :param n_heads: Reads the query-head count from an attention module.
    :param n_kv_heads: Reads the key/value-head count (equals the query count
        except under grouped-query attention).
    :param head_dim: Reads the per-head width.
    :param projections: Maps a child projection's name (last path token, e.g.
        ``c_proj``) to its :class:`ProjRole`; names absent here are not separable.
    """

    n_heads: Callable
    n_kv_heads: Callable
    head_dim: Callable
    projections: dict[str, ProjRole]


ARCH_REGISTRY: dict[str, ArchSpec] = {}


def register_arch(class_name: str, spec: ArchSpec) -> None:
    """Register head geometry for an attention module class.

    :param class_name: The attention module's ``type(...).__name__``.
    :param spec: The :class:`ArchSpec` describing its projections.
    """
    ARCH_REGISTRY[class_name] = spec


def resolve_head_spec(attn_module: object, proj_name: str, hook_type: str) -> HeadSpec | None:
    """Resolve head geometry for one projection site, or ``None`` if not separable.

    Example::

        resolve_head_spec(attn, "c_proj", "in")   # HeadSpec(4, 8, "contiguous")
        resolve_head_spec(attn, "c_proj", "out")  # None — output mixes heads

    :param attn_module: The owning attention module (parent of the projection).
    :param proj_name: The projection's name (last path token), e.g. ``"c_proj"``.
    :param hook_type: ``"in"`` or ``"out"`` — the site's hook side.
    :returns: A :class:`HeadSpec` when the projection is head-separable on this
        side under a registered architecture, else ``None``.
    """
    arch = ARCH_REGISTRY.get(type(attn_module).__name__)
    if arch is None:
        return None
    role = arch.projections.get(proj_name)
    if role is None or role.side != hook_type:
        return None
    n = arch.n_heads(attn_module) if role.heads == "q" else arch.n_kv_heads(attn_module)
    return HeadSpec(n_heads=int(n), head_dim=int(arch.head_dim(attn_module)), layout=role.layout)


def _cfg(module: object, *names: str, default: object = None) -> object:
    """Read the first present attribute on a module or its ``.config``."""
    for name in names:
        if hasattr(module, name):
            return getattr(module, name)
    cfg = getattr(module, "config", None)
    if cfg is not None:
        for name in names:
            if hasattr(cfg, name):
                return getattr(cfg, name)
    return default


# --- Built-in architectures (looked up by class name; no imports needed) ---

register_arch(
    "GPT2Attention",
    ArchSpec(
        n_heads=lambda m: _cfg(m, "num_heads", "num_attention_heads"),
        n_kv_heads=lambda m: _cfg(m, "num_heads", "num_attention_heads"),
        head_dim=lambda m: _cfg(m, "head_dim"),
        projections={
            "c_attn": ProjRole(side="out", layout="qkv", heads="q"),
            "c_proj": ProjRole(side="in", layout="contiguous", heads="q"),
        },
    ),
)

register_arch(
    "LlamaAttention",
    ArchSpec(
        n_heads=lambda m: _cfg(m, "num_attention_heads"),
        n_kv_heads=lambda m: _cfg(m, "num_key_value_heads"),
        head_dim=lambda m: _cfg(m, "head_dim"),
        projections={
            "q_proj": ProjRole(side="out", layout="contiguous", heads="q"),
            "k_proj": ProjRole(side="out", layout="contiguous", heads="kv"),
            "v_proj": ProjRole(side="out", layout="contiguous", heads="kv"),
            "o_proj": ProjRole(side="in", layout="contiguous", heads="q"),
        },
    ),
)

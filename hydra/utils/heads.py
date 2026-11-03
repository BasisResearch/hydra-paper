"""Which activations split into attention heads, and how.

:class:`~hydra.utils.wrapper.HookedModel` and :func:`~hydra.graph.expand_heads`
emit one site per head for an activation that splits into heads. The shape
of a tensor does not say which activations those are:

* ``c_proj:in`` holds the heads' outputs side by side, and ``c_proj:out`` mixes
  them. Both have the same width, and only ``c_proj:in`` splits into heads.
* Under grouped-query attention (Llama, Qwen) ``k_proj`` and ``v_proj`` have
  fewer heads than ``q_proj``.
* ``head_dim`` is not always ``hidden_size // num_heads``.

The head layouts therefore come from a registry, :data:`ARCH_REGISTRY`, keyed
by the class name of the attention module, e.g. ``"GPT2Attention"``. A lookup
by name needs no import of the model library.

Three more registries are keyed by the class name of the whole model: its
base site, its attention class and its rank-agnostic patch.
"""

from __future__ import annotations

import dataclasses
import importlib
from collections.abc import Callable, Mapping
from typing import Literal

__all__ = [
    "HeadSpec",
    "ProjRole",
    "ArchSpec",
    "register_arch",
    "resolve_head_spec",
    "resolve_head_override",
    "resolve_head_sites",
    "position_entries",
    "ARCH_REGISTRY",
    "register_base_site",
    "resolve_base_site",
    "BASE_SITE_REGISTRY",
    "register_attention_class",
    "resolve_attention_class_name",
    "ATTENTION_CLASS_REGISTRY",
    "register_rank_agnostic",
    "resolve_rank_agnostic",
    "RANK_AGNOSTIC_REGISTRY",
    "SiteName",
    "parse_site_name",
]


@dataclasses.dataclass(frozen=True)
class HeadSpec:
    """The head layout of one activation: how many heads, how wide, in what order.

    Example, 4 heads of 8 features::

        HeadSpec(4, 8).column_sites("c_proj:in")
        # [("c_proj:in:head0", slice(0, 8)), ..., ("c_proj:in:head3", slice(24, 32))]

    :param n_heads: Number of heads.
    :param head_dim: Number of features per head.
    :param layout: ``"contiguous"``: the heads' features side by side, as in
        ``c_proj:in``. ``"qkv"``: three such blocks, for query, key and value,
        as in GPT-2's fused ``c_attn:out``.
    """

    n_heads: int
    head_dim: int
    layout: str = "contiguous"

    @property
    def width(self) -> int:
        """Width the activation's last dimension must have."""
        blocks = 3 if self.layout == "qkv" else 1
        return blocks * self.n_heads * self.head_dim

    def column_sites(self, base_name: str, heads: set[int] | None = None) -> list[tuple[str, slice]]:
        """Return a ``(site_name, column_slice)`` pair for each head.

        A contiguous layout gives ``<base>:head{h}``. A qkv layout gives
        ``<base>:head{h}:q``, ``:k`` and ``:v``, one per head in each block.
        The slices do not overlap.

        :param base_name: Name of the whole site, e.g. ``"transformer.h.0.attn.c_proj:in"``.
        :param heads: Head indices to keep, or ``None`` for all.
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
    """How the activation of one projection inside an attention module splits into heads.

    :param side: ``"in"`` or ``"out"``, the side of the projection whose
        activation splits.
    :param layout: ``"contiguous"`` or ``"qkv"``; see :class:`HeadSpec`.
    :param heads: ``"q"`` for the number of query heads, ``"kv"`` for the
        number of key/value heads, which is smaller under grouped-query attention.
    """

    side: str
    layout: str
    heads: str  # "q" | "kv"


@dataclasses.dataclass(frozen=True)
class ArchSpec:
    """The head layout of every projection in one attention-module class.

    :param n_heads: Reads the number of query heads from an attention module or
        its config.
    :param n_kv_heads: Reads the number of key/value heads.
    :param head_dim: Reads the number of features per head.
    :param projections: Maps a projection's attribute name, e.g. ``"c_proj"``, to
        its :class:`ProjRole`. A projection not listed does not split into heads.
    """

    n_heads: Callable
    n_kv_heads: Callable
    head_dim: Callable
    projections: dict[str, ProjRole]


ARCH_REGISTRY: dict[str, ArchSpec] = {}


def register_arch(class_name: str, spec: ArchSpec) -> None:
    """Register the head layout of an attention-module class.

    :param class_name: Class name of the attention module, e.g. ``"GPT2Attention"``.
    """
    ARCH_REGISTRY[class_name] = spec


# The hydra.models module that registers each model class.
LAZY_MODEL_MODULES: dict[str, str] = {
    "GPT2LMHeadModel": "hydra.models.gpt2",
    "GPT2Model": "hydra.models.gpt2",
    "LlamaForCausalLM": "hydra.models.llama",
    "LlamaModel": "hydra.models.llama",
    "Qwen2ForCausalLM": "hydra.models.qwen2",
    "Qwen3ForCausalLM": "hydra.models.qwen3",
    "Qwen3Model": "hydra.models.qwen3",
    "Gemma2ForCausalLM": "hydra.models.gemma2",
    "Gemma2Model": "hydra.models.gemma2",
}


def _load_support(class_name: str) -> None:
    """Import the :mod:`hydra.models` module that registers ``class_name``.

    Each model's registrations sit in its :mod:`hydra.models` module, which
    imports that model's ``transformers`` code. Lookups call this on a miss, so
    a model's code is imported only when that model is used.

    An unknown name or a failed import does nothing. The lookup then reports
    the missing entry itself.
    """
    module = LAZY_MODEL_MODULES.get(class_name)
    if module is None:
        return
    try:
        importlib.import_module(module)
    except ImportError:
        pass


BASE_SITE_REGISTRY: dict[str, str] = {}


def register_base_site(class_name: str, site: str) -> None:
    """Register the base site of a model class.

    The base site is the input of the first transformer block, e.g.
    ``"transformer.h.0:in"`` for GPT-2. The token and position embeddings are
    already added there, so replacing it with the activation of another prompt
    runs the model on that prompt.

    :param class_name: Class name of the whole model, e.g. ``"GPT2LMHeadModel"``.
    :param site: The site name.
    """
    BASE_SITE_REGISTRY[class_name] = site


def resolve_base_site(model: object) -> str:
    """Return the registered base site of the class of ``model``.

    :raises ValueError: If the class has none. Register one, or pass the site
        explicitly.
    """
    class_name = type(model).__name__
    if class_name not in BASE_SITE_REGISTRY:
        _load_support(class_name)
    try:
        return BASE_SITE_REGISTRY[class_name]
    except KeyError:
        raise ValueError(
            f"no base site registered for {class_name!r}. Register one with "
            "register_base_site(), or pass base_site explicitly."
        ) from None


ATTENTION_CLASS_REGISTRY: dict[str, str] = {}


def register_attention_class(model_class_name: str, attention_class_name: str) -> None:
    """Register the attention-module class a model class uses.

    :data:`ARCH_REGISTRY` is keyed by the attention class, e.g.
    ``"LlamaAttention"``. A model's config names only the model class, e.g.
    ``"LlamaForCausalLM"``. With this link, code can read head counts from a
    config without loading the model.

    :param model_class_name: Class name of the whole model, as in
        ``config.architectures``.
    :param attention_class_name: A key of :data:`ARCH_REGISTRY`.
    """
    ATTENTION_CLASS_REGISTRY[model_class_name] = attention_class_name


def resolve_attention_class_name(model_class_name: str) -> str | None:
    """Return the attention class name registered for ``model_class_name``, or ``None``."""
    if model_class_name not in ATTENTION_CLASS_REGISTRY:
        _load_support(model_class_name)
    return ATTENTION_CLASS_REGISTRY.get(model_class_name)


RANK_AGNOSTIC_REGISTRY: dict[str, Callable[..., object]] = {}


def register_rank_agnostic(class_name: str, patch_fn: Callable[..., object]) -> None:
    """Register the function that makes a model class accept leading world dims.

    Under a ChiRho counterfactual a site's value gains world dims on the left.
    Stock model code breaks on that. The patch, e.g.
    :func:`~hydra.models.gpt2.make_rank_agnostic`, fixes the model in place and
    keeps its weights.

    :param class_name: Class name of the whole model.
    :param patch_fn: Takes a model, patches it in place, and returns it.
    """
    RANK_AGNOSTIC_REGISTRY[class_name] = patch_fn


def resolve_rank_agnostic(model: object) -> Callable[..., object]:
    """Return the registered patch function for the class of ``model``.

    :raises ValueError: If the class has none. Register one with
        :func:`register_rank_agnostic`.
    """
    class_name = type(model).__name__
    if class_name not in RANK_AGNOSTIC_REGISTRY:
        _load_support(class_name)
    try:
        return RANK_AGNOSTIC_REGISTRY[class_name]
    except KeyError:
        raise ValueError(
            f"no rank-agnostic patch registered for {class_name!r}. Register one with register_rank_agnostic()."
        ) from None


def resolve_head_spec(attn_module: object, proj_name: str, hook_type: str) -> HeadSpec | None:
    """Return the head layout of one projection's activation, or ``None`` if it does not split.

    Example, for a GPT-2 attention module ``attn`` with 4 heads of 8 features::

        resolve_head_spec(attn, "c_proj", "in")   # HeadSpec(4, 8, "contiguous")
        resolve_head_spec(attn, "c_proj", "out")  # None: the output mixes the heads

    :param attn_module: The attention module that contains the projection.
    :param proj_name: The projection's attribute name, e.g. ``"c_proj"``.
    :param hook_type: ``"in"`` or ``"out"``.
    """
    arch = ARCH_REGISTRY.get(type(attn_module).__name__)
    if arch is None:
        return None
    role = arch.projections.get(proj_name)
    if role is None or role.side != hook_type:
        return None
    n_heads = arch.n_heads(attn_module) if role.heads == "q" else arch.n_kv_heads(attn_module)
    head_dim = arch.head_dim(attn_module)
    if n_heads is None or head_dim is None:
        return None
    return HeadSpec(n_heads=int(n_heads), head_dim=int(head_dim), layout=role.layout)


def resolve_head_override(
    override: object, resolve_default: Callable[[], HeadSpec | None]
) -> tuple[HeadSpec | None, set[int] | None]:
    """Read one ``split_heads`` entry as ``(layout, head_indices)``.

    * A :class:`HeadSpec` gives the layout, with every head.
    * ``(HeadSpec, indices)`` gives the layout and the heads to keep.
    * A list or set of indices keeps those heads of the registered layout.
    * ``None``, for a site with no entry, gives the registered layout with every head.

    ``head_indices`` of ``None`` means every head. The layout is ``None`` if
    neither the entry nor the registry gives one.

    :param override: The entry.
    :param resolve_default: Returns the registered layout. Called only when the
        entry gives none.
    """
    if isinstance(override, HeadSpec):
        return override, None
    if isinstance(override, tuple) and len(override) == 2 and isinstance(override[0], HeadSpec):
        spec, indices = override
        return spec, set(indices)
    subset = set(override) if isinstance(override, (list, set)) else None
    return resolve_default(), subset


def resolve_head_sites(
    split_heads: Mapping[str, object],
    base: str,
    resolve_default: Callable[[], HeadSpec | None],
    width: int | None,
) -> list[tuple[str, slice]] | None:
    """Return ``(head_site_name, column_slice)`` for each head site of ``base``, or ``None``.

    :class:`~hydra.utils.wrapper.HookedModel` and :func:`~hydra.graph.expand_heads`
    both call this, so a wrapped model and its graph get the same head sites. A
    site with no ``split_heads`` entry gets every head of its registered layout.
    An entry of ``None`` turns head sites off. :func:`resolve_head_override`
    reads any other entry.

    :param split_heads: The caller's ``split_heads``, keyed by full site name.
    :param base: Full site name, e.g. ``"transformer.h.0.attn.c_proj:in"``.
    :param resolve_default: Returns the registered layout of the site, or ``None``.
    :param width: Width of the activation's last dimension, or ``None`` if unknown.
    :raises ValueError: If an explicit entry gives no layout or no heads, if the
        layout's width differs from ``width``, or if two head slices overlap.
    """
    explicit = base in split_heads
    override = split_heads.get(base)
    if explicit and override is None:
        return None
    spec, subset = resolve_head_override(override, resolve_default)

    if spec is None:
        if explicit:
            raise ValueError(
                f"split_heads key '{base}' does not resolve to a head-separable site: the head "
                f"registry has no geometry for this side of the module, and no HeadSpec was given. "
                f"An output projection is often head-separable on ':in' rather than ':out'."
            )
        return None

    if width is not None and spec.width != width:
        raise ValueError(
            f"Head geometry for site '{base}' expects last-dim width {spec.width} "
            f"(n_heads={spec.n_heads} x head_dim={spec.head_dim}"
            f"{' x 3 for qkv' if spec.layout == 'qkv' else ''}), but the activation's last "
            f"dimension is {width}. The site may not be head-separable on this side (e.g. "
            f"':out' of an output projection rather than ':in'), or the geometry is wrong."
        )

    sites = spec.column_sites(base, heads=subset)
    if not sites and explicit:
        requested = sorted(subset) if subset is not None else "all"
        raise ValueError(
            f"split_heads entry for '{base}' requested head indices {requested}, but the site "
            f"has {spec.n_heads} heads (valid indices: 0..{spec.n_heads - 1}); no head sites "
            f"were produced."
        )
    # The wrapper writes all replaced heads into one copy of the activation, so
    # overlapping slices would overwrite each other.
    ordered = sorted(sites, key=lambda s: s[1].start)
    for (_, a), (_, b) in zip(ordered, ordered[1:]):
        if a.stop > b.start:
            raise ValueError(
                f"Head geometry for site '{base}' produced overlapping slices {a} and {b}. "
                f"Check the registered or explicit HeadSpec."
            )
    return sites


def position_entries(site: str, spec: object) -> list[tuple[object, int]]:
    """Read one ``split_positions`` entry as ``(name_tag, token_index)`` pairs.

    A list of indices names each position site ``:pos{i}``, with ``i`` as
    written: ``[-1]`` gives ``:pos-1``. A ``{label: index}`` dict names it
    ``:pos{label}``. :class:`~hydra.utils.wrapper.HookedModel` and
    :func:`~hydra.graph.expand_positions` both call this, then check the
    indices against the token axis.

    :param site: Full site name, for error messages.
    :param spec: The ``split_positions`` entry.
    :raises ValueError: If ``spec`` is neither a list nor a dict, a label
        contains ``':'``, or an index is not an int.
    """
    if isinstance(spec, Mapping):
        items: list[tuple[object, object]] = list(spec.items())
    elif isinstance(spec, (list, tuple, set)):
        items = [(i, i) for i in spec]
    else:
        raise ValueError(
            f"split_positions[{site!r}] must be a list of token indices or a "
            f"{{label: index}} dict, got {type(spec).__name__}."
        )
    for tag, index in items:
        if ":" in str(tag):
            raise ValueError(f"split_positions label {tag!r} for site '{site}' may not contain ':'.")
        if not isinstance(index, int) or isinstance(index, bool):
            raise ValueError(f"split_positions index {index!r} for site '{site}' must be an int.")
    return items  # type: ignore[return-value]


def _cfg(module: object, *names: str, default: object = None) -> object:
    """Return the first of ``names`` found on ``module`` or its ``config``, else ``default``."""
    for name in names:
        if hasattr(module, name):
            return getattr(module, name)
    cfg = getattr(module, "config", None)
    if cfg is not None:
        for name in names:
            if hasattr(cfg, name):
                return getattr(cfg, name)
    return default


# Built-in head layouts.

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

# Llama, Qwen2, Qwen3 and Gemma-2 attention share one layout.
_LLAMA_FAMILY = ArchSpec(
    n_heads=lambda m: _cfg(m, "num_attention_heads"),
    n_kv_heads=lambda m: _cfg(m, "num_key_value_heads"),
    head_dim=lambda m: _cfg(m, "head_dim"),
    projections={
        "q_proj": ProjRole(side="out", layout="contiguous", heads="q"),
        "k_proj": ProjRole(side="out", layout="contiguous", heads="kv"),
        "v_proj": ProjRole(side="out", layout="contiguous", heads="kv"),
        "o_proj": ProjRole(side="in", layout="contiguous", heads="q"),
    },
)
for _attention in ("LlamaAttention", "Qwen2Attention", "Qwen3Attention", "Gemma2Attention"):
    register_arch(_attention, _LLAMA_FAMILY)

# hydra.models.toy registers ToyGPT's base site the same way.
register_base_site("GPT2LMHeadModel", "transformer.h.0:in")
register_base_site("LlamaModel", "layers.0:in")
register_base_site("LlamaForCausalLM", "model.layers.0:in")
register_base_site("Qwen2ForCausalLM", "model.layers.0:in")
register_base_site("Qwen3Model", "layers.0:in")
register_base_site("Qwen3ForCausalLM", "model.layers.0:in")
register_base_site("Gemma2ForCausalLM", "model.layers.0:in")

register_attention_class("GPT2LMHeadModel", "GPT2Attention")
register_attention_class("GPT2Model", "GPT2Attention")
register_attention_class("LlamaForCausalLM", "LlamaAttention")
register_attention_class("LlamaModel", "LlamaAttention")
register_attention_class("Qwen2ForCausalLM", "Qwen2Attention")
register_attention_class("Qwen3ForCausalLM", "Qwen3Attention")
register_attention_class("Qwen3Model", "Qwen3Attention")
register_attention_class("Gemma2ForCausalLM", "Gemma2Attention")


@dataclasses.dataclass(frozen=True)
class SiteName:
    """The parts of a site name ``<module_path>:<in|out>[:head<N>[:<q|k|v>]][:pos<label>]``.

    ``"transformer.h.0.attn.c_attn:out:head3:q:posEND"`` has module path
    ``transformer.h.0.attn.c_attn``, hook ``out``, head 3, qkv ``q`` and
    position label ``END``.

    :param module_path: Dotted path of the module.
    :param hook: ``"in"`` or ``"out"``.
    :param head: Head index, or ``None`` for a whole site.
    :param qkv: ``"q"``, ``"k"`` or ``"v"`` for a head of a qkv layout, else ``None``.
    :param position_label: The label after ``:pos``, or ``None``.
    """

    module_path: str
    hook: Literal["in", "out"]
    head: int | None = None
    qkv: Literal["q", "k", "v"] | None = None
    position_label: str | None = None


def parse_site_name(site: str) -> SiteName | None:
    """Split a site name into a :class:`SiteName`, or return ``None`` if it has another form.

    A plain module path, with no ``:in`` or ``:out``, gives ``None``. Graph code
    calls this on every node, plain modules included.
    """
    parts = site.split(":")
    if len(parts) < 2 or parts[1] not in ("in", "out"):
        return None
    module_path, hook = parts[0], parts[1]
    rest = parts[2:]

    head: int | None = None
    qkv: Literal["q", "k", "v"] | None = None
    if rest and rest[0].startswith("head") and rest[0][4:].isdigit():
        head = int(rest[0][4:])
        rest = rest[1:]
        if rest and rest[0] in ("q", "k", "v"):
            qkv = rest[0]  # type: ignore[assignment]
            rest = rest[1:]

    position_label: str | None = None
    if rest and rest[0].startswith("pos"):
        position_label = rest[0][3:]
        rest = rest[1:]

    if rest:
        return None  # trailing junk that doesn't match the grammar

    return SiteName(module_path=module_path, hook=hook, head=head, qkv=qkv, position_label=position_label)  # type: ignore[arg-type]

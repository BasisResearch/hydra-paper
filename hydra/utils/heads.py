"""Architecture-keyed head geometry for per-head activation sites.

The :class:`HookedModel` wrapper splits a head-separable activation into one
:func:`pyro.sample` site per head, layered on top of the whole-matrix site.
Deciding *which* activations are head-separable, and with what geometry, cannot
be done from tensor shape alone:

* ``c_proj:in`` (concatenated per-head outputs) and ``c_proj:out`` (mixed across
  heads) have the *same* width but only the former is separable.
* GQA models (Llama) give ``k_proj``/``v_proj`` *fewer* heads than ``q_proj``.
* ``head_dim`` is not always ``hidden // num_heads`` (Llama sets it in config).

So separability is a property of role × side, resolved from a cached,
architecture-keyed registry rather than inferred.  Each entry maps an attention
module's class name to how its child projections expose heads.  Lookups are by
``type(module).__name__`` so importing the model libraries is never required.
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
    "register_readout_site",
    "resolve_readout_site",
    "READOUT_SITE_REGISTRY",
    "register_attention_class",
    "resolve_attention_class_name",
    "ATTENTION_CLASS_REGISTRY",
    "register_rank_agnostic",
    "resolve_rank_agnostic",
    "RANK_AGNOSTIC_REGISTRY",
    "LAZY_MODEL_MODULES",
    "SiteName",
    "parse_site_name",
    "short_site_label",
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

    :param side: ``"in"`` or ``"out"``, the hook side on which the projection's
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

    The registrations live next to the patch they describe, so a caller that
    never mentions :mod:`hydra.models.qwen3` still finds Qwen3 registered.
    Importing pulls in that architecture's ``transformers`` module, so it
    happens lazily, on the lookup that needs it.

    Unknown names and a failed import are both silent: the caller's own
    ``KeyError`` path already raises with a message naming the class.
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
    """Register ``site`` as ``class_name``'s whole-context entry point.

    A model's "base site" is the one pyro site name where swapping the traced
    activation swaps its entire input context, e.g. the factual prompt for a
    counterfactual alternative. By convention that is the ``:in`` hook of the
    first block in the model's repeated stack, the point every embedding and
    positional contribution has already merged into before any block-level
    computation runs.

    :func:`register_arch` keys on the attention submodule's class name, a
    per-block fact. The base site is a whole-model fact, so this keys on the
    top-level model's.

    :param class_name: The top-level model's ``type(model).__name__``.
    :param site: The pyro site name, e.g. ``"transformer.h.0:in"``.
    """
    BASE_SITE_REGISTRY[class_name] = site


def resolve_base_site(model: object) -> str:
    """Look up ``model``'s registered base site.

    :param model: A model instance, keyed by ``type(model).__name__``.
    :returns: The registered site name.
    :raises ValueError: If ``type(model).__name__`` has no registered base
        site. Register one, or pass the site explicitly.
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


READOUT_SITE_REGISTRY: dict[str, str] = {}


def register_readout_site(class_name: str, site: str) -> None:
    """Register ``site`` as ``class_name``'s readout site.

    A model's "readout site" is the one pyro site name whose logits are what a
    downstream reader scores an answer against, typically the language-modeling
    head's output at the final position, e.g. ``"lm_head:out:posEND"``.

    Keyed by the top-level model's class name, like :func:`register_base_site`.

    :param class_name: The top-level model's ``type(model).__name__``.
    :param site: The pyro site name.
    """
    READOUT_SITE_REGISTRY[class_name] = site


def resolve_readout_site(class_name: str, default: str | None = None) -> str:
    """Look up ``class_name``'s registered readout site.

    :param class_name: A top-level model's ``type(model).__name__``, or the
        architecture string off its ``AutoConfig``.
    :param default: Returned in place of raising when nothing is registered.
    :returns: The registered site name.
    :raises ValueError: If ``class_name`` has no registered readout site and no
        ``default`` was given. Register one with :func:`register_readout_site`.
    """
    if class_name not in READOUT_SITE_REGISTRY:
        _load_support(class_name)
    site = READOUT_SITE_REGISTRY.get(class_name, default)
    if site is None:
        raise ValueError(
            f"no readout site registered for {class_name!r}. Register one with "
            "register_readout_site(), or pass a default."
        )
    return site


ATTENTION_CLASS_REGISTRY: dict[str, str] = {}


def register_attention_class(model_class_name: str, attention_class_name: str) -> None:
    """Register ``model_class_name``'s attention submodule class name.

    :func:`register_arch` keys :data:`ARCH_REGISTRY` on the attention
    submodule's own class name, which is not recoverable from a bare
    ``AutoConfig`` alone. This is the missing link: a top-level model class,
    e.g. ``"LlamaForCausalLM"``, to the attention class registered for it, e.g.
    ``"LlamaAttention"``, so head geometry can be resolved from a config
    without instantiating the model.

    :param model_class_name: The top-level model's ``type(model).__name__``,
        or the architecture string off its ``AutoConfig``.
    :param attention_class_name: A key of :data:`ARCH_REGISTRY`.
    """
    ATTENTION_CLASS_REGISTRY[model_class_name] = attention_class_name


def resolve_attention_class_name(model_class_name: str) -> str | None:
    """Look up ``model_class_name``'s registered attention class name.

    :param model_class_name: The top-level model's ``type(model).__name__``,
        or the architecture string off its ``AutoConfig``.
    :returns: The matching key of :data:`ARCH_REGISTRY`, or ``None`` if nothing
        is registered.
    """
    if model_class_name not in ATTENTION_CLASS_REGISTRY:
        _load_support(model_class_name)
    return ATTENTION_CLASS_REGISTRY.get(model_class_name)


RANK_AGNOSTIC_REGISTRY: dict[str, Callable[..., object]] = {}


def register_rank_agnostic(class_name: str, patch_fn: Callable[..., object]) -> None:
    """Register ``patch_fn`` as ``class_name``'s rank-agnostic patch.

    A model's "rank-agnostic patch" makes it tolerate the leading world
    dimension chirho's counterfactual handlers prepend to a site's value, e.g.
    :func:`~hydra.models.gpt2.make_rank_agnostic` for GPT-2. It patches in
    place, preserves the weights, and leaves ordinary rank-3 input alone.

    Keyed by the top-level model's class name, like
    :func:`register_base_site`.

    :param class_name: The top-level model's ``type(model).__name__``.
    :param patch_fn: Callable that patches a model instance in place and
        returns it.
    """
    RANK_AGNOSTIC_REGISTRY[class_name] = patch_fn


def resolve_rank_agnostic(model: object) -> Callable[..., object]:
    """Look up ``model``'s registered rank-agnostic patch function.

    :param model: A model instance, keyed by ``type(model).__name__``.
    :returns: The registered patch function.
    :raises ValueError: If ``type(model).__name__`` has no registered patch.
        Register one with :func:`register_rank_agnostic`.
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
    """Resolve head geometry for one projection site, or ``None`` if not separable.

    Example::

        resolve_head_spec(attn, "c_proj", "in")   # HeadSpec(4, 8, "contiguous")
        resolve_head_spec(attn, "c_proj", "out")  # None: output mixes heads

    :param attn_module: The owning attention module (parent of the projection).
    :param proj_name: The projection's name (last path token), e.g. ``"c_proj"``.
    :param hook_type: ``"in"`` or ``"out"``, the site's hook side.
    :returns: A :class:`HeadSpec` when the projection is head-separable on this
        side under a registered architecture, else ``None``.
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
    """Resolve one ``split_heads`` entry against a site's registry-resolved default.

    :func:`resolve_head_sites` calls this. The default geometry arrives as a
    callable, so an ``override`` that carries its own geometry never looks it up.

    :param override: A :class:`HeadSpec`, a ``(HeadSpec, indices)`` pair, a
        list or set of head indices, or ``None`` for a site with no
        ``split_heads`` entry, which means the registry geometry and every head.
    :param resolve_default: Zero-argument callable returning the
        registry-resolved geometry for this site, or ``None`` if it isn't
        head-separable; called only when ``override`` doesn't supply its own
        geometry.
    :returns: ``(spec, subset)``. ``spec`` is ``None`` when the site is
        head-separable under neither the override nor the registry. ``subset``
        of ``None`` means every head.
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
    """Return the head sites of site ``base``, or ``None`` if it gets none.

    :class:`~hydra.utils.wrapper.HookedModel` and :func:`~hydra.graph.expand_heads`
    share this. A site with no ``split_heads`` entry gets every head of its
    registered geometry, and one with an entry of ``None`` gets no head sites.
    :func:`resolve_head_override` reads any other entry.

    :param split_heads: The caller's ``split_heads``, keyed by full site name.
    :param base: Full site name, e.g. ``"transformer.h.0.attn.c_proj:in"``.
    :param resolve_default: Returns the registered geometry of the site, or ``None``.
    :param width: The activation's last-dim width, or ``None`` if unknown.
    :returns: ``(head_site_name, column_slice)`` pairs, or ``None``.
    :raises ValueError: If an explicit entry yields no geometry or no head sites,
        if the geometry's width differs from ``width``, or if two head slices overlap.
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
    # The wrapper writes all head patches into one clone, so where slices
    # overlapped a later patch would overwrite an earlier one.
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
    written, so ``[-1]`` gives ``:pos-1``. A ``{label: index}`` dict names it
    ``:pos{label}``. :class:`~hydra.utils.wrapper.HookedModel` and
    :func:`~hydra.graph.expand_positions` share this, and each checks the
    indices against what it knows of the token axis.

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

register_arch(
    "Qwen2Attention",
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

register_arch(
    "Qwen3Attention",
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

register_arch(
    "Gemma2Attention",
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

# hydra.models.toy registers ToyGPT's base site the same way.
register_base_site("GPT2LMHeadModel", "transformer.h.0:in")
register_base_site("LlamaModel", "layers.0:in")
register_base_site("LlamaForCausalLM", "model.layers.0:in")
register_base_site("Qwen2ForCausalLM", "model.layers.0:in")
register_base_site("Qwen3Model", "layers.0:in")
register_base_site("Qwen3ForCausalLM", "model.layers.0:in")
register_base_site("Gemma2ForCausalLM", "model.layers.0:in")

# The four causal-LM variants all read their logits off a top-level "lm_head",
# at the final position of whatever's traced there.
register_readout_site("GPT2LMHeadModel", "lm_head:out:posEND")
register_readout_site("LlamaForCausalLM", "lm_head:out:posEND")
register_readout_site("Qwen2ForCausalLM", "lm_head:out:posEND")
register_readout_site("Qwen3ForCausalLM", "lm_head:out:posEND")
register_readout_site("Gemma2ForCausalLM", "lm_head:out:posEND")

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
    """Parsed components of a pyro site name produced by :func:`~hydra.graph.expand_heads` /
    :func:`~hydra.graph.expand_positions`: ``<module_path>:<in|out>[:head<N>[:<q|k|v>]][:pos<label>]``.

    :param module_path: The module's dotted path.
    :param hook: Which hook side the site is on, ``"in"`` or ``"out"``.
    :param head: The head index if this is a head-separable site, else ``None``.
    :param qkv: Which of ``"q"``, ``"k"``, ``"v"`` this site is, only set for a
        qkv-layout head site, else ``None``.
    :param position_label: The ``:pos<label>`` refinement if this site has been
        position-expanded, else ``None``.
    """

    module_path: str
    hook: Literal["in", "out"]
    head: int | None = None
    qkv: Literal["q", "k", "v"] | None = None
    position_label: str | None = None


def parse_site_name(site: str) -> SiteName | None:
    """Parse a pyro site name into its structural components.

    A bare module path (no ``:in``/``:out`` suffix), or any other
    non-matching string, returns ``None`` instead of raising. Callers scan
    every node in a graph, plain ones included, and need this safe to call on
    anything.

    :param site: A site name, e.g. produced by :func:`~hydra.graph.expand_heads`
        or :func:`~hydra.graph.expand_positions`, or a bare ``"<module>:<in|out>"``.
    :returns: The parsed :class:`SiteName`, or ``None`` if ``site`` doesn't
        match the grammar.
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


def short_site_label(site: str) -> str:
    """A short display label for a pyro site name, for a legend or an axis tick.

    Reads the layer index off the rightmost purely-numeric path component, so
    it needs no per-architecture registration: ``"transformer.h.9.attn.c_proj:in:head6"``
    and ``"model.layers.9.self_attn.o_proj:in:head6"`` both label ``"L9.H6"``.

    :param site: A site name, as :func:`parse_site_name` takes it.
    :returns: ``"L<n>.H<head>"`` for a head-separable site, ``"L<n>.<proj>"``
        for another site in a numbered layer, or ``site`` unchanged where no
        layer index can be found.
    """
    parsed = parse_site_name(site)
    if parsed is None:
        return site
    parts = parsed.module_path.split(".")
    layer = next((part for part in reversed(parts) if part.isdigit()), None)
    if layer is None:
        return site
    if parsed.head is not None:
        return f"L{layer}.H{parsed.head}"
    return f"L{layer}.{parts[-1]}"

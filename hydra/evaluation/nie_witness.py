"""Configuration, results, tasks and scoring helpers for the NIE witness experiment.

:class:`~hydra.evaluation.nie_witness_experiment.NieWitnessExperiment` ranks a
model's heads on one task and walks each ordering on that task and on control
tasks. A circuit removes the task's behaviour and leaves the controls intact. A
list of generally useful heads removes both.

The orderings come in three families:

- sampling: candidate sets scored by natural indirect effect under several
  witness regimes, turned into per-head scores by :func:`within_size_contrast`;
- training: a junta sampler trained on the same objective, for each witness
  regime and each of three ladders (annealing, flat at ``k=1``, reversed);
- baselines: gradient estimators, an exhaustive per-head grid, the sliced
  Wasserstein distance between each head's two prompt clouds, the published
  IOI circuit and random orders.

This module defines every class a saved ``result.pt`` holds. It also re-exports
``NieWitnessExperiment`` and :func:`~hydra.evaluation.nie_witness_experiment.run_cli`.
"""

from __future__ import annotations

import json
import math
import random
import re
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import torch
from loguru import logger
from matplotlib.colors import to_hex, to_rgb
from matplotlib.lines import Line2D
from matplotlib.typing import FillStyleType, RcKeyType
from transformers import AutoConfig

import hydra.models.gpt2  # noqa: F401  registers GPT-2's rank-agnostic patch
from hydra.datasets import (
    make_arithmetic_dataset,
    make_entity_tracking_v2_dataset,
    make_greater_than_dataset,
    make_induction_dataset,
    make_ioi_dataset,
    make_sva_dataset,
)
from hydra.datasets.mib_dataset import MIB_REPOS, make_mib_dataset
from hydra.estimands.mediation import logit_difference  # noqa: F401  (re-exported for callers of this module)
from hydra.learning.junta import JuntaTrace
from hydra.metrics.faithfulness import K_PROPORTIONS, circuit_model_distance, circuit_performance_ratio
from hydra.utils.heads import ARCH_REGISTRY, BASE_SITE_REGISTRY, parse_site_name, resolve_attention_class_name

if TYPE_CHECKING:
    from hydra.evaluation.nie_witness_experiment import NieWitnessExperiment, run_cli

__all__ = [
    "TASKS",
    "Baseline",
    "FaithfulnessCurve",
    "TransformerSites",
    "Gpt2Sites",
    "Qwen3Sites",
    "LlamaSites",
    "Qwen2Sites",
    "resolve_sites",
    "NieWitnessConfig",
    "NieWitnessExperiment",
    "NieWitnessResult",
    "Prompts",
    "Ranking",
    "WalkCurve",
    "configure_logging",
    "circuit_necessity_distance",
    "circuit_necessity_ratio",
    "leads",
    "kill_index",
    "necessity_curve",
    "share_removed",
    "unpatched",
    "run_cli",
]

INK, WEAK, GHOST = "#52514e", "#a8a6a0", "#dcdad4"
# Figures are drawn at their printed width, so these are the printed point sizes.
PAGE = 7.4  # inches, one text column
TITLE, PANEL, LABEL, TICK, KEY, ANNOT = 11.5, 10.5, 10.0, 9.0, 9.0, 8.5
PAPER_RC: dict[RcKeyType, Any] = {
    "font.family": "sans-serif",
    "font.sans-serif": ["TeX Gyre Heros", "Nimbus Sans", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": TICK,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.labelsize": LABEL,
    "axes.titlesize": PANEL,
    "xtick.labelsize": TICK,
    "ytick.labelsize": TICK,
    "legend.fontsize": KEY,
    "figure.titlesize": TITLE,
    "axes.linewidth": 0.7,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
    "savefig.pad_inches": 0.02,
}
FAMILY_COLOUR = {
    "sampling": ("#08306b", "#6baed6"),
    "training": ("#00441b", "#74c476"),
    "baselines": ("#7f2704", "#fdae6b"),
}
DASHES = ("-", (0, (4, 2)), (0, (1, 1.4)), (0, (3, 1, 1, 1)), (0, (6, 2, 1, 2)), (0, (2, 2)))
# Marker and fill per witness regime. Circles fill as more of the pool is held.
# The integrated regimes get their own shapes.
REGIME_MARKER: dict[str, tuple[str, FillStyleType]] = {
    "free": ("o", "none"),
    "half held": ("o", "left"),
    "held": ("o", "full"),
    "integrated": ("s", "full"),
    "integrated full range": ("D", "full"),
    "": ("X", "full"),  # the baselines pin nothing and sweep nothing
}
# Share of a score's headroom left when a task counts as gone, the same for every score.
KILL_RESIDUAL = 0.1
# The walk row that decides when each task is gone.
# :func:`hydra.evaluation.nie_witness_figures._kill_criterion` falls back to
# margin_removed where the named row has no headroom on the run.
KILL_CRITERION: dict[str, str] = {
    "ioi": "top1",
    "sva": "answer_over_foil",
    "greater_than": "answer_over_foil",
    "induction": "top1",
    "arithmetic": "top1",
}
# Label of the random-order floor: the mean over ``config.random_orders``
# shuffles. Each shuffle carries :func:`shuffle_label` until
# :func:`collapse_shuffles` folds them into this one entry.
RANDOM_LABEL = "random order"


def shuffle_label(draw: int) -> str:
    """Return the label of the ``draw``-th shuffle, e.g. ``"random order (3)"``."""
    return f"{RANDOM_LABEL} ({draw})"


# Short score names for captions.
SHORT_SCORE = {
    "margin_removed": "margin removed",
    "top1": "top-1",
    "top5": "top-5",
    "answer_over_foil": "answer over foil",
}
CHANCE = 0.5  # floor of answer_over_foil: the foil wins as often as the answer


def configure_logging(level: str = "INFO") -> None:
    """Replace loguru's sinks with one stderr sink at ``level``.

    The default ``"INFO"`` hides the DEBUG line ``PCI.sample`` logs on every call.
    """
    logger.remove()
    logger.add(sys.stderr, level=level, format="<green>{time:HH:mm:ss}</green> | <level>{message}</level>")


# ---------------------------------------------------------------------------
# Model site layouts
# ---------------------------------------------------------------------------
#
# Head counts, layer counts and the projection that takes the concatenated head
# outputs come from hydra.utils.heads's architecture registry, which HookedModel
# also uses to split heads. The MLP write site and the token embedding path are
# not in the registry and live in _BLOCK_LAYOUT.


@dataclass(frozen=True)
class TransformerSites:
    """Site names, head layout and readout site for one transformer checkpoint.

    Build one with :func:`resolve_sites`, or with :func:`Gpt2Sites`,
    :func:`Qwen3Sites`, :func:`LlamaSites` or :func:`Qwen2Sites` when the layer
    and head counts are known.

    Example: ``Gpt2Sites().head(9, 6)`` is ``"transformer.h.9.attn.c_proj:in:head6"``.
    """

    layers: int
    heads_per_layer: int
    top_level_class: str
    block_prefix: str  # e.g. "transformer.h.{layer}"
    attn_attr: str  # e.g. "attn" or "self_attn"
    attn_proj: str  # e.g. "c_proj" or "o_proj"
    mlp_attr: str  # e.g. "mlp"
    mlp_proj: str  # e.g. "c_proj" or "down_proj"
    embed_attr: str  # e.g. "wte" or "embed_tokens"
    logits_site: str = "lm_head:out:posEND"

    def _block(self, layer: int) -> str:
        return self.block_prefix.format(layer=layer)

    def head(self, layer: int, head: int) -> str:
        return f"{self._block(layer)}.{self.attn_attr}.{self.attn_proj}:in:head{head}"

    def mlp(self, layer: int) -> str:
        return f"{self._block(layer)}.{self.mlp_attr}.{self.mlp_proj}:out"

    def all_heads(self) -> list[str]:
        return [self.head(layer, head) for layer in range(self.layers) for head in range(self.heads_per_layer)]

    def all_mlps(self) -> list[str]:
        return [self.mlp(layer) for layer in range(self.layers)]

    def short(self, site: str) -> str:
        return short_site_label(site)

    def _block_module(self, model: Any, layer: int) -> Any:
        list_path = self.block_prefix.rsplit(".", 1)[0]  # "transformer.h.{layer}" -> "transformer.h"
        module_list = _navigate(model, list_path)
        return module_list[layer]

    def attention_projections(self, model: Any) -> list[torch.nn.Module]:
        """Return each layer's projection whose input is the concatenated head outputs."""
        return [
            getattr(getattr(self._block_module(model, layer), self.attn_attr), self.attn_proj)
            for layer in range(self.layers)
        ]

    def mlp_projections(self, model: Any) -> list[torch.nn.Module]:
        return [
            getattr(getattr(self._block_module(model, layer), self.mlp_attr), self.mlp_proj)
            for layer in range(self.layers)
        ]

    def token_embedding(self, model: Any) -> torch.nn.Module:
        root = self.block_prefix.rsplit(".", 1)[0].rsplit(".", 1)[0]  # "transformer.h" -> "transformer"
        return getattr(_navigate(model, root), self.embed_attr)


def _navigate(obj: Any, dotted: str) -> Any:
    """Follow a dotted attribute path from ``obj``, one ``getattr`` per part."""
    for part in dotted.split("."):
        obj = getattr(obj, part)
    return obj


# Block attributes hydra.utils.heads's registry does not carry, keyed on the
# attention class name ARCH_REGISTRY uses.
_BLOCK_LAYOUT: dict[str, tuple[str, str, str, str]] = {
    # attention class -> (attn_attr, mlp_attr, mlp_proj, embed_attr)
    "GPT2Attention": ("attn", "mlp", "c_proj", "wte"),
    "LlamaAttention": ("self_attn", "mlp", "down_proj", "embed_tokens"),
    "Qwen2Attention": ("self_attn", "mlp", "down_proj", "embed_tokens"),
    "Qwen3Attention": ("self_attn", "mlp", "down_proj", "embed_tokens"),
    # the MLP site is down_proj's output, before Gemma-2's post-feedforward norm
    "Gemma2Attention": ("self_attn", "mlp", "down_proj", "embed_tokens"),
}


def _in_side_projection(attention_class: str) -> str:
    """Return the projection :data:`ARCH_REGISTRY` lists as taking the concatenated head outputs."""
    for name, role in ARCH_REGISTRY[attention_class].projections.items():
        if role.side == "in":
            return name
    raise ValueError(f"{attention_class!r} has no input-side head-separable projection registered")


def _block_prefix_for(top_level_class: str) -> str:
    """Return the layer stack's path template, built from :data:`BASE_SITE_REGISTRY`.

    GPT-2's base site ``"transformer.h.0:in"`` gives ``"transformer.h.{layer}"``.
    """
    base_site = resolve_base_site_for(top_level_class)
    block_path = base_site.split(":", 1)[0]
    prefix, _, last = block_path.rpartition(".")
    if not last.isdigit():
        raise ValueError(f"base site {base_site!r} for {top_level_class!r} does not end in a layer index")
    return f"{prefix}.{{layer}}"


def resolve_base_site_for(top_level_class: str) -> str:
    """Look up ``top_level_class`` in :data:`BASE_SITE_REGISTRY`, raising ``ValueError`` if absent."""
    if top_level_class not in BASE_SITE_REGISTRY:
        raise ValueError(f"no base site registered for {top_level_class!r}; needed to place its layer stack")
    return BASE_SITE_REGISTRY[top_level_class]


def _sites_for(
    attention_class: str, top_level_class: str, layers: int, heads_per_layer: int, logits_site: str
) -> TransformerSites:
    """Assemble a :class:`TransformerSites` from the registry plus :data:`_BLOCK_LAYOUT`."""
    if attention_class not in _BLOCK_LAYOUT:
        raise ValueError(
            f"no MLP/embedding layout for {attention_class!r}; add a row to _BLOCK_LAYOUT beside the others."
        )
    attn_attr, mlp_attr, mlp_proj, embed_attr = _BLOCK_LAYOUT[attention_class]
    return TransformerSites(
        layers=layers,
        heads_per_layer=heads_per_layer,
        top_level_class=top_level_class,
        block_prefix=_block_prefix_for(top_level_class),
        attn_attr=attn_attr,
        attn_proj=_in_side_projection(attention_class),
        mlp_attr=mlp_attr,
        mlp_proj=mlp_proj,
        embed_attr=embed_attr,
        logits_site=logits_site,
    )


def Gpt2Sites(layers: int = 12, heads_per_layer: int = 12, logits_site: str = "lm_head:out:posEND") -> TransformerSites:
    """GPT-2 small's site layout, at its published size by default."""
    return _sites_for("GPT2Attention", "GPT2LMHeadModel", layers, heads_per_layer, logits_site)


def Qwen3Sites(layers: int, heads_per_layer: int, logits_site: str = "lm_head:out:posEND") -> TransformerSites:
    """A Qwen3 checkpoint's site layout; read ``layers`` and ``heads_per_layer`` off its config.

    Heads are the inputs of ``o_proj`` and the MLP writes through ``down_proj``.
    """
    return _sites_for("Qwen3Attention", "Qwen3ForCausalLM", layers, heads_per_layer, logits_site)


def LlamaSites(layers: int, heads_per_layer: int, logits_site: str = "lm_head:out:posEND") -> TransformerSites:
    """A Llama checkpoint's site layout; ``layers``/``heads_per_layer`` come off its config."""
    return _sites_for("LlamaAttention", "LlamaForCausalLM", layers, heads_per_layer, logits_site)


def Qwen2Sites(layers: int, heads_per_layer: int, logits_site: str = "lm_head:out:posEND") -> TransformerSites:
    """A Qwen2 checkpoint's site layout; ``layers``/``heads_per_layer`` come off its config."""
    return _sites_for("Qwen2Attention", "Qwen2ForCausalLM", layers, heads_per_layer, logits_site)


def short_site_label(site: str) -> str:
    """A short display label for a pyro site name, for a legend or an axis tick.

    Reads the layer index off the rightmost purely-numeric path component, so
    it needs no per-architecture registration: ``"transformer.h.9.attn.c_proj:in:head6"``
    and ``"model.layers.9.self_attn.o_proj:in:head6"`` both label ``"L9.H6"``.

    :param site: A site name, as :func:`~hydra.utils.heads.parse_site_name` takes it.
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


def resolve_sites(model_name: str) -> TransformerSites:
    """Return the site layout for a checkpoint, keyed on its architecture.

    Head and layer counts come from :data:`~hydra.utils.heads.ARCH_REGISTRY` and
    the checkpoint's config, the sources :class:`~hydra.utils.wrapper.HookedModel`
    reads.

    :param model_name: A HuggingFace model id, e.g. ``NieWitnessConfig.model_name``.
    :returns: The checkpoint's :class:`TransformerSites`.
    :raises ValueError: If the architecture has no attention class registered
        (:func:`~hydra.utils.heads.register_attention_class`), no MLP/embedding
        layout (:data:`_BLOCK_LAYOUT`), or its layer/head counts cannot be read
        off its config.
    """
    config = AutoConfig.from_pretrained(model_name)
    architecture = (config.architectures or [""])[0]
    attention_class = resolve_attention_class_name(architecture)
    if attention_class is None:
        raise ValueError(
            f"no attention class registered for {architecture!r} ({model_name}); "
            "register one with hydra.utils.heads.register_attention_class."
        )
    heads_per_layer = ARCH_REGISTRY[attention_class].n_heads(config)
    layers = getattr(config, "num_hidden_layers", None) or getattr(config, "n_layer", None)
    if heads_per_layer is None or layers is None:
        raise ValueError(f"could not read layer/head counts for {architecture!r} ({model_name}) off its config")
    return _sites_for(attention_class, architecture, int(layers), int(heads_per_layer), "lm_head:out:posEND")


# The IOI circuit of Wang et al. (2022), "Interpretability in the Wild", in
# GPT-2 small: 26 heads in seven classes, as (class, ((layer, head), ...)).
#
# Classes go in order of the effect the paper reports, under top_signed's sign
# convention:
#
#   name mover           large drop in logit difference
#   S-inhibition         significant drop
#   induction            acts on the S-inhibition heads' values
#   duplicate token      same indirect path as induction
#   previous token       feeds induction
#   backup name mover    >2% effect, once the name movers are patched
#   negative name mover  patching raises the margin, so these rank last
#
# Within a class, heads follow the authors' released code
# (ArthurConmy/Automatic-Circuit-Discovery acdc/ioi/utils.py; ARENA's
# ioi_circuit_extraction.py agrees).
#
# Wang patches each class at one token position (END, S2 or S1+1). These
# candidates patch every position, so this baseline patches more than the
# paper's circuit. At k=26 the walk covers exactly the published heads.
WANG_IOI_CIRCUIT: tuple[tuple[str, tuple[tuple[int, int], ...]], ...] = (
    ("name mover", ((9, 9), (10, 0), (9, 6))),
    ("S-inhibition", ((7, 3), (7, 9), (8, 6), (8, 10))),
    ("induction", ((5, 5), (5, 8), (5, 9), (6, 9))),
    ("duplicate token", ((0, 1), (0, 10), (3, 0))),
    ("previous token", ((2, 2), (4, 11))),
    ("backup name mover", ((10, 10), (10, 6), (10, 2), (10, 1), (11, 2), (9, 7), (9, 0), (11, 9))),
    ("negative name mover", ((10, 7), (11, 10))),
)


def wang_ordering(sites: TransformerSites, candidates: Sequence[str], seed: int = 0) -> list[str]:
    """Order ``candidates`` with :data:`WANG_IOI_CIRCUIT` first and the rest shuffled.

    :param sites: GPT-2's site layout, which names the head writes.
    :param candidates: The pool to rank. Circuit heads missing from it are skipped.
    :param seed: Seeds the shuffle of the non-circuit candidates, so their pool
        order (by layer) does not shape the curve past the circuit.
    :returns: An ordering over exactly ``candidates``.
    """
    pool = list(candidates)
    in_pool = set(pool)
    circuit = [
        site
        for _, heads in WANG_IOI_CIRCUIT
        for site in (sites.head(layer, head) for layer, head in heads)
        if site in in_pool
    ]
    rest = [site for site in pool if site not in set(circuit)]
    random.Random(seed).shuffle(rest)
    return circuit + rest


# ---------------------------------------------------------------------------
# Tasks
# ---------------------------------------------------------------------------

TaskFactory = Callable[[int, Any, int], tuple[Any, Any]]


def _ioi(n: int, tokenizer: Any, seed: int) -> tuple[Any, Any]:
    return make_ioi_dataset(N=n, tokenizer=tokenizer, seed=seed)


def _sva(n: int, tokenizer: Any, seed: int) -> tuple[Any, Any]:
    return make_sva_dataset("simple", n=n, tokenizer=tokenizer, seed=seed)


def _separator_fuses(tokenizer: Any) -> bool:
    """Return whether ``tokenizer`` encodes ``" 94"`` as a single token.

    The walk scores the token at ``lm_head:out:posEND``, so the answer's first
    token must include the space when the tokenizer fuses it (GPT-2), and the
    prompt must end in the space when it does not (Qwen spells ``[" ", "9", "4"]``).
    A prompt ending in a bare space is off-distribution for GPT-2.
    """
    return len(tokenizer.encode(" 94", add_special_tokens=False)) == 1


def _arithmetic(n: int, tokenizer: Any, seed: int) -> tuple[Any, Any]:
    # filter_single_token=False keeps Qwen's records, whose two-digit sums span
    # several tokens; correct_tokenIDs holds the answer's first content token.
    # answer_digits=2 gives every model the same pool, and gives answer and foil
    # the same width so answer_over_foil compares like with like.
    return make_arithmetic_dataset(
        "addition",
        "random",
        n=n,
        tokenizer=tokenizer,
        seed=seed,
        filter_single_token=False,
        answer_digits=2,
        space_in_prompt=not _separator_fuses(tokenizer),
    )


def _greater_than(n: int, tokenizer: Any, seed: int) -> tuple[Any, Any]:
    return make_greater_than_dataset(n=n, tokenizer=tokenizer, seed=seed)


def _induction(n: int, tokenizer: Any, seed: int) -> tuple[Any, Any]:
    return make_induction_dataset(n=n, tokenizer=tokenizer, seed=seed)


def _mib(task: str, n: int, tokenizer: Any, seed: int) -> tuple[Any, Any]:
    return make_mib_dataset(task, n, tokenizer, seed, split="train")


def _entity_tracking_v2(n: int, tokenizer: Any, seed: int) -> tuple[Any, Any]:
    return make_entity_tracking_v2_dataset(n=n, tokenizer=tokenizer, seed=seed)


TASKS: dict[str, TaskFactory] = {
    "ioi": _ioi,
    "sva": _sva,
    "arithmetic": _arithmetic,
    "greater_than": _greater_than,
    "induction": _induction,
    "entity_tracking_v2": _entity_tracking_v2,
    # MIB's circuit-track tasks, read off its train split (hydra.datasets.mib_dataset).
    **{f"mib_{task}": partial(_mib, task) for task in MIB_REPOS},
}
# Task names as figure titles print them.
TASK_LABEL = {
    "ioi": "IOI",
    "sva": "SVA",
    "arithmetic": "Arithmetic",
    "greater_than": "Greater-Than",
    "induction": "Induction",
    "entity_tracking_v2": "Entity-Tracking-v2",
}


@dataclass
class Prompts:
    """One task's prompt pairs, all of one token length."""

    task: str
    clean: list[str]
    alternative: list[str]
    correct_ids: list[int]
    incorrect_ids: list[int]

    def __len__(self) -> int:
        return len(self.clean)

    def subset(self, indices: Sequence[int]) -> Prompts:
        return Prompts(
            task=self.task,
            clean=[self.clean[i] for i in indices],
            alternative=[self.alternative[i] for i in indices],
            correct_ids=[self.correct_ids[i] for i in indices],
            incorrect_ids=[self.incorrect_ids[i] for i in indices],
        )


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# (set size k, number of sets drawn) for the NIE sweep.
DRAWS_PER_K = ((144, 20), (96, 60), (72, 120), (48, 90), (32, 60), (16, 45), (4, 30), (1, 30))
# Ladder tags a junta arm may carry in place of explicit rungs. ``None`` takes
# the config's narrowing ``junta_k_ladder``; RISING_LADDER walks those rungs in
# reverse; FLAT_LADDER puts one candidate in each world throughout. Tags are
# resolved against the pool at training time.
FLAT_LADDER = "flat"
RISING_LADDER = "rising"

# Annealing rungs as shares of the candidate pool: (72, 32, 16, 4) of 144.
# Scaling rungs with the pool keeps each candidate's draws per run constant.
JUNTA_LADDER_SHARES = (1 / 2, 2 / 9, 1 / 9, 1 / 36)


def scaled_ladder(pool: int, shares: Sequence[float] = JUNTA_LADDER_SHARES) -> tuple[int, ...]:
    """Return the annealing rungs for a pool of ``pool`` candidates.

    Example: ``scaled_ladder(144)`` is ``(72, 32, 16, 4)``.

    :param pool: How many candidates the run ranks.
    :param shares: Rung sizes as shares of the pool, descending.
    :returns: Rungs of at least one candidate, with consecutive duplicates dropped.
    """
    rungs: list[int] = []
    for share in shares:
        rung = max(1, min(pool, round(share * pool)))
        if not rungs or rung != rungs[-1]:
            rungs.append(rung)
    return tuple(rungs)


# (label, share of the witness pool held, ladder): every ladder at every regime.
JUNTA_ARMS = tuple(
    (f"{regime}{suffix}", share, ladder)
    for suffix, ladder in (("", None), (" (k=1)", FLAT_LADDER), (" (reverted)", RISING_LADDER))
    for regime, share in (("free", 0.0), ("half held", 0.5), ("held", 1.0))
)


@dataclass(frozen=True)
class NieWitnessConfig:
    """Settings of one :class:`~hydra.evaluation.nie_witness_experiment.NieWitnessExperiment` run.

    Example: ``NieWitnessConfig(task="sva", model_name="gpt2")`` runs at full
    size; ``NieWitnessConfig.smoke_test("sva")`` runs every stage on a CPU in minutes.

    :param name: Directory name under ``root``. ``None`` derives one from the
        settings that change the compute (see :attr:`slug`). A fixed name can
        overwrite a run made under another configuration.
    :param candidate_pool: ``"heads"`` ranks the attention head writes (144 for
        GPT-2, 448 for Qwen3-1.7B). ``"heads_and_mlp"`` adds one MLP write per
        layer, which arithmetic and greater-than need: their published circuits
        run through the MLPs. :func:`~hydra.graph.site_to_node` maps an MLP
        site (``...mlp.c_proj:out``) to its graph node. ``WitnessSampler`` keeps
        a candidate out of its own witness set.
    :param witness_pool: Sites that may be held fixed while a candidate moves.
        ``None`` follows ``candidate_pool``. With MLP writes out of the witness
        pool, a candidate's score includes any effect that passes through them.
    :param objective: The score of a candidate set, for every ranking and every
        trained arm. ``"nie"`` is the natural indirect effect.
        ``"pie"`` is the pure indirect effect
        (:func:`~hydra.estimands.mediation.pure_indirect_effect`) on a
        ``base="alternative"`` draw, at the same cost as ``"nie"``.
        ``"nie_plus_pie"`` (:func:`~hydra.estimands.mediation.nie_plus_pie`)
        and ``"nie_pie_bottleneck"`` combine both on one ``base="both"`` draw,
        at twice the forward passes of ``"nie"``.
    :param world_batch: Worlds per forward pass. It bounds peak memory and does
        not change the numbers.
    :param score_chunk: Candidate sets per ``PCI.sample`` call. It bounds peak
        memory and changes the numbers: the held and integrated regimes draw
        witnesses per chunk. Runs to be compared need the same value.
    :param score_prompt_batch: Prompt pairs per ``PCI.sample`` call in
        :meth:`~hydra.evaluation.nie_witness_worldrunner._WorldRunnerMixin._run_sets`.
        ``None`` scores the whole train pool in one call. A smaller value bounds
        memory along the pair axis, e.g. for ``"nie_plus_pie"``, and does not
        change the numbers.
    :param oversample: Multiple of ``n_pairs`` to request from the dataset
        before the modal-length filter. Arithmetic mixes templates of several lengths.
    :param train_split: Share of the kept pairs that rank heads. The rest
        evaluate. ``1.0`` evaluates on the ranking prompts.
    :param k_walk: Circuit sizes the walk patches. ``k=0`` patches nothing and
        anchors each curve at the unpatched model.
    :param faithfulness_proportions: Shares of the candidate pool at which the
        faithfulness curve is read, each rounded up to whole candidates. The
        default is the ten-rung ladder of Mueller et al. (2025), which ends at
        the whole pool, as CPR and CMD require. ``None`` reads every size from
        one to the pool, at about twenty times the forward passes.
    :param other_tasks: Control tasks. ``None`` uses every other non-MIB key of
        :data:`TASKS`.
    :param transfer_ablation: ``"paired"`` patches a control task's sites to
        their values on that task's alternative prompts. ``"mean"`` patches them
        to the per-position mean over its clean prompts.
    :param figure_titles: Draw each caption on the figure. Captions go to
        ``figures/captions.txt`` either way.
    :param kill_criterion: The walk row, a key of :data:`NECESSITY_FLOOR`, that
        decides how many candidates an ordering needs to remove the task. ``None``
        takes the task's entry in :data:`KILL_CRITERION`. A row with no headroom
        on the run falls back to ``margin_removed``.
    :param random_orders: Number of shuffles behind the ``"random order"``
        floor. Each is walked like any ordering. The result reports their mean
        and keeps each member's curves. One shuffle reproduces runs made before
        this setting existed.
    :param wasserstein_projections: Random directions per sliced Wasserstein estimate.
    :param refresh: Cache prefixes to recompute: ``"sweep"``, ``"grid"``,
        ``"eap"``, ``"wasserstein"``, ``"junta"``, ``"walk"``, ``"faithful"``.
        ``refresh=("walk",)`` keeps every ranking and redoes the walks. To
        redraw figures without a rerun, use
        :meth:`~hydra.evaluation.nie_witness_experiment.NieWitnessExperiment.redraw`.
    """

    task: str = "ioi"
    name: str | None = None
    model_name: str = "gpt2"
    n_pairs: int = 100
    oversample: int = 4
    train_split: float = 0.7
    seed: int = 0
    candidate_pool: Literal["heads", "heads_and_mlp"] = "heads"
    witness_pool: Literal["heads", "heads_and_mlp"] | None = None
    objective: Literal["nie", "nie_plus_pie", "pie", "nie_pie_bottleneck"] = "nie"
    #: Draws per covered candidate for a measurement stage on the ladder's last
    #: rung. ``None`` trains through every rung. The stage engages only on a
    #: ladder whose last rung is 1 (see MeasurementStage).
    junta_measurement_min_draws: int | None = None
    witness_ladder: tuple[int, ...] = (0, 6, 12, 18, 27)
    full_range_ladder: tuple[int, ...] = (18, 36, 72, 144)
    draws_per_k: tuple[tuple[int, int], ...] = DRAWS_PER_K
    eap_steps: tuple[int, ...] = (1, 5)
    random_orders: int = 10
    wasserstein_projections: int = 128
    junta_arms: tuple[tuple[str, float, tuple[int, ...] | str | None], ...] = JUNTA_ARMS
    junta_seeds: tuple[int, ...] = (0,)
    junta_steps: int = 30
    junta_k_ladder: tuple[int, ...] | None = None
    junta_subsets_per_step: int = 16
    junta_prompts_per_step: int = 10
    k_walk: tuple[int, ...] = tuple(range(0, 26))
    faithfulness_proportions: tuple[float, ...] | None = K_PROPORTIONS
    other_tasks: tuple[str, ...] | None = None
    kill_criterion: str | None = None
    figure_titles: bool = False
    transfer_ablation: Literal["paired", "mean"] = "paired"
    transfer_k_grid: tuple[int, ...] | None = None
    refresh: tuple[str, ...] = ()
    world_batch: int = 4
    score_chunk: int = 10
    score_prompt_batch: int | None = None
    figure_dpi: int = 300
    device: str | None = None
    torch_dtype: str | None = None
    root: Path = Path("runs")
    smoke: bool = False

    def __post_init__(self) -> None:
        if self.task not in TASKS:
            raise ValueError(f"unknown task {self.task!r}; known tasks are {sorted(TASKS)}")
        unknown = sorted(set(self.control_tasks()) - set(TASKS))
        if unknown:
            raise ValueError(f"unknown control tasks {unknown}; known tasks are {sorted(TASKS)}")
        if not 0.0 < self.train_split <= 1.0:
            raise ValueError(f"train_split must satisfy 0 < s <= 1, got {self.train_split}")
        if self.random_orders < 1:
            raise ValueError(f"random_orders must be at least 1, got {self.random_orders}")

    @property
    def slug(self) -> str:
        """Run directory name: ``name``, or one built from model, task, pairs, split, pool and seed."""
        if self.name is not None:
            return self.name
        return (
            f"{self.model_name}_{self.task}_{self.n_pairs}p_"
            f"{int(round(self.train_split * 100))}split_{self.candidate_pool}_s{self.seed}"
        )

    def control_tasks(self) -> tuple[str, ...]:
        if self.other_tasks is not None:
            return tuple(self.other_tasks)
        # MIB tasks stay out of the default controls so earlier runs keep their controls.
        return tuple(name for name in TASKS if name != self.task and not name.startswith("mib_"))

    def walk_grid(self, task: str) -> tuple[int, ...]:
        if task == self.task or self.transfer_k_grid is None:
            return self.k_walk
        return self.transfer_k_grid

    @classmethod
    def smoke_test(cls, task: str = "ioi", **overrides: Any) -> NieWitnessConfig:
        """Return a configuration that runs every stage on a CPU in minutes.

        ``root`` defaults to a new temporary directory. ``overrides`` replace
        any field.
        """
        defaults: dict[str, Any] = dict(
            task=task,
            root=Path(tempfile.mkdtemp(prefix="nie_smoke_")),
            n_pairs=8,
            train_split=0.5,
            witness_ladder=(0, 2),
            full_range_ladder=(2, 4),
            draws_per_k=((4, 3), (2, 3), (1, 3)),
            eap_steps=(1, 2),
            junta_arms=(
                ("free", 0.0, None),
                ("held", 1.0, None),
                ("free (k=1)", 0.0, FLAT_LADDER),
                ("free (reverted)", 0.0, RISING_LADDER),
            ),
            junta_seeds=(0,),
            # fit_ladder_to_budget needs three steps per rung to keep both rungs
            junta_steps=6,
            junta_k_ladder=(4, 2),
            junta_subsets_per_step=2,
            junta_prompts_per_step=2,
            k_walk=(0, 1, 2),
            faithfulness_proportions=(0.02, 0.5, 1.0),
            # the per-head grid still covers all 144 candidates
            world_batch=12,
            score_chunk=36,
            figure_dpi=100,
            smoke=True,
        )
        defaults.update(overrides)
        return cls(**defaults)

    def to_smoke(self) -> NieWitnessConfig:
        """Return this configuration at :meth:`smoke_test` size.

        The model, objective, pools, controls, kill criterion, arms and
        measurement stage carry over. Explicit arm ladders shrink to a top rung
        of 4. A ladder ending at 1 still ends at 1, so the measurement stage engages.
        """
        ends_at_one = self.junta_k_ladder is not None and self.junta_k_ladder[-1] == 1
        smoke = NieWitnessConfig.smoke_test(self.task)
        arms = (
            smoke.junta_arms
            if self.junta_arms == JUNTA_ARMS
            else tuple((label, share, _smoke_rungs(rungs)) for label, share, rungs in self.junta_arms)
        )
        return replace(
            smoke,
            model_name=self.model_name,
            candidate_pool=self.candidate_pool,
            witness_pool=self.witness_pool,
            objective=self.objective,
            other_tasks=self.other_tasks,
            transfer_ablation=self.transfer_ablation,
            kill_criterion=self.kill_criterion,
            junta_arms=arms,
            junta_k_ladder=(4, 1) if ends_at_one else smoke.junta_k_ladder,
            # MeasurementStage's least allowed value
            junta_measurement_min_draws=None if self.junta_measurement_min_draws is None else 2,
        )


def _smoke_rungs(rungs: tuple[int, ...] | str | None) -> tuple[int, ...] | str | None:
    """Scale an explicit ladder to a top rung of 4; return tags and ``None`` unchanged."""
    if rungs is None or isinstance(rungs, str):
        return rungs
    scaled: list[int] = []
    for k in rungs:
        rung = max(1, round(k * 4 / rungs[0]))
        if not scaled or rung != scaled[-1]:
            scaled.append(rung)
    return tuple(scaled)


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------


@dataclass
class Baseline:
    """The unpatched model's scores on one prompt pool.

    ``full_patch_margin`` is the margin with every candidate patched.
    """

    margin: float
    full_patch_margin: float
    top1: float
    top5: float
    correct_over_incorrect: float
    n_prompts: int


@dataclass
class Ranking:
    """One method's ordering over the candidate pool, best first."""

    label: str
    family: str
    ordering: list[str]
    scores: torch.Tensor | None = None
    seconds: float = 0.0


@dataclass
class WalkCurve:
    """Scores after patching an ordering's first k sites, one entry per k in ``k``."""

    k: list[int]
    margin_removed: list[float]
    margin_removed_clean: list[float]
    top1: list[float]
    top5: list[float]
    answer_over_foil: list[float]


@dataclass
class FaithfulnessCurve:
    """Faithfulness of an ordering's top k, one entry per proportion of the pool.

    Each rung patches every candidate outside the top k and reads the
    faithfulness of :mod:`hydra.metrics.faithfulness`: one is the unpatched
    model, zero is the whole pool patched.
    """

    proportion: list[float]
    k: list[int]
    f: list[float]

    @property
    def cpr(self) -> float:
        """Circuit performance ratio: area under the curve, higher is better."""
        return circuit_performance_ratio(torch.tensor(self.f), self.proportion)

    @property
    def cmd(self) -> float:
        """Circuit model distance: area between the curve and one, counting overshoot and shortfall alike."""
        return circuit_model_distance(torch.tensor(self.f), self.proportion)


@dataclass
class NieWitnessResult:
    """Everything one experiment produced, saved as ``<run_dir>/result.pt``.

    The ``control_*`` and ``shuffle_*`` fields are keyed by task first.
    """

    config: NieWitnessConfig
    run_dir: Path
    baseline_train: Baseline
    baseline_test: Baseline
    control_baselines: dict[str, Baseline] = field(default_factory=dict)
    rankings: dict[str, Ranking] = field(default_factory=dict)
    curves: dict[str, WalkCurve] = field(default_factory=dict)
    control_curves: dict[str, dict[str, WalkCurve]] = field(default_factory=dict)
    faithfulness: dict[str, FaithfulnessCurve] = field(default_factory=dict)
    control_faithfulness: dict[str, dict[str, FaithfulnessCurve]] = field(default_factory=dict)
    #: The shuffles behind ``"random order"``, per task, before averaging.
    #: Empty on a run of one shuffle.
    shuffle_curves: dict[str, list[WalkCurve]] = field(default_factory=dict)
    shuffle_faithfulness: dict[str, list[FaithfulnessCurve]] = field(default_factory=dict)
    junta_traces: dict[tuple[str, int], JuntaTrace] = field(default_factory=dict)
    figures: dict[str, Path] = field(default_factory=dict)
    prompts_kept: dict[str, int] = field(default_factory=dict)
    seconds: float = 0.0

    def family_of(self, label: str) -> str:
        return self.rankings[label].family

    def save(self) -> None:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        torch.save(self, self.run_dir / "result.pt")
        (self.run_dir / "summary.json").write_text(json.dumps(self.summary(), indent=2))

    def summary(self) -> dict[str, Any]:
        return {
            "slug": self.config.slug,
            "task": self.config.task,
            "control_tasks": list(self.control_curves),
            "seconds": self.seconds,
            "prompts_kept": self.prompts_kept,
            "baseline_train": vars(self.baseline_train),
            "baseline_test": vars(self.baseline_test),
            "control_baselines": {task: vars(b) for task, b in self.control_baselines.items()},
            "rankings": {
                label: {"family": r.family, "seconds": r.seconds, "top": r.ordering[:8]}
                for label, r in self.rankings.items()
            },
            "cnr": self._necessity("cnr", self.config.task),
            "cnd": self._necessity("cnd", self.config.task),
            "control_cnr": {task: self._necessity("cnr", task) for task in self.control_curves},
            "control_cnd": {task: self._necessity("cnd", task) for task in self.control_curves},
            "cpr": {label: curve.cpr for label, curve in self.faithfulness.items()},
            "cmd": {label: curve.cmd for label, curve in self.faithfulness.items()},
            "control_cpr": {
                task: {label: curve.cpr for label, curve in curves.items()}
                for task, curves in self.control_faithfulness.items()
            },
            "control_cmd": {
                task: {label: curve.cmd for label, curve in curves.items()}
                for task, curves in self.control_faithfulness.items()
            },
            # one entry per shuffle, for the floor's spread
            "shuffle_cpr": {
                task: [curve.cpr for curve in curves] for task, curves in self.shuffle_faithfulness.items()
            },
            "shuffle_cnr": {
                task: [circuit_necessity_ratio(curve, self._baseline_for(task)) for curve in curves]
                for task, curves in self.shuffle_curves.items()
            },
        }

    def _baseline_for(self, task: str) -> Baseline:
        return self.baseline_test if task == self.config.task else self.control_baselines[task]

    def _necessity(self, score: Literal["cnr", "cnd"], task: str) -> dict[str, dict[str, float]]:
        """Return CNR or CND per ordering per walk row, for :meth:`summary`."""
        read = circuit_necessity_ratio if score == "cnr" else circuit_necessity_distance
        curves = self.curves if task == self.config.task else self.control_curves[task]
        baseline = self.baseline_test if task == self.config.task else self.control_baselines[task]
        return {label: {row: read(curve, baseline, row) for row in NECESSITY_FLOOR} for label, curve in curves.items()}

    @classmethod
    def load(cls, run_dir: Path) -> NieWitnessResult:
        """Load ``<run_dir>/result.pt``, which :meth:`save` wrote."""
        return torch.load(Path(run_dir) / "result.pt", weights_only=False)


# ---------------------------------------------------------------------------
# Scoring helpers
# ---------------------------------------------------------------------------


def within_size_contrast(member: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
    """Score each site by the mean over sets with it minus the mean over sets without it.

    The contrast is taken within each set size and averaged over sizes, so a
    site drawn mostly into large sets gets no credit for their size.

    :param member: ``(rows, sites)`` 0/1 membership.
    :param value: ``(rows,)`` score per set.
    :returns: ``(sites,)`` contrast; zero for a site no size splits.
    """
    size = member.sum(-1)
    total = torch.zeros(member.shape[-1], device=value.device)
    counted = torch.zeros(member.shape[-1], device=value.device)
    for k in size.unique():
        rows = size == k
        m, v = member[rows].to(value.device), value[rows]
        n_in, n_out = m.sum(0), (1 - m).sum(0)
        usable = (n_in > 0) & (n_out > 0)  # a size with no split says nothing
        inside = (m * v[:, None]).sum(0) / n_in.clamp(min=1)
        outside = ((1 - m) * v[:, None]).sum(0) / n_out.clamp(min=1)
        total += torch.where(usable, inside - outside, torch.zeros_like(inside))
        counted += usable
    return total / counted.clamp(min=1)


def unit_directions(dim: int, count: int, seed: int = 0, device: Any = None) -> torch.Tensor:
    """Return ``(dim, count)`` random unit column vectors, seeded on the CPU."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    directions = torch.randn(dim, count, generator=generator).to(device)
    return directions / directions.norm(dim=0, keepdim=True)


def sliced_wasserstein(clean: torch.Tensor, alternative: torch.Tensor, directions: torch.Tensor) -> torch.Tensor:
    """Sliced W1 distance between one site's clean and alternative clouds, per prompt.

    A cloud holds one point per position. Along each direction, W1 is the mean
    gap between the sorted projections. The result averages over directions.

    :param clean: ``(prompts, positions, dim)`` harvested under the clean prompt.
    :param alternative: the same shape, row for row.
    :param directions: ``(dim, projections)`` unit vectors.
    :return: ``(prompts,)``.
    """
    here = (clean @ directions).sort(dim=1).values
    there = (alternative @ directions).sort(dim=1).values
    return (here - there).abs().mean(dim=(1, 2))


def _check_scores(values: torch.Tensor, sites: Sequence[str]) -> None:
    """Raise ``ValueError`` unless there is one score per site, as a stale cache may not have."""
    if len(values) != len(sites):
        raise ValueError(
            f"{len(values)} scores for {len(sites)} candidates; a cached artifact was written for a "
            f"different candidate_pool. Delete the run's cache/ and rerun."
        )


def top_signed(values: torch.Tensor, sites: Sequence[str]) -> list[str]:
    """Order sites by signed score, highest first.

    A site whose patching raises the metric gets a negative score and ranks last.
    """
    _check_scores(values, sites)
    order = sorted(range(len(sites)), key=lambda i: -float(values[i]))
    return [sites[i] for i in order]


def top_magnitude(values: torch.Tensor, sites: Sequence[str]) -> list[str]:
    """Order sites by absolute score, largest first."""
    _check_scores(values, sites)
    order = sorted(range(len(sites)), key=lambda i: -abs(float(values[i])))
    return [sites[i] for i in order]


def _safe_ratio(numerator: float, denominator: float) -> float:
    return numerator / denominator if abs(denominator) > 1e-8 else float("nan")


# Each walk row's score once the task is gone. margin_removed is already a
# share of its range, so it has no floor.
NECESSITY_FLOOR: dict[str, float | None] = {
    "margin_removed": None,
    "top1": 0.0,
    "top5": 0.0,
    "answer_over_foil": CHANCE,
}


def unpatched(baseline: Baseline, row: str) -> float | None:
    """Return the unpatched score of walk row ``row``, or ``None`` for ``margin_removed``."""
    if row == "margin_removed":
        return None
    return {
        "top1": baseline.top1,
        "top5": baseline.top5,
        "answer_over_foil": baseline.correct_over_incorrect,
    }[row]


def share_removed(row: str, value: float, baseline: Baseline) -> float | None:
    """Return the share of ``row``'s headroom that a walk score of ``value`` removes.

    This is one rung of :func:`necessity_curve`. It puts all four walk rows on
    one scale: zero is the unpatched score, one is the floor in
    :data:`NECESSITY_FLOOR` (for ``margin_removed``, every candidate patched).

    :return: ``None`` where the unpatched score is already on its floor.
    :raises ValueError: If ``row`` is not a key of :data:`NECESSITY_FLOOR`.
    """
    if row not in NECESSITY_FLOOR:
        raise ValueError(f"unknown walk row {row!r}; known rows are {sorted(NECESSITY_FLOOR)}")
    if row == "margin_removed":
        return value
    start = unpatched(baseline, row)
    assert start is not None
    floor = NECESSITY_FLOOR[row]
    assert floor is not None
    headroom = start - floor
    return (start - value) / headroom if headroom > 1e-6 else None


def necessity_curve(curve: WalkCurve, baseline: Baseline, row: str = "margin_removed") -> list[float] | None:
    """Return the share of ``row``'s headroom that patching the top k removes, for each k > 0.

    One means the top k remove as much as patching every candidate. Above one,
    they remove more, as happens when a suppressive head sits in the tail.

    :param row: A field of :class:`WalkCurve` and a key of :data:`NECESSITY_FLOOR`.
    :return: ``None`` where the unpatched score is already on its floor or the
        walk has no k > 0.
    :raises ValueError: If ``row`` is not a key of :data:`NECESSITY_FLOOR`.
    """
    if row not in NECESSITY_FLOOR:
        raise ValueError(f"unknown walk row {row!r}; known rows are {sorted(NECESSITY_FLOOR)}")
    rungs = [i for i, k in enumerate(curve.k) if k > 0]  # k=0 is the same for every ordering
    if not rungs:
        return None
    if row == "margin_removed":
        return [curve.margin_removed[i] for i in rungs]
    floor = NECESSITY_FLOOR[row]
    assert floor is not None
    start = {
        "top1": baseline.top1,
        "top5": baseline.top5,
        "answer_over_foil": baseline.correct_over_incorrect,
    }[row]
    headroom = start - floor
    if headroom <= 1e-6:
        return None
    return [(start - value) / headroom for value in (getattr(curve, row)[i] for i in rungs)]


def circuit_necessity_ratio(curve: WalkCurve, baseline: Baseline, row: str = "margin_removed") -> float:
    """Circuit necessity ratio: the mean of :func:`necessity_curve`, higher is better.

    CNR is the necessity counterpart of MIB's CPR. It is nan where the curve is ``None``.
    """
    removed = necessity_curve(curve, baseline, row)
    return sum(removed) / len(removed) if removed else float("nan")


def circuit_necessity_distance(curve: WalkCurve, baseline: Baseline, row: str = "margin_removed") -> float:
    """Circuit necessity distance: the mean of ``|1 - necessity_curve|``, zero is best.

    CND is the necessity counterpart of MIB's CMD. It is nan where the curve is ``None``.
    """
    removed = necessity_curve(curve, baseline, row)
    return sum(abs(1.0 - value) for value in removed) / len(removed) if removed else float("nan")


def _column_means(rows: Sequence[Sequence[float]]) -> list[float]:
    """Return the elementwise mean of equal-length rows."""
    return [sum(column) / len(column) for column in zip(*rows, strict=True)]


def mean_walk(curves: Sequence[WalkCurve]) -> WalkCurve:
    """Average several walks rung by rung.

    The mean walk's CNR equals the mean of the members' CNRs. Its CND is the
    distance of the mean curve, which can be smaller than the members' mean CND.

    :raises ValueError: If the walks do not share a k grid.
    """
    grid = curves[0].k
    if any(curve.k != grid for curve in curves):
        raise ValueError("walks averaged together must share a k grid")
    rows = ("margin_removed", "margin_removed_clean", "top1", "top5", "answer_over_foil")
    return WalkCurve(k=list(grid), **{row: _column_means([getattr(c, row) for c in curves]) for row in rows})


def mean_faithfulness(curves: Sequence[FaithfulnessCurve]) -> FaithfulnessCurve:
    """Average several faithfulness curves rung by rung.

    The mean curve's CPR equals the mean of the members' CPRs. Its CMD is the
    distance of the mean curve, as in :func:`mean_walk`.

    :raises ValueError: If the curves do not share a proportion grid.
    """
    grid = curves[0].proportion
    if any(curve.proportion != grid for curve in curves):
        raise ValueError("faithfulness curves averaged together must share a proportion grid")
    return FaithfulnessCurve(proportion=list(grid), k=list(curves[0].k), f=_column_means([curve.f for curve in curves]))


def collapse_shuffles(scored: dict[str, Any], mean: Callable[[Sequence[Any]], Any]) -> list[Any]:
    """Fold the shuffle members of ``scored`` into one :data:`RANDOM_LABEL` entry.

    Mutates ``scored`` in place and appends the ``mean`` of the members as the
    last entry. A run of one shuffle already uses that label and is left as is.

    :returns: The members in draw order, or an empty list.
    """
    members = [scored.pop(label) for label in list(scored) if label.startswith(f"{RANDOM_LABEL} (")]
    if members:
        scored[RANDOM_LABEL] = mean(members)
    return members


def leads(curves: Mapping[str, WalkCurve], baseline: Baseline, row: str = "margin_removed") -> str | None:
    """Return the label with the highest CNR on ``row``, or ``None`` if no curve has a finite CNR.

    The default row, ``margin_removed``, has headroom on every task.
    """
    scored = {
        label: circuit_necessity_ratio(curve, baseline, row)
        for label, curve in curves.items()
        if necessity_curve(curve, baseline, row) is not None
    }
    live = {label: value for label, value in scored.items() if value == value}
    return max(live, key=live.__getitem__) if live else None


def _slug(text: str) -> str:
    """Turn a label into a filename stem: lowercase alphanumeric runs joined by ``_``."""
    return "_".join(re.findall(r"[a-z0-9]+", text.lower()))


def _proportion_grid_for(pool: int, shares: Sequence[float] | None) -> list[tuple[float, int]]:
    """Return the faithfulness grid as (proportion, circuit size) pairs.

    Each share rounds up to a whole number of candidates. ``shares=None`` gives
    one rung per size from 1 to ``pool``. The evaluator and the
    faithfulness-summary figure both read this grid.
    """
    if shares is None:
        return [(k / pool, k) for k in range(1, pool + 1)]
    return [(share, max(1, min(pool, math.ceil(share * pool)))) for share in shares]


# ---------------------------------------------------------------------------
# Experiment mixin interface
# ---------------------------------------------------------------------------


class _ExperimentState:
    """Attributes and methods every mixin of ``NieWitnessExperiment`` may use on ``self``.

    The mixins type-check against this interface.
    :class:`~hydra.evaluation.nie_witness_experiment.NieWitnessExperiment`
    sets the attributes and implements the methods.
    """

    config: NieWitnessConfig
    sites: TransformerSites
    device: torch.device
    tokenizer: Any
    candidates: list[str]
    witness_pool: list[str]
    index: dict[str, int]
    unit: str
    cache_dir: Path
    timings: dict[str, float]
    timings_path: Path

    def _stale(self, name: str) -> bool:
        raise NotImplementedError

    def _cached(self, name: str, build: Callable[..., Any]) -> Any:
        raise NotImplementedError

    def _seconds(self, *names: str) -> float:
        raise NotImplementedError

    def _fresh_model(self) -> torch.nn.Module:
        raise NotImplementedError

    def _release(self) -> None:
        raise NotImplementedError


def __getattr__(name: str) -> Any:
    # nie_witness_experiment imports this module, so its two names load on first use.
    if name in ("NieWitnessExperiment", "run_cli"):
        from hydra.evaluation import nie_witness_experiment

        return getattr(nie_witness_experiment, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# ---------------------------------------------------------------------------
# Figure helpers
# ---------------------------------------------------------------------------

_TICK_TEXT: dict[str, Any] = dict(textcoords="offset points", va="center", fontsize=ANNOT)


def _legend(fig, regimes: bool = True) -> None:
    """Add the figure key: colour per family, marker and fill per witness regime.

    :param regimes: ``False`` drops the regime markers from the key.
    """
    handles = [
        Line2D([], [], color=FAMILY_COLOUR[family][0], lw=2.0, label=family)
        for family in ("sampling", "training", "baselines")
    ]
    if regimes:
        handles += [
            Line2D([], [], color=INK, lw=0, marker=marker, fillstyle=fill, markersize=6, mew=1.1, label=name or "none")
            for name, (marker, fill) in REGIME_MARKER.items()
        ]
    fig.legend(
        handles=handles,
        # matplotlib fills columns first: families in one column, regimes in the next two
        ncol=3,
        loc="outside lower center",
        frameon=False,
        fontsize=KEY,
        labelcolor=INK,
        handlelength=1.4,
        columnspacing=1.3,
    )


def _style(result: NieWitnessResult, label: str) -> tuple[str, str, str, str]:
    """Return one ordering's dark colour, pale colour, marker and fill."""
    dark, pale = FAMILY_COLOUR[result.rankings[label].family]
    marker, fill = REGIME_MARKER[_regime(label)]
    return dark, pale, marker, fill


def _position_scores(result: NieWitnessResult, labels: Sequence[str]) -> dict[str, torch.Tensor]:
    """Score each ordering's sites by negative position, over one sorted site list.

    The first site scores 0, the next -1, and so on. A site missing from an
    ordering scores below all of its sites. Several orderings carry no scores,
    so position is the common scale.
    """
    sites = sorted(result.rankings[labels[0]].ordering)
    index = {site: i for i, site in enumerate(sites)}
    scores = {}
    for label in labels:
        vector = torch.full((len(sites),), -float(len(sites)))
        for position, site in enumerate(result.rankings[label].ordering):
            vector[index[site]] = -float(position)
        scores[label] = vector
    return scores


def _equal_widths(fig, grid, panels, rounds: int = 3) -> None:
    """Rescale ``grid``'s width ratios until every panel draws at the narrowest panel's width.

    Row labels take width from their column, so equal ratios give unequal
    panels. The function draws the canvas to measure them.
    """
    for _ in range(rounds):
        fig.canvas.draw()
        widths = [ax.get_position().width for ax in panels]
        if min(widths) <= 0:
            return
        target = min(widths)
        grid.set_width_ratios([r * target / w for r, w in zip(grid.get_width_ratios(), widths)])


def _count_ticks(pool: int) -> tuple[list[int], list[str]]:
    """Return tick positions and labels for a log axis of candidate counts, ending on ``pool``.

    Example: ``_count_ticks(144)`` gives ticks at 1, 2, 5, 10, 20, 50 and 144.
    """
    # a step too close to the pool would overprint its label
    steps = [step for step in (1, 2, 5, 10, 20, 50, 100) if step * 1.6 < pool]
    counts = [*steps, pool]
    return counts, [str(count) for count in counts]


def _finite(value: float | None, worst: float) -> float:
    """Return ``value``, or ``worst`` if it is ``None`` or nan, for use as a sort key."""
    return worst if value is None or value != value else value


def _no_effect(ax) -> None:
    """Grey a panel where patching the whole pool leaves the margin unchanged."""
    ax.set_facecolor(GHOST)
    ax.text(
        0.5,
        0.5,
        "every candidate patched\nleaves the margin unchanged",
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=ANNOT,
        color=INK,
    )


def _never_killed(ax, criterion: str, limit: int, unit: str, say: bool = True) -> None:
    """Grey a panel where no ordering brings ``criterion`` to its threshold.

    :param say: ``False`` greys the panel without the explanatory text.
    """
    ax.set_facecolor(GHOST)
    if not say:
        return
    ax.text(
        0.5,
        0.5,
        f"no ordering here reaches\nthe {criterion.lower()} threshold\nwithin {limit} {unit}",
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=ANNOT,
        color=INK,
    )


def _no_baseline(ax) -> None:
    """Grey a panel where the model scores zero before any patching."""
    ax.set_facecolor(GHOST)
    ax.text(
        0.5,
        0.5,
        "the model scores\nzero unpatched",
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=ANNOT,
        color=INK,
    )


def kill_index(curve: WalkCurve, attribute: str, threshold: float, rising: bool) -> int | None:
    """Return the first index into ``curve.k`` where ``attribute`` reaches ``threshold``.

    :param rising: ``True`` for ``margin_removed``, which rises to its
        threshold. The accuracies fall to theirs.
    :return: ``None`` if the walk never reaches the threshold.
    """
    values = getattr(curve, attribute)
    for index, value in enumerate(values):
        if (value >= threshold) if rising else (value <= threshold):
            return index
    return None


def _kill_targets(baseline: Baseline) -> list[tuple[str, str, float, bool, float]]:
    """Return (row, title, threshold, rising, headroom) for each walk row.

    A task is gone once :data:`KILL_RESIDUAL` of a score's headroom is left.
    ``margin_removed`` rises to ``1 - KILL_RESIDUAL``. Each accuracy falls
    toward its floor (zero for top-1 and top-5, :data:`CHANCE` for answer over
    foil), with headroom measured from its unpatched value.
    """
    return [
        ("margin_removed", "Margin Removed", 1.0 - KILL_RESIDUAL, True, 1.0),
        ("top1", "Top-1 Accuracy", KILL_RESIDUAL * baseline.top1, False, baseline.top1),
        ("top5", "Top-5 Accuracy", KILL_RESIDUAL * baseline.top5, False, baseline.top5),
        (
            "answer_over_foil",
            "Answer over Foil",
            CHANCE + KILL_RESIDUAL * (baseline.correct_over_incorrect - CHANCE),
            False,
            baseline.correct_over_incorrect - CHANCE,
        ),
    ]


def _duration(seconds: float) -> str:
    if seconds != seconds:  # nan: never timed
        return "?"
    return f"{seconds / 60:.1f} min" if seconds >= 90 else f"{seconds:.0f}s"


def _device_name(device: torch.device) -> str:
    return torch.cuda.get_device_name(device) if device.type == "cuda" else device.type


def _dash_period(labels: int) -> tuple[int, int]:
    """Return (dashes per cycle, shades) for ``labels`` curves.

    Up to six labels use the six dashes. More use three dashes and enough
    shades to tell them apart. Because ``JUNTA_ARMS`` varies the witness
    regime fastest, the dash marks the regime and the shade the ladder.
    """
    if labels <= len(DASHES):
        return len(DASHES), 1
    return 3, -(-labels // 3)


def _shade(pale: str, dark: str, step: int, steps: int) -> str:
    """Blend from ``pale`` toward ``dark``, at most 60% of the way, in ``steps`` shades.

    The full dark colour is left for the starred curve.
    """
    if steps < 2:
        return pale
    weight = 0.6 * step / (steps - 1)
    pr, pg, pb = to_rgb(pale)
    dr, dg, db = to_rgb(dark)
    return to_hex((pr + weight * (dr - pr), pg + weight * (dg - pg), pb + weight * (db - pb)))


def _regime(label: str) -> str:
    """Return the witness regime a ranking's label names, or ``""`` for the baselines.

    Example: ``_regime("trained, free (k=1)")`` is ``"free"``.
    """
    _, _, regime = label.partition(", ")
    regime = regime.partition(" (")[0]
    return regime if regime in REGIME_MARKER else ""


def _and_list(names: Sequence[str]) -> str:
    """Join names as ``"a"``, ``"a and b"`` or ``"a, b and c"``."""
    if len(names) < 3:
        return " and ".join(names)
    return ", ".join(names[:-1]) + f" and {names[-1]}"


def _log_baseline(name: str, baseline: Baseline) -> None:
    logger.info(
        "{}: {} prompts, margin {:+.3f} (all candidates patched {:+.3f}), top-1 {:.0%}, top-5 {:.0%}, "
        "correct over incorrect {:.0%}",
        name,
        baseline.n_prompts,
        baseline.margin,
        baseline.full_patch_margin,
        baseline.top1,
        baseline.top5,
        baseline.correct_over_incorrect,
    )

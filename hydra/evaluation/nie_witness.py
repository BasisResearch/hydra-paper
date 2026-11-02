"""Rank a model's heads on one task, then check the ranking against other tasks.

The pipeline follows ``experiments/rafal/nie/nie_witnesses_overview.ipynb``: draw
candidate sets, score them by natural indirect effect under several witness
regimes, turn set scores into per-head scores by the within-size inclusion
contrast, and compare the resulting orderings against gradient estimators, an
exhaustive per-head grid, the sliced Wasserstein distance between each head's
two prompt clouds and a random order. A third family of orderings comes from
training a sampler on the same objective, under those same witness regimes
crossed with three candidate ladders: the annealing one, a flat ladder at
``k=1``, and the annealing one reversed. The two extra ladders measure what the
annealing itself contributes. Each ordering is then walked from zero heads
patched to twenty-five, first on the task it was found on and then on the other
tasks, which is what separates a circuit from a list of generally useful heads.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from typing import Any, Literal

import torch
from loguru import logger
from matplotlib.colors import to_hex, to_rgb
from matplotlib.lines import Line2D
from matplotlib.typing import FillStyleType, RcKeyType
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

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
from hydra.learning.junta import JuntaTrace
from hydra.metrics.faithfulness import K_PROPORTIONS, circuit_model_distance, circuit_performance_ratio
from hydra.utils.heads import (
    ARCH_REGISTRY,
    BASE_SITE_REGISTRY,
    resolve_attention_class_name,
    resolve_readout_site,
    short_site_label,
)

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
# Every figure is drawn at the width it will occupy on the page, so these point
# sizes are the point sizes the reader gets. PAGE is a one-column text width.
PAGE = 7.4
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
# How much of the witness pool a ranking held, as marker and fill: the circles
# fill up as more is pinned, and the integrated variants take their own shape
# because integrating over the ladder is a different axis, not more holding.
REGIME_MARKER: dict[str, tuple[str, FillStyleType]] = {
    "free": ("o", "none"),
    "half held": ("o", "left"),
    "held": ("o", "full"),
    "integrated": ("s", "full"),
    "integrated full range": ("D", "full"),
    "": ("X", "full"),  # the baselines pin nothing and sweep nothing
}
# A task is "gone" when a tenth of what patching can take is still there. Every
# score gets that same rule, so the four panels of the kill figure are read the
# same way and the thresholds carry across tasks whose baselines differ.
KILL_RESIDUAL = 0.1
# Which score decides when a task is gone, per task. The walk reads four, and
# they disagree: sva scores zero top-1 unpatched, so only the contrast can fall,
# while induction copies the right token every time and top-1 has the whole
# range to lose. A score already on its floor cannot be killed, so
# :func:`hydra.evaluation.nie_witness_figures._kill_criterion` drops back to margin_removed
# where the named one has no headroom on the run at hand.
KILL_CRITERION: dict[str, str] = {
    "ioi": "top1",
    "sva": "answer_over_foil",
    "greater_than": "answer_over_foil",
    "induction": "top1",
    "arithmetic": "top1",
}
# The floor every other ordering is read against. A single shuffle is one draw
# from a distribution wide enough to move a ranking's margin, so the run draws
# several, evaluates each, and reports the ensemble under this one label. The
# members keep their own labels until :func:`collapse_shuffles` folds them.
RANDOM_LABEL = "random order"


def shuffle_label(draw: int) -> str:
    """What the ``draw``-th shuffle is called while it is still its own ordering."""
    return f"{RANDOM_LABEL} ({draw})"


# Each score in a few words, for a caption that names several of them at once.
SHORT_SCORE = {
    "margin_removed": "margin removed",
    "top1": "top-1",
    "top5": "top-5",
    "answer_over_foil": "answer over foil",
}
CHANCE = 0.5  # the floor of a two-way contrast: the foil wins as often as the answer


def configure_logging(level: str = "INFO") -> None:
    """Install one stderr sink at ``level`` and silence hydra's per-call DEBUG.

    ``PCI.sample`` logs a line per call, so a bare ``logger.add(sys.stderr)``
    buries a run under thousands of them.
    """
    logger.remove()
    logger.add(sys.stderr, level=level, format="<green>{time:HH:mm:ss}</green> | <level>{message}</level>")


# ---------------------------------------------------------------------------
# Model seam
# ---------------------------------------------------------------------------
#
# Head counts, layer counts and which projection takes the concatenated head
# outputs come from hydra.utils.heads's architecture registry, the same
# registry HookedModel uses to split a head-separable activation. So they
# cannot silently drift from what patching a "head" site does. What the
# registry omits stays local: the MLP's own write site, and the token
# embedding's path.


@dataclass(frozen=True)
class TransformerSites:
    """Site names, head layout and readout position for one transformer checkpoint.

    Built by :func:`resolve_sites`, or directly by :func:`Gpt2Sites` /
    :func:`Qwen3Sites` / :func:`LlamaSites` / :func:`Qwen2Sites` where the
    layer and head counts are already known.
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
        """The per-layer projection whose input is the concatenated head outputs."""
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


# What hydra.utils.heads's registry does not carry, because none of it is
# about head-separable activations: the MLP's own write site, and the token
# embedding's attribute name. Keyed on the same attention class name
# ARCH_REGISTRY and resolve_attention_class_name use.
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
    """The projection whose input is the concatenated per-head outputs, per :data:`ARCH_REGISTRY`."""
    for name, role in ARCH_REGISTRY[attention_class].projections.items():
        if role.side == "in":
            return name
    raise ValueError(f"{attention_class!r} has no input-side head-separable projection registered")


def _block_prefix_for(top_level_class: str) -> str:
    """The layer stack's path template, derived from :data:`BASE_SITE_REGISTRY`.

    ``"transformer.h.0:in"`` (GPT-2's base site) becomes ``"transformer.h.{layer}"``.
    """
    base_site = resolve_base_site_for(top_level_class)
    block_path = base_site.split(":", 1)[0]
    prefix, _, last = block_path.rpartition(".")
    if not last.isdigit():
        raise ValueError(f"base site {base_site!r} for {top_level_class!r} does not end in a layer index")
    return f"{prefix}.{{layer}}"


def resolve_base_site_for(top_level_class: str) -> str:
    """:data:`BASE_SITE_REGISTRY` lookup that raises with ``top_level_class`` named."""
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
    """A Qwen3 checkpoint's site layout; ``layers``/``heads_per_layer`` come off its config.

    Grouped-query attention splits what GPT-2 fuses: ``o_proj`` takes the
    concatenated per-head outputs, the role ``c_proj`` plays for GPT-2, and the
    MLP writes through ``down_proj``. ``layers`` and ``heads_per_layer`` have no
    default, since the family runs from 0.6B to 32B.
    """
    return _sites_for("Qwen3Attention", "Qwen3ForCausalLM", layers, heads_per_layer, logits_site)


def LlamaSites(layers: int, heads_per_layer: int, logits_site: str = "lm_head:out:posEND") -> TransformerSites:
    """A Llama checkpoint's site layout; ``layers``/``heads_per_layer`` come off its config."""
    return _sites_for("LlamaAttention", "LlamaForCausalLM", layers, heads_per_layer, logits_site)


def Qwen2Sites(layers: int, heads_per_layer: int, logits_site: str = "lm_head:out:posEND") -> TransformerSites:
    """A Qwen2 checkpoint's site layout; ``layers``/``heads_per_layer`` come off its config."""
    return _sites_for("Qwen2Attention", "Qwen2ForCausalLM", layers, heads_per_layer, logits_site)


MODEL_SLUG = {"gpt2": "gpt2", "Qwen/Qwen3-1.7B-Base": "qwen17b"}


def resolve_sites(model_name: str) -> TransformerSites:
    """The site layout for a checkpoint, keyed on its architecture.

    Head and layer counts come off :data:`~hydra.utils.heads.ARCH_REGISTRY` and
    the checkpoint's own config, the same source :class:`~hydra.utils.wrapper.HookedModel`
    reads for the same architecture, so this cannot quietly disagree with what
    patching a "head" site actually does.

    :param model_name: A HuggingFace model id, as ``NieWitnessConfig.model_name``
        holds it.
    :returns: The matching sites object.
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
    logits_site = resolve_readout_site(architecture, default="lm_head:out:posEND")
    return _sites_for(attention_class, architecture, int(layers), int(heads_per_layer), logits_site)


# The circuit Wang et al. (2022), "Interpretability in the Wild", report for
# indirect object identification in GPT-2 small: 26 heads in seven classes.
#
# The classes are listed in the order this baseline walks them, ordered by the
# effect the paper itself reports for each, with the sign convention
# ``top_signed`` uses: a site whose patching raises the metric belongs in no
# circuit meant to be removed.
#
#   name mover           "large positive drops in logit difference", copy score >95%
#   S-inhibition         "significant drop"; mean S2 attention 0.51
#   induction            acts on the S-inhibition heads' values, so one step further out
#   duplicate token      same indirect path as induction
#   previous token       feeds induction, furthest from the logits
#   backup name mover    >2% effect, and only once the name movers are knocked out
#   negative name mover  "large increases": patching these RAISES the margin,
#                        so by top_signed's convention they rank last
#
# The paper gives per-head effects in bar charts rather than tables, so there is
# no numeric series in its text to sort by. Within a class the heads are in the
# order the authors' own released code lists them, which it annotates "# by
# importance" for the name movers; the head sets match that code exactly
# (ArthurConmy/Automatic-Circuit-Discovery acdc/ioi/utils.py, and ARENA's
# ioi_circuit_extraction.py, which agree).
#
# One difference from the published circuit remains and cannot be closed here.
# Wang defines the circuit per token position: name movers and S-inhibition at
# END, induction and duplicate token at S2, previous token at S1+1. These
# candidates patch a head's write at every position instead, so this baseline
# patches strictly more than the paper's circuit does.
#
# The one k the comparison is cleanest at is k=26, where the walk covers exactly
# the published head set and nothing else.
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
    """The published IOI circuit first, then every other candidate in no order.

    :param sites: GPT-2's site layout, which names the head writes.
    :param candidates: The pool being ranked; the circuit is intersected with it,
        so a pool that omits a head simply carries fewer of them.
    :param seed: Seeds the shuffle over the candidates the paper says nothing
        about. They are shuffled rather than left in pool order, which would sort
        them by layer and lend the curve past the circuit a shape the paper never
        claimed.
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
    """Whether ``tokenizer`` spells ``" 94"`` as one token rather than a space then digits.

    Decides which side of the boundary the separator belongs on, and it is not a
    matter of taste. The walk reads one position, ``lm_head:out:posEND``, so the
    scored token has to be the one the model emits *there*. GPT-2 fuses the
    space into the answer token, so the answer's first token is ``" 94"`` and it
    lands at that position. Qwen spells the same answer ``[" ", "9", "4"]``, so
    leaving the space on the answer scores ``" "`` and moving to the first
    content token scores ``"9"`` a position too late. Its rank there was 108,
    and top-1 was structurally 0% however much was patched.

    Moving the separator into the prompt fixes Qwen and would cost GPT-2 dearly:
    a prompt ending in a bare space token is off-distribution for byte-level BPE,
    which drops the answer's log-probability by 2.6 to 4.4 nats. Hence the test
    rather than a global convention.
    """
    return len(tokenizer.encode(" 94", add_special_tokens=False)) == 1


def _arithmetic(n: int, tokenizer: Any, seed: int) -> tuple[Any, Any]:
    # filter_single_token=False: it keeps every one of GPT-2's 51,864 bundled
    # records and drops every one of Qwen's, whose tokenizer spells no two-digit
    # sum in a single token. correct_tokenIDs then holds the answer's first
    # content token either way.
    #
    # answer_digits=2 applies to both models so they run on the identical pool,
    # which is what makes a ranking comparable across them. It is what fixes the
    # answer at two digit tokens for Qwen; GPT-2 needs no such help, since it
    # spells an answer of any width in one token. Both sides of the pair have to
    # match: the contrast scores P(answer) against P(foil), and a foil of a
    # different width carries a systematically different probability for its
    # length rather than for being wrong. That costs data: 5,303 of addition's
    # 34,440 records survive under the "random" counterfactual, against 12,882
    # under "ones_op2". 5,303 is still ample for the hundred pairs drawn here.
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
# Directory names go in a title, so a figure spells them the way the paper does.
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
    """One task's prompt pairs, already filtered to a single token length."""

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

DRAWS_PER_K = ((144, 20), (96, 60), (72, 120), (48, 90), (32, 60), (16, 45), (4, 30), (1, 30))
# The candidate ladder an arm trains on. ``None`` takes the config's
# ``junta_k_ladder``, which narrows. RISING_LADDER walks those rungs the other
# way and FLAT_LADDER holds one candidate per world for the whole run. Both are
# resolved against the pool at training time, so they are tags rather than
# rungs; an arm may also carry an explicit tuple.
FLAT_LADDER = "flat"
RISING_LADDER = "rising"

# The ladder as shares of the candidate pool, taken from the (72, 32, 16, 4)
# GPT-2 ran with: 72/144, 32/144, 16/144, 4/144. A rung is a number of
# candidates drawn into each world, so how many draws a candidate collects over
# a run is steps x subsets x mean(rungs) / pool. Holding the rungs fixed while
# the pool grows therefore thins every candidate's evidence in proportion:
# Qwen3-1.7B's 448 heads gave 19.3 draws per candidate against GPT-2's 84.9,
# and the learner's own separation margin ended at +0.050 against +0.174.
# Scaling the rungs with the pool restores both, and costs nothing: a world
# patching 79 sites is the same forward pass as one patching 18.
JUNTA_LADDER_SHARES = (1 / 2, 2 / 9, 1 / 9, 1 / 36)


def scaled_ladder(pool: int, shares: Sequence[float] = JUNTA_LADDER_SHARES) -> tuple[int, ...]:
    """The annealing rungs for a pool of ``pool`` candidates.

    ``scaled_ladder(144)`` is ``(72, 32, 16, 4)``, the ladder GPT-2's runs used,
    so a 144-candidate pool is unaffected by the derivation.

    :param pool: How many candidates the run ranks.
    :param shares: Rung sizes as shares of the pool, descending.
    :returns: Rungs of at least one candidate, with consecutive duplicates
        dropped, so a small pool cannot produce a ladder that stalls.
    """
    rungs: list[int] = []
    for share in shares:
        rung = max(1, min(pool, round(share * pool)))
        if not rungs or rung != rungs[-1]:
            rungs.append(rung)
    return tuple(rungs)


# Label, share of the witness pool the arm pins, ladder. The two axes cross, so
# each schedule is read at every witness regime.
JUNTA_ARMS = tuple(
    (f"{regime}{suffix}", share, ladder)
    for suffix, ladder in (("", None), (" (k=1)", FLAT_LADDER), (" (reverted)", RISING_LADDER))
    for regime, share in (("free", 0.0), ("half held", 0.5), ("held", 1.0))
)


@dataclass(frozen=True)
class NieWitnessConfig:
    """Everything that varies the compute of one :class:`NieWitnessExperiment`.

    :param name: Directory name under ``root`` for this run. ``None`` derives one
        from the settings that vary the compute, which keeps two configurations
        apart; naming it puts the run where you say and makes overwriting a
        different configuration your problem.
    :param candidate_pool: ``"heads"`` patches the attention head writes alone,
        144 of them for GPT-2 and 448 for Qwen3-1.7B. ``"heads_and_mlp"`` adds
        one MLP write per layer, which is what arithmetic and greater-than want:
        the published circuits for those tasks run through the MLPs, so a
        heads-only pool produces nearly flat curves. An MLP write reaches PCI as
        a site name (``...mlp.c_proj:out``) while its graph node is the bare
        module path, and :func:`~hydra.graph.site_to_node` is what reconciles
        the two. Such a candidate is also in the witness pool, so
        ``WitnessSampler`` excludes it from its own witness set.
    :param witness_pool: Which sites may be held fixed while a candidate moves.
        ``None`` follows ``candidate_pool``, so a heads-only run holds heads
        only. Naming it separately keeps the older arrangement available, where
        the MLP writes were witnesses without being candidates. Excluding them
        is not free: an MLP write that mediates a candidate's effect can then
        not be held, so what the candidate is credited with includes whatever
        travels through it.
    :param objective: What every ranking (sweep, grid) and every trained arm
        scores a candidate set by. ``"nie"`` is the natural indirect effect
        alone. ``"nie_plus_pie"`` adds the pure indirect effect, unweighted:
        :func:`~hydra.estimands.mediation.nie_plus_pie` on one shared
        ``base="both"`` draw, rewarding a set for both how far it moves the
        factual run when patched to its alternative value (NIE) and how far it
        moves the alternative run back when patched to its clean value (PIE).
        Doubles the forward passes of every scored set and every training step
        against ``"nie"``, since both directions are drawn. ``"pie"`` scores the
        pure indirect effect alone (:func:`~hydra.estimands.mediation.pure_indirect_effect`),
        on a ``base="alternative"`` draw: how far a set moves the alternative
        run back toward the clean answer when patched to its clean value. Same
        forward-pass cost as ``"nie"``, since only one direction is drawn.
    :param world_batch: How many worlds share one forward pass. It bounds peak
        memory and leaves the numbers alone, so it is the knob to turn for a
        smaller card.
    :param score_chunk: How many candidate sets one ``PCI.sample`` call scores.
        It bounds peak memory too, but it moves the numbers: the held and
        integrated regimes draw their witnesses per chunk, so a run at a
        different chunk size gives a world a different rung of the ladder. Two
        runs meant to be compared need the same value.
    :param score_prompt_batch: How many pairs :meth:`NieWitnessExperiment._run_sets`
        scores in one ``PCI.sample`` call. ``None`` (the default) scores the
        whole train pool at once, as every existing run does. ``world_batch``
        bounds memory along the world axis; this bounds it along the pair
        axis, the one ``world_batch`` cannot reach because ``_run_sets`` never
        passes ``batch_size``/``pair_indices`` on its own. Only worth setting
        below the pool size once ``objective="nie_plus_pie"``'s ``base="both"``
        draw (which scores both directions in one forward pass and so roughly
        doubles memory per pair over a single-direction run) no longer fits.
        Once set, each block is scored in this many pairs at a time and
        reassembled, leaving the numbers unchanged the way ``world_batch``
        does (same systematic, non-random slicing of the pool, just chunked).
    :param oversample: How many times ``n_pairs`` to ask the dataset for
        before the modal-length filter runs. Arithmetic mixes prompt templates
        of different lengths in one file, so asking for exactly ``n_pairs``
        would come back short.
    :param train_split: Share of the surviving pairs used to rank heads. The
        rest evaluates. ``1.0`` evaluates on the ranking prompts.
    :param k_walk: Circuit sizes the evaluation walks. Zero patches nothing and
        anchors every curve at the unpatched model.
    :param faithfulness_proportions: Shares of the candidate pool the
        faithfulness curve is read at, each rounded up to whole candidates. The
        default is the ten-rung ladder of Mueller et al. (2025), which has to
        reach the whole pool because CPR and CMD integrate over the full range.
        ``None`` reads every size from one candidate to the pool instead, which
        costs about twenty times the forward passes.
    :param other_tasks: Control tasks. ``None`` uses every other key of
        :data:`TASKS`.
    :param transfer_ablation: ``"paired"`` patches a control task's heads to the
        values they took on that task's own alternative prompts. ``"mean"``
        ablates to the per-position mean of its clean prompts instead.
    :param figure_titles: Draw each figure's caption onto the canvas. The
        default leaves it off, since the paper sets captions in LaTeX, and
        writes the text to ``figures/captions.txt`` either way.
    :param kill_criterion: The walk row whose fall decides how few candidates an
        ordering needs, one of :data:`NECESSITY_FLOOR`. ``None`` takes the
        task's entry in :data:`KILL_CRITERION`. Either way a row with no
        headroom on this run gives way to ``margin_removed``.
    :param random_orders: How many shuffles the floor is drawn from. Each is
        walked and read as a circuit like any other ordering, and the run then
        reports their mean curve under ``"random order"``, with the members'
        own scores kept for the spread. One reproduces the single shuffle the
        earlier runs used, since the draws come off one generator in order.
    :param wasserstein_projections: How many random directions the sliced
        Wasserstein ranking projects each write onto before comparing the clean
        and alternative clouds. The estimate settles well below a hundred; the
        cost is a matrix product, so the default overshoots on purpose.
    :param refresh: Cache prefixes to recompute rather than load, from
        ``"sweep"``, ``"grid"``, ``"eap"``, ``"wasserstein"``, ``"junta"``,
        ``"walk"`` and ``"faithful"``. Fixing
        an evaluation means rerunning with ``refresh=("walk",)``, which keeps
        every ranking and redoes the walks alone. Redrawing a figure needs no
        rerun at all: see :meth:`NieWitnessExperiment.redraw`.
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
    #: Run the ladder's last rung as a measurement stage instead of training
    #: through it, with this many draws per covered candidate. ``None`` trains
    #: throughout, which is what every main-pipeline run has done: the stage
    #: existed only in the curriculum matrix and in hand-rolled Llama scripts,
    #: so it was unreachable from a config and therefore unsweepable. It
    #: engages only on a ladder whose last rung is 1, per MeasurementStage.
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
        if self.name is not None:
            return self.name
        return (
            f"{self.model_name}_{self.task}_{self.n_pairs}p_"
            f"{int(round(self.train_split * 100))}split_{self.candidate_pool}_s{self.seed}"
        )

    def control_tasks(self) -> tuple[str, ...]:
        if self.other_tasks is not None:
            return tuple(self.other_tasks)
        # MIB's tasks stay out of the default controls: they joined the table after
        # every run that relies on this default, and would change what those runs walk.
        return tuple(name for name in TASKS if name != self.task and not name.startswith("mib_"))

    def walk_grid(self, task: str) -> tuple[int, ...]:
        if task == self.task or self.transfer_k_grid is None:
            return self.k_walk
        return self.transfer_k_grid

    @classmethod
    def smoke_test(cls, task: str = "ioi", **overrides: Any) -> NieWitnessConfig:
        """A configuration small enough to run every stage on a CPU in minutes.

        ``root`` defaults to a fresh temporary directory, so a smoke run leaves
        nothing behind and reads no cache a real run wrote.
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
            # fit_ladder_to_budget keeps a rung only where it can run three
            # steps, so six is the least that lets a two-rung ladder keep both
            junta_steps=6,
            junta_k_ladder=(4, 2),
            junta_subsets_per_step=2,
            junta_prompts_per_step=2,
            k_walk=(0, 1, 2),
            faithfulness_proportions=(0.02, 0.5, 1.0),
            # the per-head grid patches all 144 candidates whatever else shrinks,
            # so smoke leans on batching rather than on a smaller pool
            world_batch=12,
            score_chunk=36,
            figure_dpi=100,
            smoke=True,
        )
        defaults.update(overrides)
        return cls(**defaults)

    def to_smoke(self) -> NieWitnessConfig:
        """This configuration at :meth:`smoke_test` size, measuring the same thing.

        The objective, pools, controls, kill criterion, arms and measurement
        stage carry over. Explicit arm ladders shrink to a top rung of 4, and a
        ladder ending at 1 still ends at 1, so the measurement stage engages.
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
    """An explicit ladder scaled to a top rung of 4; tags and ``None`` unchanged."""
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
    """The unpatched model on one prompt pool."""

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
    """What patching an ordering's first k sites costs, over a grid of k."""

    k: list[int]
    margin_removed: list[float]
    margin_removed_clean: list[float]
    top1: list[float]
    top5: list[float]
    answer_over_foil: list[float]


@dataclass
class FaithfulnessCurve:
    """What an ordering's top k recover on their own, over a grid of k.

    Each rung patches every candidate outside the top k and reads the
    faithfulness of :mod:`hydra.metrics.faithfulness`, where one is the
    unpatched model and zero is the whole pool patched. A curve that reaches
    one early says the first few candidates carry the task by themselves.
    """

    proportion: list[float]
    k: list[int]
    f: list[float]

    @property
    def cpr(self) -> float:
        """Area under the curve. Higher means the effect concentrates in the first few."""
        return circuit_performance_ratio(torch.tensor(self.f), self.proportion)

    @property
    def cmd(self) -> float:
        """Area between the curve and one. Overshoot counts the same as shortfall."""
        return circuit_model_distance(torch.tensor(self.f), self.proportion)


@dataclass
class NieWitnessResult:
    """Everything one experiment produced."""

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
    #: The shuffles behind ``"random order"``, per task, before they were averaged.
    #: Empty on a run of one shuffle, where the floor is the draw itself.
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
            # One entry per shuffle, so a figure can put a spread on the floor
            # without loading result.pt back.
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
        """One walk score per ordering per row, for :meth:`summary`."""
        read = circuit_necessity_ratio if score == "cnr" else circuit_necessity_distance
        curves = self.curves if task == self.config.task else self.control_curves[task]
        baseline = self.baseline_test if task == self.config.task else self.control_baselines[task]
        return {label: {row: read(curve, baseline, row) for row in NECESSITY_FLOOR} for label, curve in curves.items()}

    @classmethod
    def load(cls, run_dir: Path) -> NieWitnessResult:
        return torch.load(Path(run_dir) / "result.pt", weights_only=False)


# ---------------------------------------------------------------------------
# Scoring helpers
# ---------------------------------------------------------------------------


def logit_difference(target_logits: torch.Tensor) -> torch.Tensor:
    """Correct token's logit minus the incorrect one's, at the readout position."""
    return target_logits[..., 0] - target_logits[..., 1]


def within_size_contrast(member: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
    """Mean score over sets containing a site minus mean over sets without it,
    taken within each set size and averaged over sizes.

    Bigger sets score higher whoever is in them, so a site drawn mostly into
    large sets would otherwise be credited for the size.

    :param member: ``(rows, sites)`` 0/1 membership.
    :param value: ``(rows,)`` score per set.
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
    """``(dim, count)`` random unit vectors to project a cloud onto."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    directions = torch.randn(dim, count, generator=generator).to(device)
    return directions / directions.norm(dim=0, keepdim=True)


def sliced_wasserstein(clean: torch.Tensor, alternative: torch.Tensor, directions: torch.Tensor) -> torch.Tensor:
    """W1 between one site's two clouds of position vectors, per prompt.

    Each cloud holds one point per position, so along a single direction the two
    projections match up in sorted order and W1 is the mean gap between them.
    The directions are averaged over, which is the sliced estimate.

    :param clean: ``(prompts, positions, dim)`` harvested under the clean prompt.
    :param alternative: the same shape, row for row.
    :param directions: ``(dim, projections)`` unit vectors.
    :return: ``(prompts,)``.
    """
    here = (clean @ directions).sort(dim=1).values
    there = (alternative @ directions).sort(dim=1).values
    return (here - there).abs().mean(dim=(1, 2))


def _check_scores(values: torch.Tensor, sites: Sequence[str]) -> None:
    """A score per site, which a cache written for another pool would not have."""
    if len(values) != len(sites):
        raise ValueError(
            f"{len(values)} scores for {len(sites)} candidates; a cached artifact was written for a "
            f"different candidate_pool. Delete the run's cache/ and rerun."
        )


def top_signed(values: torch.Tensor, sites: Sequence[str]) -> list[str]:
    """Sites by score, highest first. A site whose patching raises the metric
    belongs in no circuit meant to be removed, so the sign is kept."""
    _check_scores(values, sites)
    order = sorted(range(len(sites)), key=lambda i: -float(values[i]))
    return [sites[i] for i in order]


def top_magnitude(values: torch.Tensor, sites: Sequence[str]) -> list[str]:
    """Sites by absolute score, largest first."""
    _check_scores(values, sites)
    order = sorted(range(len(sites)), key=lambda i: -abs(float(values[i])))
    return [sites[i] for i in order]


def _safe_ratio(numerator: float, denominator: float) -> float:
    return numerator / denominator if abs(denominator) > 1e-8 else float("nan")


# Each walk row with the floor its score falls to once the task is gone. The
# margin arrives already divided by the distance to its own floor, so it needs none.
NECESSITY_FLOOR: dict[str, float | None] = {
    "margin_removed": None,
    "top1": 0.0,
    "top5": 0.0,
    "answer_over_foil": CHANCE,
}


def unpatched(baseline: Baseline, row: str) -> float | None:
    """What ``row`` scores before any patching, and ``None`` for the one row that has no such reading.

    ``margin_removed`` starts at zero by construction, so a bar chart drawing it
    beside the accuracies has nothing to put behind it.
    """
    if row == "margin_removed":
        return None
    return {
        "top1": baseline.top1,
        "top5": baseline.top5,
        "answer_over_foil": baseline.correct_over_incorrect,
    }[row]


def share_removed(row: str, value: float, baseline: Baseline) -> float | None:
    """One rung of :func:`necessity_curve`: what share of ``row``'s headroom ``value`` gives up.

    The four walk rows move in opposite directions, ``margin_removed`` up and
    the three accuracies down, so a figure comparing them needs them on one
    scale. This is that scale, with one meaning what patching every candidate
    does and zero meaning the score has not moved.

    :return: ``None`` where the score began on its floor, having nothing to lose.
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
    """The share of ``row``'s headroom that patching the top k removes, k from one up.

    One means the top k already do what patching every candidate does. Above one
    they do more, which a suppressive head in the tail brings about.

    :param row: A field of :class:`WalkCurve`, keyed in :data:`NECESSITY_FLOOR`.
    :return: ``None`` where the score starts on its floor with nothing to remove.
    """
    if row not in NECESSITY_FLOOR:
        raise ValueError(f"unknown walk row {row!r}; known rows are {sorted(NECESSITY_FLOOR)}")
    rungs = [i for i, k in enumerate(curve.k) if k > 0]  # k=0 removes nothing whoever ordered the pool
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
    """CNR: the mean of :func:`necessity_curve` over the walk's grid, higher being better.

    The necessity mirror of MIB's CPR. Where head effects add, the two agree.
    """
    removed = necessity_curve(curve, baseline, row)
    return sum(removed) / len(removed) if removed else float("nan")


def circuit_necessity_distance(curve: WalkCurve, baseline: Baseline, row: str = "margin_removed") -> float:
    """CND: the mean distance of :func:`necessity_curve` from one, zero being best.

    The necessity mirror of MIB's CMD, so overshooting the floor costs what
    falling short of it costs.
    """
    removed = necessity_curve(curve, baseline, row)
    return sum(abs(1.0 - value) for value in removed) / len(removed) if removed else float("nan")


def _column_means(rows: Sequence[Sequence[float]]) -> list[float]:
    """Entry by entry mean of several equally long readings."""
    return [sum(column) / len(column) for column in zip(*rows, strict=True)]


def mean_walk(curves: Sequence[WalkCurve]) -> WalkCurve:
    """One walk averaging several, rung by rung.

    CNR is the mean of the curve, so the ensemble's CNR is the mean of its
    members'. CND takes an absolute value first, so what comes out is the mean
    curve's distance from one rather than the mean of the members' distances.
    """
    grid = curves[0].k
    if any(curve.k != grid for curve in curves):
        raise ValueError("walks averaged together must share a k grid")
    rows = ("margin_removed", "margin_removed_clean", "top1", "top5", "answer_over_foil")
    return WalkCurve(k=list(grid), **{row: _column_means([getattr(c, row) for c in curves]) for row in rows})


def mean_faithfulness(curves: Sequence[FaithfulnessCurve]) -> FaithfulnessCurve:
    """One faithfulness curve averaging several, rung by rung.

    CPR is an area under the curve and so passes through the mean untouched;
    CMD carries the same caveat as in :func:`mean_walk`.
    """
    grid = curves[0].proportion
    if any(curve.proportion != grid for curve in curves):
        raise ValueError("faithfulness curves averaged together must share a proportion grid")
    return FaithfulnessCurve(proportion=list(grid), k=list(curves[0].k), f=_column_means([curve.f for curve in curves]))


def collapse_shuffles(scored: dict[str, Any], mean: Callable[[Sequence[Any]], Any]) -> list[Any]:
    """Fold the shuffle members of ``scored`` into one :data:`RANDOM_LABEL` entry.

    Mutates ``scored`` in place, leaving the ensemble where the last member sat
    so that the floor stays at the end of the baselines. A run of one shuffle
    already carries that label and comes back untouched.

    :returns: The members, in draw order, for whoever wants their spread.
    """
    members = [scored.pop(label) for label in list(scored) if label.startswith(f"{RANDOM_LABEL} (")]
    if members:
        scored[RANDOM_LABEL] = mean(members)
    return members


def leads(curves: Mapping[str, WalkCurve], baseline: Baseline, row: str = "margin_removed") -> str | None:
    """The ordering with the highest CNR on ``row``, or None where the row has no headroom.

    The logit difference has headroom on every task, which is why it and not an
    accuracy ranks the orderings.
    """
    scored = {
        label: circuit_necessity_ratio(curve, baseline, row)
        for label, curve in curves.items()
        if necessity_curve(curve, baseline, row) is not None
    }
    live = {label: value for label, value in scored.items() if value == value}
    return max(live, key=live.__getitem__) if live else None


def _slug(text: str) -> str:
    """A filename from a label: lowercase, one underscore between alphanumeric runs."""
    return "_".join(re.findall(r"[a-z0-9]+", text.lower()))


def _proportion_grid_for(pool: int, shares: Sequence[float] | None) -> list[tuple[float, int]]:
    """Each proportion of a ``pool``-candidate set the faithfulness curve is read
    at, with the circuit size it rounds up to.

    ``shares=None`` walks every size instead, one rung per candidate. Shared by
    :meth:`~hydra.evaluation.nie_witness_evaluator._EvaluatorMixin._proportion_grid`
    and the faithfulness-summary figure, which both need the same grid the
    curves were actually read on.
    """
    if shares is None:
        return [(k / pool, k) for k in range(1, pool + 1)]
    return [(share, max(1, min(pool, math.ceil(share * pool)))) for share in shares]


# ---------------------------------------------------------------------------
# Experiment
# ---------------------------------------------------------------------------


class _ExperimentState:
    """Attributes and cache/model methods every mixin composing
    :class:`NieWitnessExperiment` can assume on ``self``.

    Declared once so each mixin type-checks against one shared interface
    instead of each assuming its own subset of ``NieWitnessExperiment.__init__``'s
    attributes. The methods below are declared here for that reason alone and
    implemented for real on :class:`NieWitnessExperiment`, which is always
    ahead of these mixins in its own method-resolution order, so calling one
    through a mixin always reaches the real implementation.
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


# The mixins compose NieWitnessExperiment below; each reads TASKS, Prompts,
# NieWitnessConfig, Baseline, Ranking, WalkCurve, FaithfulnessCurve and the
# scoring helpers above off this module, and each needs _ExperimentState just
# defined, so the import happens here rather than at module top to avoid a
# cycle: hydra.evaluation.nie_witness_harvest (etc.) import from this module,
# so this module cannot import them before the names they need already exist.
from hydra.evaluation.nie_witness_evaluator import _EvaluatorMixin  # noqa: E402
from hydra.evaluation.nie_witness_harvest import _HarvestMixin  # noqa: E402
from hydra.evaluation.nie_witness_scorer import _ScorerMixin  # noqa: E402


class NieWitnessExperiment(_HarvestMixin, _ScorerMixin, _EvaluatorMixin):
    """Rank heads on one task by every method the overview notebook uses, then
    walk each ordering on that task and on the control tasks.

    Each stage caches its artifact under ``<root>/<slug>/cache`` and returns
    early when the file is there, so a killed run resumes at the first
    uncomputed stage. ``config.smoke`` reads and writes no cache.

    The class itself is the orchestrator: ``__init__`` and the cache/model
    plumbing below, then :meth:`run`/:meth:`redraw`. What ranks candidates,
    what runs a patched world, and what walks a ranking into a curve are three
    mixins pulled in from sibling modules:
    :mod:`~hydra.evaluation.nie_witness_harvest`,
    :mod:`~hydra.evaluation.nie_witness_worldrunner` (via
    :mod:`~hydra.evaluation.nie_witness_scorer` and
    :mod:`~hydra.evaluation.nie_witness_evaluator`, both of which build on it),
    and :mod:`~hydra.evaluation.nie_witness_scorer`/:mod:`~hydra.evaluation.nie_witness_evaluator`
    themselves. They compose here as base classes rather than as attributes,
    so that every method they add keeps living at ``self.<name>`` exactly
    where the tests and the scripts that call it as ``experiment._sweep(...)``,
    ``experiment._build_pci(...)`` and so on already expect it, and so that
    monkeypatching one of those names on this class still reaches the callers
    inside another mixin that invoke it as ``self.<name>(...)``. Figure drawing
    is the one piece kept out of this hierarchy: see :meth:`_figures`.
    """

    def __init__(self, config: NieWitnessConfig) -> None:
        self.config = config
        self.sites = resolve_sites(config.model_name)
        self.run_dir = Path(config.root) / config.slug
        self.cache_dir = self.run_dir / "cache"
        self.figure_dir = self.run_dir / "figures"
        # Where a figure came from, read off the run it was written by: the run
        # directory, the model, the task the ranking was built on. Hyphens join
        # the three, so everything before the first underscore is provenance.
        model = MODEL_SLUG.get(config.model_name, _squash(config.model_name))
        self.figure_prefix = f"{_squash(Path(config.root).name)}-{model}-{_squash(config.task)}_"
        self.device = torch.device(config.device) if config.device else _default_device()
        self.tokenizer = AutoTokenizer.from_pretrained(config.model_name)
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.candidates = self.sites.all_heads()
        if config.candidate_pool == "heads_and_mlp":
            self.candidates = self.candidates + self.sites.all_mlps()
        witness_pool = config.witness_pool or config.candidate_pool
        self.witness_pool = self.sites.all_heads()
        if witness_pool == "heads_and_mlp":
            self.witness_pool = self.witness_pool + self.sites.all_mlps()
        self.index = {site: i for i, site in enumerate(self.candidates)}
        self.unit = "heads" if config.candidate_pool == "heads" else "sites"  # what one k step patches

        self.timings_path = self.cache_dir / "timings.json"
        self.timings: dict[str, float] = json.loads(self.timings_path.read_text()) if self.timings_path.exists() else {}

    # -- infrastructure ----------------------------------------------------

    def _stale(self, name: str) -> bool:
        """Whether ``config.refresh`` asks for this artifact to be recomputed."""
        return any(name.startswith(prefix) for prefix in self.config.refresh)

    def _cached(self, name: str, build: Callable[..., Any]) -> Any:
        """Load ``name`` from the cache, or build it and write it there.

        What it cost to build goes to ``cache/timings.json`` beside the artifact,
        so a resumed run reports what each stage took when it ran rather than
        what loading it back cost.
        """
        if self.config.smoke:
            start = time.perf_counter()
            value = build()
            self.timings[name] = time.perf_counter() - start
            return value
        path = self.cache_dir / name
        if path.exists() and not self._stale(name):
            logger.info("{}: cached, {:.1f}s when it ran", name, self.timings.get(name, float("nan")))
            return torch.load(path, weights_only=False)
        path.parent.mkdir(parents=True, exist_ok=True)
        start = time.perf_counter()
        value = build()
        torch.save(value, path)
        self.timings[name] = time.perf_counter() - start
        self.timings_path.write_text(json.dumps(self.timings, indent=2, sort_keys=True))
        logger.info("{}: computed in {:.1f}s", name, self.timings[name])
        return value

    def _seconds(self, *names: str) -> float:
        """What the named cache entries cost, nan if none of them was ever timed.

        A prefix ending in the artifact's stem takes every file under it, which
        is what a sweep regime spread over its k ladder needs.
        """
        known = [seconds for name in names for key, seconds in self.timings.items() if key.startswith(name)]
        return sum(known) if known else float("nan")

    def _fresh_model(self) -> torch.nn.Module:
        kwargs: dict[str, Any] = {}
        if self.config.torch_dtype is not None:
            kwargs["torch_dtype"] = getattr(torch, self.config.torch_dtype)
        model = AutoModelForCausalLM.from_pretrained(self.config.model_name, **kwargs)
        model.eval()
        return model

    def _release(self) -> None:
        """Hand the card's cached blocks back after dropping a PCI or a model."""
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    # -- orchestration -----------------------------------------------------

    def run(self) -> NieWitnessResult:
        """Rank, evaluate, plot and (outside smoke mode) save."""
        started = time.perf_counter()
        logger.info("run {} on {}", self.config.slug, self.device)
        prompts = self._prompts(self.config.task)
        train, test = self._split(prompts)
        kept = {self.config.task: len(prompts)}
        logger.info(
            "{}: {} train pairs, {} test pairs, {} candidates",
            self.config.task,
            len(train),
            len(test),
            len(self.candidates),
        )

        pci = self._build_pci(train)
        logger.info("witness pool: {} sites downstream of some candidate", len(pci.query.witnesses))
        baseline_train = self._baseline(pci, train)
        _log_baseline("train", baseline_train)
        swept = self._sweep(pci)
        grid = self._grid(pci)
        grid_nie = self._grid_nie(pci)
        wasserstein = self._cached("wasserstein.pt", lambda pci=pci: self._wasserstein(pci))
        traces = self._train(pci)
        del pci
        self._release()

        eap = {
            steps: self._cached(f"eap_m{steps}.pt", lambda steps=steps: self._eap(train, steps))
            for steps in self.config.eap_steps
        }
        rankings = self._assemble(swept, grid, grid_nie, eap, wasserstein, traces)
        logger.info("{} orderings over {} candidates", len(rankings), len(self.candidates))

        pci = self._build_pci(test)
        baseline_test = self._baseline(pci, test)
        _log_baseline("test", baseline_test)
        curves = self._walk(pci, test, baseline_test, rankings, self.config.task)
        faithfulness = self._faithfulness(pci, test, baseline_test, rankings, self.config.task)
        del pci
        self._release()

        # Every shuffle is evaluated like any other ordering; what the rest of
        # the run sees under "random order" is their mean.
        shuffle_curves = {self.config.task: collapse_shuffles(curves, mean_walk)}
        shuffle_faithfulness = {self.config.task: collapse_shuffles(faithfulness, mean_faithfulness)}

        control_curves: dict[str, dict[str, WalkCurve]] = {}
        control_faithfulness: dict[str, dict[str, FaithfulnessCurve]] = {}
        control_baselines: dict[str, Baseline] = {}
        for task in self.config.control_tasks():
            logger.info("control task {}", task)
            control_prompts = self._prompts(task)
            kept[task] = len(control_prompts)
            _, control_test = self._split(control_prompts)
            control_pci = self._build_pci(control_test)
            if self.config.transfer_ablation == "mean":
                self._apply_mean_ablation(control_pci)
            control_baselines[task] = self._baseline(control_pci, control_test)
            _log_baseline(task, control_baselines[task])
            control_curves[task] = self._walk(control_pci, control_test, control_baselines[task], rankings, task)
            control_faithfulness[task] = self._faithfulness(
                control_pci, control_test, control_baselines[task], rankings, task
            )
            shuffle_curves[task] = collapse_shuffles(control_curves[task], mean_walk)
            shuffle_faithfulness[task] = collapse_shuffles(control_faithfulness[task], mean_faithfulness)
            del control_pci
            self._release()

        # The orderings collapse last, since the evaluations above needed each
        # shuffle by name. The ensemble keeps the first draw's ordering, which
        # is what the run would have carried had it drawn one.
        shuffle_curves = {task: members for task, members in shuffle_curves.items() if members}
        shuffle_faithfulness = {task: members for task, members in shuffle_faithfulness.items() if members}
        drawn = [label for label in rankings if label.startswith(f"{RANDOM_LABEL} (")]
        if drawn:
            first = rankings[drawn[0]]
            for label in drawn:
                del rankings[label]
            rankings[RANDOM_LABEL] = replace(first, label=RANDOM_LABEL)

        result = NieWitnessResult(
            config=self.config,
            run_dir=self.run_dir,
            baseline_train=baseline_train,
            baseline_test=baseline_test,
            control_baselines=control_baselines,
            rankings=rankings,
            curves=curves,
            control_curves=control_curves,
            faithfulness=faithfulness,
            control_faithfulness=control_faithfulness,
            shuffle_curves=shuffle_curves,
            shuffle_faithfulness=shuffle_faithfulness,
            junta_traces=dict(traces),
            prompts_kept=kept,
        )
        result.figures = self._figures(result)
        result.seconds = time.perf_counter() - started
        if not self.config.smoke:
            result.save()
        logger.info("done in {:.1f}s, results in {}", result.seconds, self.run_dir)
        for family in ("sampling", "training", "baselines"):
            within = {label: curves[label] for label, r in rankings.items() if r.family == family}
            best = leads(within, baseline_test)
            if best is None:
                continue
            logger.info(
                "best {}: {!r}, CNR {:.3f}, CND {:.3f}",
                family,
                best,
                circuit_necessity_ratio(curves[best], baseline_test),
                circuit_necessity_distance(curves[best], baseline_test),
            )
        return result

    # -- figures (see hydra.evaluation.nie_witness_figures) -----------------

    def redraw(self) -> NieWitnessResult:
        """Redraw every figure from the saved result, running no forward pass.

        Fixing a plot after a long run costs nothing: the walks, the rankings
        and the baselines all come off ``result.pt``. A caption names the pool
        the numbers came from, so an edit to the configuration since the run
        draws under the configuration the run saved and says so.
        """
        result = NieWitnessResult.load(self.run_dir)
        drawer = self
        if result.config != self.config:
            logger.warning(
                "{}: the saved run used a different configuration, so the figures are drawn under it; "
                "rerun to pick up the change",
                self.config.slug,
            )
            drawer = NieWitnessExperiment(result.config)
        result.figures = drawer._figures(result)
        result.save()
        return result

    def _figures(self, result: NieWitnessResult) -> dict[str, Path]:
        """Draw every figure a run produces; see :mod:`hydra.evaluation.nie_witness_figures`.

        The drawing code needs only ``self.config``, ``self.sites``,
        ``self.figure_dir``, ``self.figure_prefix`` and ``self.device``, so it
        lives as free functions over a :class:`~hydra.evaluation.nie_witness_figures.FigureContext`
        rather than as bound methods here.
        """
        from hydra.evaluation.nie_witness_figures import FigureContext, draw_figures

        ctx = FigureContext(
            config=self.config,
            sites=self.sites,
            figure_dir=self.figure_dir,
            figure_prefix=self.figure_prefix,
            device=self.device,
        )
        return draw_figures(ctx, result)


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


def run_cli(config: NieWitnessConfig, argv: Sequence[str] | None = None, description: str | None = None) -> int:
    """Run one configuration from a command line and print what each ordering cost.

    The per-task scripts under ``experiments/rafal/exp_nie`` differ only in the
    configuration they hand here, so a flag or a column added in this function
    reaches all of them.

    :param config: What to run. ``--refresh`` and ``--smoke`` override it.
    :param argv: Arguments to parse, defaulting to the process's.
    :param description: Help text, usually the calling script's ``__doc__``.
    """
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--refresh",
        nargs="*",
        default=[],
        metavar="PREFIX",
        help="cache prefixes to recompute: sweep, grid, eap, wasserstein, junta, walk, faithful",
    )
    parser.add_argument("--redraw", action="store_true", help="redraw figures from the saved result and exit")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="run every stage at toy size in a temporary directory, reading and writing no cache",
    )
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args(argv)

    configure_logging(args.log_level)
    if args.smoke:
        config = config.to_smoke()
    experiment = NieWitnessExperiment(replace(config, refresh=tuple(args.refresh)))
    result = experiment.redraw() if args.redraw else experiment.run()

    # One score across every column, read on the logit difference, which is the
    # one row with headroom on all five tasks.
    def score(task: str, label: str) -> float:
        curves = result.curves if task == result.config.task else result.control_curves[task]
        baseline = result.baseline_test if task == result.config.task else result.control_baselines[task]
        return circuit_necessity_ratio(curves[label], baseline)

    main = result.config.task
    header = f"\n{'ordering':>32s} {'CNR':>8s} {'CND':>8s} {'CPR':>8s} {'CMD':>8s} {'cost':>9s} "
    print(header + "".join(f"{task:>14s}" for task in result.control_curves))
    ranked = sorted(result.curves, key=lambda label: -_finite(score(main, label), -float("inf")))
    for label in ranked:
        control = "".join(f"{score(task, label):>14.3f}" for task in result.control_curves)
        seconds = _duration(result.rankings[label].seconds)
        faith = result.faithfulness.get(label)
        cpr = f"{faith.cpr:>8.3f}" if faith else f"{'-':>8s}"
        cmd = f"{faith.cmd:>8.3f}" if faith else f"{'-':>8s}"
        cnd = circuit_necessity_distance(result.curves[label], result.baseline_test)
        print(f"{label:>32s} {score(main, label):>8.3f} {cnd:>8.3f} {cpr} {cmd} {seconds:>9s} {control}")
    print(
        "\nCNR and CND read the walk over the first "
        f"{max(next(iter(result.curves.values())).k)} {'sites' if result.config.candidate_pool != 'heads' else 'heads'}"
        ", CPR and CMD the faithfulness curve over the whole pool."
    )
    if result.faithfulness:
        read = next(iter(result.faithfulness.values()))
        sizes = sorted(set(read.k))
        span = read.proportion[-1] - read.proportion[0]
        print(
            f"\nCPR and CMD read the faithfulness curve at {len(sizes)} circuit sizes, "
            f"from {sizes[0]} to {sizes[-1]} candidates. A circuit matching the model at "
            f"every size scores CPR {span:.3f} and CMD 0.000."
        )
    print(f"\nresults in {result.run_dir}")
    return 0


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _default_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


_TICK_TEXT: dict[str, Any] = dict(textcoords="offset points", va="center", fontsize=ANNOT)


def _legend(fig, regimes: bool = True) -> None:
    """Colour is the family an ordering came from, marker and fill how much of
    the witness pool it held.

    :param regimes: Pass ``False`` on a figure whose axis has nothing to do with
        holding witnesses, which drops the marker half of the key.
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
        # three columns puts the families in one and each regime block in the
        # next, since matplotlib fills a legend column by column
        ncol=3,
        loc="outside lower center",
        frameon=False,
        fontsize=KEY,
        labelcolor=INK,
        handlelength=1.4,
        columnspacing=1.3,
    )


def _style(result: NieWitnessResult, label: str) -> tuple[str, str, str, str]:
    """One ordering's dark and pale colour, marker and fill."""
    dark, pale = FAMILY_COLOUR[result.rankings[label].family]
    marker, fill = REGIME_MARKER[_regime(label)]
    return dark, pale, marker, fill


def _position_scores(result: NieWitnessResult, labels: Sequence[str]) -> dict[str, torch.Tensor]:
    """Each ordering as a score over one fixed site order, its first site highest.

    The orderings are being compared with one another and not with a scale, and
    several of them carry no scores at all, so position in the list is the
    score. A site an ordering never mentions sits below every site it did.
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
    """Widen each column of ``grid`` until its panel matches the narrowest one.

    A column carrying row labels loses their width to them, and the same value
    would then be a longer bar there than in the column beside it. How much the
    labels take is a property of the rendered text, so the layout is measured
    and corrected rather than guessed at.
    """
    for _ in range(rounds):
        fig.canvas.draw()
        widths = [ax.get_position().width for ax in panels]
        if min(widths) <= 0:
            return
        target = min(widths)
        grid.set_width_ratios([r * target / w for r, w in zip(grid.get_width_ratios(), widths)])


def _count_ticks(pool: int) -> tuple[list[int], list[str]]:
    """Positions and labels for a log axis counting candidates, ending on ``pool``.

    A log locator labels in powers of ten, which on a pool of 144 leaves three
    ticks and nothing at the end the reader most needs to place.
    """
    # a step too close to the pool overprints its label on a log axis
    steps = [step for step in (1, 2, 5, 10, 20, 50, 100) if step * 1.6 < pool]
    counts = [*steps, pool]
    return counts, [str(count) for count in counts]


def _finite(value: float | None, worst: float) -> float:
    """``value``, or ``worst`` where it came back nan or missing, so a sort puts it last."""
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
    """Grey a panel whose family never drove ``criterion`` to its threshold.

    :param say: ``False`` greys the panel and leaves the reason to a neighbour.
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
    """Where on the walk ``attribute`` first reaches ``threshold``, as an index into ``curve.k``.

    :param rising: ``True`` for a score that climbs to its threshold, which is
        ``margin_removed`` alone; the accuracies fall to theirs.
    :return: ``None`` for an ordering that never gets there over the grid walked.
    """
    values = getattr(curve, attribute)
    for index, value in enumerate(values):
        if (value >= threshold) if rising else (value <= threshold):
            return index
    return None


def _kill_targets(baseline: Baseline) -> list[tuple[str, str, float, bool, float]]:
    """Each score's threshold for "gone", whether reaching it means rising, and
    how much the score has above its floor unpatched.

    ``margin_removed`` is already a share of what patching every candidate
    takes, so it is gone at ``1 - residual`` whatever the task. The accuracies
    fall to their own floor instead, which is zero for the two argmax scores and
    chance for the contrast, and each is scaled by its unpatched value: a task
    the model half fails at cannot lose the accuracy it never had.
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
    if seconds != seconds:  # never timed: the cache predates timings.json
        return "?"
    return f"{seconds / 60:.1f} min" if seconds >= 90 else f"{seconds:.0f}s"


def _device_name(device: torch.device) -> str:
    return torch.cuda.get_device_name(device) if device.type == "cuda" else device.type


def _dash_period(labels: int) -> tuple[int, int]:
    """How often the dash cycle repeats, and how many shades separate its
    repeats.

    Nine training curves in six dashes would give two of them a twin. Three
    dashes and three shades separate all nine, and ``JUNTA_ARMS`` runs the
    witness regime fastest, so the dash comes out as the regime and the shade as
    the ladder. Six or fewer labels take the dashes alone.
    """
    if labels <= len(DASHES):
        return len(DASHES), 1
    return 3, -(-labels // 3)


def _shade(pale: str, dark: str, step: int, steps: int) -> str:
    """``step`` of ``steps`` from a family's pale colour toward its dark one.

    The walk stops six tenths of the way, which leaves the dark end to the
    starred curve.
    """
    if steps < 2:
        return pale
    weight = 0.6 * step / (steps - 1)
    pr, pg, pb = to_rgb(pale)
    dr, dg, db = to_rgb(dark)
    return to_hex((pr + weight * (dr - pr), pg + weight * (dg - pg), pb + weight * (db - pb)))


def _regime(label: str) -> str:
    """The witness regime a ranking's label names, empty for the baselines.

    A trained arm qualifies its regime with the ladder it ran, as in
    ``"trained, free (k=1)"``. The marker keys off the regime alone, so the
    qualifier comes off here.
    """
    _, _, regime = label.partition(", ")
    regime = regime.partition(" (")[0]
    return regime if regime in REGIME_MARKER else ""


def _and_list(names: Sequence[str]) -> str:
    """``"a"``, ``"a and b"``, ``"a, b and c"``."""
    if len(names) < 3:
        return " and ".join(names)
    return ", ".join(names[:-1]) + f" and {names[-1]}"


def _squash(text: str) -> str:
    """Lowercase alphanumerics run together, so a prefix slot cannot eat a separator."""
    return "".join(re.findall(r"[a-z0-9]+", text.lower()))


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

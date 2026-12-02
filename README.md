# hydra

[![Test](https://github.com/BasisResearch/hydra-paper/actions/workflows/test.yml/badge.svg?branch=main)](https://github.com/BasisResearch/hydra-paper/actions/workflows/test.yml)
[![Lint](https://github.com/BasisResearch/hydra-paper/actions/workflows/lint.yml/badge.svg?branch=main)](https://github.com/BasisResearch/hydra-paper/actions/workflows/lint.yml)
[![Golden](https://github.com/BasisResearch/hydra-paper/actions/workflows/golden.yml/badge.svg?branch=main)](https://github.com/BasisResearch/hydra-paper/actions/workflows/golden.yml)
[![Test notebooks](https://github.com/BasisResearch/hydra-paper/actions/workflows/test_notebooks.yml/badge.svg?branch=main)](https://github.com/BasisResearch/hydra-paper/actions/workflows/test_notebooks.yml)
[![arXiv](https://img.shields.io/badge/arXiv-2610.04017-b31b1b.svg)](https://arxiv.org/abs/2610.04017)
[![Python](https://img.shields.io/badge/python-3.11%E2%80%933.14-blue.svg)](https://www.python.org)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

Code for [*Slaying the Hydra: Interaction-Aware Circuit Discovery in Language Models*](https://arxiv.org/abs/2610.04017)<br>
by Sankaran Vaidyanathan, Rafal Urbaniak, Emily Bunnapradist, Michelangelo Naim and Daniel Waxman<br>
© 2026 Basis Research Institute

- [hydra](#hydra)
  - [Overview](#overview)
  - [Evaluation and results](#evaluation-and-results)
  - [Install](#install)
  - [Quickstart](#quickstart)
  - [Code structure](#code-structure)
  - [Development](#development)
  - [Contributors](#contributors)
  - [Citation](#citation)
  - [License](#license)

## Overview

Interpretability research aims to identify the small set of components inside a language model, called a *circuit*, that is responsible for a given behavior. The standard method, *activation patching*, replaces the output of one component with the value it takes on a similar alternative prompt not expected to induce the given behavior, and measures how this changes the output.

Alas, scoring components one at a time in this way (1) does not scale up very well, and (2) misses interactions between them. The literature knows cases ([Wang et al., 2023](https://openreview.net/forum?id=NpsVSN6o4ul); [Mueller, 2024](https://openreview.net/forum?id=pJs3ZiKBM5)) in which patching an attention head identified as playing a strong role does not change the outcome much in an otherwise unpatched model run, as a *backup* head can take over its function. McGrath et al. (2023) call this self-repair the *Hydra effect*. And in general, it turns out that the effects of patching a circuit are not best predicted by looking at per-component causal effect scores.

To alleviate both of those problems, we introduce a method that (1) explores sets of components in a differentiable fashion enabling learning, and (2) does so while searching through contexts (selections of downstream components to be held at their original values) which prevent backups from taking over.

Our method, *JuntaLearner*, uses annealed gradient descent, backpropagating effects to sets of components and ranking the components by their contribution across sets of decreasing size. This generalizes the intuition underlying the twelve-ball balance puzzle:

<figure>
  <p align="center"><img src="docs/figures/balance-puzzle.gif" alt="Three weighings find the heavier ball among twelve" width="420"></p>
  <figcaption><b>Figure 1.</b> We find the heavier of twelve balls in three weighings. The first weighing puts four balls against four, the second two against two, and the third one against one. Each time the scale tips, we keep the balls on the heavier pan and discard the rest. Over training, JuntaLearner shrinks its sets of candidate causes in the same way.</figcaption>
</figure>

<br><br>

The idea of holding contexts comes from Probabilistic Causal Impact (which, to philosophers, is *actual causality* on steroids) ([Urbaniak et al., 2026](https://arxiv.org/abs/2609.04177); [code](https://github.com/rfl-urbaniak/explainable_paper)). We call such a context a *witness*. We keep each witness at its value from the original run, and a backup kept this way cannot compensate for a patched component:

<figure>
  <p align="center"><img src="docs/figures/witness-circuit.gif" alt="Two circuits with a primary switch A and a backup relay B. When A is patched the bulb stays lit if B is free and goes out if B is held." width="100%"></p>
  <figcaption><b>Figure 2.</b> The bulb is the output <i>Y</i>. Switch A, the cause <i>M</i>, lights the bulb, and a backup relay B closes the circuit if A fails. When we patch A open with no witness (left), B closes and the bulb stays lit, so the natural indirect effect (NIE) of A is 1 − 1 = 0. When we hold B open as a witness <i>W</i> (right), the bulb goes out, and the witness-NIE is 1 − 0 = 1. <i>a</i> is the factual prompt and <i>a′</i> is the alternative prompt.</figcaption>
</figure>

<br><br>

Every component has a learnable score, a logit that determines how likely it is to be selected as a candidate cause. At each step, JuntaLearner draws a batch of candidate cause sets and, for each set, samples witnesses from the components downstream of it. It patches each candidate set to alternative activation values while holding the witnesses at their original values, and measures the change in behavior. The gradient of the average change in the outcome (typically, the logit margin between the correct and incorrect tokens) updates the scores:

<figure>
  <p align="center"><img src="docs/figures/junta-loop.png" alt="One JuntaLearner training step as a loop of four panels" width="560"></p>
  <figcaption><b>Figure 3.</b> One JuntaLearner training step. Each attention head has a learnable score (1). The method samples a set of high-scoring heads as <i>causes</i> and a selection of downstream heads as <i>contexts</i> (2). It patches the causes to their counterfactual values while holding the contexts fixed (3), and updates the scores by how much the behavior changes (4). Over training the set of causes shrinks, and the heads are ranked by their accumulated gradients. The code calls causes <i>candidates</i> and contexts <i>witnesses</i>.</figcaption>
</figure>

## Evaluation and results

We also propose improvements to the ways the discipline evaluates circuits. The standard evaluation asks whether running the circuit while patching other model components preserves the behavior (faithfulness), usually measured in terms of the area under the curve obtained by plotting faithfulness against circuit size (CPR), or of the area between that curve and the intact model's level (CMD). (A) We suggest a more extensive, multi-dimensional evaluation thereof, in which we additionally measure whether removing the circuit disables the behavior (necessity), and whether removing it leaves other tasks intact (specificity). (B) We also argue that the area-under-curve metrics should be replaced by early-detection metrics, which allow the user to avoid a pathology in which a method that recovers nothing with small circuits, but overshoots the intact model with larger ones, scores better than a method that recovers the behavior from the smallest circuits onward.

<figure>
  <p align="center"><img src="docs/figures/auc-metrics.png" alt="Left: a faithfulness curve with the areas that define CPR, CMD and CRS shaded in three colours. Right: an early curve A and a late curve B, with CPR and 1 minus CMD preferring B and CRS preferring A." width="100%"></p>
  <figcaption><b>Figure 4.</b> The left panel defines CPR and CMD as areas over circuit size <i>k</i>, and CRS as an area over log <i>k</i>. In the right panel, curve A recovers the behavior at smaller circuit sizes than curve B, and only CRS prefers A.</figcaption>
</figure>

On five tasks and three models (GPT-2 small, Qwen3-1.7B and Llama-3.1-8B), JuntaLearner's circuits, tuned per task, score highest on average on all three measures; with one fixed setting per model, they match exact per-head patching and beat the other existing methods. On the circuit localization track of the MIB benchmark, with six tasks (IOI, multiple-choice question answering, addition, subtraction, and easy and challenging ARC science questions) on four models (GPT-2 small, Qwen2.5-0.5B, Gemma-2-2B and Llama-3.1-8B), a single untuned run beats MAttr's published circuits on necessity and specificity, and MAttr's lead on CPR comes largely from overshoot. On Llama-3.1-8B, JuntaLearner runs 4–7× faster than patching each head individually.

The code calls necessity *kill* and specificity *net*. It summarizes each measure over circuit sizes with the *circuit recognition score* (CRS), which uses a logarithmic scale so that small circuits count most. See the paper for details.

<figure>
  <p align="center"><img src="docs/figures/overview.png" alt="Two radar plots for three methods on IOI in GPT-2: relative scores on faithfulness, kill and net, and damage to the SVA, induction and arithmetic tasks." width="100%"></p>
  <figcaption><b>Figure 5.</b> Evaluation of JuntaLearner, signed per-head NIE and MAttr on IOI in GPT-2. The left panel shows each method's relative score on faithfulness, kill and net, under CRS, CPR and 1 − CMD. The right panel shows the damage to three other tasks when the 10-head IOI circuit is removed. Net subtracts this damage.</figcaption>
</figure>

## Install

Python 3.11 to 3.14, with [uv](https://docs.astral.sh/uv/). To add `hydra` to a uv project:

```bash
uv add git+https://github.com/BasisResearch/hydra-paper
```

The plotting functions in `hydra.visualization` also need matplotlib, which the `plot` extra installs:

```bash
uv add "hydra[plot] @ git+https://github.com/BasisResearch/hydra-paper"
```

For development:

```bash
git clone https://github.com/BasisResearch/hydra-paper && cd hydra-paper
uv sync --group dev
```

`hydra` is unrelated to Meta's [`hydra-core`](https://github.com/facebookresearch/hydra). Both use the import name `hydra`. Do not install them in the same environment.

## Quickstart

This example ranks the 144 attention heads of GPT-2 small on indirect object identification (IOI). Once the IOI prompt pairs are drawn and split into training and test prompts, `run()` ranks the heads in several ways: with JuntaLearner, with WISE scores computed from sampled head sets, and with a handful of baselines (per-head NIE, EAP, EAP-IG, sliced Wasserstein distance, the IOI circuit of Wang et al. (2022), and a random order). (A head's name is its site: `transformer.h.9.attn.c_proj:in:head9` is layer 9, head 9.) To evaluate a ranking, we patch more and more of its top heads on the test prompts and see how much of the correct answer's logit margin is gone, with the other tasks as controls.

```python
from hydra.evaluation import NieWitnessConfig, NieWitnessExperiment

result = NieWitnessExperiment(NieWitnessConfig.smoke_test("ioi")).run()
for label, ranking in result.rankings.items():
    print(label, ranking.ordering[:5])  # the five top-ranked heads
print(result.curves[label].margin_removed)  # margin removed at each k
```

Mind that `smoke_test` is only there to check that the pipeline runs, which takes minutes on a CPU; its numbers mean nothing. For the full-size run, use `NieWitnessConfig(task="ioi")`.

Tasks: `ioi`, `sva`, `arithmetic`, `induction`, `greater_than`, `entity_tracking_v2`, and the MIB circuit-track tasks. Models: GPT-2, Qwen2.5, Qwen3, Llama 3.1 and Gemma 2.

## Code structure

`hydra.pci.PCI` samples the patched worlds. `hydra.estimands` computes natural and pure indirect effects, and `hydra.learning.junta.JuntaLearner` ranks components by these effects. The notebook [`docs/structure.ipynb`](docs/structure.ipynb) draws the figures below. Its last cell checks that every attribute and method in the figures exists in the code.

<figure>
  <p align="center"><img src="docs/figures/build.png" alt="The lines that build PCI and JuntaLearner, and the objects each line creates" width="92%"></p>
  <figcaption><b>Figure 6.</b> Building the learner. On the left are the lines of the <code>PCI</code> and <code>JuntaLearner</code> constructors, top to bottom in run order. On the right, <code>learner</code> contains <code>pci</code>, and <code>pci</code> contains the prompt encoder, samplers, causal graph and query. <code>llm_sampler</code> holds the frozen LLM, wrapped as <code>pm</code>, and its harvested activations. The numbers on a box refer to the lines that create it.</figcaption>
</figure>

<figure>
  <p align="center"><img src="docs/figures/step.png" alt="The calls made by one learner.step(), and the object each call runs in" width="92%"></p>
  <figcaption><b>Figure 7.</b> A single <code>learner.step()</code>. The left side lists the calls it makes, indented by depth. The numbers on a box on the right refer to the calls that run inside that object. <code>learner.fit()</code> calls <code>step()</code> repeatedly, shrinking the set size <i>k</i> according to <code>k_ladder</code>.</figcaption>
</figure>

<figure>
  <p align="center"><img src="docs/figures/tensor_step.png" alt="The tensors of one JuntaLearner step, from selection logits to loss and back" width="100%"></p>
  <figcaption><b>Figure 8.</b> The tensors of one JuntaLearner step, with toy sizes. We get S candidate sets (1) by perturbing the selection logits θ with Gumbel noise and taking a soft top k; the forward pass sees a 0/1 mask, while the backward pass uses the gradient of a relaxed one. Another soft top k (2) then chooses witness heads from those downstream of at least one candidate. The frozen model runs on the factual prompts for every candidate/witness selection (3), with candidates taking the activations harvested from the alternative prompt and witnesses keeping those harvested from the factual prompt. The NIE of a candidate set (4) is the margin on the intact run minus the margin on the patched run, averaged over prompts, and by default the loss is the negative mean NIE over sets. Finally, the gradient flows back through the frozen model to θ (5).</figcaption>
</figure>

## Development

After the development install above:

```bash
make install-hooks   # run make lint before every push
make test_fast       # unit tests, minutes
make golden          # pinned end-to-end numbers on GPT-2
make lint
```

On every pull request to `main`, CI runs these checks, the full test suite and `docs/structure.ipynb`.

A maintainer has reviewed every line of the files that start with `# HUMAN-REFACTORED-AND-APPROVED`. Keep changes to these files small. A maintainer reviews each change before merging it.

## Contributors

<a href="https://github.com/sankaranv"><img src="https://github.com/sankaranv.png" width="64" alt="Sankaran Vaidyanathan"></a>
<a href="https://github.com/rfl-urbaniak"><img src="https://github.com/rfl-urbaniak.png" width="64" alt="Rafal Urbaniak"></a>
<a href="https://github.com/emilybunna"><img src="https://github.com/emilybunna.png" width="64" alt="Emily Bunnapradist"></a>
<a href="https://github.com/naiimic"><img src="https://github.com/naiimic.png" width="64" alt="Michelangelo Naim"></a>
<a href="https://github.com/DanWaxman"><img src="https://github.com/DanWaxman.png" width="64" alt="Daniel Waxman"></a>

Sankaran Vaidyanathan and Rafal Urbaniak led the project. Sankaran proposed using witnesses for circuit discovery, and Sankaran and Rafal proposed the initial mathematical formulation. Sankaran, Rafal and Emily Bunnapradist developed and implemented the core samplers, the forward methods and the dataset formatting. Rafal designed and implemented the JuntaLearner training algorithm, suggested the new metrics, and designed and ran the experiments. Daniel Waxman and Michelangelo Naim contributed to the WISE estimand and its theory. Michelangelo also wrote the induction and greater-than dataset loaders and the analyses of backup heads, preemption and superadditivity. GitHub does not list Michelangelo as a contributor, because Michelangelo's commits predate the published history.

## Citation

See [`CITATION.cff`](CITATION.cff).

## License

Copyright 2026 Basis Research Institute. The code is under the Apache License 2.0 (see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE)). The bundled datasets have their own licences, listed in [`hydra/data/README.md`](hydra/data/README.md).

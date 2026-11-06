# hydra

[![Test](https://github.com/BasisResearch/hydra-paper/actions/workflows/test.yml/badge.svg?branch=main)](https://github.com/BasisResearch/hydra-paper/actions/workflows/test.yml)
[![Lint](https://github.com/BasisResearch/hydra-paper/actions/workflows/lint.yml/badge.svg?branch=main)](https://github.com/BasisResearch/hydra-paper/actions/workflows/lint.yml)
[![Golden](https://github.com/BasisResearch/hydra-paper/actions/workflows/golden.yml/badge.svg?branch=main)](https://github.com/BasisResearch/hydra-paper/actions/workflows/golden.yml)
[![Test notebooks](https://github.com/BasisResearch/hydra-paper/actions/workflows/test_notebooks.yml/badge.svg?branch=main)](https://github.com/BasisResearch/hydra-paper/actions/workflows/test_notebooks.yml)
[![arXiv](https://img.shields.io/badge/arXiv-2610.04017-b31b1b.svg)](https://arxiv.org/abs/2610.04017)
[![Python](https://img.shields.io/badge/python-3.11%E2%80%933.14-blue.svg)](https://www.python.org)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

Code for [*Slaying the Hydra: Interaction-Aware Circuit Discovery in Language Models*](https://arxiv.org/abs/2610.04017) by Sankaran Vaidyanathan, Rafal Urbaniak, Emily Bunnapradist, Michelangelo Naim and Daniel Waxman (Basis Research Institute, 2026).

- [Overview](#overview)
- [Evaluation and results](#evaluation-and-results)
- [Install](#install)
- [Quickstart](#quickstart)
- [Code structure](#code-structure)
- [Tests](#tests)
- [Contributors](#contributors)

## Overview

Interpretability research aims to identify the small set of components inside a language model, called a *circuit*, that is responsible for a given behavior. The standard method, *activation patching*, replaces the output of one component with the value it takes on a similar alternative prompt not expected to induce the given behavior, and measures how this changes the output.

Alas, scoring components one at a time in this way (1) does not scale up very well, and (2) misses interactions between them. The literature knows cases ([Wang et al., 2023](https://openreview.net/forum?id=NpsVSN6o4ul); [Mueller, 2024](https://openreview.net/forum?id=pJs3ZiKBM5)) in which patching an attention head identified as playing a strong role does not change the outcome much in an otherwise unpatched model run, as a *backup* head can take over its function. McGrath et al. (2023) call this self-repair the *Hydra effect*. And in general, it turns out that the effects of patching a circuit are not best predicted by looking at per-component causal effect scores.

To alleviate both of those problems, we introduce a method that (1) explores sets of components in a differentiable fashion enabling learning, and (2) does so while searching through contexts (selections of downstream components to be held at their original values) which prevent backups from taking over. The idea comes from Probabilistic Causal Impact (which, to philosophers, is *actual causality* on steroids) ([Urbaniak et al., 2026](https://arxiv.org/abs/2609.04177); [code](https://github.com/rfl-urbaniak/explainable_paper)). Our method, *JuntaLearner*, uses annealed gradient descent, backpropagating effects to sets of components and ranking the components by their contribution across sets of decreasing size.

<figure>
  <p align="center"><img src="docs/figures/balance-puzzle.gif" alt="Three weighings find the heavier ball among twelve" width="420"></p>
  <figcaption><b>Figure 1.</b> Three weighings find the heavier ball among twelve. The first compares two groups of four, the second two groups of two, and the third one ball against one. Each weighing rules out the balls on the lighter side and any left off the scale. JuntaLearner shrinks its sets of causes over training in the same order, from large sets to small ones.</figcaption>
</figure>

<figure>
  <p align="center"><img src="docs/figures/junta-loop.png" alt="One JuntaLearner training step as a loop of four panels" width="560"></p>
  <figcaption><b>Figure 2.</b> One JuntaLearner training step. Each attention head has a learnable score (1). The method samples a set of high-scoring heads as <i>causes</i> and a selection of downstream heads as <i>contexts</i> (2). It patches the causes to their counterfactual values while holding the contexts fixed (3), and updates the scores by how much the behavior changes (4). Over training the set of causes shrinks, and the heads are ranked by their accumulated gradients. The code calls causes <i>candidates</i> and contexts <i>witnesses</i>.</figcaption>
</figure>

<figure>
  <p align="center"><img src="docs/figures/ioi_step.png" alt="One JuntaLearner step on an IOI prompt pair, with the model drawn as a graph of heads" width="100%"></p>
  <figcaption><b>Figure 3.</b> The same step on an indirect object identification (IOI) prompt pair, with a toy model of five layers and six heads drawn as a graph. In the factual prompt Amber appears twice, so the model should continue with Lauren. The alternative prompt replaces the second Amber with Rose, so no name is singled out. The causes take their values from the alternative prompt, and the witnesses keep their values from the factual prompt. The drop in margin, logit(" Lauren") − logit(" Amber"), is the natural indirect effect (NIE) that updates the scores. Each step on the right names the code that runs it. The causes, witnesses and margins are illustrative.</figcaption>
</figure>

## Evaluation and results

We also propose improvements to the ways the discipline evaluates circuits. The standard evaluation asks whether running the circuit while patching other model components preserves the behavior (faithfulness), usually measured in terms of the area under the curve obtained by plotting faithfulness against circuit size (CPR), or of the area between that curve and the intact model's level (CMD). (A) We suggest a more extensive, multi-dimensional evaluation thereof, in which we additionally measure whether removing the circuit disables the behavior (necessity), and whether removing it leaves other tasks intact (specificity). (B) We also argue that the area-under-curve metrics should be replaced by early-detection metrics, which allow the user to avoid a pathology in which a method that recovers nothing with small circuits, but overshoots the intact model with larger ones, scores better than a method that recovers the behavior from the smallest circuits onward.

On five tasks and three models (GPT-2 small, Qwen3-1.7B and Llama-3.1-8B), JuntaLearner's circuits, tuned per task, score highest on average on all three measures; with one fixed setting per model, they match exact per-head patching and beat the other existing methods. On the circuit localization track of the MIB benchmark, with six tasks (IOI, multiple-choice question answering, addition, subtraction, and easy and challenging ARC science questions) on four models (GPT-2 small, Qwen2.5-0.5B, Gemma-2-2B and Llama-3.1-8B), a single untuned run beats MAttr's published circuits on necessity and specificity, and MAttr's lead on CPR comes largely from overshoot. On Llama-3.1-8B, JuntaLearner runs 4–7× faster than patching each head individually.

The code calls necessity *kill* and specificity *net*. It summarizes each measure over circuit sizes with the *circuit recognition score* (CRS), which uses a logarithmic scale so that small circuits count most. See the paper for details.

## Install

Python 3.11 to 3.14, with [uv](https://docs.astral.sh/uv/). To add `hydra` to a uv project:

```bash
uv add git+https://github.com/BasisResearch/hydra-paper
```

For development:

```bash
git clone https://github.com/BasisResearch/hydra-paper && cd hydra-paper
uv sync --group dev
```

`hydra` is unrelated to Meta's [`hydra-core`](https://github.com/facebookresearch/hydra). Both use the import name `hydra`. Do not install them in the same environment.

## Quickstart

This example ranks the 144 attention heads of GPT-2 small on indirect object identification (IOI). `run()` does four things:

1. Draws IOI prompt pairs and splits them into training and test prompts.
2. Ranks the heads with JuntaLearner, with WISE scores from sampled head sets, and with baselines: per-head NIE, EAP, EAP-IG, sliced Wasserstein distance, the IOI circuit of Wang et al. (2022) and a random order. Heads are named by their site, for example `transformer.h.9.attn.c_proj:in:head9` for layer 9, head 9.
3. Patches the top k heads of each ranking on the test prompts, for increasing k, and records how much of the model's logit margin for the correct answer is removed. It repeats this on the other tasks as controls.
4. Draws figures of these curves into `result.run_dir`.

```python
from hydra.evaluation import NieWitnessConfig, NieWitnessExperiment

result = NieWitnessExperiment(NieWitnessConfig.smoke_test("ioi")).run()
for label, ranking in result.rankings.items():
    print(label, ranking.ordering[:5])  # the five top-ranked heads
print(result.curves[label].margin_removed)  # margin removed at each k
print(result.run_dir)  # figures
```

`smoke_test` shrinks every stage to run on a CPU in minutes, so its numbers only show that the pipeline works. `NieWitnessConfig(task="ioi")` is the full-size run.

Tasks: `ioi`, `sva`, `arithmetic`, `induction`, `greater_than`, `entity_tracking_v2`, and the MIB circuit-track tasks. Models: GPT-2, Qwen2.5, Qwen3, Llama 3.1 and Gemma 2.

## Code structure

Main modules:

- `hydra.pci.PCI`: samples patched worlds.
- `hydra.estimands`: natural and pure indirect effects.
- `hydra.learning.junta.JuntaLearner`: ranks components by their effect.

The figures below come from [`docs/source/structure.ipynb`](docs/source/structure.ipynb).

<figure>
  <p align="center"><img src="docs/figures/build.png" alt="The lines that build PCI and JuntaLearner, and the objects each line creates" width="92%"></p>
  <figcaption><b>Figure 4.</b> Building the learner. On the left are the lines of the <code>PCI</code> and <code>JuntaLearner</code> constructors, top to bottom in run order. On the right, <code>learner</code> contains <code>pci</code>, and <code>pci</code> contains the prompt encoder, samplers, causal graph and query. The numbers on a box refer to the lines that create it.</figcaption>
</figure>

<figure>
  <p align="center"><img src="docs/figures/step.png" alt="The calls made by one learner.step(), and the object each call runs in" width="92%"></p>
  <figcaption><b>Figure 5.</b> A single <code>learner.step()</code>. The left side lists the calls it makes, indented by depth. The numbers on a box on the right refer to the calls that run inside that object. <code>learner.fit()</code> calls <code>step()</code> repeatedly, shrinking the set size <i>k</i> according to <code>k_ladder</code>.</figcaption>
</figure>

<figure>
  <p align="center"><img src="docs/figures/tensor_step.png" alt="The tensors of one JuntaLearner step, from selection logits to loss and back" width="100%"></p>
  <figcaption><b>Figure 6.</b> The tensors of one JuntaLearner step, toy sizes. (1) Draw S candidate sets by adding Gumbel noise to the selection logits θ and taking a soft top k. This gives a 0/1 mask in the forward pass and the gradient of a relaxed mask in the backward pass. (2) A second soft top k picks witness heads among those downstream of at least one candidate. (3) Run the frozen model on the factual prompts for all candidate/witness selections obtained. Candidates take their activations from the alternative prompt, and witnesses keep their activations from the factual prompt (previously harvested). (4) Each candidate set gets its NIE: the margin on the intact run minus the margin on the patched run, averaged over prompts. By default, the loss is the negative mean NIE over sets. (5) The gradient passes back through the frozen model to θ.</figcaption>
</figure>

## Tests

```bash
make test_fast   # unit tests, minutes
make golden      # pinned end-to-end numbers on GPT-2
make lint
```

## Contributors

<a href="https://github.com/sankaranv"><img src="https://github.com/sankaranv.png" width="64" alt="Sankaran Vaidyanathan"></a>
<a href="https://github.com/rfl-urbaniak"><img src="https://github.com/rfl-urbaniak.png" width="64" alt="Rafal Urbaniak"></a>
<a href="https://github.com/emilybunna"><img src="https://github.com/emilybunna.png" width="64" alt="Emily Bunnapradist"></a>
<a href="https://github.com/naiimic"><img src="https://github.com/naiimic.png" width="64" alt="Michelangelo Naim"></a>
<a href="https://github.com/DanWaxman"><img src="https://github.com/DanWaxman.png" width="64" alt="Daniel Waxman"></a>

The paper's contribution statement:

- Sankaran Vaidyanathan and Rafal Urbaniak jointly led the project.
- Sankaran, Rafal and Emily Bunnapradist developed and implemented the core samplers, forward methods and dataset formatting.
- Sankaran proposed using witness-based methods for circuit discovery. Sankaran and Rafal jointly proposed the initial mathematical formulation.
- Rafal designed and implemented the JuntaLearner training algorithm, suggested new metrics and ran the experiments.
- Daniel Waxman and Michelangelo Naim contributed to the WISE estimand and its supporting theory.

Michelangelo also wrote the induction and greater-than dataset loaders and the backup-head, preemption and superadditivity analyses. GitHub's contributor list omits Michelangelo because that work predates the published history.

## Citation

See [`CITATION.cff`](CITATION.cff).

## License

Copyright 2026 Basis Research Institute. Licensed under the Apache License 2.0; see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).

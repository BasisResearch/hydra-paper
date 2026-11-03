# hydra

Code for [*Slaying the Hydra: Interaction-Aware Circuit Discovery in Language Models*](https://arxiv.org/abs/2610.04017) by Sankaran Vaidyanathan, Rafal Urbaniak, Emily Bunnapradist, Michelangelo Naim and Daniel Waxman (Basis Research Institute, 2026).

`hydra` is inspired by Probabilistic Causal Impact (PCI), the witness-based framework of [Urbaniak et al. (2026), *A computationally feasible framework for causal probabilistic explanation*](https://arxiv.org/abs/2609.04177) ([code](https://github.com/rfl-urbaniak/explainable_paper)).

`hydra` ranks the components of a language model, such as attention heads, by their causal effect on a task. Scoring components one at a time misses backups: when a primary head is patched, a backup head can take over its function and the behavior survives (the *Hydra effect*). `hydra` treats the interiors of an LLM as a causal model, and searches for responsible sets of components while also searching for context components that make them responsible. These contexts, called *witnesses*, are downstream components held at their values on the original prompt, so a backup cannot compensate. It runs many counterfactual worlds in one batched forward pass, and uses an annealed search set size to learn component responsibility logits. JuntaLearner, the training algorithm, draws sets of causes from the logits, patches them, and backpropagates the drop in the model's preference for the correct answer; the sets shrink over training, and components are ranked by their accumulated gradients.

Besides *faithfulness* (keeping only the circuit preserves the behavior), `hydra` scores circuits by *kill* (removing the circuit disables the behavior) and *net* (removing it leaves other tasks intact). The *circuit recognition score* (CRS) summarizes each measure over circuit sizes on a logarithmic scale to priviledge early small circuit discovery. See the paper for details.

`hydra` is unrelated to Meta's [`hydra-core`](https://github.com/facebookresearch/hydra). Both use the import name `hydra`. Do not install them in the same environment.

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

Main modules:

- `hydra.pci.PCI`: samples patched worlds.
- `hydra.estimands`: natural and pure indirect effects.
- `hydra.learning.junta.JuntaLearner`: ranks components by their effect.

Overview notebook: `docs/source/structure.ipynb`.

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

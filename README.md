# hydra

hydra finds the attention heads, and other components, that a language model uses for a task. It patches sets of components at once, counterfactual worlds in one batched forward pass, and learns which sets carry the task's effect. Interactions between components, such as backup heads that take over when another head is removed, are part of what it measures.

It is the code for *Slaying the Hydra: Interaction-Aware Circuit Discovery in Language Models* (Vaidyanathan, Urbaniak, Bunnapradist, Waxman, Naim; Basis Research Institute, 2026).

hydra is not related to Meta's [`hydra-core`](https://github.com/facebookresearch/hydra). Both install as `import hydra`, so do not install them in the same environment.

## Install

Python 3.11 to 3.14.

```bash
pip install git+https://github.com/BasisResearch/hydra-paper
```

For development, with [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/BasisResearch/hydra-paper && cd hydra-paper
uv sync --group dev
```

## Quickstart

Rank GPT-2's heads on indirect object identification. `smoke_test` runs every stage at toy size on a CPU in minutes; `NieWitnessConfig(task="ioi")` is the full-size run.

```python
from hydra.evaluation import NieWitnessConfig, NieWitnessExperiment

result = NieWitnessExperiment(NieWitnessConfig.smoke_test("ioi")).run()
for label, ranking in result.rankings.items():
    print(label, ranking.ordering[:5])
```

Tasks: `ioi`, `sva`, `arithmetic`, `induction`, `greater_than`, `entity_tracking_v2`, and the MIB circuit-track tasks. Models: GPT-2, Qwen2.5, Qwen3, Llama 3.1 and Gemma 2.

The lower-level pieces can be used on their own: `hydra.pci.PCI` samples patched worlds, `hydra.estimands` scores them (natural and pure indirect effects), and `hydra.learning.junta.JuntaLearner` learns which components matter. `docs/source/structure.ipynb` shows how they fit together.

## Tests

```bash
make test_fast   # unit tests, minutes
make golden      # pinned end-to-end numbers on GPT-2
make lint
```

## Acknowledgments

Michelangelo Naim wrote the induction and greater-than dataset loaders and the backup-head, preemption and superadditivity analyses.

## Citation

See [`CITATION.cff`](CITATION.cff).

## License

Apache 2.0. See [`LICENSE`](LICENSE).

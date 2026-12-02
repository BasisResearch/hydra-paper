# Bundled datasets

The prompt pairs that the loaders in `hydra/datasets/` read, with where each comes from. IOI and induction prompts are generated in code and have no files here.

| Folder | Loader | Source | Licence |
|---|---|---|---|
| `sva/` | `make_sva_dataset` | Marks et al. (2024), *Sparse Feature Circuits*: [saprmarks/feature-circuits](https://github.com/saprmarks/feature-circuits/tree/main/data) `data/` | MIT, Copyright (c) 2024 saprmarks |
| `arithmetic_addition/`, `arithmetic_subtraction/` | `make_arithmetic_dataset` | MIB (Mueller et al., 2025): [mib-bench/arithmetic_addition](https://huggingface.co/datasets/mib-bench/arithmetic_addition), [mib-bench/arithmetic_subtraction](https://huggingface.co/datasets/mib-bench/arithmetic_subtraction) | none declared on the datasets; the MIB code ([aaronmueller/MIB](https://github.com/aaronmueller/MIB)) is Apache-2.0 |
| `greater_than/gpt2.csv` | `make_greater_than_dataset` | Hanna et al. (2023), *How does GPT-2 compute greater-than?*: [hannamw/eap-ig-faithfulness](https://github.com/hannamw/eap-ig-faithfulness) `data/greater-than/gpt2.csv` | none declared |
| `entity_tracking_v2/train.jsonl` | `make_entity_tracking_v2_dataset` | Prakash et al. (2024), *Fine-Tuning Enhances Existing Mechanisms: A Case Study on Entity Tracking* | none declared |

The MIB circuit-track tasks are not bundled: `make_mib_dataset` downloads them from the [mib-bench](https://huggingface.co/mib-bench) datasets.

The SVA data is MIT-licensed; its licence text is in [`sva/LICENSE`](sva/LICENSE). The sources marked "none declared" publish no licence; their files are bundled for research use, with the attribution above.

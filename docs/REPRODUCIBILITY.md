# Reproducibility protocol

## Immutable evidence

For each final experiment retain:

- raw file hashes and access URLs;
- category-mapping ledger;
- duplicate audit;
- harmonized monthly file hash;
- chronological split manifest;
- fitted preprocessing object;
- resolved configuration;
- source-code commit;
- environment snapshot;
- model checkpoint;
- training history;
- validation and test logits;
- calibrated probabilities;
- prediction-level CSVs;
- metric summaries and bootstrap indices;
- statistical-test family and adjusted p-values;
- complexity profiling logs.

## Deterministic seeds

The manuscript uses `13, 21, 42, 87, 101`. Chronological partitions are identical across models. Seeds affect stochastic optimization only.

## Hardware target

- Intel Core i9-14900K
- NVIDIA GeForce RTX 4090, 24 GB GDDR6X
- 64 GB DDR5 RAM
- Ubuntu 22.04.5 LTS
- Python 3.11.9
- PyTorch 2.5.1
- CUDA 12.4 / cuDNN 9.1
- scikit-learn 1.6.1

## Submission gate

Do not submit the manuscript while any table is sourced from `results/provisional/`. The command below should return no provisional paths in the manuscript build log:

```bash
grep -R "PROVISIONAL" paper results outputs
```

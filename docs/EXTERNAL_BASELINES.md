# External recent tabular baselines

The repository never substitutes a generic neural network and labels it as a published method.

## Direct optional adapters

- **RealMLP:** `pytabkit.RealMLP_TD_Classifier`
- **TabPFN v2:** `tabpfn.TabPFNClassifier`
- **TabICL:** `tabicl.TabICLClassifier`

Install with `requirements-optional.txt` and verify the exact checkpoint/version in the experiment manifest.

## Standardized external-run workflow

TabR, TabM, and ModernNCA can be evaluated in their official repositories:

1. Export train/validation/test matrices:

```bash
python scripts/export_external_baseline_data.py --config configs/hast_crimenet.yaml --out external_data
```

2. Run the official model without altering the provided splits.
3. Save one CSV per split with columns:

```text
sample_id,true_label,predicted_label,prob_class_0,prob_class_1,prob_class_2
```

4. Import predictions:

```bash
python scripts/import_external_predictions.py   --model TabR --prediction-dir path/to/predictions --results outputs
```

## Official upstream projects

- TabR: `https://github.com/yandex-research/tabular-dl-tabr`
- TabM: `https://github.com/yandex-research/tabm`
- ModernNCA/TALENT: `https://github.com/LAMDA-Tabular/TALENT`
- RealMLP/PyTabKit: `https://github.com/dholzmueller/pytabkit`
- TabPFN: `https://github.com/PriorLabs/TabPFN`
- TabICL: `https://github.com/soda-inria/tabicl`

Record upstream commit hashes and model checkpoint identifiers in `environment.json`.

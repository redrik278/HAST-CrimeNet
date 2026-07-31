# HAST-CrimeNet

**Heterogeneity-Aware Spatiotemporal Learning for Cross-Source Crime-Risk Classification in Bangladesh**

This repository is the reproducibility package for the HAST-CrimeNet IEEE conference manuscript. It implements a leakage-resistant pipeline for predicting **next-month aggregate crime risk** (low, moderate, or high) from two public, non-competition sources:

1. **CrimeDataBD v4** — incident records released through Mendeley Data (DOI: `10.17632/d7vzpcdzcw.4`).
2. **Dhaka Metropolitan Police (DMP) Crime Data** — official monthly crime bulletins.

The code separates source-specific processing, chronological partitioning, training-only preprocessing, source-aware representation learning, validation-only calibration, retained prediction-level outputs, statistical testing, and publication figure generation.

> **Research-use warning:** The repository models aggregate reported-crime patterns. It must not be used for person-level profiling, autonomous enforcement, or causal claims. Geographic risk estimates are not evidence of criminality among residents.

## Repository status

- Core HAST-CrimeNet implementation: **complete**
- Direct A→B/B→A and joint-source experiments: **complete**
- Classical baselines: **complete**
- TabPFN v2, TabICL, and RealMLP adapters: **optional dependencies supported**
- TabR, TabM, and ModernNCA: **standardized external-run interface provided**
- DMP image-bulletin extraction: **audit-assisted workflow; manual verification required**
- Manuscript values under `results/provisional/`: **simulated placeholders only**

## Quick start

### 1. Create the environment

The manuscript environment is Ubuntu 22.04.5 LTS, Python 3.11.9, PyTorch 2.5.1, CUDA 12.4, and scikit-learn 1.6.1 on an NVIDIA RTX 4090 (24 GB).

```bash
conda env create -f environment.yml
conda activate hast-crimenet
pip install -e .
```

For pip-based CUDA installation:

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
pip install -e . --no-deps
```

### 2. Run the self-contained smoke experiment

```bash
hast-crimenet demo --config configs/hast_crimenet.yaml
```

This creates a synthetic monthly panel solely to verify the software pipeline. It does **not** reproduce manuscript results.

### 3. Prepare real data

Download CrimeDataBD v4 from the official Mendeley page and place the CSV under:

```text
data/raw/crimedatabd/
```

Download or transcribe DMP monthly bulletins and save a verified CSV under:

```text
data/raw/dmp/dmp_monthly_verified.csv
```

Then edit `configs/data_schema.yaml` to map raw columns and run:

```bash
hast-crimenet prepare \
  --config configs/hast_crimenet.yaml \
  --schema configs/data_schema.yaml
```

The harmonized contract is documented in `docs/DATA_CONTRACT.md`.

### 4. Train HAST-CrimeNet

```bash
hast-crimenet train --config configs/hast_crimenet.yaml
```

Run all five paper seeds:

```bash
python scripts/run_all_seeds.py --config configs/hast_crimenet.yaml
```

### 5. Run baselines

```bash
python scripts/run_baselines.py --config configs/hast_crimenet.yaml \
  --models logistic random_forest histgb realmlp tabpfn tabicl
```

Unavailable optional models are skipped with an explicit reason. TabR, TabM, and ModernNCA can be run through their official repositories; export/import commands are described in `docs/EXTERNAL_BASELINES.md`.

### 6. Cross-source and ablation experiments

```bash
python scripts/run_cross_source.py --config configs/hast_crimenet.yaml
python scripts/run_ablations.py --config configs/hast_crimenet.yaml
```

### 7. Aggregate metrics, statistics, and complexity

```bash
python scripts/aggregate_results.py --results outputs
python scripts/run_statistics.py --results outputs
python scripts/profile_model.py --config configs/hast_crimenet.yaml
```

### 8. Generate publication figures

```bash
python scripts/generate_figures.py --results outputs --out paper/figures
```

To regenerate only the manuscript's provisional draft figures:

```bash
python scripts/generate_provisional_figures.py
```

## Leakage-control guarantees

The implementation enforces the following order:

1. Normalize and audit raw records.
2. Aggregate to source–unit–month–category observations.
3. Construct lagged features using values available by reference month `t` only.
4. Assign chronological train/validation/test partitions by **target month `t+1`**.
5. Fit imputers, scalers, vocabularies, class weights, and risk thresholds on training samples only.
6. Select checkpoints on validation macro-F1.
7. Fit temperature scaling on validation logits only.
8. Evaluate the untouched test partitions and retain prediction-level evidence.

Unit tests explicitly check lag construction and training-only threshold estimation.

## Expected raw and processed outputs

```text
data/processed/harmonized_monthly.csv
outputs/<experiment>/<seed>/
  config_resolved.yaml
  environment.json
  split_manifest.csv
  preprocessing.joblib
  checkpoint.pt
  history.csv
  predictions_train.csv
  predictions_val.csv
  predictions_test.csv
  metrics_train.json
  metrics_val.json
  metrics_test.json
  calibration.json
```

## Optional recent tabular baselines

The repository supports direct adapters for:

- `tabpfn.TabPFNClassifier`
- `tabicl.TabICLClassifier`
- `pytabkit.RealMLP_TD_Classifier`

TabR, TabM, and ModernNCA have evolving official APIs. To avoid silently approximating published methods, this repository exports standardized matrices and imports their prediction files instead of relabeling substitute models.

## Manuscript source

The IEEE LaTeX source, bibliography, figures, and pre-submission audit are under `paper/manuscript/`. Compile with `latexmk -pdf main.tex` from that directory.

## Reproducibility checklist

See `docs/REPRODUCIBILITY.md`. Before submission, replace all files under `results/provisional/` with measured outputs and update the Git commit in the manuscript using:

```bash
git rev-parse --short HEAD
```

## Data and licensing

- Code: MIT License.
- CrimeDataBD: follow the Mendeley record's CC BY-NC 4.0 terms.
- DMP bulletins: follow the official website's access and reuse terms.
- Pretrained or external baseline weights retain their original licenses.

Raw datasets and pretrained checkpoints are not redistributed in this archive.

## Citation

See `CITATION.cff` and `docs/CITATION.bib`.

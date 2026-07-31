from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.metrics import f1_score

from hast_crimenet.evaluation.bootstrap import paired_block_bootstrap_difference
from hast_crimenet.evaluation.stats import holm_bonferroni, mcnemar_exact


parser = argparse.ArgumentParser()
parser.add_argument("--results", default="outputs")
parser.add_argument("--reference", default="HAST-CrimeNet")
parser.add_argument("--comparators", nargs="+", default=["tabicl", "tabm", "tabr"])
parser.add_argument("--replicates", type=int, default=2000)
args = parser.parse_args()

prediction_files = list(Path(args.results).rglob("predictions_test.csv"))
frames = [pd.read_csv(path, parse_dates=["target_month"]) for path in prediction_files]
all_predictions = pd.concat(frames, ignore_index=True)
reference = all_predictions.loc[all_predictions["model"].str.lower() == args.reference.lower()]
rows = []
for comparator_name in args.comparators:
    comparator = all_predictions.loc[all_predictions["model"].str.lower() == comparator_name.lower()]
    if reference.empty or comparator.empty:
        print(f"Skipping {comparator_name}: predictions unavailable")
        continue
    common_seed = sorted(set(reference["seed"]) & set(comparator["seed"]))[0]
    ref = reference.loc[reference["seed"] == common_seed]
    comp = comparator.loc[comparator["seed"] == common_seed]
    bootstrap = paired_block_bootstrap_difference(
        ref,
        comp,
        metric_fn=lambda y, p: f1_score(y, p, average="macro", zero_division=0),
        block_columns=["source", "administrative_unit", "target_month"],
        replicates=args.replicates,
    )
    paired = ref[["sample_id", "true_label", "predicted_label"]].merge(
        comp[["sample_id", "predicted_label"]], on="sample_id", suffixes=("_ref", "_cmp")
    )
    mcnemar = mcnemar_exact(
        paired["true_label"].to_numpy(),
        paired["predicted_label_ref"].to_numpy(),
        paired["predicted_label_cmp"].to_numpy(),
    )
    rows.append({"comparator": comparator_name, **bootstrap, "mcnemar_p": mcnemar["p_value"]})
if rows:
    corrected = holm_bonferroni([row["p_value"] for row in rows])
    for row, correction in zip(rows, corrected):
        row.update(correction)
    pd.DataFrame(rows).to_csv(Path(args.results) / "statistical_tests.csv", index=False)

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from hast_crimenet.evaluation.metrics import compute_metrics
from hast_crimenet.utils.io import save_json


parser = argparse.ArgumentParser()
parser.add_argument("--model", required=True)
parser.add_argument("--prediction-dir", required=True)
parser.add_argument("--results", default="outputs/external")
args = parser.parse_args()
source = Path(args.prediction_dir) / "test.csv"
frame = pd.read_csv(source)
required = {"sample_id", "true_label", "predicted_label", "prob_class_0", "prob_class_1", "prob_class_2"}
missing = required - set(frame.columns)
if missing:
    raise ValueError(f"Prediction file is missing: {sorted(missing)}")
out = Path(args.results) / args.model
out.mkdir(parents=True, exist_ok=True)
frame.to_csv(out / "predictions_test.csv", index=False)
probabilities = frame[["prob_class_0", "prob_class_1", "prob_class_2"]].to_numpy()
save_json(compute_metrics(frame["true_label"].to_numpy(), probabilities), out / "metrics_test.json")

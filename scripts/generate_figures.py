from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from hast_crimenet.visualization.figures import calibration_and_pr, confusion_matrices


parser = argparse.ArgumentParser()
parser.add_argument("--results", default="outputs")
parser.add_argument("--out", default="paper/figures")
args = parser.parse_args()
files = list(Path(args.results).rglob("predictions_test.csv"))
if not files:
    raise FileNotFoundError("No prediction-level outputs found")
frame = pd.concat([pd.read_csv(path) for path in files], ignore_index=True)
# Prefer the proposed model and aggregate the first available seed for prediction plots.
if "model" in frame:
    proposed = frame.loc[frame["model"] == "HAST-CrimeNet"]
    if not proposed.empty:
        frame = proposed
if "seed" in frame:
    frame = frame.loc[frame["seed"] == sorted(frame["seed"].unique())[0]]
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
confusion_matrices(frame, out / "confusion_matrices.pdf")
calibration_and_pr(frame, out / "calibration_pr_curves.pdf")
print(out)

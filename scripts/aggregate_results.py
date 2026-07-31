from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


parser = argparse.ArgumentParser()
parser.add_argument("--results", default="outputs")
parser.add_argument("--out", default="outputs/metric_summary.csv")
args = parser.parse_args()
rows = []
for path in Path(args.results).rglob("metrics_test.json"):
    metrics = json.loads(path.read_text(encoding="utf-8"))
    seed_folder = path.parent.name
    experiment = path.parent.parent.name
    rows.append({"experiment": experiment, "seed": seed_folder.replace("seed_", ""), **metrics})
if not rows:
    raise FileNotFoundError(f"No metrics_test.json found under {args.results}")
frame = pd.DataFrame(rows)
summary = frame.groupby("experiment").agg(["mean", "std"])
summary.columns = ["_".join(column) for column in summary.columns]
summary.reset_index().to_csv(args.out, index=False)
print(args.out)

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from hast_crimenet.config import load_config
from hast_crimenet.experiments.baseline_runner import run_baseline
from hast_crimenet.experiments.runner import prepare_supervised_data


parser = argparse.ArgumentParser()
parser.add_argument("--config", default="configs/hast_crimenet.yaml")
parser.add_argument(
    "--models",
    nargs="+",
    default=["logistic", "random_forest", "histgb"],
)
parser.add_argument("--strict", action="store_true", help="Fail instead of skipping unavailable optional baselines")
args = parser.parse_args()
config = load_config(args.config)
monthly = pd.read_csv(Path(config["paths"]["harmonized_csv"]), parse_dates=["month"])
samples, _ = prepare_supervised_data(monthly, config)
for seed in config["experiment"]["seeds"]:
    for model in args.models:
        try:
            path = run_baseline(samples, model, int(seed), Path(config["paths"]["output_root"]) / "baselines")
            print(path)
        except RuntimeError as exc:
            if args.strict:
                raise
            print(f"SKIPPED {model}: {exc}")

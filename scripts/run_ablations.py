from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from hast_crimenet.config import load_config
from hast_crimenet.experiments.runner import run_all_seeds


parser = argparse.ArgumentParser()
parser.add_argument("--config", default="configs/hast_crimenet.yaml")
parser.add_argument("--ablations", default="configs/ablations")
args = parser.parse_args()
monthly = pd.read_csv(load_config(args.config)["paths"]["harmonized_csv"], parse_dates=["month"])
for path in sorted(Path(args.ablations).glob("*.yaml")):
    config = load_config(args.config, [path])
    name = f"ablation_{path.stem}"
    for output in run_all_seeds(monthly, config, experiment_name=name):
        print(output)

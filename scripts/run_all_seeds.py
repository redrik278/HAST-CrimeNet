from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from hast_crimenet.config import load_config
from hast_crimenet.experiments.runner import run_all_seeds


parser = argparse.ArgumentParser()
parser.add_argument("--config", default="configs/hast_crimenet.yaml")
args = parser.parse_args()
config = load_config(args.config)
monthly = pd.read_csv(Path(config["paths"]["harmonized_csv"]), parse_dates=["month"])
for path in run_all_seeds(monthly, config):
    print(path)

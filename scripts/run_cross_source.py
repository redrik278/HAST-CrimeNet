from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path

import pandas as pd

from hast_crimenet.config import load_config
from hast_crimenet.experiments.runner import run_all_seeds
from hast_crimenet.experiments.transfer import run_direct_transfer


parser = argparse.ArgumentParser()
parser.add_argument("--config", default="configs/hast_crimenet.yaml")
args = parser.parse_args()
config = load_config(args.config)
monthly = pd.read_csv(Path(config["paths"]["harmonized_csv"]), parse_dates=["month"])
sources = list(monthly["source"].drop_duplicates())
if len(sources) != 2:
    raise ValueError(f"Expected exactly two sources, found {sources}")

for source_train, source_test in [(sources[0], sources[1]), (sources[1], sources[0])]:
    for seed in config["experiment"]["seeds"]:
        print(run_direct_transfer(monthly, config, int(seed), source_train, source_test))

for output in run_all_seeds(monthly, deepcopy(config), experiment_name="joint_hast_crimenet"):
    print(output)

no_adapter = deepcopy(config)
no_adapter["model"]["use_source_adapter"] = False
for output in run_all_seeds(monthly, no_adapter, experiment_name="joint_no_adapter"):
    print(output)

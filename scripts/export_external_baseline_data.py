from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from hast_crimenet.config import load_config
from hast_crimenet.experiments.runner import prepare_supervised_data
from hast_crimenet.models.baselines import _feature_columns


parser = argparse.ArgumentParser()
parser.add_argument("--config", default="configs/hast_crimenet.yaml")
parser.add_argument("--out", default="external_data")
args = parser.parse_args()
config = load_config(args.config)
monthly = pd.read_csv(config["paths"]["harmonized_csv"], parse_dates=["month"])
samples, _ = prepare_supervised_data(monthly, config)
train = samples.loc[samples["split"] == "train"].reset_index(drop=True)
numerical, categorical = _feature_columns(train)
transformer = ColumnTransformer(
    [
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), numerical),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), categorical),
    ],
    sparse_threshold=0.0,
)
transformer.fit(train)
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
for split in ["train", "validation", "test"]:
    subset = samples.loc[samples["split"] == split].reset_index(drop=True)
    matrix = transformer.transform(subset)
    columns = [f"x_{index}" for index in range(matrix.shape[1])]
    exported = pd.DataFrame(matrix, columns=columns)
    exported.insert(0, "sample_id", subset["sample_id"])
    exported["target_label"] = subset["target_label"].to_numpy()
    exported.to_csv(out / f"{split}.csv", index=False)

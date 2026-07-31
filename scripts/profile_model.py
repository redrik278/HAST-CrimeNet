from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from hast_crimenet.config import load_config
from hast_crimenet.data.datasets import make_loader
from hast_crimenet.data.preprocess import SequencePreprocessor
from hast_crimenet.evaluation.complexity import inference_latency_ms, parameter_count, peak_memory_gb
from hast_crimenet.experiments.runner import _make_model, prepare_supervised_data


parser = argparse.ArgumentParser()
parser.add_argument("--config", default="configs/hast_crimenet.yaml")
parser.add_argument("--seed", type=int, default=13)
args = parser.parse_args()
config = load_config(args.config)
monthly = pd.read_csv(config["paths"]["harmonized_csv"], parse_dates=["month"])
samples, _ = prepare_supervised_data(monthly, config)
train = samples.loc[samples["split"] == "train"].reset_index(drop=True)
preprocessor = SequencePreprocessor(
    int(config["features"]["sequence_length"]), list(config["features"]["context_columns"])
).fit(train)
arrays = preprocessor.transform(train.head(int(config["training"]["batch_size"])))
loader = make_loader(arrays, len(train.head(int(config["training"]["batch_size"]))), False)
batch = next(iter(loader))
model = _make_model(preprocessor, config)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
profile = {
    "parameters": parameter_count(model),
    **inference_latency_ms(model, batch, device, warmup=5, repeats=20),
    "peak_memory_gb": peak_memory_gb(model, batch, device),
}
output = Path(config["paths"]["output_root"]) / "complexity_profile.json"
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text(json.dumps(profile, indent=2), encoding="utf-8")
print(output)

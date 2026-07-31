from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from hast_crimenet.data.contracts import validate_harmonized
from hast_crimenet.utils.reproducibility import sha256_file


parser = argparse.ArgumentParser()
parser.add_argument("--input", default="data/processed/harmonized_monthly.csv")
parser.add_argument("--out", default="outputs/data_audit.json")
args = parser.parse_args()
path = Path(args.input)
frame = pd.read_csv(path, parse_dates=["month"])
audit = validate_harmonized(frame, strict=False)
keys = ["source", "administrative_unit", "month", "crime_category"]
report = {
    **audit.__dict__,
    "sha256": sha256_file(path),
    "missingness_percent": (frame.isna().mean() * 100).round(4).to_dict(),
    "source_rows": frame["source"].value_counts().to_dict(),
    "category_rows": frame["crime_category"].value_counts().to_dict(),
    "duplicate_key_examples": frame.loc[frame.duplicated(keys, keep=False), keys].head(20).astype(str).to_dict("records"),
}
out = Path(args.out)
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(report, indent=2), encoding="utf-8")
print(out)

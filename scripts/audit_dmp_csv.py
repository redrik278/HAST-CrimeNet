from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


parser = argparse.ArgumentParser()
parser.add_argument("--input", default="data/raw/dmp/dmp_monthly_verified.csv")
parser.add_argument("--out", default="outputs/dmp_transcription_audit.json")
args = parser.parse_args()
frame = pd.read_csv(args.input)
required = ["month", "administrative_unit", "crime_category", "count"]
missing = [column for column in required if column not in frame]
if missing:
    raise ValueError(f"Missing required DMP columns: {missing}")
frame["month"] = pd.to_datetime(frame["month"], errors="coerce").dt.to_period("M").dt.to_timestamp()
frame["count"] = pd.to_numeric(frame["count"], errors="coerce")
keys = ["month", "administrative_unit", "crime_category"]
report = {
    "rows": len(frame),
    "unparseable_months": int(frame["month"].isna().sum()),
    "missing_counts": int(frame["count"].isna().sum()),
    "negative_counts": int((frame["count"] < 0).sum()),
    "duplicate_keys": int(frame.duplicated(keys, keep=False).sum()),
    "months": int(frame["month"].nunique()),
    "month_min": str(frame["month"].min()),
    "month_max": str(frame["month"].max()),
    "categories": sorted(frame["crime_category"].dropna().astype(str).unique()),
    "has_source_url": bool("source_url" in frame),
    "has_verifier": bool("verified_by" in frame),
}
out = Path(args.out)
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(report, indent=2), encoding="utf-8")
print(out)

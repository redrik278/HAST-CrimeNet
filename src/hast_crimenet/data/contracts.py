from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = (
    "source",
    "administrative_unit",
    "month",
    "crime_category",
    "count",
    "observed",
)

OPTIONAL_CONTEXT_COLUMNS = (
    "division",
    "latitude",
    "longitude",
    "total_population",
    "household",
    "population_per_household",
    "avg_temp",
    "humidity",
    "precip",
    "visibility",
)


@dataclass(frozen=True)
class AuditSummary:
    rows: int
    sources: int
    units: int
    categories: int
    month_min: str
    month_max: str
    duplicate_keys: int
    negative_counts: int
    missing_count_rows: int


def validate_harmonized(frame: pd.DataFrame, strict: bool = True) -> AuditSummary:
    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing required harmonized columns: {missing}")

    local = frame.copy()
    local["month"] = pd.to_datetime(local["month"], errors="coerce").dt.to_period("M").dt.to_timestamp()
    if local["month"].isna().any():
        raise ValueError("The harmonized month column contains unparseable values")

    numeric_count = pd.to_numeric(local["count"], errors="coerce")
    negative_counts = int((numeric_count < 0).sum())
    if strict and negative_counts:
        raise ValueError(f"Found {negative_counts} negative reported counts")

    keys = ["source", "administrative_unit", "month", "crime_category"]
    duplicate_keys = int(local.duplicated(keys, keep=False).sum())
    if strict and duplicate_keys:
        raise ValueError(f"Found {duplicate_keys} rows participating in duplicate panel keys")

    return AuditSummary(
        rows=len(local),
        sources=local["source"].nunique(),
        units=local["administrative_unit"].nunique(),
        categories=local["crime_category"].nunique(),
        month_min=str(local["month"].min().date()),
        month_max=str(local["month"].max().date()),
        duplicate_keys=duplicate_keys,
        negative_counts=negative_counts,
        missing_count_rows=int(numeric_count.isna().sum()),
    )


def coerce_harmonized_types(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame["source"] = frame["source"].astype(str).str.strip()
    frame["administrative_unit"] = frame["administrative_unit"].astype(str).str.strip()
    frame["crime_category"] = frame["crime_category"].astype(str).str.strip()
    frame["month"] = pd.to_datetime(frame["month"], errors="raise").dt.to_period("M").dt.to_timestamp()
    frame["count"] = pd.to_numeric(frame["count"], errors="coerce")
    frame["observed"] = pd.to_numeric(frame["observed"], errors="coerce").fillna(0).astype(int)
    for column in OPTIONAL_CONTEXT_COLUMNS:
        if column in frame.columns and column not in {"division"}:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame.replace([np.inf, -np.inf], np.nan, inplace=True)
    return frame

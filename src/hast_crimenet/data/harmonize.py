from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pandas as pd

from .contracts import OPTIONAL_CONTEXT_COLUMNS, coerce_harmonized_types, validate_harmonized


def _canonical_text(value: Any) -> str:
    text = "" if pd.isna(value) else str(value)
    text = re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()
    return re.sub(r"\s+", " ", text)


def _map_categories(series: pd.Series, mapping: dict[str, str]) -> pd.Series:
    canonical_mapping = {_canonical_text(key): value for key, value in mapping.items()}
    return series.map(lambda value: canonical_mapping.get(_canonical_text(value), str(value).strip()))


def _resolve_month(frame: pd.DataFrame, columns: dict[str, str | None]) -> pd.Series:
    date_col = columns.get("date")
    if date_col and date_col in frame:
        return pd.to_datetime(frame[date_col], errors="coerce").dt.to_period("M").dt.to_timestamp()

    month_col = columns.get("month")
    year_col = columns.get("year")
    if month_col and month_col in frame:
        if year_col and year_col in frame:
            month_values = frame[month_col].astype(str).str.strip()
            year_values = frame[year_col].astype(str).str.strip()
            parsed = pd.to_datetime(year_values + "-" + month_values + "-01", errors="coerce")
            if parsed.notna().mean() < 0.8:
                parsed = pd.to_datetime(
                    year_values + "-" + month_values.str[:3] + "-01", errors="coerce"
                )
            return parsed.dt.to_period("M").dt.to_timestamp()
        return pd.to_datetime(frame[month_col], errors="coerce").dt.to_period("M").dt.to_timestamp()
    raise KeyError("Provide either a date column or a month column in the schema")


def harmonize_crimedatabd(
    frame: pd.DataFrame,
    columns: dict[str, str | None],
    category_map: dict[str, str],
) -> pd.DataFrame:
    local = frame.copy()
    local["month"] = _resolve_month(local, columns)
    unit_col = columns["administrative_unit"]
    crime_col = columns["crime_category"]
    if unit_col not in local or crime_col not in local:
        raise KeyError("CrimeDataBD schema does not identify administrative unit and crime category")

    out = pd.DataFrame(
        {
            "source": "CrimeDataBD",
            "administrative_unit": local[unit_col].astype(str).str.strip(),
            "month": local["month"],
            "crime_category": _map_categories(local[crime_col], category_map),
            "count": 1.0,
            "observed": 1,
        }
    )
    division_col = columns.get("division")
    if division_col and division_col in local:
        out["division"] = local[division_col].astype(str).str.strip()

    for target in OPTIONAL_CONTEXT_COLUMNS:
        source_col = columns.get(target)
        if source_col and source_col in local:
            out[target] = local[source_col].values

    aggregation: dict[str, str] = {"count": "sum", "observed": "max"}
    for column in out.columns:
        if column in {"source", "administrative_unit", "month", "crime_category", "count", "observed"}:
            continue
        aggregation[column] = "first" if column == "division" else "median"

    keys = ["source", "administrative_unit", "month", "crime_category"]
    out = out.dropna(subset=["month"]).groupby(keys, as_index=False, dropna=False).agg(aggregation)
    if "total_population" in out and "household" in out:
        out["population_per_household"] = out["total_population"] / out["household"].replace(0, pd.NA)
    return coerce_harmonized_types(out)


def harmonize_dmp(
    frame: pd.DataFrame,
    columns: dict[str, str | None],
    category_map: dict[str, str],
) -> pd.DataFrame:
    month_col = columns["month"]
    unit_col = columns["administrative_unit"]
    crime_col = columns["crime_category"]
    count_col = columns["count"]
    required = [month_col, unit_col, crime_col, count_col]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise KeyError(f"DMP verified CSV is missing columns: {missing}")

    out = pd.DataFrame(
        {
            "source": "DMP-CR",
            "administrative_unit": frame[unit_col].astype(str).str.strip(),
            "month": pd.to_datetime(frame[month_col], errors="coerce").dt.to_period("M").dt.to_timestamp(),
            "crime_category": _map_categories(frame[crime_col], category_map),
            "count": pd.to_numeric(frame[count_col], errors="coerce"),
            "observed": 1,
        }
    ).dropna(subset=["month", "count"])
    keys = ["source", "administrative_unit", "month", "crime_category"]
    out = out.groupby(keys, as_index=False).agg(count=("count", "sum"), observed=("observed", "max"))
    return coerce_harmonized_types(out)


def prepare_from_schema(schema: dict[str, Any]) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    crime_cfg = schema["crimedatabd"]
    crime_paths = sorted(Path().glob(crime_cfg["input_glob"]))
    if not crime_paths:
        raise FileNotFoundError(f"No CrimeDataBD CSV matched {crime_cfg['input_glob']}")
    crime_raw = pd.concat((pd.read_csv(path, low_memory=False) for path in crime_paths), ignore_index=True)
    frames.append(harmonize_crimedatabd(crime_raw, crime_cfg["columns"], crime_cfg["category_map"]))

    dmp_cfg = schema["dmp"]
    dmp_path = Path(dmp_cfg["input_csv"])
    if not dmp_path.exists():
        raise FileNotFoundError(f"Missing verified DMP CSV: {dmp_path}")
    dmp_raw = pd.read_csv(dmp_path, low_memory=False)
    frames.append(harmonize_dmp(dmp_raw, dmp_cfg["columns"], dmp_cfg["category_map"]))

    merged = pd.concat(frames, ignore_index=True, sort=False)
    validate_harmonized(merged, strict=True)
    return merged.sort_values(["source", "administrative_unit", "crime_category", "month"])

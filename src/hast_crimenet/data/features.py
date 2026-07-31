from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

from .contracts import coerce_harmonized_types, validate_harmonized


def _rolling_slope(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    mask = np.isfinite(values)
    if mask.sum() < 2:
        return np.nan
    x = np.arange(len(values), dtype=float)[mask]
    y = values[mask]
    x = x - x.mean()
    denominator = np.square(x).sum()
    return float((x * (y - y.mean())).sum() / denominator) if denominator > 0 else 0.0


def build_supervised_table(
    monthly: pd.DataFrame,
    sequence_length: int = 6,
    rolling_windows: Iterable[int] = (3, 6),
    context_columns: Iterable[str] = (),
) -> pd.DataFrame:
    """Build leakage-safe reference-month samples for a next-month target.

    Every lag and rolling statistic is shifted by at least one month. Split assignment must
    subsequently use ``target_month``, not the reference month.
    """
    validate_harmonized(monthly, strict=True)
    frame = coerce_harmonized_types(monthly)
    keys = ["source", "administrative_unit", "crime_category"]
    frame = frame.sort_values(keys + ["month"]).reset_index(drop=True)

    grouped = frame.groupby(keys, sort=False, group_keys=False)
    for lag in range(1, sequence_length + 1):
        frame[f"count_lag_{lag}"] = grouped["count"].shift(lag)
        frame[f"observed_lag_{lag}"] = grouped["observed"].shift(lag)

    shifted_count = grouped["count"].shift(1)
    for window in rolling_windows:
        frame[f"count_roll_mean_{window}"] = (
            shifted_count.groupby([frame[key] for key in keys], sort=False)
            .rolling(window, min_periods=max(2, window // 2))
            .mean()
            .reset_index(level=list(range(len(keys))), drop=True)
        )
        frame[f"count_roll_std_{window}"] = (
            shifted_count.groupby([frame[key] for key in keys], sort=False)
            .rolling(window, min_periods=max(2, window // 2))
            .std()
            .reset_index(level=list(range(len(keys))), drop=True)
        )
        frame[f"count_roll_slope_{window}"] = (
            shifted_count.groupby([frame[key] for key in keys], sort=False)
            .rolling(window, min_periods=max(2, window // 2))
            .apply(_rolling_slope, raw=True)
            .reset_index(level=list(range(len(keys))), drop=True)
        )

    frame["target_count"] = grouped["count"].shift(-1)
    frame["target_month"] = grouped["month"].shift(-1)
    month_number = frame["month"].dt.month.astype(float)
    frame["month_sin"] = np.sin(2 * np.pi * month_number / 12.0)
    frame["month_cos"] = np.cos(2 * np.pi * month_number / 12.0)

    lag_one = frame["count_lag_1"]
    monthly_total = lag_one.groupby([frame["source"], frame["administrative_unit"], frame["month"]]).transform("sum")
    frame["historical_category_share"] = lag_one / monthly_total.replace(0, np.nan)

    for column in context_columns:
        if column not in frame:
            frame[column] = np.nan

    frame = frame.dropna(subset=["target_count", "target_month"]).reset_index(drop=True)
    frame["sample_id"] = (
        frame["source"].astype(str)
        + "|"
        + frame["administrative_unit"].astype(str)
        + "|"
        + frame["crime_category"].astype(str)
        + "|"
        + frame["month"].dt.strftime("%Y-%m")
    )
    return frame

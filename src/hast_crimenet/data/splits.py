from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SplitBoundaries:
    source: str
    train_end: str
    validation_end: str
    test_end: str


def chronological_split(
    frame: pd.DataFrame,
    train_fraction: float = 0.70,
    validation_fraction: float = 0.15,
    group_by_source: bool = True,
) -> tuple[pd.DataFrame, list[SplitBoundaries]]:
    if not 0 < train_fraction < 1 or not 0 < validation_fraction < 1:
        raise ValueError("Train and validation fractions must lie in (0, 1)")
    if train_fraction + validation_fraction >= 1:
        raise ValueError("Train + validation fraction must be below one")

    out = frame.copy()
    out["target_month"] = pd.to_datetime(out["target_month"]).dt.to_period("M").dt.to_timestamp()
    out["split"] = ""
    groups = out.groupby("source", sort=False) if group_by_source else [("all", out)]
    boundaries: list[SplitBoundaries] = []

    for source, subset in groups:
        months = np.array(sorted(subset["target_month"].dropna().unique()))
        if len(months) < 6:
            raise ValueError(f"At least six target months are required for {source}")
        train_count = max(1, int(np.floor(len(months) * train_fraction)))
        val_count = max(1, int(np.floor(len(months) * validation_fraction)))
        if train_count + val_count >= len(months):
            val_count = 1
            train_count = len(months) - 2
        train_end = months[train_count - 1]
        validation_end = months[train_count + val_count - 1]
        mask = subset.index
        target = out.loc[mask, "target_month"]
        out.loc[mask, "split"] = np.select(
            [target <= train_end, target <= validation_end],
            ["train", "validation"],
            default="test",
        )
        boundaries.append(
            SplitBoundaries(
                source=str(source),
                train_end=str(pd.Timestamp(train_end).date()),
                validation_end=str(pd.Timestamp(validation_end).date()),
                test_end=str(pd.Timestamp(months[-1]).date()),
            )
        )
    return out, boundaries


def fit_risk_thresholds(
    train: pd.DataFrame,
    lower_quantile: float = 0.33,
    upper_quantile: float = 0.67,
    group_columns: tuple[str, ...] = ("source", "crime_category"),
) -> pd.DataFrame:
    if not 0 < lower_quantile < upper_quantile < 1:
        raise ValueError("Risk quantiles must satisfy 0 < lower < upper < 1")
    if "split" in train and not set(train["split"].dropna().unique()).issubset({"train"}):
        raise ValueError("Risk thresholds may be fitted on training samples only")
    thresholds = (
        train.groupby(list(group_columns), dropna=False)["target_count"]
        .quantile([lower_quantile, upper_quantile])
        .unstack()
        .reset_index()
        .rename(columns={lower_quantile: "risk_q_low", upper_quantile: "risk_q_high"})
    )
    return thresholds


def apply_risk_labels(
    frame: pd.DataFrame,
    thresholds: pd.DataFrame,
    group_columns: tuple[str, ...] = ("source", "crime_category"),
) -> pd.DataFrame:
    out = frame.merge(thresholds, on=list(group_columns), how="left", validate="many_to_one")
    if out[["risk_q_low", "risk_q_high"]].isna().any().any():
        missing_groups = out.loc[
            out["risk_q_low"].isna(), list(group_columns)
        ].drop_duplicates().to_dict("records")
        raise ValueError(f"Thresholds missing for groups: {missing_groups[:5]}")
    out["target_label"] = np.select(
        [out["target_count"] <= out["risk_q_low"], out["target_count"] <= out["risk_q_high"]],
        [0, 1],
        default=2,
    ).astype(int)
    return out

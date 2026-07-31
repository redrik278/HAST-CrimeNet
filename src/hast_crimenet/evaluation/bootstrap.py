from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd


def block_bootstrap_metric(
    frame: pd.DataFrame,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    block_columns: list[str],
    replicates: int = 2000,
    seed: int = 13,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    blocks = frame[block_columns].astype(str).agg("|".join, axis=1)
    unique_blocks = blocks.unique()
    output = np.empty(replicates, dtype=float)
    for index in range(replicates):
        sampled = rng.choice(unique_blocks, size=len(unique_blocks), replace=True)
        positions = np.concatenate([np.flatnonzero(blocks.to_numpy() == block) for block in sampled])
        subset = frame.iloc[positions]
        output[index] = metric_fn(subset["true_label"].to_numpy(), subset["predicted_label"].to_numpy())
    return output


def paired_block_bootstrap_difference(
    first: pd.DataFrame,
    second: pd.DataFrame,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    block_columns: list[str],
    replicates: int = 2000,
    seed: int = 13,
) -> dict[str, float]:
    keys = ["sample_id"] + block_columns + ["true_label"]
    left = first[keys + ["predicted_label"]].rename(columns={"predicted_label": "pred_a"})
    right = second[["sample_id", "predicted_label"]].rename(columns={"predicted_label": "pred_b"})
    paired = left.merge(right, on="sample_id", how="inner", validate="one_to_one")
    if len(paired) != len(left) or len(paired) != len(right):
        raise ValueError("Paired bootstrap requires identical sample identifiers")

    rng = np.random.default_rng(seed)
    blocks = paired[block_columns].astype(str).agg("|".join, axis=1)
    unique_blocks = blocks.unique()
    differences = np.empty(replicates, dtype=float)
    for index in range(replicates):
        sampled = rng.choice(unique_blocks, size=len(unique_blocks), replace=True)
        positions = np.concatenate([np.flatnonzero(blocks.to_numpy() == block) for block in sampled])
        subset = paired.iloc[positions]
        labels = subset["true_label"].to_numpy()
        differences[index] = metric_fn(labels, subset["pred_a"].to_numpy()) - metric_fn(
            labels, subset["pred_b"].to_numpy()
        )
    observed = metric_fn(paired["true_label"].to_numpy(), paired["pred_a"].to_numpy()) - metric_fn(
        paired["true_label"].to_numpy(), paired["pred_b"].to_numpy()
    )
    lower, upper = np.quantile(differences, [0.025, 0.975])
    two_sided = 2 * min(np.mean(differences <= 0), np.mean(differences >= 0))
    return {
        "difference": float(observed),
        "ci_low": float(lower),
        "ci_high": float(upper),
        "p_value": float(min(1.0, two_sided)),
    }

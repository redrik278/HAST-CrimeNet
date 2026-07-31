from __future__ import annotations

import numpy as np
from scipy.stats import binomtest


def mcnemar_exact(
    labels: np.ndarray,
    prediction_a: np.ndarray,
    prediction_b: np.ndarray,
) -> dict[str, float]:
    labels = np.asarray(labels)
    correct_a = np.asarray(prediction_a) == labels
    correct_b = np.asarray(prediction_b) == labels
    b = int(np.sum(correct_a & ~correct_b))
    c = int(np.sum(~correct_a & correct_b))
    discordant = b + c
    p_value = 1.0 if discordant == 0 else float(binomtest(min(b, c), discordant, 0.5).pvalue)
    odds_ratio = float(b / c) if c > 0 else float("inf")
    return {"a_correct_b_wrong": b, "a_wrong_b_correct": c, "odds_ratio": odds_ratio, "p_value": p_value}


def holm_bonferroni(p_values: list[float], alpha: float = 0.05) -> list[dict[str, float | bool]]:
    values = np.asarray(p_values, dtype=float)
    order = np.argsort(values)
    adjusted = np.empty_like(values)
    running = 0.0
    for rank, index in enumerate(order):
        candidate = (len(values) - rank) * values[index]
        running = max(running, candidate)
        adjusted[index] = min(1.0, running)
    return [
        {"raw_p": float(raw), "adjusted_p": float(adj), "significant": bool(adj < alpha)}
        for raw, adj in zip(values, adjusted)
    ]

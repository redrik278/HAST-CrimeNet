from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from hast_crimenet.evaluation.metrics import compute_metrics
from hast_crimenet.models.baselines import fit_optional_baseline, fit_sklearn_baseline
from hast_crimenet.utils.io import ensure_dir, save_json


def run_baseline(
    samples: pd.DataFrame,
    model_name: str,
    seed: int,
    output_root: str | Path,
    device: str = "cuda",
) -> Path:
    train = samples.loc[samples["split"] == "train"].reset_index(drop=True)
    test = samples.loc[samples["split"] == "test"].reset_index(drop=True)
    if model_name in {"logistic", "random_forest", "histgb"}:
        result = fit_sklearn_baseline(model_name, train, test, seed)
    else:
        result = fit_optional_baseline(model_name, train, test, seed, device=device)
    out = ensure_dir(Path(output_root) / model_name / f"seed_{seed}")
    prediction = test[
        ["sample_id", "source", "administrative_unit", "crime_category", "month", "target_month", "split"]
    ].copy()
    prediction["model"] = model_name
    prediction["seed"] = seed
    prediction["true_label"] = test["target_label"].to_numpy()
    prediction["predicted_label"] = result.predicted_labels
    for index in range(result.probabilities.shape[1]):
        prediction[f"prob_class_{index}"] = result.probabilities[:, index]
    prediction["confidence"] = result.probabilities.max(axis=1)
    prediction["correct"] = (prediction["true_label"] == prediction["predicted_label"]).astype(int)
    prediction.to_csv(out / "predictions_test.csv", index=False)
    save_json(compute_metrics(prediction["true_label"].to_numpy(), result.probabilities), out / "metrics_test.json")
    return out

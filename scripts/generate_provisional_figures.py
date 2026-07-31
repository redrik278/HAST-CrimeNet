from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from hast_crimenet.data.synthetic import generate_synthetic_monthly_panel
from hast_crimenet.visualization.figures import (
    calibration_and_pr,
    confusion_matrices,
    cross_source_ablation,
    dataset_eda,
    model_comparison,
)


root = Path(__file__).resolve().parents[1]
results = root / "results" / "provisional"
out = root / "paper" / "figures"
out.mkdir(parents=True, exist_ok=True)
model_comparison(pd.read_csv(results / "model_summary.csv"), out / "model_comparison.pdf")
cross_source_ablation(
    pd.read_csv(results / "cross_source.csv"),
    pd.read_csv(results / "ablation.csv"),
    pd.read_csv(results / "calibration_ablation.csv"),
    out / "cross_source_ablation.pdf",
)
monthly = generate_synthetic_monthly_panel(seed=13, periods=48)
dataset_eda(monthly, out / "dataset_eda.pdf")

# Prediction-level placeholder data with realistic, imperfect probabilities.
rng = np.random.default_rng(13)
frames = []
confusions = {
    "CrimeDataBD": np.array([[.90, .08, .02], [.07, .83, .10], [.03, .11, .86]]),
    "DMP-CR": np.array([[.87, .10, .03], [.09, .78, .13], [.04, .14, .82]]),
}
for source, matrix in confusions.items():
    rows = []
    for true_label in range(3):
        for index in range(240):
            predicted = rng.choice(3, p=matrix[true_label])
            concentration = np.ones(3) * 1.4
            concentration[predicted] = 8.0 if source == "CrimeDataBD" else 6.5
            probabilities = rng.dirichlet(concentration)
            rows.append({
                "sample_id": f"{source}-{true_label}-{index}",
                "source": source,
                "administrative_unit": "demo",
                "crime_category": "demo",
                "month": "2024-01-01",
                "target_month": "2024-02-01",
                "split": "test",
                "model": "HAST-CrimeNet",
                "seed": 13,
                "true_label": true_label,
                "predicted_label": int(np.argmax(probabilities)),
                "prob_class_0": probabilities[0],
                "prob_class_1": probabilities[1],
                "prob_class_2": probabilities[2],
                "confidence": probabilities.max(),
                "correct": int(np.argmax(probabilities) == true_label),
            })
    frames.append(pd.DataFrame(rows))
predictions = pd.concat(frames, ignore_index=True)
predictions.to_csv(results / "predictions.csv", index=False)
confusion_matrices(predictions, out / "confusion_matrices.pdf")
calibration_and_pr(predictions, out / "calibration_pr_curves.pdf")
print(f"Generated provisional figures in {out}")

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import PrecisionRecallDisplay, precision_recall_curve

from hast_crimenet.evaluation.metrics import normalized_confusion
from .style import apply_publication_style


def _ensure(path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def model_comparison(summary: pd.DataFrame, output: str | Path) -> None:
    apply_publication_style()
    metrics = [
        ("macro_f1", "Macro-F1", False),
        ("balanced_accuracy", "Balanced accuracy", False),
        ("mcc", "MCC", False),
        ("ece", "ECE", True),
    ]
    datasets = list(summary["dataset"].drop_duplicates())
    models = list(summary["model"].drop_duplicates())
    x = np.arange(len(models))
    fig, axes = plt.subplots(2, 2, figsize=(7.16, 5.1), constrained_layout=True)
    for axis, (metric, label, lower) in zip(axes.flat, metrics):
        for data_index, dataset in enumerate(datasets):
            local = summary.loc[summary["dataset"] == dataset].set_index("model").reindex(models)
            axis.errorbar(
                x,
                local[f"{metric}_mean"],
                yerr=local.get(f"{metric}_std"),
                marker="o" if data_index == 0 else "s",
                capsize=2.2,
                label=dataset,
            )
        axis.set_ylabel(label + (" (lower is better)" if lower else ""))
        axis.set_xticks(x, models, rotation=28, ha="right")
        axis.grid(axis="y", linestyle="--", alpha=0.45)
    axes[0, 0].legend(frameon=True, ncol=max(1, len(datasets)))
    fig.savefig(_ensure(output))
    plt.close(fig)


def confusion_matrices(predictions: pd.DataFrame, output: str | Path) -> None:
    apply_publication_style()
    datasets = list(predictions["source"].drop_duplicates())
    fig, axes = plt.subplots(1, len(datasets), figsize=(7.16, 2.4), constrained_layout=True)
    axes = np.atleast_1d(axes)
    for axis, dataset in zip(axes, datasets):
        local = predictions.loc[predictions["source"] == dataset]
        probabilities = local[["prob_class_0", "prob_class_1", "prob_class_2"]].to_numpy()
        matrix = normalized_confusion(local["true_label"].to_numpy(), probabilities)
        image = axis.imshow(matrix, vmin=0, vmax=1, cmap="Blues")
        for row in range(3):
            for column in range(3):
                axis.text(column, row, f"{matrix[row, column]:.2f}", ha="center", va="center", color="white" if matrix[row, column] > 0.55 else "black")
        axis.set_title(dataset)
        axis.set_xticks(range(3), ["Low", "Moderate", "High"])
        axis.set_yticks(range(3), ["Low", "Moderate", "High"])
        axis.set_xlabel("Predicted label")
        axis.set_ylabel("True label")
    fig.colorbar(image, ax=axes.tolist(), fraction=0.025, pad=0.02, label="Normalized frequency")
    fig.savefig(_ensure(output))
    plt.close(fig)


def calibration_and_pr(predictions: pd.DataFrame, output: str | Path) -> None:
    apply_publication_style()
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.6), constrained_layout=True)
    axes[0].plot([0, 1], [0, 1], linestyle="--", label="Perfect")
    for source in predictions["source"].drop_duplicates():
        local = predictions.loc[predictions["source"] == source]
        confidence = local[["prob_class_0", "prob_class_1", "prob_class_2"]].max(axis=1).to_numpy()
        correctness = local["correct"].to_numpy()
        observed, predicted = calibration_curve(correctness, confidence, n_bins=10, strategy="uniform")
        axes[0].plot(predicted, observed, marker="o", label=source)
    axes[0].set_xlabel("Mean confidence")
    axes[0].set_ylabel("Observed accuracy")
    axes[0].grid(linestyle="--", alpha=0.4)
    axes[0].legend(frameon=True)

    labels = predictions["true_label"].to_numpy()
    for class_index, class_name in enumerate(["Low", "Moderate", "High"]):
        scores = predictions[f"prob_class_{class_index}"].to_numpy()
        precision, recall, _ = precision_recall_curve(labels == class_index, scores)
        axes[1].plot(recall, precision, label=class_name)
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].grid(linestyle="--", alpha=0.4)
    axes[1].legend(frameon=True)
    fig.savefig(_ensure(output))
    plt.close(fig)


def cross_source_ablation(
    cross_source: pd.DataFrame,
    ablation: pd.DataFrame,
    calibration: pd.DataFrame,
    output: str | Path,
) -> None:
    apply_publication_style()
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.5), constrained_layout=True)
    x = np.arange(len(cross_source))
    axes[0].bar(x, cross_source["macro_f1_mean"], yerr=cross_source["macro_f1_std"], capsize=2)
    axes[0].set_xticks(x, cross_source["condition"], rotation=30, ha="right")
    axes[0].set_ylabel("Macro-F1")
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)

    ordered = ablation.sort_values("delta_macro_f1")
    axes[1].barh(ordered["variant"], ordered["delta_macro_f1"])
    axes[1].axvline(0, linewidth=0.7)
    axes[1].set_xlabel(r"$\Delta$ Macro-F1")
    axes[1].grid(axis="x", linestyle="--", alpha=0.4)

    axes[2].plot(calibration["variant"], calibration["ece"], marker="o", label="ECE")
    secondary = axes[2].twinx()
    secondary.plot(calibration["variant"], calibration["macro_f1"], marker="s", linestyle="--", label="Macro-F1")
    axes[2].tick_params(axis="x", rotation=30)
    axes[2].set_ylabel("ECE")
    secondary.set_ylabel("Macro-F1")
    axes[2].grid(axis="y", linestyle="--", alpha=0.4)
    fig.savefig(_ensure(output))
    plt.close(fig)


def dataset_eda(monthly: pd.DataFrame, output: str | Path) -> None:
    apply_publication_style()
    fig, axes = plt.subplots(2, 1, figsize=(3.5, 4.2), constrained_layout=True)
    class_counts = monthly.groupby(["crime_category", "source"])["count"].sum(min_count=1).unstack(fill_value=0)
    class_counts.plot(kind="bar", ax=axes[0], width=0.8)
    axes[0].set_ylabel("Reported cases")
    axes[0].set_xlabel("")
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)
    monthly_counts = monthly.groupby(["month", "source"])["observed"].sum().unstack(fill_value=0)
    monthly_counts.plot(ax=axes[1])
    axes[1].set_xlabel("Month")
    axes[1].set_ylabel("Available records")
    axes[1].grid(linestyle="--", alpha=0.4)
    fig.savefig(_ensure(output))
    plt.close(fig)

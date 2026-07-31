from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize


def expected_calibration_error(
    labels: np.ndarray,
    probabilities: np.ndarray,
    bins: int = 15,
) -> float:
    confidence = probabilities.max(axis=1)
    predictions = probabilities.argmax(axis=1)
    correctness = (predictions == labels).astype(float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for lower, upper in zip(edges[:-1], edges[1:]):
        mask = (confidence > lower) & (confidence <= upper)
        if mask.any():
            ece += mask.mean() * abs(correctness[mask].mean() - confidence[mask].mean())
    return float(ece)


def multiclass_brier(labels: np.ndarray, probabilities: np.ndarray, num_classes: int = 3) -> float:
    one_hot = np.eye(num_classes, dtype=float)[labels]
    return float(np.mean(np.sum((probabilities - one_hot) ** 2, axis=1)))


def compute_metrics(labels: np.ndarray, probabilities: np.ndarray) -> dict[str, float]:
    labels = np.asarray(labels, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    probabilities = np.clip(probabilities, 1e-12, None)
    probabilities = probabilities / probabilities.sum(axis=1, keepdims=True)
    predictions = probabilities.argmax(axis=1)
    classes = np.arange(probabilities.shape[1])
    binary = label_binarize(labels, classes=classes)
    if binary.shape[1] == 1 and len(classes) == 2:
        binary = np.column_stack([1 - binary, binary])
    result = {
        "accuracy": accuracy_score(labels, predictions),
        "balanced_accuracy": balanced_accuracy_score(labels, predictions),
        "macro_precision": precision_score(labels, predictions, average="macro", zero_division=0),
        "macro_recall": recall_score(labels, predictions, average="macro", zero_division=0),
        "macro_f1": f1_score(labels, predictions, average="macro", zero_division=0),
        "weighted_f1": f1_score(labels, predictions, average="weighted", zero_division=0),
        "mcc": matthews_corrcoef(labels, predictions),
        "kappa": cohen_kappa_score(labels, predictions),
        "nll": log_loss(labels, probabilities, labels=classes),
        "brier": multiclass_brier(labels, probabilities, len(classes)),
        "ece": expected_calibration_error(labels, probabilities),
    }
    try:
        result["macro_auroc"] = roc_auc_score(binary, probabilities, average="macro", multi_class="ovr")
    except ValueError:
        result["macro_auroc"] = float("nan")
    try:
        result["macro_auprc"] = average_precision_score(binary, probabilities, average="macro")
    except ValueError:
        result["macro_auprc"] = float("nan")
    for class_index in classes:
        result[f"f1_class_{class_index}"] = f1_score(
            labels == class_index, predictions == class_index, zero_division=0
        )
    return {key: float(value) for key, value in result.items()}


def normalized_confusion(labels: np.ndarray, probabilities: np.ndarray) -> np.ndarray:
    predictions = np.asarray(probabilities).argmax(axis=1)
    return confusion_matrix(labels, predictions, labels=[0, 1, 2], normalize="true")

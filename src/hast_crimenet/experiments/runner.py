from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from hast_crimenet.config import save_yaml
from hast_crimenet.data.datasets import make_loader
from hast_crimenet.data.features import build_supervised_table
from hast_crimenet.data.preprocess import SequencePreprocessor
from hast_crimenet.data.splits import apply_risk_labels, chronological_split, fit_risk_thresholds
from hast_crimenet.evaluation.metrics import compute_metrics
from hast_crimenet.models.hast_crimenet import HASTCrimeNet
from hast_crimenet.training.trainer import (
    calibrate_validation_logits,
    fit_model,
    predict,
    probabilities_with_temperature,
)
from hast_crimenet.utils.io import ensure_dir, save_json
from hast_crimenet.utils.reproducibility import save_environment, seed_everything


def prepare_supervised_data(monthly: pd.DataFrame, config: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    features = config["features"]
    split_cfg = config["split"]
    risk_cfg = config["risk"]
    samples = build_supervised_table(
        monthly,
        sequence_length=int(features["sequence_length"]),
        rolling_windows=features["rolling_windows"],
        context_columns=features["context_columns"],
    )
    samples, boundaries = chronological_split(
        samples,
        train_fraction=float(split_cfg["train_fraction"]),
        validation_fraction=float(split_cfg["validation_fraction"]),
        group_by_source=bool(split_cfg.get("group_by_source", True)),
    )
    train = samples.loc[samples["split"] == "train"].copy()
    thresholds = fit_risk_thresholds(
        train,
        lower_quantile=float(risk_cfg["lower_quantile"]),
        upper_quantile=float(risk_cfg["upper_quantile"]),
        group_columns=tuple(risk_cfg["group_columns"]),
    )
    samples = apply_risk_labels(samples, thresholds, tuple(risk_cfg["group_columns"]))
    boundary_frame = pd.DataFrame([boundary.__dict__ for boundary in boundaries])
    return samples, boundary_frame


def _make_model(preprocessor: SequencePreprocessor, config: dict[str, Any]) -> HASTCrimeNet:
    metadata = preprocessor.metadata()
    model_cfg = config["model"]
    return HASTCrimeNet(
        num_units=metadata["num_units"],
        num_crimes=metadata["num_crimes"],
        num_sources=metadata["num_sources"],
        context_dim=len(metadata["context_columns"]),
        sequence_length=metadata["sequence_length"],
        d_model=int(model_cfg["d_model"]),
        temporal_layers=int(model_cfg["temporal_layers"]),
        spatial_layers=int(model_cfg["spatial_layers"]),
        attention_heads=int(model_cfg["attention_heads"]),
        hidden_dim=int(model_cfg["hidden_dim"]),
        adapter_bottleneck=int(model_cfg["adapter_bottleneck"]),
        dropout=float(model_cfg["dropout"]),
        use_source_adapter=bool(model_cfg["use_source_adapter"]),
        use_temporal_encoder=bool(model_cfg["use_temporal_encoder"]),
        use_spatial_encoder=bool(model_cfg["use_spatial_encoder"]),
        use_context_encoder=bool(model_cfg["use_context_encoder"]),
        use_gated_fusion=bool(model_cfg["use_gated_fusion"]),
        use_time_encoding=bool(model_cfg["use_time_encoding"]),
    )


def _prediction_frame(
    subset: pd.DataFrame,
    labels: np.ndarray,
    probabilities: np.ndarray,
    gates: np.ndarray,
    model_name: str,
    seed: int,
) -> pd.DataFrame:
    frame = subset[
        ["sample_id", "source", "administrative_unit", "crime_category", "month", "target_month", "split"]
    ].reset_index(drop=True).copy()
    frame["model"] = model_name
    frame["seed"] = seed
    frame["true_label"] = labels
    frame["predicted_label"] = probabilities.argmax(axis=1)
    for index in range(probabilities.shape[1]):
        frame[f"prob_class_{index}"] = probabilities[:, index]
    frame["confidence"] = probabilities.max(axis=1)
    frame["correct"] = (frame["true_label"] == frame["predicted_label"]).astype(int)
    if gates.shape[1] == 3:
        frame[["gate_temporal", "gate_spatial", "gate_context"]] = gates
    return frame


def run_experiment(
    monthly: pd.DataFrame,
    config: dict[str, Any],
    seed: int,
    experiment_name: str | None = None,
) -> Path:
    seed_everything(seed, bool(config["experiment"].get("deterministic", True)))
    samples, boundaries = prepare_supervised_data(monthly, config)
    name = experiment_name or config["experiment"]["name"]
    output_dir = ensure_dir(Path(config["paths"]["output_root"]) / name / f"seed_{seed}")
    save_yaml(config, output_dir / "config_resolved.yaml")
    save_environment(output_dir / "environment.json", extra=config.get("hardware"))
    boundaries.to_csv(output_dir / "split_boundaries.csv", index=False)
    samples[
        ["sample_id", "source", "administrative_unit", "crime_category", "month", "target_month", "split", "target_label"]
    ].to_csv(output_dir / "split_manifest.csv", index=False)

    train = samples.loc[samples["split"] == "train"].reset_index(drop=True)
    validation = samples.loc[samples["split"] == "validation"].reset_index(drop=True)
    test = samples.loc[samples["split"] == "test"].reset_index(drop=True)
    preprocessor = SequencePreprocessor(
        sequence_length=int(config["features"]["sequence_length"]),
        context_columns=list(config["features"]["context_columns"]),
    ).fit(train)
    preprocessor.save(output_dir / "preprocessing.joblib")

    arrays = {split: preprocessor.transform(frame) for split, frame in {"train": train, "validation": validation, "test": test}.items()}
    batch_size = int(config["training"]["batch_size"])
    workers = int(config["training"].get("num_workers", 0))
    loaders = {
        "train": make_loader(arrays["train"], batch_size, True, workers),
        "validation": make_loader(arrays["validation"], batch_size, False, workers),
        "test": make_loader(arrays["test"], batch_size, False, workers),
    }
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _make_model(preprocessor, config)
    model, _ = fit_model(model, loaders["train"], loaders["validation"], config, output_dir, device)

    raw_predictions = {split: predict(model, loader, device) for split, loader in loaders.items()}
    validation_bundle = raw_predictions["validation"]
    temperature, validation_probabilities = calibrate_validation_logits(
        validation_bundle.logits,
        validation_bundle.labels,
        enabled=bool(config["calibration"]["enabled"]),
        max_iter=int(config["calibration"]["max_iter"]),
        device=device,
    )
    save_json({"temperature": temperature, "validation_only": True}, output_dir / "calibration.json")

    split_frames = {"train": train, "validation": validation, "test": test}
    for split, bundle in raw_predictions.items():
        probabilities = (
            validation_probabilities if split == "validation" else probabilities_with_temperature(bundle.logits, temperature)
        )
        prediction_frame = _prediction_frame(
            split_frames[split], bundle.labels, probabilities, bundle.gates, "HAST-CrimeNet", seed
        )
        prediction_frame.to_csv(output_dir / f"predictions_{split}.csv", index=False)
        save_json(compute_metrics(bundle.labels, probabilities), output_dir / f"metrics_{split}.json")
    return output_dir


def run_all_seeds(monthly: pd.DataFrame, config: dict[str, Any], experiment_name: str | None = None) -> list[Path]:
    return [
        run_experiment(monthly, deepcopy(config), int(seed), experiment_name=experiment_name)
        for seed in config["experiment"]["seeds"]
    ]

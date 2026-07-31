from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import pandas as pd
import torch

from hast_crimenet.config import save_yaml
from hast_crimenet.data.datasets import make_loader
from hast_crimenet.data.preprocess import SequencePreprocessor
from hast_crimenet.evaluation.metrics import compute_metrics
from hast_crimenet.experiments.runner import _make_model, _prediction_frame, prepare_supervised_data
from hast_crimenet.training.trainer import (
    calibrate_validation_logits,
    fit_model,
    predict,
    probabilities_with_temperature,
)
from hast_crimenet.utils.io import ensure_dir, save_json
from hast_crimenet.utils.reproducibility import save_environment, seed_everything


def run_direct_transfer(
    monthly: pd.DataFrame,
    config: dict[str, Any],
    seed: int,
    source_train: str,
    source_test: str,
) -> Path:
    """Train on one source and evaluate the chronological test partition of another.

    Risk-label thresholds for each source are estimated from that source's training period before
    the training-source filter is applied. The target source contributes no model fitting,
    preprocessing, checkpoint selection, or calibration data. Because a target-specific adapter
    cannot be learned in zero-shot transfer, source adaptation is disabled and the target source ID
    is mapped to the training-source identity at inference.
    """
    seed_everything(seed, bool(config["experiment"].get("deterministic", True)))
    local_config = deepcopy(config)
    local_config["model"]["use_source_adapter"] = False
    samples, boundaries = prepare_supervised_data(monthly, local_config)

    train = samples.loc[(samples["source"] == source_train) & (samples["split"] == "train")].reset_index(drop=True)
    validation = samples.loc[(samples["source"] == source_train) & (samples["split"] == "validation")].reset_index(drop=True)
    target = samples.loc[(samples["source"] == source_test) & (samples["split"] == "test")].reset_index(drop=True)
    if train.empty or validation.empty or target.empty:
        raise ValueError(f"Insufficient samples for transfer {source_train} -> {source_test}")

    experiment = f"transfer_{source_train}_to_{source_test}".replace(" ", "_")
    output_dir = ensure_dir(Path(local_config["paths"]["output_root"]) / experiment / f"seed_{seed}")
    save_yaml(local_config, output_dir / "config_resolved.yaml")
    save_environment(output_dir / "environment.json", extra=local_config.get("hardware"))
    boundaries.to_csv(output_dir / "split_boundaries.csv", index=False)

    preprocessor = SequencePreprocessor(
        sequence_length=int(local_config["features"]["sequence_length"]),
        context_columns=list(local_config["features"]["context_columns"]),
    ).fit(train)
    preprocessor.save(output_dir / "preprocessing.joblib")

    # The target source is unseen by the model. Preserve its metadata but use the training-source
    # identity for the source embedding so inference does not depend on an untrained random token.
    target_for_transform = target.copy()
    target_for_transform["source"] = source_train
    arrays = {
        "train": preprocessor.transform(train),
        "validation": preprocessor.transform(validation),
        "test": preprocessor.transform(target_for_transform),
    }
    batch_size = int(local_config["training"]["batch_size"])
    workers = int(local_config["training"].get("num_workers", 0))
    loaders = {
        "train": make_loader(arrays["train"], batch_size, True, workers),
        "validation": make_loader(arrays["validation"], batch_size, False, workers),
        "test": make_loader(arrays["test"], batch_size, False, workers),
    }
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _make_model(preprocessor, local_config)
    model, _ = fit_model(model, loaders["train"], loaders["validation"], local_config, output_dir, device)

    validation_bundle = predict(model, loaders["validation"], device)
    temperature, _ = calibrate_validation_logits(
        validation_bundle.logits,
        validation_bundle.labels,
        enabled=bool(local_config["calibration"]["enabled"]),
        max_iter=int(local_config["calibration"]["max_iter"]),
        device=device,
    )
    test_bundle = predict(model, loaders["test"], device)
    probabilities = probabilities_with_temperature(test_bundle.logits, temperature)
    prediction = _prediction_frame(
        target,
        test_bundle.labels,
        probabilities,
        test_bundle.gates,
        model_name="HAST-CrimeNet",
        seed=seed,
    )
    prediction["training_source"] = source_train
    prediction["evaluation_source"] = source_test
    prediction.to_csv(output_dir / "predictions_test.csv", index=False)
    save_json(compute_metrics(test_bundle.labels, probabilities), output_dir / "metrics_test.json")
    save_json(
        {
            "temperature": temperature,
            "calibration_source": source_train,
            "target_source_used_for_model_fitting": False,
            "target_source_used_for_label_definition_only": True,
        },
        output_dir / "calibration.json",
    )
    return output_dir

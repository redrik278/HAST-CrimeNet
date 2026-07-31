from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from hast_crimenet.evaluation.metrics import compute_metrics
from hast_crimenet.models.calibration import TemperatureScaler
from hast_crimenet.models.hast_crimenet import HASTCrimeNet
from hast_crimenet.training.losses import coral_loss, effective_number_weights, focal_loss, temporal_smoothness


@dataclass
class PredictionBundle:
    sample_ids: list[str]
    labels: np.ndarray
    logits: np.ndarray
    probabilities: np.ndarray
    gates: np.ndarray


def _device_batch(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {key: value.to(device) if torch.is_tensor(value) else value for key, value in batch.items()}


def predict(model: HASTCrimeNet, loader: DataLoader, device: torch.device) -> PredictionBundle:
    model.eval()
    identifiers: list[str] = []
    labels: list[np.ndarray] = []
    logits: list[np.ndarray] = []
    gates: list[np.ndarray] = []
    with torch.no_grad():
        for batch in loader:
            identifiers.extend(batch["sample_id"])
            local = _device_batch(batch, device)
            output = model(local)
            labels.append(local["label"].cpu().numpy())
            logits.append(output.logits.cpu().numpy())
            gates.append(output.gates.cpu().numpy())
    logits_array = np.concatenate(logits)
    probabilities = torch.softmax(torch.from_numpy(logits_array), dim=1).numpy()
    return PredictionBundle(
        sample_ids=identifiers,
        labels=np.concatenate(labels),
        logits=logits_array,
        probabilities=probabilities,
        gates=np.concatenate(gates),
    )


def fit_model(
    model: HASTCrimeNet,
    train_loader: DataLoader,
    validation_loader: DataLoader,
    config: dict[str, Any],
    output_dir: str | Path,
    device: torch.device,
) -> tuple[HASTCrimeNet, pd.DataFrame]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    training = config["training"]
    model.to(device)
    optimizer = AdamW(
        model.parameters(),
        lr=float(training["learning_rate"]),
        weight_decay=float(training["weight_decay"]),
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=int(training["max_epochs"]))
    all_train_labels = torch.cat([batch["label"] for batch in train_loader]).to(device)
    class_weights = effective_number_weights(all_train_labels, num_classes=3)
    scaler = torch.amp.GradScaler("cuda", enabled=bool(training.get("mixed_precision", True) and device.type == "cuda"))
    best_score = -np.inf
    best_state = deepcopy(model.state_dict())
    patience_counter = 0
    history: list[dict[str, float]] = []

    for epoch in range(1, int(training["max_epochs"]) + 1):
        model.train()
        running_loss = 0.0
        examples = 0
        for batch in train_loader:
            local = _device_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=scaler.is_enabled()):
                output = model(local)
                classification = focal_loss(
                    output.logits,
                    local["label"],
                    gamma=float(training["focal_gamma"]),
                    class_weights=class_weights,
                )
                domain = coral_loss(output.representation, local["source_id"])
                smooth = temporal_smoothness(output.temporal_states)
                loss = (
                    classification
                    + float(training["domain_loss_weight"]) * domain
                    + float(training["smoothness_loss_weight"]) * smooth
                )
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), float(training["gradient_clip_norm"]))
            scaler.step(optimizer)
            scaler.update()
            running_loss += float(loss.detach().cpu()) * len(local["label"])
            examples += len(local["label"])
        scheduler.step()

        validation = predict(model, validation_loader, device)
        metrics = compute_metrics(validation.labels, validation.probabilities)
        record = {
            "epoch": epoch,
            "train_loss": running_loss / max(examples, 1),
            "validation_macro_f1": metrics["macro_f1"],
            "validation_ece": metrics["ece"],
            "learning_rate": optimizer.param_groups[0]["lr"],
        }
        history.append(record)
        if metrics["macro_f1"] > best_score + 1e-6:
            best_score = metrics["macro_f1"]
            best_state = deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1
        if patience_counter >= int(training["patience"]):
            break

    model.load_state_dict(best_state)
    torch.save({"model_state": best_state, "best_validation_macro_f1": best_score}, output_dir / "checkpoint.pt")
    history_frame = pd.DataFrame(history)
    history_frame.to_csv(output_dir / "history.csv", index=False)
    return model, history_frame


def calibrate_validation_logits(
    logits: np.ndarray,
    labels: np.ndarray,
    enabled: bool,
    max_iter: int,
    device: torch.device,
) -> tuple[float, np.ndarray]:
    if not enabled:
        probabilities = torch.softmax(torch.from_numpy(logits), dim=1).numpy()
        return 1.0, probabilities
    scaler = TemperatureScaler().to(device)
    logits_tensor = torch.as_tensor(logits, dtype=torch.float32, device=device)
    labels_tensor = torch.as_tensor(labels, dtype=torch.long, device=device)
    temperature = scaler.fit(logits_tensor, labels_tensor, max_iter=max_iter)
    probabilities = torch.softmax(scaler(logits_tensor), dim=1).detach().cpu().numpy()
    return temperature, probabilities


def probabilities_with_temperature(logits: np.ndarray, temperature: float) -> np.ndarray:
    return torch.softmax(torch.from_numpy(logits) / float(temperature), dim=1).numpy()

from __future__ import annotations

import torch
import torch.nn.functional as F


def effective_number_weights(labels: torch.Tensor, num_classes: int, beta: float = 0.999) -> torch.Tensor:
    counts = torch.bincount(labels, minlength=num_classes).float().clamp_min(1.0)
    effective = 1.0 - torch.pow(torch.tensor(beta, device=labels.device), counts)
    weights = (1.0 - beta) / effective
    return weights / weights.mean()


def focal_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    gamma: float = 2.0,
    class_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    ce = F.cross_entropy(logits, labels, weight=class_weights, reduction="none")
    probability = torch.exp(-ce)
    return ((1.0 - probability).pow(gamma) * ce).mean()


def coral_loss(representation: torch.Tensor, source_id: torch.Tensor) -> torch.Tensor:
    sources = torch.unique(source_id)
    if len(sources) < 2:
        return representation.new_tensor(0.0)
    covariances: list[torch.Tensor] = []
    for source in sources:
        subset = representation[source_id == source]
        if subset.shape[0] < 2:
            continue
        centered = subset - subset.mean(dim=0, keepdim=True)
        covariances.append(centered.T @ centered / (subset.shape[0] - 1))
    if len(covariances) < 2:
        return representation.new_tensor(0.0)
    losses = []
    for index in range(len(covariances) - 1):
        losses.append(torch.mean((covariances[index] - covariances[index + 1]).pow(2)))
    return torch.stack(losses).mean()


def temporal_smoothness(states: torch.Tensor) -> torch.Tensor:
    if states.shape[1] < 2:
        return states.new_tensor(0.0)
    return torch.mean((states[:, 1:] - states[:, :-1]).pow(2))

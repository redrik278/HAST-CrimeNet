from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch
from torch import nn


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def inference_latency_ms(
    model: nn.Module,
    batch: dict[str, Any],
    device: torch.device,
    warmup: int = 20,
    repeats: int = 100,
) -> dict[str, float]:
    model.eval().to(device)
    local = {key: value.to(device) if torch.is_tensor(value) else value for key, value in batch.items()}
    with torch.no_grad():
        for _ in range(warmup):
            model(local)
        if device.type == "cuda":
            torch.cuda.synchronize()
        timings = []
        for _ in range(repeats):
            start = time.perf_counter()
            model(local)
            if device.type == "cuda":
                torch.cuda.synchronize()
            timings.append((time.perf_counter() - start) * 1000.0)
    return {
        "latency_ms_mean": float(np.mean(timings)),
        "latency_ms_std": float(np.std(timings)),
        "latency_ms_p95": float(np.quantile(timings, 0.95)),
    }


def peak_memory_gb(
    model: nn.Module,
    batch: dict[str, Any],
    device: torch.device,
) -> float | None:
    if device.type != "cuda":
        return None
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    local = {key: value.to(device) if torch.is_tensor(value) else value for key, value in batch.items()}
    model.to(device).eval()
    with torch.no_grad():
        model(local)
    torch.cuda.synchronize()
    return float(torch.cuda.max_memory_allocated(device) / (1024**3))


def optional_macs(model: nn.Module, batch: dict[str, Any]) -> int | None:
    try:
        from thop import profile
    except ImportError:
        return None
    positional = ({key: value for key, value in batch.items() if torch.is_tensor(value)},)
    try:
        macs, _ = profile(model, inputs=positional, verbose=False)
        return int(macs)
    except Exception:
        return None

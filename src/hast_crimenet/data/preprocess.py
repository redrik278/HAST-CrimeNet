from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


@dataclass
class Vocab:
    values: dict[str, int] = field(default_factory=dict)

    @classmethod
    def fit(cls, series: pd.Series) -> "Vocab":
        unique = sorted(series.astype(str).fillna("<MISSING>").unique())
        return cls({"<UNK>": 0, **{value: index + 1 for index, value in enumerate(unique)}})

    def transform(self, series: pd.Series) -> np.ndarray:
        return series.astype(str).map(lambda value: self.values.get(value, 0)).to_numpy(np.int64)

    def __len__(self) -> int:
        return len(self.values)


@dataclass
class SequencePreprocessor:
    sequence_length: int
    context_columns: list[str]
    temporal_imputer: SimpleImputer = field(default_factory=lambda: SimpleImputer(strategy="median"))
    temporal_scaler: StandardScaler = field(default_factory=StandardScaler)
    context_imputer: SimpleImputer = field(default_factory=lambda: SimpleImputer(strategy="median"))
    context_scaler: StandardScaler = field(default_factory=StandardScaler)
    unit_vocab: Vocab | None = None
    crime_vocab: Vocab | None = None
    source_vocab: Vocab | None = None

    @property
    def temporal_columns(self) -> list[str]:
        return [f"count_lag_{lag}" for lag in range(self.sequence_length, 0, -1)]

    def fit(self, train: pd.DataFrame) -> "SequencePreprocessor":
        if "split" in train and not set(train["split"].unique()).issubset({"train"}):
            raise ValueError("SequencePreprocessor.fit accepts training samples only")
        temporal = train[self.temporal_columns].to_numpy(float)
        temporal_flat = temporal.reshape(-1, 1)
        self.temporal_scaler.fit(self.temporal_imputer.fit_transform(temporal_flat))

        for column in self.context_columns:
            if column not in train:
                train = train.assign(**{column: np.nan})
        context = train[self.context_columns].to_numpy(float)
        if context.shape[1] > 0:
            self.context_scaler.fit(self.context_imputer.fit_transform(context))

        self.unit_vocab = Vocab.fit(train["administrative_unit"])
        self.crime_vocab = Vocab.fit(train["crime_category"])
        self.source_vocab = Vocab.fit(train["source"])
        return self

    def transform(self, frame: pd.DataFrame) -> dict[str, np.ndarray]:
        if self.unit_vocab is None or self.crime_vocab is None or self.source_vocab is None:
            raise RuntimeError("Fit the preprocessor before transform")
        local = frame.copy()
        for column in self.context_columns:
            if column not in local:
                local[column] = np.nan

        temporal_raw = local[self.temporal_columns].to_numpy(float)
        temporal_mask = np.isnan(temporal_raw).astype(np.float32)
        temporal = self.temporal_imputer.transform(temporal_raw.reshape(-1, 1))
        temporal = self.temporal_scaler.transform(temporal).reshape(len(local), self.sequence_length, 1)

        context_raw = local[self.context_columns].to_numpy(float)
        context_mask = np.isnan(context_raw).astype(np.float32)
        if context_raw.shape[1] > 0:
            context = self.context_scaler.transform(self.context_imputer.transform(context_raw))
        else:
            context = np.zeros((len(local), 0), dtype=np.float32)

        month = local[["month_sin", "month_cos"]].to_numpy(np.float32)
        return {
            "temporal": temporal.astype(np.float32),
            "temporal_mask": temporal_mask[..., None].astype(np.float32),
            "context": context.astype(np.float32),
            "context_mask": context_mask.astype(np.float32),
            "month": month,
            "unit_id": self.unit_vocab.transform(local["administrative_unit"]),
            "crime_id": self.crime_vocab.transform(local["crime_category"]),
            "source_id": self.source_vocab.transform(local["source"]),
            "label": local["target_label"].to_numpy(np.int64),
            "sample_id": local["sample_id"].astype(str).to_numpy(),
        }

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str | Path) -> "SequencePreprocessor":
        value = joblib.load(path)
        if not isinstance(value, cls):
            raise TypeError(f"Expected {cls.__name__}, received {type(value).__name__}")
        return value

    def metadata(self) -> dict[str, Any]:
        return {
            "sequence_length": self.sequence_length,
            "context_columns": self.context_columns,
            "num_units": len(self.unit_vocab or Vocab()),
            "num_crimes": len(self.crime_vocab or Vocab()),
            "num_sources": len(self.source_vocab or Vocab()),
        }

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


@dataclass
class BaselineResult:
    model_name: str
    probabilities: np.ndarray
    predicted_labels: np.ndarray
    fitted_model: Any


def _feature_columns(frame: pd.DataFrame) -> tuple[list[str], list[str]]:
    excluded = {
        "sample_id",
        "split",
        "target_count",
        "target_label",
        "target_month",
        "risk_q_low",
        "risk_q_high",
        "month",
    }
    categorical = ["source", "administrative_unit", "crime_category"]
    categorical = [column for column in categorical if column in frame]
    numerical = [
        column
        for column in frame.columns
        if column not in excluded and column not in categorical and pd.api.types.is_numeric_dtype(frame[column])
    ]
    return numerical, categorical


def _pipeline(frame: pd.DataFrame, estimator: Any, dense: bool = True) -> Pipeline:
    numerical, categorical = _feature_columns(frame)
    numeric_pipeline = Pipeline(
        [("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
    )
    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=not dense)),
        ]
    )
    transformer = ColumnTransformer(
        [("numeric", numeric_pipeline, numerical), ("categorical", categorical_pipeline, categorical)],
        remainder="drop",
        sparse_threshold=0.0 if dense else 0.3,
    )
    return Pipeline([("preprocess", transformer), ("model", estimator)])


def fit_sklearn_baseline(
    model_name: str,
    train: pd.DataFrame,
    evaluation: pd.DataFrame,
    seed: int,
) -> BaselineResult:
    if model_name == "logistic":
        estimator = LogisticRegression(
            max_iter=3000,
            class_weight="balanced",
            random_state=seed,
            solver="lbfgs",
        )
    elif model_name == "random_forest":
        estimator = RandomForestClassifier(
            n_estimators=500,
            max_depth=None,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=seed,
            n_jobs=-1,
        )
    elif model_name == "histgb":
        estimator = HistGradientBoostingClassifier(
            learning_rate=0.05,
            max_iter=300,
            max_leaf_nodes=63,
            l2_regularization=1e-4,
            early_stopping=True,
            random_state=seed,
        )
    else:
        raise KeyError(f"Unknown sklearn baseline: {model_name}")
    pipeline = _pipeline(train, estimator, dense=True)
    pipeline.fit(train, train["target_label"])
    probabilities = pipeline.predict_proba(evaluation)
    return BaselineResult(model_name, probabilities, probabilities.argmax(axis=1), pipeline)


def _dense_matrix(train: pd.DataFrame, evaluation: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    numerical, categorical = _feature_columns(train)
    transformer = ColumnTransformer(
        [
            (
                "numeric",
                Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())]),
                numerical,
            ),
            (
                "categorical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                categorical,
            ),
        ],
        sparse_threshold=0.0,
    )
    return transformer.fit_transform(train), transformer.transform(evaluation)


def fit_optional_baseline(
    model_name: str,
    train: pd.DataFrame,
    evaluation: pd.DataFrame,
    seed: int,
    device: str = "cuda",
) -> BaselineResult:
    x_train, x_eval = _dense_matrix(train, evaluation)
    y_train = train["target_label"].to_numpy()

    if model_name == "realmlp":
        try:
            from pytabkit import RealMLP_TD_Classifier
        except ImportError as exc:
            raise RuntimeError("Install pytabkit to run RealMLP") from exc
        estimator = RealMLP_TD_Classifier(device=device, random_state=seed, n_cv=1, n_refit=0)
    elif model_name == "tabpfn":
        try:
            from tabpfn import TabPFNClassifier
        except ImportError as exc:
            raise RuntimeError("Install the official tabpfn package") from exc
        estimator = TabPFNClassifier(device=device, random_state=seed)
    elif model_name == "tabicl":
        try:
            from tabicl import TabICLClassifier
        except ImportError as exc:
            raise RuntimeError("Install the official tabicl package") from exc
        estimator = TabICLClassifier(device=device, random_state=seed, verbose=False)
    else:
        raise KeyError(f"Unknown optional baseline: {model_name}")

    estimator.fit(x_train, y_train)
    probabilities = estimator.predict_proba(x_eval)
    return BaselineResult(model_name, probabilities, probabilities.argmax(axis=1), estimator)

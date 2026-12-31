"""IsolationForest anomaly detection pipeline with calibrated [0, 1] scoring."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from fraud_system.ml.features import BINARY_FEATURES, CATEGORICAL_FEATURES, NUMERIC_FEATURES


def build_anomaly_preprocessor() -> ColumnTransformer:
    """Create a preprocessing ColumnTransformer suitable for unsupervised anomaly scoring."""
    return ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                list(NUMERIC_FEATURES),
            ),
            (
                "bin",
                Pipeline(steps=[("imputer", SimpleImputer(strategy="most_frequent"))]),
                list(BINARY_FEATURES),
            ),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                list(CATEGORICAL_FEATURES),
            ),
        ],
        remainder="drop",
    )


class AnomalyDetectorPipeline:
    """Wraps preprocessing + IsolationForest with deterministic [0, 1] score calibration.

    Higher `anomaly_score` means more anomalous (closer to 1.0). Raw `decision_function`
    values are mapped using percentile bounds learned strictly from the training fold so
    inference remains bounded, monotonic, and free of test-set leakage.
    """

    def __init__(
        self,
        *,
        n_estimators: int = 200,
        contamination: float | str = 0.02,
        random_state: int = 42,
    ) -> None:
        self.n_estimators = n_estimators
        self.contamination = contamination
        self.random_state = random_state
        self.pipeline = Pipeline(
            steps=[
                ("preprocessor", build_anomaly_preprocessor()),
                (
                    "model",
                    IsolationForest(
                        n_estimators=n_estimators,
                        contamination=contamination,
                        random_state=random_state,
                        n_jobs=-1,
                    ),
                ),
            ]
        )
        self.min_raw_score_: float = -0.2
        self.max_raw_score_: float = 0.2
        self.fitted_: bool = False

    def fit(self, X_normal: pd.DataFrame) -> AnomalyDetectorPipeline:
        """Fit the IsolationForest on normal (non-fraud) training features only."""
        if X_normal.empty:
            raise ValueError("Cannot fit AnomalyDetectorPipeline on an empty DataFrame.")
        self.pipeline.fit(X_normal)
        raw_scores = self.pipeline.decision_function(X_normal)
        # Flip sign so larger = more anomalous, then store robust training bounds.
        negated = -np.asarray(raw_scores, dtype=np.float64)
        self.min_raw_score_ = float(np.percentile(negated, 1))
        self.max_raw_score_ = float(np.percentile(negated, 99.9))
        if self.max_raw_score_ <= self.min_raw_score_:
            self.max_raw_score_ = self.min_raw_score_ + 1e-6
        self.fitted_ = True
        return self

    def score_samples(self, X: pd.DataFrame) -> np.ndarray:
        """Return normalized anomaly scores in [0.0, 1.0] (1.0 = most anomalous)."""
        if not self.fitted_:
            raise RuntimeError("AnomalyDetectorPipeline must be fitted before scoring.")
        if X.empty:
            return np.array([], dtype=np.float64)
        raw_scores = self.pipeline.decision_function(X)
        negated = -np.asarray(raw_scores, dtype=np.float64)
        scaled = (negated - self.min_raw_score_) / (self.max_raw_score_ - self.min_raw_score_)
        return np.clip(scaled, 0.0, 1.0)

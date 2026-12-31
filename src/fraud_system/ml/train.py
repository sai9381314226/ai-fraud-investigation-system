"""End-to-end training, model comparison, evaluation, and artifact persistence."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from fraud_system.ml.anomaly import AnomalyDetectorPipeline
from fraud_system.ml.evaluation import (
    evaluate_binary_predictions,
    evaluate_legacy_rule_baseline,
    time_aware_split,
    tune_threshold_on_validation,
)
from fraud_system.ml.features import (
    ALL_MODEL_FEATURES,
    BINARY_FEATURES,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
    engineer_features,
)

logger = logging.getLogger(__name__)

CLASSIFIER_FILENAME = "classifier.joblib"
ANOMALY_FILENAME = "anomaly_detector.joblib"
METADATA_FILENAME = "metadata.json"
METRICS_FILENAME = "metrics.json"


@dataclass(frozen=True)
class TrainingConfig:
    """Reproducible training and artifact-persistence configuration."""

    output_dir: str = "models"
    model_version: str = "paysim-ml-v1"
    random_state: int = 42
    train_ratio: float = 0.60
    val_ratio: float = 0.20
    isolation_contamination: float = 0.02


@dataclass(frozen=True)
class TrainingResult:
    """Summary returned after training, benchmarking, and persisting artifacts."""

    model_version: str
    selected_model: str
    classifier_threshold: float
    anomaly_threshold: float
    output_dir: Path
    metrics: dict[str, Any]
    metadata: dict[str, Any]


def build_classifier_preprocessor() -> ColumnTransformer:
    """Build a fresh preprocessing ColumnTransformer for supervised classifiers."""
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


def build_candidate_models(random_state: int) -> dict[str, Pipeline]:
    """Instantiate imbalanced-aware Scikit-learn candidate classification pipelines."""
    return {
        "logistic_regression": Pipeline(
            steps=[
                ("preprocessor", build_classifier_preprocessor()),
                (
                    "model",
                    LogisticRegression(
                        class_weight="balanced",
                        max_iter=1000,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "random_forest": Pipeline(
            steps=[
                ("preprocessor", build_classifier_preprocessor()),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=200,
                        max_depth=14,
                        min_samples_leaf=5,
                        class_weight="balanced_subsample",
                        random_state=random_state,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "hist_gradient_boosting": Pipeline(
            steps=[
                ("preprocessor", build_classifier_preprocessor()),
                (
                    "model",
                    HistGradientBoostingClassifier(
                        max_iter=200,
                        max_depth=8,
                        learning_rate=0.08,
                        class_weight="balanced",
                        random_state=random_state,
                    ),
                ),
            ]
        ),
    }


def train_fraud_pipeline(
    raw_df: pd.DataFrame,
    config: TrainingConfig | None = None,
    *,
    dataset_description: str = "unspecified",
) -> TrainingResult:
    """Train, compare, evaluate, and persist supervised + anomaly fraud detection pipelines.

    Model selection and threshold tuning use **strictly the validation fold** from a
    chronological time-aware split; the held-out test fold is evaluated once for reporting.
    """
    cfg = config or TrainingConfig()
    if TARGET_COLUMN not in raw_df.columns:
        raise ValueError(f"Training dataset must contain target column '{TARGET_COLUMN}'.")

    split = time_aware_split(
        raw_df,
        train_ratio=cfg.train_ratio,
        val_ratio=cfg.val_ratio,
    )

    X_train = engineer_features(split.train_df)
    y_train = split.train_df[TARGET_COLUMN].astype(np.int64).to_numpy()
    X_val = engineer_features(split.val_df)
    y_val = split.val_df[TARGET_COLUMN].astype(np.int64).to_numpy()
    X_test = engineer_features(split.test_df)
    y_test = split.test_df[TARGET_COLUMN].astype(np.int64).to_numpy()

    candidates = build_candidate_models(cfg.random_state)
    classifier_reports: dict[str, Any] = {}
    fitted_models: dict[str, Pipeline] = {}
    tuned_thresholds: dict[str, float] = {}

    best_name: str | None = None
    best_selection_key: tuple[float, float] = (-1.0, -1.0)

    for name, pipeline in candidates.items():
        pipeline.fit(X_train, y_train)
        val_probs = pipeline.predict_proba(X_val)[:, 1]
        test_probs = pipeline.predict_proba(X_test)[:, 1]

        tuned_threshold, _ = tune_threshold_on_validation(y_val, val_probs, beta=1.0)
        val_metrics_tuned = evaluate_binary_predictions(y_val, val_probs, threshold=tuned_threshold)
        test_metrics_default = evaluate_binary_predictions(y_test, test_probs, threshold=0.5)
        test_metrics_tuned = evaluate_binary_predictions(
            y_test, test_probs, threshold=tuned_threshold
        )

        classifier_reports[name] = {
            "tuned_threshold": round(tuned_threshold, 6),
            "validation_tuned": val_metrics_tuned.to_dict(),
            "test_default_0_5": test_metrics_default.to_dict(),
            "test_tuned": test_metrics_tuned.to_dict(),
        }
        fitted_models[name] = pipeline
        tuned_thresholds[name] = tuned_threshold

        # Rank strictly on validation PR-AUC, tie-breaking on validation F1.
        selection_key = (val_metrics_tuned.pr_auc, val_metrics_tuned.f1)
        if selection_key > best_selection_key:
            best_selection_key = selection_key
            best_name = name

        logger.info(
            "Evaluated candidate classifier",
            extra={
                "model": name,
                "val_pr_auc": val_metrics_tuned.pr_auc,
                "test_pr_auc": test_metrics_tuned.pr_auc,
                "test_f1": test_metrics_tuned.f1,
                "threshold": round(tuned_threshold, 4),
            },
        )

    assert best_name is not None
    winning_pipeline = fitted_models[best_name]
    winning_threshold = tuned_thresholds[best_name]

    # Fit IsolationForest strictly on normal (non-fraud) training rows.
    normal_mask = y_train == 0
    anomaly_pipeline = AnomalyDetectorPipeline(
        n_estimators=200,
        contamination=cfg.isolation_contamination,
        random_state=cfg.random_state,
    )
    anomaly_pipeline.fit(X_train.loc[normal_mask])
    val_anomaly_scores = anomaly_pipeline.score_samples(X_val)
    test_anomaly_scores = anomaly_pipeline.score_samples(X_test)
    anomaly_threshold, _ = tune_threshold_on_validation(y_val, val_anomaly_scores, beta=1.0)
    anomaly_report = {
        "fit_rows_normal": int(np.sum(normal_mask)),
        "tuned_threshold": round(anomaly_threshold, 6),
        "validation_tuned": evaluate_binary_predictions(
            y_val, val_anomaly_scores, threshold=anomaly_threshold
        ).to_dict(),
        "test_tuned": evaluate_binary_predictions(
            y_test, test_anomaly_scores, threshold=anomaly_threshold
        ).to_dict(),
    }

    legacy_baseline = evaluate_legacy_rule_baseline(split.test_df).to_dict()

    output_path = Path(cfg.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    metadata: dict[str, Any] = {
        "model_version": cfg.model_version,
        "selected_model": best_name,
        "classifier_threshold": round(winning_threshold, 6),
        "anomaly_threshold": round(anomaly_threshold, 6),
        "feature_columns": list(ALL_MODEL_FEATURES),
        "numeric_features": list(NUMERIC_FEATURES),
        "binary_features": list(BINARY_FEATURES),
        "categorical_features": list(CATEGORICAL_FEATURES),
        "dataset_description": dataset_description,
        "total_rows": int(len(raw_df)),
        "total_positives": int(raw_df[TARGET_COLUMN].sum()),
        "positive_rate": round(float(raw_df[TARGET_COLUMN].mean()), 6),
        "split_boundaries": split.boundaries,
        "training_config": asdict(cfg),
        "versions": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__,
        },
        "trained_at": datetime.now(UTC).isoformat(),
    }

    metrics: dict[str, Any] = {
        "model_version": cfg.model_version,
        "selected_model": best_name,
        "selection_criterion": "validation PR-AUC (tie-break: validation F1)",
        "split_boundaries": split.boundaries,
        "classifiers": classifier_reports,
        "isolation_forest": anomaly_report,
        "legacy_rule_baseline_test": legacy_baseline,
    }

    joblib.dump(winning_pipeline, output_path / CLASSIFIER_FILENAME)
    joblib.dump(anomaly_pipeline, output_path / ANOMALY_FILENAME)
    (output_path / METADATA_FILENAME).write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    (output_path / METRICS_FILENAME).write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )

    logger.info(
        "Persisted ML artifacts",
        extra={"output_dir": str(output_path), "selected_model": best_name},
    )
    return TrainingResult(
        model_version=cfg.model_version,
        selected_model=best_name,
        classifier_threshold=round(winning_threshold, 6),
        anomaly_threshold=round(anomaly_threshold, 6),
        output_dir=output_path,
        metrics=metrics,
        metadata=metadata,
    )

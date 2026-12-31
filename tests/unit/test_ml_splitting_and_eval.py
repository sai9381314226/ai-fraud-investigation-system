"""Unit tests for time-aware splits, threshold tuning, metrics, and anomaly scoring."""

import numpy as np
import pytest

from fraud_system.ml.anomaly import AnomalyDetectorPipeline
from fraud_system.ml.data_generator import PaySimGeneratorConfig, generate_paysim_dataset
from fraud_system.ml.evaluation import (
    evaluate_binary_predictions,
    evaluate_legacy_rule_baseline,
    time_aware_split,
    tune_threshold_on_validation,
)
from fraud_system.ml.features import TARGET_COLUMN, engineer_features


def test_time_aware_split_prevents_temporal_leakage() -> None:
    df = generate_paysim_dataset(
        PaySimGeneratorConfig(n_samples=1500, n_steps=100, fraud_rate=0.06, seed=9)
    )
    split = time_aware_split(df, train_ratio=0.60, val_ratio=0.20)

    assert split.train_df["step"].max() < split.val_df["step"].min()
    assert split.val_df["step"].max() < split.test_df["step"].min()
    assert len(split.train_df) + len(split.val_df) + len(split.test_df) == len(df)
    assert split.boundaries["train"]["positives"] > 0
    assert split.boundaries["validation"]["positives"] > 0
    assert split.boundaries["test"]["positives"] > 0


def test_time_aware_split_rejects_invalid_ratios() -> None:
    df = generate_paysim_dataset(
        PaySimGeneratorConfig(n_samples=300, n_steps=30, fraud_rate=0.1, seed=1)
    )
    with pytest.raises(ValueError, match="sum to less than 1.0"):
        time_aware_split(df, train_ratio=0.7, val_ratio=0.3)


def test_evaluation_metrics_confusion_matrix_and_threshold_tuning() -> None:
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    scores = np.array([0.05, 0.10, 0.25, 0.60, 0.55, 0.80, 0.90, 0.95])

    best_thr, best_f1 = tune_threshold_on_validation(y_true, scores, beta=1.0)
    assert 0.25 < best_thr <= 0.55
    assert best_f1 >= 0.85

    metrics = evaluate_binary_predictions(y_true, scores, threshold=0.5)
    assert metrics.confusion_matrix == {"tn": 3, "fp": 1, "fn": 0, "tp": 4}
    assert metrics.recall == 1.0
    assert metrics.precision == 0.8
    assert metrics.pr_auc > 0.9

    # All-negative predictions must not crash or warn.
    zero_pred = evaluate_binary_predictions(y_true, scores, threshold=0.99)
    assert zero_pred.precision == 0.0
    assert zero_pred.recall == 0.0
    assert zero_pred.f1 == 0.0


def test_legacy_rule_baseline_evaluation() -> None:
    df = generate_paysim_dataset(
        PaySimGeneratorConfig(n_samples=1000, n_steps=50, fraud_rate=0.05, seed=11)
    )
    baseline = evaluate_legacy_rule_baseline(df)
    assert baseline.support_pos == int(df[TARGET_COLUMN].sum())
    assert 0.0 <= baseline.precision <= 1.0
    assert 0.0 <= baseline.recall <= 1.0


def test_isolation_forest_outputs_bounded_scores() -> None:
    df = generate_paysim_dataset(
        PaySimGeneratorConfig(n_samples=800, n_steps=40, fraud_rate=0.05, seed=21)
    )
    X = engineer_features(df)
    y = df[TARGET_COLUMN].to_numpy()

    detector = AnomalyDetectorPipeline(n_estimators=50, contamination=0.03, random_state=42)
    with pytest.raises(RuntimeError, match="must be fitted"):
        detector.score_samples(X.iloc[:5])

    detector.fit(X.loc[y == 0])
    scores = detector.score_samples(X)
    assert scores.shape == (len(X),)
    assert np.all((scores >= 0.0) & (scores <= 1.0))
    # Synthetic fraud should score noticeably more anomalous on average than legitimate traffic.
    assert float(np.mean(scores[y == 1])) > float(np.mean(scores[y == 0]))

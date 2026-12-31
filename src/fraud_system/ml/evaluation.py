"""Time-aware data splitting, threshold tuning, and imbalanced evaluation metrics."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

from fraud_system.ml.features import LEGACY_FLAG_COLUMN, TARGET_COLUMN


@dataclass(frozen=True)
class TimeSplitResult:
    """Chronological, non-overlapping train/validation/test DataFrames."""

    train_df: pd.DataFrame
    val_df: pd.DataFrame
    test_df: pd.DataFrame
    boundaries: dict[str, dict[str, int]]


@dataclass(frozen=True)
class ClassificationMetrics:
    """Evaluation summary tailored to imbalanced fraud detection."""

    threshold: float
    pr_auc: float
    roc_auc: float | None
    precision: float
    recall: float
    f1: float
    confusion_matrix: dict[str, int]
    support_pos: int
    support_neg: int
    positive_rate: float
    predicted_positive_rate: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def time_aware_split(
    df: pd.DataFrame,
    *,
    step_column: str = "step",
    target_column: str = TARGET_COLUMN,
    train_ratio: float = 0.60,
    val_ratio: float = 0.20,
) -> TimeSplitResult:
    """Split transactions chronologically by unique `step` values with zero overlap.

    Guarantees `max(train.step) < min(val.step)` and `max(val.step) < min(test.step)`
    so no future transaction can leak into training or validation folds.
    """
    if step_column not in df.columns:
        raise ValueError(f"Missing step column '{step_column}' for time-aware split.")
    if target_column not in df.columns:
        raise ValueError(f"Missing target column '{target_column}' for time-aware split.")
    if not (0.0 < train_ratio < 1.0 and 0.0 < val_ratio < 1.0 and train_ratio + val_ratio < 1.0):
        raise ValueError("train_ratio and val_ratio must be positive and sum to less than 1.0.")

    unique_steps = np.sort(df[step_column].unique())
    if len(unique_steps) < 3:
        raise ValueError("Need at least 3 distinct step values for train/val/test split.")

    train_end_idx = max(1, int(round(len(unique_steps) * train_ratio)))
    val_end_idx = max(train_end_idx + 1, int(round(len(unique_steps) * (train_ratio + val_ratio))))
    if val_end_idx >= len(unique_steps):
        val_end_idx = len(unique_steps) - 1

    train_cutoff = int(unique_steps[train_end_idx - 1])
    val_cutoff = int(unique_steps[val_end_idx - 1])

    train_df = df[df[step_column] <= train_cutoff].reset_index(drop=True)
    val_df = df[(df[step_column] > train_cutoff) & (df[step_column] <= val_cutoff)].reset_index(
        drop=True
    )
    test_df = df[df[step_column] > val_cutoff].reset_index(drop=True)

    for split_name, split_frame in (("train", train_df), ("validation", val_df), ("test", test_df)):
        if split_frame.empty:
            raise ValueError(f"Time-aware split produced an empty {split_name} fold.")
        if split_frame[target_column].nunique() < 2:
            raise ValueError(
                f"Time-aware split fold '{split_name}' must contain both fraud and non-fraud rows."
            )

    boundaries = {
        "train": {
            "min_step": int(train_df[step_column].min()),
            "max_step": int(train_df[step_column].max()),
            "rows": int(len(train_df)),
            "positives": int(train_df[target_column].sum()),
        },
        "validation": {
            "min_step": int(val_df[step_column].min()),
            "max_step": int(val_df[step_column].max()),
            "rows": int(len(val_df)),
            "positives": int(val_df[target_column].sum()),
        },
        "test": {
            "min_step": int(test_df[step_column].min()),
            "max_step": int(test_df[step_column].max()),
            "rows": int(len(test_df)),
            "positives": int(test_df[target_column].sum()),
        },
    }
    return TimeSplitResult(
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        boundaries=boundaries,
    )


def tune_threshold_on_validation(
    y_true: np.ndarray,
    scores: np.ndarray,
    *,
    beta: float = 1.0,
) -> tuple[float, float]:
    """Select the score threshold maximizing F-beta strictly on the validation fold."""
    y_arr = np.asarray(y_true, dtype=np.int64)
    s_arr = np.asarray(scores, dtype=np.float64)
    precisions, recalls, thresholds = precision_recall_curve(y_arr, s_arr)

    if len(thresholds) == 0:
        return 0.5, 0.0

    # Align precision/recall arrays with thresholds (last point has no threshold).
    p = precisions[:-1]
    r = recalls[:-1]
    beta_sq = beta**2
    denom = (beta_sq * p) + r
    f_scores = np.where(denom > 0.0, (1.0 + beta_sq) * p * r / denom, 0.0)

    best_idx = int(np.argmax(f_scores))
    return float(thresholds[best_idx]), float(f_scores[best_idx])


def evaluate_binary_predictions(
    y_true: np.ndarray,
    scores: np.ndarray,
    *,
    threshold: float = 0.5,
) -> ClassificationMetrics:
    """Compute PR-AUC, ROC-AUC, precision, recall, F1, and confusion matrix safely."""
    y_arr = np.asarray(y_true, dtype=np.int64)
    s_arr = np.asarray(scores, dtype=np.float64)
    y_pred = (s_arr >= threshold).astype(np.int64)

    pr_auc = float(average_precision_score(y_arr, s_arr))
    roc_auc: float | None = None
    if len(np.unique(y_arr)) == 2:
        roc_auc = float(roc_auc_score(y_arr, s_arr))

    tn, fp, fn, tp = confusion_matrix(y_arr, y_pred, labels=[0, 1]).ravel()
    support_pos = int(np.sum(y_arr == 1))
    support_neg = int(np.sum(y_arr == 0))
    total = max(1, len(y_arr))

    return ClassificationMetrics(
        threshold=round(float(threshold), 6),
        pr_auc=round(pr_auc, 6),
        roc_auc=round(roc_auc, 6) if roc_auc is not None else None,
        precision=round(float(precision_score(y_arr, y_pred, zero_division=0)), 6),
        recall=round(float(recall_score(y_arr, y_pred, zero_division=0)), 6),
        f1=round(float(f1_score(y_arr, y_pred, zero_division=0)), 6),
        confusion_matrix={"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        support_pos=support_pos,
        support_neg=support_neg,
        positive_rate=round(support_pos / total, 6),
        predicted_positive_rate=round(int(np.sum(y_pred == 1)) / total, 6),
    )


def evaluate_legacy_rule_baseline(
    df: pd.DataFrame,
    *,
    target_column: str = TARGET_COLUMN,
    flag_column: str = LEGACY_FLAG_COLUMN,
) -> ClassificationMetrics:
    """Benchmark the PaySim legacy rule (`TRANSFER` and `amount > 200,000`)."""
    if flag_column in df.columns:
        flags = df[flag_column].astype(np.float64).to_numpy()
    else:
        flags = (
            ((df["type"] == "TRANSFER") & (df["amount"] > 200_000.0))
            .astype(np.float64)
            .to_numpy()
        )
    y_true = df[target_column].astype(np.int64).to_numpy()
    return evaluate_binary_predictions(y_true, flags, threshold=0.5)

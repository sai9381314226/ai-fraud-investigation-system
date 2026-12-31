"""Thread-safe ML inference loader integrating persisted artifacts with SQL models."""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from fraud_system.core.exceptions import ModelNotLoadedError, ResourceNotFoundError
from fraud_system.db.models import Transaction
from fraud_system.db.repositories import TransactionRepository
from fraud_system.ml.anomaly import AnomalyDetectorPipeline
from fraud_system.ml.features import engineer_features, transactions_to_raw_dataframe
from fraud_system.ml.train import (
    ANOMALY_FILENAME,
    CLASSIFIER_FILENAME,
    METADATA_FILENAME,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class MLPrediction:
    """Inference output combining supervised probability and anomaly score."""

    model_version: str
    model_name: str
    fraud_probability: float
    anomaly_score: float
    predicted_fraud: bool
    threshold: float
    is_anomaly: bool
    anomaly_threshold: float


class FraudModelPredictor:
    """Loads persisted classifier + IsolationForest pipelines for low-latency scoring."""

    def __init__(self, model_dir: str | Path = "models") -> None:
        self.model_dir = Path(model_dir)
        self._lock = threading.Lock()
        self._classifier: Any | None = None
        self._anomaly_detector: AnomalyDetectorPipeline | None = None
        self._metadata: dict[str, Any] | None = None

    @property
    def is_loaded(self) -> bool:
        return (
            self._classifier is not None
            and self._anomaly_detector is not None
            and self._metadata is not None
        )

    @property
    def metadata(self) -> dict[str, Any]:
        if self._metadata is None:
            raise ModelNotLoadedError("ML model artifacts have not been loaded.")
        return self._metadata

    def load(self) -> FraudModelPredictor:
        """Load persisted joblib artifacts and metadata from `self.model_dir`."""
        with self._lock:
            classifier_path = self.model_dir / CLASSIFIER_FILENAME
            anomaly_path = self.model_dir / ANOMALY_FILENAME
            metadata_path = self.model_dir / METADATA_FILENAME

            missing = [
                p.name for p in (classifier_path, anomaly_path, metadata_path) if not p.exists()
            ]
            if missing:
                raise ModelNotLoadedError(
                    f"Missing ML artifact(s) in '{self.model_dir}': {', '.join(missing)}. "
                    "Run scripts/train_model.py first."
                )

            try:
                classifier = joblib.load(classifier_path)
                anomaly_detector = joblib.load(anomaly_path)
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            except Exception as exc:
                logger.exception("Failed to load ML artifacts", extra={"dir": str(self.model_dir)})
                raise ModelNotLoadedError(
                    f"Failed to load ML artifacts from '{self.model_dir}'."
                ) from exc

            self._classifier = classifier
            self._anomaly_detector = anomaly_detector
            self._metadata = metadata
            logger.info(
                "ML artifacts loaded",
                extra={
                    "model_version": metadata.get("model_version"),
                    "selected_model": metadata.get("selected_model"),
                },
            )
            return self

    def _ensure_loaded(self) -> tuple[Any, AnomalyDetectorPipeline, dict[str, Any]]:
        if not self.is_loaded:
            self.load()
        assert self._classifier is not None
        assert self._anomaly_detector is not None
        assert self._metadata is not None
        return self._classifier, self._anomaly_detector, self._metadata

    def predict_dataframe(self, raw_df: pd.DataFrame) -> list[MLPrediction]:
        """Run supervised and unsupervised inference on a raw PaySim-schema DataFrame."""
        if raw_df.empty:
            return []
        classifier, anomaly_detector, metadata = self._ensure_loaded()
        features = engineer_features(raw_df)

        probs = np.clip(classifier.predict_proba(features)[:, 1].astype(np.float64), 0.0, 1.0)
        anomalies = np.clip(anomaly_detector.score_samples(features).astype(np.float64), 0.0, 1.0)

        model_version = str(metadata["model_version"])
        model_name = str(metadata["selected_model"])
        threshold = float(metadata["classifier_threshold"])
        anomaly_threshold = float(metadata["anomaly_threshold"])

        return [
            MLPrediction(
                model_version=model_version,
                model_name=model_name,
                fraud_probability=round(float(prob), 6),
                anomaly_score=round(float(anom), 6),
                predicted_fraud=bool(prob >= threshold),
                threshold=threshold,
                is_anomaly=bool(anom >= anomaly_threshold),
                anomaly_threshold=anomaly_threshold,
            )
            for prob, anom in zip(probs, anomalies, strict=True)
        ]

    def predict_batch(self, transactions: Sequence[Transaction]) -> list[MLPrediction]:
        """Score a batch of ORM `Transaction` records using shared feature engineering."""
        if not transactions:
            return []
        raw_df = transactions_to_raw_dataframe(transactions)
        return self.predict_dataframe(raw_df)

    def predict_transaction(self, transaction: Transaction) -> MLPrediction:
        """Score a single ORM `Transaction` record."""
        return self.predict_batch([transaction])[0]

    def predict_from_db(
        self, repository: TransactionRepository, transaction_id: str
    ) -> MLPrediction:
        """Fetch a transaction by UUID from SQL and score it with loaded artifacts."""
        transaction = repository.get_by_id(transaction_id)
        if transaction is None:
            raise ResourceNotFoundError(
                f"Transaction '{transaction_id}' was not found.",
                details=[{"field": "transaction_id", "value": transaction_id}],
            )
        return self.predict_transaction(transaction)

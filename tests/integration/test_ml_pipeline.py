"""Integration tests for full ML train -> persist -> reload -> DB inference lifecycle."""

import json
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

import pytest
from sqlalchemy.orm import Session

from fraud_system.core.exceptions import ModelNotLoadedError, ResourceNotFoundError
from fraud_system.db.models import Transaction, TransactionType
from fraud_system.db.repositories import TransactionRepository
from fraud_system.ml.data_generator import PaySimGeneratorConfig, generate_paysim_dataset
from fraud_system.ml.predictor import FraudModelPredictor
from fraud_system.ml.train import (
    ANOMALY_FILENAME,
    CLASSIFIER_FILENAME,
    METADATA_FILENAME,
    METRICS_FILENAME,
    TrainingConfig,
    train_fraud_pipeline,
)


def test_train_persist_reload_and_db_inference(tmp_path: Path, db_session: Session) -> None:
    model_dir = tmp_path / "models_test"
    df = generate_paysim_dataset(
        PaySimGeneratorConfig(n_samples=2500, n_steps=120, fraud_rate=0.04, seed=42)
    )
    train_cfg = TrainingConfig(
        output_dir=str(model_dir),
        model_version="test-ml-v1",
        random_state=42,
    )
    result = train_fraud_pipeline(df, train_cfg, dataset_description="pytest_synthetic")

    for filename in (CLASSIFIER_FILENAME, ANOMALY_FILENAME, METADATA_FILENAME, METRICS_FILENAME):
        assert (model_dir / filename).exists()

    saved_metrics = json.loads((model_dir / METRICS_FILENAME).read_text(encoding="utf-8"))
    assert saved_metrics["selected_model"] == result.selected_model
    assert set(saved_metrics["classifiers"].keys()) == {
        "logistic_regression",
        "random_forest",
        "hist_gradient_boosting",
    }
    assert "confusion_matrix" in saved_metrics["isolation_forest"]["test_tuned"]

    # Persist realistic normal & suspicious transactions in SQLite and score via repository.
    repo = TransactionRepository(db_session)
    normal_tx = repo.create(
        Transaction(
            external_tx_id="ML-INT-NORMAL",
            tx_type=TransactionType.PAYMENT.value,
            amount=Decimal("45.00"),
            currency="USD",
            name_orig="C1001001",
            old_balance_orig=Decimal("2500.00"),
            new_balance_orig=Decimal("2455.00"),
            name_dest="M9009001",
            old_balance_dest=Decimal("0.00"),
            new_balance_dest=Decimal("0.00"),
            step=10,
            timestamp=datetime(2026, 12, 20, 14, 0, tzinfo=UTC),
        )
    )
    suspicious_tx = repo.create(
        Transaction(
            external_tx_id="ML-INT-SUSPECT",
            tx_type=TransactionType.TRANSFER.value,
            amount=Decimal("180000.00"),
            currency="USD",
            name_orig="C8008001",
            old_balance_orig=Decimal("180000.00"),
            new_balance_orig=Decimal("0.00"),
            name_dest="C5005009",
            old_balance_dest=Decimal("0.00"),
            new_balance_dest=Decimal("0.00"),
            step=11,
            timestamp=datetime(2026, 12, 20, 2, 0, tzinfo=UTC),
        )
    )

    predictor = FraudModelPredictor(model_dir=model_dir).load()
    normal_pred = predictor.predict_from_db(repo, normal_tx.id)
    suspect_pred = predictor.predict_from_db(repo, suspicious_tx.id)

    assert normal_pred.model_version == "test-ml-v1"
    assert 0.0 <= normal_pred.fraud_probability <= 1.0
    assert 0.0 <= normal_pred.anomaly_score <= 1.0
    assert 0.0 <= suspect_pred.fraud_probability <= 1.0
    assert 0.0 <= suspect_pred.anomaly_score <= 1.0
    assert suspect_pred.fraud_probability > normal_pred.fraud_probability

    batch_preds = predictor.predict_batch([normal_tx, suspicious_tx])
    assert len(batch_preds) == 2
    assert batch_preds[0] == normal_pred
    assert batch_preds[1] == suspect_pred

    with pytest.raises(ResourceNotFoundError):
        predictor.predict_from_db(repo, "missing-id")


def test_predictor_raises_when_artifacts_missing(tmp_path: Path) -> None:
    predictor = FraudModelPredictor(model_dir=tmp_path / "empty_models")
    with pytest.raises(ModelNotLoadedError, match="Missing ML artifact"):
        predictor.load()
    with pytest.raises(ModelNotLoadedError, match="not been loaded"):
        _ = predictor.metadata


def test_training_is_reproducible_with_same_seed(tmp_path: Path) -> None:
    df = generate_paysim_dataset(
        PaySimGeneratorConfig(n_samples=1500, n_steps=90, fraud_rate=0.05, seed=99)
    )
    res_a = train_fraud_pipeline(df, TrainingConfig(output_dir=str(tmp_path / "a"), random_state=7))
    res_b = train_fraud_pipeline(df, TrainingConfig(output_dir=str(tmp_path / "b"), random_state=7))

    assert res_a.selected_model == res_b.selected_model
    assert res_a.classifier_threshold == res_b.classifier_threshold
    assert (
        res_a.metrics["classifiers"][res_a.selected_model]["test_tuned"]
        == res_b.metrics["classifiers"][res_b.selected_model]["test_tuned"]
    )

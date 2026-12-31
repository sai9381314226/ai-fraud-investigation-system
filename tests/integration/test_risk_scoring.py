"""Integration tests for HybridRiskScorer persistence, API routes, fallback, and dedup."""

from __future__ import annotations

import json
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from fraud_system.api.main import create_app
from fraud_system.core.config import Settings
from fraud_system.core.exceptions import ModelNotLoadedError
from fraud_system.db.models import AuditEntityType, RiskTier, RoutingDecision, Transaction
from fraud_system.db.repositories import (
    AuditLogRepository,
    RiskAssessmentRepository,
    TransactionRepository,
)
from fraud_system.ml.data_generator import PaySimGeneratorConfig, generate_paysim_dataset
from fraud_system.ml.predictor import FraudModelPredictor
from fraud_system.ml.train import TrainingConfig, train_fraud_pipeline
from fraud_system.risk.models import RiskConfig
from fraud_system.risk.scorer import RULES_ONLY_MODEL_VERSION, HybridRiskScorer

SAMPLE_FILE = Path(__file__).resolve().parents[2] / "data" / "sample" / "sample_transactions.json"


@pytest.fixture(scope="module")
def trained_model_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Train a lightweight deterministic pipeline once per module for isolated testing."""
    model_dir = tmp_path_factory.mktemp("risk_models")
    df = generate_paysim_dataset(
        PaySimGeneratorConfig(n_samples=2000, n_steps=100, fraud_rate=0.04, seed=42)
    )
    train_fraud_pipeline(
        df,
        TrainingConfig(
            output_dir=str(model_dir),
            model_version="phase4-test-v1",
            random_state=42,
        ),
        dataset_description="phase4_pytest_synthetic",
    )
    return model_dir


def _seed_sample_transactions(session: Session) -> dict[str, Transaction]:
    tx_repo = TransactionRepository(session)
    raw_items = json.loads(SAMPLE_FILE.read_text(encoding="utf-8"))
    models = [
        Transaction(
            external_tx_id=item["external_tx_id"],
            tx_type=item["tx_type"],
            amount=Decimal(item["amount"]),
            currency=item["currency"],
            name_orig=item["name_orig"],
            old_balance_orig=Decimal(item["old_balance_orig"]),
            new_balance_orig=Decimal(item["new_balance_orig"]),
            name_dest=item["name_dest"],
            old_balance_dest=Decimal(item["old_balance_dest"]),
            new_balance_dest=Decimal(item["new_balance_dest"]),
            step=item["step"],
            timestamp=datetime.fromisoformat(item["timestamp"]),
            description=item["description"],
        )
        for item in raw_items
    ]
    created = tx_repo.create_many(models)
    return {tx.external_tx_id: tx for tx in created}


def test_hybrid_scorer_tiers_dedup_determinism_and_audit(
    db_session: Session, trained_model_dir: Path
) -> None:
    tx_map = _seed_sample_transactions(db_session)
    tx_repo = TransactionRepository(db_session)
    risk_repo = RiskAssessmentRepository(db_session)
    audit_repo = AuditLogRepository(db_session)
    predictor = FraudModelPredictor(trained_model_dir).load()

    scorer = HybridRiskScorer(
        transaction_repo=tx_repo,
        risk_repo=risk_repo,
        audit_repo=audit_repo,
        predictor=predictor,
        config=RiskConfig(),
    )

    low_res = scorer.assess_transaction(tx_map["SAMPLE-TX-0001"].id)
    assert low_res.risk_tier is RiskTier.LOW
    assert low_res.routing_decision is RoutingDecision.AUTO_APPROVE
    assert low_res.reused_existing is False
    assert low_res.score_breakdown["ml_available"] is True

    crit_res = scorer.assess_transaction(tx_map["SAMPLE-TX-0005"].id)
    assert crit_res.risk_tier in (RiskTier.HIGH, RiskTier.CRITICAL)
    assert crit_res.routing_decision is RoutingDecision.AUTO_INVESTIGATE
    assert "balance_mismatch" in crit_res.score_breakdown["triggered_rules"]
    assert "account_drain" in crit_res.score_breakdown["triggered_rules"]
    assert len(crit_res.explanations) >= 3

    # Deduplication: second call without force_rescore reuses existing row.
    dedup_res = scorer.assess_transaction(tx_map["SAMPLE-TX-0005"].id)
    assert dedup_res.reused_existing is True
    assert dedup_res.assessment_id == crit_res.assessment_id
    assert len(risk_repo.list_for_transaction(tx_map["SAMPLE-TX-0005"].id)) == 1

    # Determinism: force_rescore yields identical scores and rule results.
    rescore = scorer.assess_transaction(tx_map["SAMPLE-TX-0005"].id, force_rescore=True)
    assert rescore.reused_existing is False
    assert rescore.assessment_id != crit_res.assessment_id
    assert rescore.risk_score == crit_res.risk_score
    assert rescore.rule_score == crit_res.rule_score
    assert rescore.score_breakdown["triggered_rules"] == crit_res.score_breakdown["triggered_rules"]
    assert len(risk_repo.list_for_transaction(tx_map["SAMPLE-TX-0005"].id)) == 2

    # Audit log recorded for persisted assessments.
    logs, total_logs = audit_repo.list_for_entity(
        AuditEntityType.RISK_ASSESSMENT, crit_res.assessment_id
    )
    assert total_logs == 1
    assert logs[0].action == "RISK_QUEUED_INVESTIGATION"


def test_missing_ml_artifacts_strict_and_fallback_modes(
    db_session: Session, tmp_path: Path
) -> None:
    tx_map = _seed_sample_transactions(db_session)
    tx_repo = TransactionRepository(db_session)
    risk_repo = RiskAssessmentRepository(db_session)
    audit_repo = AuditLogRepository(db_session)
    empty_predictor = FraudModelPredictor(tmp_path / "missing_models")

    strict_scorer = HybridRiskScorer(
        transaction_repo=tx_repo,
        risk_repo=risk_repo,
        audit_repo=audit_repo,
        predictor=empty_predictor,
        config=RiskConfig(allow_missing_model=False),
    )
    with pytest.raises(ModelNotLoadedError):
        strict_scorer.assess_transaction(tx_map["SAMPLE-TX-0005"].id)

    fallback_scorer = HybridRiskScorer(
        transaction_repo=tx_repo,
        risk_repo=risk_repo,
        audit_repo=audit_repo,
        predictor=empty_predictor,
        config=RiskConfig(allow_missing_model=True),
    )
    res = fallback_scorer.assess_transaction(tx_map["SAMPLE-TX-0005"].id)
    assert res.model_version == RULES_ONLY_MODEL_VERSION
    assert res.score_breakdown["ml_available"] is False
    assert res.score_breakdown["fallback_reason"] is not None
    assert res.risk_score == pytest.approx(round(100.0 * res.rule_score, 2))


def test_risk_api_endpoints_end_to_end(tmp_path: Path, trained_model_dir: Path) -> None:
    settings = Settings(
        environment="test",
        database_url=f"sqlite:///{tmp_path / 'risk_api.db'}",
        model_dir=str(trained_model_dir),
        log_format="json",
    )
    sample_records: list[dict[str, Any]] = json.loads(SAMPLE_FILE.read_text(encoding="utf-8"))

    with TestClient(create_app(settings_override=settings)) as client:
        health = client.get("/api/v1/health")
        assert health.status_code == 200
        assert health.json()["model_status"] == "loaded"

        ingest = client.post("/api/v1/transactions/batch", json={"transactions": sample_records})
        assert ingest.status_code == 201
        tx_by_ext = {item["external_tx_id"]: item["id"] for item in ingest.json()["transactions"]}

        tx_id_suspect = tx_by_ext["SAMPLE-TX-0005"]
        tx_id_normal = tx_by_ext["SAMPLE-TX-0001"]

        first = client.post(f"/api/v1/risk/assessments/{tx_id_suspect}")
        assert first.status_code == 201
        body = first.json()
        assert body["reused_existing"] is False
        assert body["routing_decision"] == "AUTO_INVESTIGATE"
        assert body["model_version"] == "phase4-test-v1"

        # Repeated call deduplicates and returns 200 OK.
        repeat = client.post(f"/api/v1/risk/assessments/{tx_id_suspect}")
        assert repeat.status_code == 200
        assert repeat.json()["id"] == body["id"]
        assert repeat.json()["reused_existing"] is True

        # Batch scores one new and reuses one existing.
        batch = client.post(
            "/api/v1/risk/assessments/batch",
            json={"transaction_ids": [tx_id_normal, tx_id_suspect]},
        )
        assert batch.status_code == 201
        assert batch.json()["assessed_count"] == 2
        assert batch.json()["reused_count"] == 1

        # Fetch by assessment ID & filter listing.
        fetched = client.get(f"/api/v1/risk/assessments/{body['id']}")
        assert fetched.status_code == 200
        assert fetched.json()["risk_score"] == body["risk_score"]

        filtered = client.get(
            "/api/v1/risk/assessments", params={"routing_decision": "AUTO_APPROVE"}
        )
        assert filtered.status_code == 200
        assert filtered.json()["total"] == 1

        # History endpoint includes latest after force_rescore.
        client.post(f"/api/v1/risk/assessments/{tx_id_suspect}", params={"force_rescore": "true"})
        hist = client.get(f"/api/v1/risk/transactions/{tx_id_suspect}")
        assert hist.status_code == 200
        assert len(hist.json()["history"]) == 2
        assert hist.json()["latest"]["id"] == hist.json()["history"][0]["id"]

        assert client.post("/api/v1/risk/assessments/missing-tx").status_code == 404
        assert client.get("/api/v1/risk/assessments/missing-id").status_code == 404
        assert client.get("/api/v1/risk/transactions/missing-tx").status_code == 404


def test_risk_api_returns_503_when_model_missing_strict(tmp_path: Path) -> None:
    settings = Settings(
        environment="test",
        database_url=f"sqlite:///{tmp_path / 'nomodel.db'}",
        model_dir=str(tmp_path / "does_not_exist"),
        risk_allow_missing_model=False,
    )
    sample_tx = json.loads(SAMPLE_FILE.read_text(encoding="utf-8"))[0]

    with TestClient(create_app(settings_override=settings)) as client:
        health = client.get("/api/v1/health")
        assert health.status_code == 200
        assert health.json()["model_status"] == "unavailable"

        # Phase 1 ingestion still works without ML artifacts.
        created = client.post("/api/v1/transactions", json=sample_tx)
        assert created.status_code == 201
        tx_id = created.json()["id"]

        scored = client.post(f"/api/v1/risk/assessments/{tx_id}")
        assert scored.status_code == 503
        assert scored.json()["error"]["code"] == "MODEL_NOT_LOADED"

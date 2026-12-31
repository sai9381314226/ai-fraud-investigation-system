"""Integration tests for FraudInvestigationAgent persistence, reproducibility, and API."""

from __future__ import annotations

import json
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from fraud_system.agent.investigator import FraudInvestigationAgent
from fraud_system.agent.models import AgentConfig
from fraud_system.api.main import create_app
from fraud_system.core.config import Settings
from fraud_system.core.exceptions import DomainValidationError
from fraud_system.db.models import (
    AnalystDecision,
    AuditEntityType,
    CaseStatus,
    Transaction,
)
from fraud_system.db.repositories import (
    AuditLogRepository,
    InvestigationCaseRepository,
    InvestigationEvidenceRepository,
    RiskAssessmentRepository,
    TransactionRepository,
)
from fraud_system.ml.data_generator import PaySimGeneratorConfig, generate_paysim_dataset
from fraud_system.ml.predictor import FraudModelPredictor
from fraud_system.ml.train import TrainingConfig, train_fraud_pipeline
from fraud_system.risk.models import RiskConfig
from fraud_system.risk.scorer import HybridRiskScorer

SAMPLE_FILE = Path(__file__).resolve().parents[2] / "data" / "sample" / "sample_transactions.json"


@pytest.fixture(scope="module")
def agent_model_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    model_dir = tmp_path_factory.mktemp("agent_models")
    df = generate_paysim_dataset(
        PaySimGeneratorConfig(n_samples=2000, n_steps=100, fraud_rate=0.04, seed=42)
    )
    train_fraud_pipeline(
        df,
        TrainingConfig(output_dir=str(model_dir), model_version="phase5-test-v1", random_state=42),
    )
    return model_dir


def _seed_sample(session: Session) -> dict[str, Transaction]:
    raw_items = json.loads(SAMPLE_FILE.read_text(encoding="utf-8"))
    created = TransactionRepository(session).create_many(
        [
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
    )
    return {tx.external_tx_id: tx for tx in created}


def test_agent_lifecycle_reproducibility_and_audit_trail(
    db_session: Session, agent_model_dir: Path
) -> None:
    tx_map = _seed_sample(db_session)
    tx_repo = TransactionRepository(db_session)
    risk_repo = RiskAssessmentRepository(db_session)
    case_repo = InvestigationCaseRepository(db_session)
    ev_repo = InvestigationEvidenceRepository(db_session)
    audit_repo = AuditLogRepository(db_session)

    scorer = HybridRiskScorer(
        transaction_repo=tx_repo,
        risk_repo=risk_repo,
        audit_repo=audit_repo,
        predictor=FraudModelPredictor(agent_model_dir).load(),
        config=RiskConfig(),
    )
    scorer.assess_batch([tx.id for tx in tx_map.values()])

    agent = FraudInvestigationAgent(
        transaction_repo=tx_repo,
        risk_repo=risk_repo,
        case_repo=case_repo,
        evidence_repo=ev_repo,
        audit_repo=audit_repo,
        config=AgentConfig(),
    )

    # Low-risk transaction rejected when require_eligible_tier=True.
    with pytest.raises(DomainValidationError, match="not eligible"):
        agent.investigate_transaction(
            tx_map["SAMPLE-TX-0001"].id, require_eligible_tier=True
        )

    # Eligible batch investigates HIGH/CRITICAL transactions only (TX-0005 & TX-0006).
    batch_results = agent.investigate_eligible_batch()
    investigated_ext = {r.external_tx_id for r in batch_results}
    assert {"SAMPLE-TX-0005", "SAMPLE-TX-0006"}.issubset(investigated_ext)
    assert "SAMPLE-TX-0001" not in investigated_ext

    res5 = next(r for r in batch_results if r.external_tx_id == "SAMPLE-TX-0005")
    assert res5.status is CaseStatus.PENDING_REVIEW
    assert res5.reused_existing is False
    assert res5.report_json["advisory_only"] is True
    assert res5.report_json["audit_metadata"]["llm_enabled"] is False
    assert "ADVISORY ONLY" in res5.report_markdown
    assert "SAMPLE-TX-0006" in res5.report_json["evidence_references"]

    # Deduplication: re-running returns the existing case.
    dedup = agent.investigate_transaction(tx_map["SAMPLE-TX-0005"].id)
    assert dedup.reused_existing is True
    assert dedup.case_id == res5.case_id

    # Reproducibility: forced re-investigation produces identical findings & metrics.
    rerun = agent.investigate_transaction(tx_map["SAMPLE-TX-0005"].id, force_reinvestigate=True)
    assert rerun.case_id != res5.case_id
    assert rerun.recommended_action == res5.recommended_action
    assert rerun.confidence == res5.confidence
    assert rerun.detected_typologies == res5.detected_typologies
    assert rerun.evidence_count == res5.evidence_count
    assert rerun.report_json["counts_by_severity"] == res5.report_json["counts_by_severity"]

    # Full audit lifecycle persisted.
    logs, _ = audit_repo.list_for_entity(AuditEntityType.INVESTIGATION_CASE, res5.case_id)
    actions = {entry.action for entry in logs}
    assert {
        "CASE_CREATED",
        "CASE_INVESTIGATION_STARTED",
        "EVIDENCE_COLLECTED",
        "REPORT_GENERATED",
        "CASE_PENDING_REVIEW",
    }.issubset(actions)


def test_investigation_api_workflows(tmp_path: Path, agent_model_dir: Path) -> None:
    settings = Settings(
        environment="test",
        database_url=f"sqlite:///{tmp_path / 'agent_api.db'}",
        model_dir=str(agent_model_dir),
        agent_llm_enabled=False,
    )
    sample_records: list[dict[str, Any]] = json.loads(SAMPLE_FILE.read_text(encoding="utf-8"))

    with TestClient(create_app(settings_override=settings)) as client:
        ingest = client.post("/api/v1/transactions/batch", json={"transactions": sample_records})
        assert ingest.status_code == 201
        tx_by_ext = {t["external_tx_id"]: t["id"] for t in ingest.json()["transactions"]}

        # Score all sample transactions.
        score = client.post(
            "/api/v1/risk/assessments/batch",
            json={"transaction_ids": list(tx_by_ext.values())},
        )
        assert score.status_code == 201

        # Trigger batch investigation for eligible HIGH/CRITICAL assessments.
        batch_inv = client.post("/api/v1/investigations/batch", json={"limit": 10})
        assert batch_inv.status_code == 201
        assert batch_inv.json()["investigated_count"] >= 2

        # Trigger single investigation on already-investigated tx -> 200 reused.
        tx5_id = tx_by_ext["SAMPLE-TX-0005"]
        single = client.post(f"/api/v1/investigations/transactions/{tx5_id}")
        assert single.status_code == 200
        assert single.json()["reused_existing"] is True
        case_id = single.json()["id"]
        assert len(single.json()["evidence_items"]) >= 6

        # Ineligible tier enforcement via API returns 422.
        ineligible = client.post(
            f"/api/v1/investigations/transactions/{tx_by_ext['SAMPLE-TX-0001']}",
            params={"require_eligible_tier": "true"},
        )
        assert ineligible.status_code == 422

        # List cases & fetch JSON / Markdown reports.
        listing = client.get(
            "/api/v1/investigations/cases", params={"status": "PENDING_REVIEW"}
        )
        assert listing.status_code == 200
        assert listing.json()["total"] >= 2

        json_report = client.get(f"/api/v1/investigations/cases/{case_id}/report")
        assert json_report.status_code == 200
        assert json_report.json()["advisory_only"] is True
        assert json_report.json()["audit_metadata"]["llm_enabled"] is False

        md_report = client.get(
            f"/api/v1/investigations/cases/{case_id}/report", params={"format": "markdown"}
        )
        assert md_report.status_code == 200
        assert "text/markdown" in md_report.headers["content-type"]
        assert "# Fraud Investigation Report" in md_report.text

        # Human-in-the-loop analyst review closes the case.
        review = client.patch(
            f"/api/v1/investigations/cases/{case_id}/review",
            json={
                "decision": AnalystDecision.CONFIRM_FRAUD.value,
                "notes": "Confirmed paired mule cash-out sequence.",
                "actor": "lead_analyst",
                "close_case": True,
            },
        )
        assert review.status_code == 200
        assert review.json()["status"] == "CLOSED"
        assert review.json()["analyst_decision"] == "CONFIRM_FRAUD"
        assert review.json()["closed_at"] is not None

        assert client.get("/api/v1/investigations/cases/missing-case").status_code == 404

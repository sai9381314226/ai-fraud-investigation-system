"""Integration tests for Phase 2 schema, constraints, relationships, and repositories."""

import json
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

import pytest
from sqlalchemy import Engine, inspect
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from fraud_system.core.exceptions import (
    DomainValidationError,
    DuplicateCaseError,
    InvalidStateTransitionError,
    ResourceNotFoundError,
)
from fraud_system.db.models import (
    AnalystDecision,
    AuditEntityType,
    CaseStatus,
    EvidenceSeverity,
    InvestigationCase,
    InvestigationEvidence,
    RecommendedAction,
    RiskAssessment,
    RiskTier,
    RoutingDecision,
    Transaction,
    TransactionType,
)
from fraud_system.db.repositories import (
    AuditLogRepository,
    InvestigationCaseRepository,
    InvestigationEvidenceRepository,
    RiskAssessmentRepository,
    TransactionRepository,
)

SAMPLE_FILE = Path(__file__).resolve().parents[2] / "data" / "sample" / "sample_transactions.json"


def _seed_single_tx(session: Session, ext_id: str = "P2-TX-001") -> Transaction:
    repo = TransactionRepository(session)
    return repo.create(
        Transaction(
            external_tx_id=ext_id,
            tx_type=TransactionType.TRANSFER.value,
            amount=Decimal("5000.00"),
            currency="USD",
            name_orig="C11112222",
            old_balance_orig=Decimal("5000.00"),
            new_balance_orig=Decimal("0.00"),
            name_dest="C33334444",
            old_balance_dest=Decimal("0.00"),
            new_balance_dest=Decimal("0.00"),
            timestamp=datetime(2026, 12, 20, 15, 0, tzinfo=UTC),
        )
    )


def test_all_phase2_tables_and_indexes_exist(db_engine: Engine) -> None:
    inspector = inspect(db_engine)
    tables = set(inspector.get_table_names())
    assert {
        "transactions",
        "risk_assessments",
        "investigation_cases",
        "investigation_evidence",
        "audit_logs",
    }.issubset(tables)

    tx_indexes = {idx["name"] for idx in inspector.get_indexes("transactions")}
    assert "ix_transactions_orig_timestamp" in tx_indexes
    assert "ix_transactions_dest_timestamp" in tx_indexes

    case_indexes = {idx["name"] for idx in inspector.get_indexes("investigation_cases")}
    assert "ix_investigation_cases_status_created" in case_indexes


def test_full_relational_lifecycle_and_eager_loading(db_session: Session) -> None:
    tx = _seed_single_tx(db_session)
    risk_repo = RiskAssessmentRepository(db_session)
    case_repo = InvestigationCaseRepository(db_session)
    ev_repo = InvestigationEvidenceRepository(db_session)
    audit_repo = AuditLogRepository(db_session)

    assessment = risk_repo.create(
        RiskAssessment(
            transaction_id=tx.id,
            model_version="placeholder-v0",
            fraud_probability=0.88,
            anomaly_score=0.72,
            rule_score=0.90,
            risk_score=86.2,
            risk_tier=RiskTier.CRITICAL.value,
            routing_decision=RoutingDecision.AUTO_INVESTIGATE.value,
            score_breakdown={"ml": 0.88, "anomaly": 0.72, "rules": 0.90},
        )
    )
    assert risk_repo.get_latest_for_transaction(tx.id).id == assessment.id  # type: ignore[union-attr]

    case = case_repo.create(
        InvestigationCase(
            transaction_id=tx.id,
            risk_assessment_id=assessment.id,
            recommended_action=RecommendedAction.HOLD.value,
            confidence=0.91,
            detected_typologies=["account_drain"],
        )
    )
    assert case.case_number.startswith("CASE-")
    assert case.status == CaseStatus.OPEN.value

    ev_repo.add_many(
        [
            InvestigationEvidence(
                case_id=case.id,
                tool_name="balance_integrity_tool",
                category="BALANCE",
                severity=EvidenceSeverity.CRITICAL.value,
                title="Origin drained to zero",
                detail="Balance dropped from 5000.00 to 0.00.",
                metrics={"orig_drained": True},
            ),
            InvestigationEvidence(
                case_id=case.id,
                tool_name="history_tool",
                category="HISTORY",
                severity=EvidenceSeverity.LOW.value,
                title="Account age note",
                detail="First observed transaction.",
                metrics={},
            ),
        ]
    )

    loaded_case = case_repo.get_by_id(case.id, load_evidence=True)
    assert loaded_case is not None
    assert len(loaded_case.evidence_items) == 2

    high_only = ev_repo.list_for_case(case.id, min_severity=EvidenceSeverity.HIGH)
    assert len(high_only) == 1
    assert high_only[0].severity == EvidenceSeverity.CRITICAL.value
    assert ev_repo.count_by_severity(case.id) == {"CRITICAL": 1, "LOW": 1}

    case = case_repo.update_status(case.id, CaseStatus.INVESTIGATING)
    case = case_repo.record_report(
        case.id,
        summary="Likely account drain to dormant destination.",
        report_markdown="# Investigation Report\nEvidence confirms drain.",
        report_json={"typologies": ["account_drain"]},
        recommended_action=RecommendedAction.BLOCK,
        confidence=0.94,
    )
    assert case.recommended_action == RecommendedAction.BLOCK.value

    case = case_repo.record_analyst_review(
        case.id,
        decision=AnalystDecision.CONFIRM_FRAUD,
        notes="Confirmed with account holder.",
        close_case=True,
    )
    assert case.status == CaseStatus.CLOSED.value
    assert case.closed_at is not None

    audit_repo.log_event(
        AuditEntityType.INVESTIGATION_CASE,
        case.id,
        "ANALYST_CLOSED_CASE",
        actor="analyst_01",
        payload={"decision": AnalystDecision.CONFIRM_FRAUD.value},
    )
    logs, total_logs = audit_repo.list_for_entity(AuditEntityType.INVESTIGATION_CASE, case.id)
    assert total_logs == 1
    assert logs[0].actor == "analyst_01"


def test_case_state_transitions_and_constraints(db_session: Session) -> None:
    tx = _seed_single_tx(db_session, "P2-TX-002")
    case_repo = InvestigationCaseRepository(db_session)
    case = case_repo.create(InvestigationCase(transaction_id=tx.id, case_number="CASE-FIXED-001"))

    with pytest.raises(DuplicateCaseError):
        case_repo.create(InvestigationCase(transaction_id=tx.id, case_number="CASE-FIXED-001"))

    closed = case_repo.update_status(case.id, CaseStatus.CLOSED)
    assert closed.closed_at is not None

    # Illegal transition from CLOSED -> INVESTIGATING must fail
    with pytest.raises(InvalidStateTransitionError):
        case_repo.update_status(case.id, CaseStatus.INVESTIGATING)

    # Re-opening to OPEN clears closed_at
    reopened = case_repo.update_status(case.id, CaseStatus.OPEN)
    assert reopened.closed_at is None


def test_risk_assessment_validation_and_db_check_constraints(db_session: Session) -> None:
    tx = _seed_single_tx(db_session, "P2-TX-003")
    risk_repo = RiskAssessmentRepository(db_session)

    with pytest.raises(DomainValidationError):
        risk_repo.create(
            RiskAssessment(
                transaction_id=tx.id,
                model_version="v0",
                fraud_probability=1.5,
                anomaly_score=0.2,
                rule_score=0.1,
                risk_score=50.0,
                risk_tier=RiskTier.MEDIUM.value,
                routing_decision=RoutingDecision.QUEUE_REVIEW.value,
            )
        )

    with pytest.raises(ResourceNotFoundError):
        risk_repo.create(
            RiskAssessment(
                transaction_id="missing-tx-id",
                model_version="v0",
                fraud_probability=0.1,
                anomaly_score=0.1,
                rule_score=0.1,
                risk_score=10.0,
                risk_tier=RiskTier.LOW.value,
                routing_decision=RoutingDecision.AUTO_APPROVE.value,
            )
        )

    # Verify the underlying SQL CHECK constraint also blocks invalid rows directly.
    db_session.add(
        RiskAssessment(
            transaction_id=tx.id,
            model_version="v0",
            fraud_probability=0.5,
            anomaly_score=0.5,
            rule_score=0.5,
            risk_score=150.0,
            risk_tier=RiskTier.HIGH.value,
            routing_decision=RoutingDecision.AUTO_INVESTIGATE.value,
        )
    )
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()


def test_foreign_key_cascade_and_set_null(db_session: Session) -> None:
    tx = _seed_single_tx(db_session, "P2-TX-004")
    risk_repo = RiskAssessmentRepository(db_session)
    case_repo = InvestigationCaseRepository(db_session)
    ev_repo = InvestigationEvidenceRepository(db_session)

    assessment = risk_repo.create(
        RiskAssessment(
            transaction_id=tx.id,
            model_version="v0",
            fraud_probability=0.7,
            anomaly_score=0.5,
            rule_score=0.6,
            risk_score=65.0,
            risk_tier=RiskTier.HIGH.value,
            routing_decision=RoutingDecision.AUTO_INVESTIGATE.value,
        )
    )
    case = case_repo.create(
        InvestigationCase(transaction_id=tx.id, risk_assessment_id=assessment.id)
    )
    ev_repo.add(
        InvestigationEvidence(
            case_id=case.id,
            tool_name="t",
            category="c",
            severity=EvidenceSeverity.MEDIUM.value,
            title="Finding",
            detail="Details",
        )
    )

    # Deleting the transaction cascades cleanly to assessments, cases, and evidence.
    db_session.delete(tx)
    db_session.commit()
    assert risk_repo.get_by_id(assessment.id) is None
    assert case_repo.get_by_id(case.id) is None
    assert ev_repo.list_for_case(case.id) == []


def test_sample_dataset_forensic_queries(db_session: Session) -> None:
    tx_repo = TransactionRepository(db_session)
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
    tx_repo.create_many(models)

    anomalies = tx_repo.find_balance_anomalies()
    flagged_ids = {item.external_tx_id for item in anomalies}
    assert "SAMPLE-TX-0005" in flagged_ids
    assert "SAMPLE-TX-0006" in flagged_ids
    assert "SAMPLE-TX-0001" not in flagged_ids  # merchant payment ignored cleanly

    velocity = tx_repo.get_velocity_metrics(
        "C8008009001",
        reference_time=datetime(2026, 12, 21, 2, 30, tzinfo=UTC),
        window_minutes=60,
        direction="sent",
    )
    assert velocity.tx_count == 2
    assert velocity.unique_recipients == 2
    assert velocity.min_gap_seconds == 480.0

"""Unit tests for AnalyticsRepository KPIs, trends, and filtered AuditLogRepository queries."""

from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest
from sqlalchemy.orm import Session

from fraud_system.core.exceptions import DomainValidationError
from fraud_system.db.models import (
    AnalystDecision,
    AuditEntityType,
    CaseStatus,
    InvestigationCase,
    RecommendedAction,
    RiskAssessment,
    RiskTier,
    RoutingDecision,
    Transaction,
    TransactionType,
)
from fraud_system.db.repositories import (
    AnalyticsRepository,
    AuditLogRepository,
    InvestigationCaseRepository,
    RiskAssessmentRepository,
    TransactionRepository,
)


def test_analytics_empty_database_returns_zeroed_kpis(db_session: Session) -> None:
    summary = AnalyticsRepository(db_session).get_summary()
    assert summary["transactions"]["total_transactions"] == 0
    assert summary["transactions"]["total_volume"] == Decimal("0.00")
    assert summary["risk_assessments"]["total_assessments"] == 0
    assert summary["risk_assessments"]["assessed_high_risk_rate"] == 0.0
    assert summary["investigations"]["total_cases"] == 0
    assert summary["investigations"]["confirmed_fraud_cases"] == 0
    assert summary["trends"]["risk_assessments"] == []
    assert summary["trends"]["investigation_cases"] == []


def test_analytics_distinguishes_assessed_risk_from_confirmed_fraud(db_session: Session) -> None:
    tx_repo = TransactionRepository(db_session)
    risk_repo = RiskAssessmentRepository(db_session)
    case_repo = InvestigationCaseRepository(db_session)
    analytics_repo = AnalyticsRepository(db_session)

    day1 = datetime(2026, 12, 20, 10, 0, tzinfo=UTC)
    day2 = day1 + timedelta(days=1)

    tx1 = tx_repo.create(
        Transaction(
            external_tx_id="AN-TX-1",
            tx_type=TransactionType.TRANSFER.value,
            amount=Decimal("1000.00"),
            currency="USD",
            name_orig="C100001",
            name_dest="C200001",
            timestamp=day1,
        )
    )
    tx2 = tx_repo.create(
        Transaction(
            external_tx_id="AN-TX-2",
            tx_type=TransactionType.PAYMENT.value,
            amount=Decimal("50.00"),
            currency="USD",
            name_orig="C100001",
            name_dest="M900001",
            timestamp=day2,
        )
    )

    # Two assessments on tx1 (re-scored) -> distinct_high_risk_transactions MUST stay 1!
    for idx, score in enumerate((82.0, 88.0)):
        risk_repo.create(
            RiskAssessment(
                transaction_id=tx1.id,
                model_version=f"v{idx}",
                fraud_probability=0.9,
                anomaly_score=0.8,
                rule_score=0.8,
                risk_score=score,
                risk_tier=RiskTier.CRITICAL.value,
                routing_decision=RoutingDecision.AUTO_INVESTIGATE.value,
                assessed_at=day1 + timedelta(hours=idx),
            )
        )
    risk_repo.create(
        RiskAssessment(
            transaction_id=tx2.id,
            model_version="v1",
            fraud_probability=0.05,
            anomaly_score=0.1,
            rule_score=0.0,
            risk_score=5.0,
            risk_tier=RiskTier.LOW.value,
            routing_decision=RoutingDecision.AUTO_APPROVE.value,
            assessed_at=day2,
        )
    )

    # Case opened for tx1, NOT confirmed yet.
    case = case_repo.create(
        InvestigationCase(
            transaction_id=tx1.id,
            status=CaseStatus.PENDING_REVIEW.value,
            recommended_action=RecommendedAction.BLOCK.value,
            created_at=day1,
        )
    )
    before_review = analytics_repo.get_summary(bucket="day")
    assert before_review["risk_assessments"]["total_assessments"] == 3
    assert before_review["risk_assessments"]["assessed_high_risk_assessments"] == 2
    assert before_review["risk_assessments"]["assessed_high_risk_transactions"] == 1
    assert before_review["risk_assessments"]["assessed_high_risk_rate"] == 0.5
    assert before_review["investigations"]["confirmed_fraud_cases"] == 0
    assert before_review["investigations"]["unreviewed_cases"] == 1
    assert len(before_review["trends"]["risk_assessments"]) == 2

    # Confirm fraud by human analyst.
    case_repo.record_analyst_review(case.id, decision=AnalystDecision.CONFIRM_FRAUD)
    after_review = analytics_repo.get_summary(bucket="week")
    assert after_review["investigations"]["confirmed_fraud_cases"] == 1
    assert after_review["investigations"]["unreviewed_cases"] == 0
    assert after_review["investigations"]["status_distribution"]["CLOSED"] == 1
    assert len(after_review["trends"]["risk_assessments"]) == 2 or len(
        after_review["trends"]["risk_assessments"]
    ) == 1

    with pytest.raises(DomainValidationError, match="bucket"):
        analytics_repo.get_summary(bucket="month")  # type: ignore[arg-type]


def test_audit_log_filtered_queries(db_session: Session) -> None:
    audit_repo = AuditLogRepository(db_session)
    audit_repo.log_event(
        AuditEntityType.RISK_ASSESSMENT, "ent-1", "RISK_AUTO_APPROVED", actor="risk_engine"
    )
    audit_repo.log_event(
        AuditEntityType.INVESTIGATION_CASE, "ent-2", "CASE_CREATED", actor="ai_agent"
    )
    audit_repo.log_event(
        AuditEntityType.INVESTIGATION_CASE, "ent-2", "ANALYST_REVIEWED_CASE", actor="analyst_01"
    )

    items, total = audit_repo.list_filtered(
        entity_type=AuditEntityType.INVESTIGATION_CASE,
        entity_id="ent-2",
        actor="analyst_01",
    )
    assert total == 1
    assert items[0].action == "ANALYST_REVIEWED_CASE"

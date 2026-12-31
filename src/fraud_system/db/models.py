"""SQLAlchemy ORM models for the AI Fraud Investigation System (Phases 1 & 2)."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from decimal import Decimal
from enum import StrEnum
from typing import Any

from sqlalchemy import (
    JSON,
    CheckConstraint,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from fraud_system.db.base import Base, MoneyCents, UTCDateTime


def _uuid_str() -> str:
    return str(uuid.uuid4())


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _generate_case_number() -> str:
    stamp = datetime.now(UTC).strftime("%Y%m%d")
    suffix = uuid.uuid4().hex[:8].upper()
    return f"CASE-{stamp}-{suffix}"


class TransactionType(StrEnum):
    """Canonical PaySim-aligned financial transaction categories."""

    PAYMENT = "PAYMENT"
    TRANSFER = "TRANSFER"
    CASH_OUT = "CASH_OUT"
    DEBIT = "DEBIT"
    CASH_IN = "CASH_IN"


class RiskTier(StrEnum):
    """Normalized severity band assigned to a scored transaction."""

    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class RoutingDecision(StrEnum):
    """Automated disposition chosen from a transaction's risk assessment."""

    AUTO_APPROVE = "AUTO_APPROVE"
    QUEUE_REVIEW = "QUEUE_REVIEW"
    AUTO_INVESTIGATE = "AUTO_INVESTIGATE"


class CaseStatus(StrEnum):
    """Lifecycle states for a fraud investigation case."""

    OPEN = "OPEN"
    INVESTIGATING = "INVESTIGATING"
    PENDING_REVIEW = "PENDING_REVIEW"
    CLOSED = "CLOSED"


class RecommendedAction(StrEnum):
    """Recommended containment action attached to an investigation case."""

    APPROVE = "APPROVE"
    HOLD = "HOLD"
    BLOCK = "BLOCK"
    ESCALATE = "ESCALATE"


class AnalystDecision(StrEnum):
    """Human-in-the-loop review outcome recorded by a fraud analyst."""

    CONFIRM_FRAUD = "CONFIRM_FRAUD"
    FALSE_POSITIVE = "FALSE_POSITIVE"
    ESCALATED = "ESCALATED"
    INCONCLUSIVE = "INCONCLUSIVE"


class EvidenceSeverity(StrEnum):
    """Severity level of an individual piece of collected evidence."""

    INFO = "INFO"
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class AuditEntityType(StrEnum):
    """Entity categories recorded in the append-only audit log."""

    TRANSACTION = "TRANSACTION"
    RISK_ASSESSMENT = "RISK_ASSESSMENT"
    INVESTIGATION_CASE = "INVESTIGATION_CASE"
    INVESTIGATION_EVIDENCE = "INVESTIGATION_EVIDENCE"


def _sql_in_list(enum_cls: type[StrEnum]) -> str:
    return ", ".join(f"'{member.value}'" for member in enum_cls)


# Allowed workflow transitions for InvestigationCase.status.
ALLOWED_CASE_TRANSITIONS: dict[CaseStatus, frozenset[CaseStatus]] = {
    CaseStatus.OPEN: frozenset(
        {CaseStatus.INVESTIGATING, CaseStatus.PENDING_REVIEW, CaseStatus.CLOSED}
    ),
    CaseStatus.INVESTIGATING: frozenset({CaseStatus.PENDING_REVIEW, CaseStatus.CLOSED}),
    CaseStatus.PENDING_REVIEW: frozenset({CaseStatus.INVESTIGATING, CaseStatus.CLOSED}),
    CaseStatus.CLOSED: frozenset({CaseStatus.OPEN}),  # explicit re-open supported
}


class Transaction(Base):
    """Immutable financial transaction record stored for scoring and investigation."""

    __tablename__ = "transactions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_str)
    external_tx_id: Mapped[str] = mapped_column(
        String(64),
        unique=True,
        nullable=False,
        default=lambda: f"TX-{uuid.uuid4().hex[:16].upper()}",
    )
    tx_type: Mapped[str] = mapped_column(String(16), nullable=False)
    amount: Mapped[Decimal] = mapped_column(MoneyCents(), nullable=False)
    currency: Mapped[str] = mapped_column(String(3), nullable=False, default="USD")

    name_orig: Mapped[str] = mapped_column(String(64), nullable=False)
    old_balance_orig: Mapped[Decimal | None] = mapped_column(MoneyCents(), nullable=True)
    new_balance_orig: Mapped[Decimal | None] = mapped_column(MoneyCents(), nullable=True)

    name_dest: Mapped[str] = mapped_column(String(64), nullable=False)
    old_balance_dest: Mapped[Decimal | None] = mapped_column(MoneyCents(), nullable=True)
    new_balance_dest: Mapped[Decimal | None] = mapped_column(MoneyCents(), nullable=True)

    # PaySim simulation hour (optional when ingesting live ISO timestamps)
    step: Mapped[int | None] = mapped_column(Integer, nullable=True)
    timestamp: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False, default=_utc_now)

    risk_assessments: Mapped[list[RiskAssessment]] = relationship(
        back_populates="transaction",
        cascade="all, delete-orphan",
        order_by="RiskAssessment.assessed_at.desc()",
    )
    investigation_cases: Mapped[list[InvestigationCase]] = relationship(
        back_populates="transaction",
        cascade="all, delete-orphan",
        order_by="InvestigationCase.created_at.desc()",
    )

    __table_args__ = (
        CheckConstraint(
            f"tx_type IN ({_sql_in_list(TransactionType)})",
            name="ck_transactions_tx_type",
        ),
        CheckConstraint("amount > 0", name="ck_transactions_amount_positive"),
        CheckConstraint(
            "old_balance_orig IS NULL OR old_balance_orig >= 0",
            name="ck_transactions_old_bal_orig_non_neg",
        ),
        CheckConstraint(
            "new_balance_orig IS NULL OR new_balance_orig >= 0",
            name="ck_transactions_new_bal_orig_non_neg",
        ),
        CheckConstraint(
            "old_balance_dest IS NULL OR old_balance_dest >= 0",
            name="ck_transactions_old_bal_dest_non_neg",
        ),
        CheckConstraint(
            "new_balance_dest IS NULL OR new_balance_dest >= 0",
            name="ck_transactions_new_bal_dest_non_neg",
        ),
        CheckConstraint("name_orig != name_dest", name="ck_transactions_distinct_accounts"),
        Index("ix_transactions_tx_type", "tx_type"),
        Index("ix_transactions_timestamp", "timestamp"),
        Index("ix_transactions_orig_timestamp", "name_orig", "timestamp"),
        Index("ix_transactions_dest_timestamp", "name_dest", "timestamp"),
        Index("ix_transactions_orig_dest_timestamp", "name_orig", "name_dest", "timestamp"),
        Index("ix_transactions_type_timestamp", "tx_type", "timestamp"),
    )

    def __repr__(self) -> str:
        return (
            f"<Transaction id={self.id} external_tx_id={self.external_tx_id} "
            f"type={self.tx_type} amount={self.amount} {self.name_orig}->{self.name_dest}>"
        )


class RiskAssessment(Base):
    """Risk scoring snapshot produced for a transaction (schema ready for Phase 3/4)."""

    __tablename__ = "risk_assessments"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_str)
    transaction_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("transactions.id", ondelete="CASCADE"),
        nullable=False,
    )
    model_version: Mapped[str] = mapped_column(String(64), nullable=False)
    fraud_probability: Mapped[float] = mapped_column(Float, nullable=False)
    anomaly_score: Mapped[float] = mapped_column(Float, nullable=False)
    rule_score: Mapped[float] = mapped_column(Float, nullable=False)
    risk_score: Mapped[float] = mapped_column(Float, nullable=False)
    risk_tier: Mapped[str] = mapped_column(String(16), nullable=False)
    routing_decision: Mapped[str] = mapped_column(String(24), nullable=False)
    score_breakdown: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    assessed_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False, default=_utc_now)

    transaction: Mapped[Transaction] = relationship(back_populates="risk_assessments")
    investigation_case: Mapped[InvestigationCase | None] = relationship(
        back_populates="risk_assessment",
        uselist=False,
    )

    __table_args__ = (
        CheckConstraint(
            "fraud_probability >= 0.0 AND fraud_probability <= 1.0",
            name="ck_risk_assessments_fraud_prob_range",
        ),
        CheckConstraint(
            "anomaly_score >= 0.0 AND anomaly_score <= 1.0",
            name="ck_risk_assessments_anomaly_range",
        ),
        CheckConstraint(
            "rule_score >= 0.0 AND rule_score <= 1.0",
            name="ck_risk_assessments_rule_range",
        ),
        CheckConstraint(
            "risk_score >= 0.0 AND risk_score <= 100.0",
            name="ck_risk_assessments_risk_score_range",
        ),
        CheckConstraint(
            f"risk_tier IN ({_sql_in_list(RiskTier)})",
            name="ck_risk_assessments_risk_tier",
        ),
        CheckConstraint(
            f"routing_decision IN ({_sql_in_list(RoutingDecision)})",
            name="ck_risk_assessments_routing_decision",
        ),
        Index("ix_risk_assessments_tx_assessed", "transaction_id", "assessed_at"),
        Index("ix_risk_assessments_tier_assessed", "risk_tier", "assessed_at"),
        Index("ix_risk_assessments_routing_decision", "routing_decision"),
        Index("ix_risk_assessments_risk_score", "risk_score"),
    )

    def __repr__(self) -> str:
        return (
            f"<RiskAssessment id={self.id} tx_id={self.transaction_id} "
            f"score={self.risk_score} tier={self.risk_tier}>"
        )


class InvestigationCase(Base):
    """Lifecycle record tracking automated or manual investigation of a transaction."""

    __tablename__ = "investigation_cases"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_str)
    case_number: Mapped[str] = mapped_column(
        String(32),
        unique=True,
        nullable=False,
        default=_generate_case_number,
    )
    transaction_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("transactions.id", ondelete="CASCADE"),
        nullable=False,
    )
    risk_assessment_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("risk_assessments.id", ondelete="SET NULL"),
        unique=True,
        nullable=True,
    )
    status: Mapped[str] = mapped_column(
        String(24),
        nullable=False,
        default=CaseStatus.OPEN.value,
    )
    recommended_action: Mapped[str | None] = mapped_column(String(16), nullable=True)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    detected_typologies: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    summary: Mapped[str | None] = mapped_column(Text, nullable=True)
    report_markdown: Mapped[str | None] = mapped_column(Text, nullable=True)
    report_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    analyst_decision: Mapped[str | None] = mapped_column(String(24), nullable=True)
    analyst_notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    closed_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False, default=_utc_now)
    updated_at: Mapped[datetime] = mapped_column(
        UTCDateTime(),
        nullable=False,
        default=_utc_now,
        onupdate=_utc_now,
    )

    transaction: Mapped[Transaction] = relationship(back_populates="investigation_cases")
    risk_assessment: Mapped[RiskAssessment | None] = relationship(
        back_populates="investigation_case"
    )
    evidence_items: Mapped[list[InvestigationEvidence]] = relationship(
        back_populates="case",
        cascade="all, delete-orphan",
        order_by="InvestigationEvidence.collected_at.asc()",
    )

    __table_args__ = (
        CheckConstraint(
            f"status IN ({_sql_in_list(CaseStatus)})",
            name="ck_investigation_cases_status",
        ),
        CheckConstraint(
            "recommended_action IS NULL OR "
            f"recommended_action IN ({_sql_in_list(RecommendedAction)})",
            name="ck_investigation_cases_recommended_action",
        ),
        CheckConstraint(
            "confidence IS NULL OR (confidence >= 0.0 AND confidence <= 1.0)",
            name="ck_investigation_cases_confidence_range",
        ),
        CheckConstraint(
            "analyst_decision IS NULL OR "
            f"analyst_decision IN ({_sql_in_list(AnalystDecision)})",
            name="ck_investigation_cases_analyst_decision",
        ),
        Index("ix_investigation_cases_tx_id", "transaction_id"),
        Index("ix_investigation_cases_status_created", "status", "created_at"),
        Index("ix_investigation_cases_recommended_action", "recommended_action"),
        Index("ix_investigation_cases_analyst_decision", "analyst_decision"),
    )

    def __repr__(self) -> str:
        return (
            f"<InvestigationCase id={self.id} case_number={self.case_number} "
            f"status={self.status} tx_id={self.transaction_id}>"
        )


class InvestigationEvidence(Base):
    """Structured finding collected during investigation of a case."""

    __tablename__ = "investigation_evidence"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_str)
    case_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("investigation_cases.id", ondelete="CASCADE"),
        nullable=False,
    )
    tool_name: Mapped[str] = mapped_column(String(64), nullable=False)
    category: Mapped[str] = mapped_column(String(48), nullable=False)
    severity: Mapped[str] = mapped_column(String(16), nullable=False)
    title: Mapped[str] = mapped_column(String(200), nullable=False)
    detail: Mapped[str] = mapped_column(Text, nullable=False)
    metrics: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    collected_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False, default=_utc_now)

    case: Mapped[InvestigationCase] = relationship(back_populates="evidence_items")

    __table_args__ = (
        CheckConstraint(
            f"severity IN ({_sql_in_list(EvidenceSeverity)})",
            name="ck_investigation_evidence_severity",
        ),
        Index("ix_investigation_evidence_case_severity", "case_id", "severity"),
        Index("ix_investigation_evidence_category", "category"),
        Index("ix_investigation_evidence_tool_name", "tool_name"),
        Index("ix_investigation_evidence_collected_at", "collected_at"),
    )

    def __repr__(self) -> str:
        return (
            f"<InvestigationEvidence id={self.id} case_id={self.case_id} "
            f"severity={self.severity} tool={self.tool_name}>"
        )


class AuditLog(Base):
    """Append-only audit trail capturing state transitions, reviews, and system events."""

    __tablename__ = "audit_logs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_str)
    entity_type: Mapped[str] = mapped_column(String(32), nullable=False)
    entity_id: Mapped[str] = mapped_column(String(36), nullable=False)
    action: Mapped[str] = mapped_column(String(64), nullable=False)
    actor: Mapped[str] = mapped_column(String(64), nullable=False, default="system")
    payload: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False, default=_utc_now)

    __table_args__ = (
        CheckConstraint(
            f"entity_type IN ({_sql_in_list(AuditEntityType)})",
            name="ck_audit_logs_entity_type",
        ),
        Index("ix_audit_logs_entity_lookup", "entity_type", "entity_id", "created_at"),
        Index("ix_audit_logs_action", "action"),
        Index("ix_audit_logs_actor", "actor"),
        Index("ix_audit_logs_created_at", "created_at"),
    )

    def __repr__(self) -> str:
        return (
            f"<AuditLog id={self.id} entity={self.entity_type}:{self.entity_id} "
            f"action={self.action} actor={self.actor}>"
        )

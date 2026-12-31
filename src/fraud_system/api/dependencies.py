"""FastAPI dependency providers for database sessions and services."""

from __future__ import annotations

from collections.abc import Generator

from fastapi import Depends, Request
from sqlalchemy.orm import Session

from fraud_system.agent.investigator import FraudInvestigationAgent
from fraud_system.agent.models import AgentConfig
from fraud_system.core.config import Settings, get_settings
from fraud_system.db.repositories import (
    AnalyticsRepository,
    AuditLogRepository,
    InvestigationCaseRepository,
    InvestigationEvidenceRepository,
    RiskAssessmentRepository,
    TransactionRepository,
)
from fraud_system.ml.predictor import FraudModelPredictor
from fraud_system.risk.models import RiskConfig
from fraud_system.risk.scorer import HybridRiskScorer
from fraud_system.services.transaction_service import TransactionService


def get_db_session(request: Request) -> Generator[Session, None, None]:
    """Yield a scoped SQLAlchemy session created from app.state.session_factory."""
    session_factory = request.app.state.session_factory
    session: Session = session_factory()
    try:
        yield session
    finally:
        session.close()


def get_transaction_repository(
    session: Session = Depends(get_db_session),
) -> TransactionRepository:
    return TransactionRepository(session)


def get_risk_repository(
    session: Session = Depends(get_db_session),
) -> RiskAssessmentRepository:
    return RiskAssessmentRepository(session)


def get_case_repository(
    session: Session = Depends(get_db_session),
) -> InvestigationCaseRepository:
    return InvestigationCaseRepository(session)


def get_evidence_repository(
    session: Session = Depends(get_db_session),
) -> InvestigationEvidenceRepository:
    return InvestigationEvidenceRepository(session)


def get_audit_repository(
    session: Session = Depends(get_db_session),
) -> AuditLogRepository:
    return AuditLogRepository(session)


def get_analytics_repository(
    session: Session = Depends(get_db_session),
) -> AnalyticsRepository:
    return AnalyticsRepository(session)


def get_transaction_service(
    repository: TransactionRepository = Depends(get_transaction_repository),
) -> TransactionService:
    """Construct a TransactionService bound to the current request's DB session."""
    return TransactionService(repository=repository)


def get_risk_scorer(
    request: Request,
    transaction_repo: TransactionRepository = Depends(get_transaction_repository),
    risk_repo: RiskAssessmentRepository = Depends(get_risk_repository),
    audit_repo: AuditLogRepository = Depends(get_audit_repository),
) -> HybridRiskScorer:
    """Construct a HybridRiskScorer bound to the request DB session and loaded predictor."""
    settings: Settings = getattr(request.app.state, "settings", get_settings())
    predictor: FraudModelPredictor | None = getattr(request.app.state, "model_predictor", None)
    return HybridRiskScorer(
        transaction_repo=transaction_repo,
        risk_repo=risk_repo,
        audit_repo=audit_repo,
        predictor=predictor,
        config=RiskConfig.from_settings(settings),
    )


def get_investigation_agent(
    request: Request,
    transaction_repo: TransactionRepository = Depends(get_transaction_repository),
    risk_repo: RiskAssessmentRepository = Depends(get_risk_repository),
    case_repo: InvestigationCaseRepository = Depends(get_case_repository),
    evidence_repo: InvestigationEvidenceRepository = Depends(get_evidence_repository),
    audit_repo: AuditLogRepository = Depends(get_audit_repository),
) -> FraudInvestigationAgent:
    """Construct a read-only FraudInvestigationAgent bound to the request DB session."""
    settings: Settings = getattr(request.app.state, "settings", get_settings())
    return FraudInvestigationAgent(
        transaction_repo=transaction_repo,
        risk_repo=risk_repo,
        case_repo=case_repo,
        evidence_repo=evidence_repo,
        audit_repo=audit_repo,
        config=AgentConfig.from_settings(settings),
    )

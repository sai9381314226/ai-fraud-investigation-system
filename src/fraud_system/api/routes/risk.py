"""Hybrid risk scoring endpoints under /api/v1/risk."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query, Response, status

from fraud_system.api.dependencies import (
    get_risk_repository,
    get_risk_scorer,
    get_transaction_repository,
)
from fraud_system.api.schemas import (
    ErrorResponse,
    RiskAssessmentBatchRequest,
    RiskAssessmentBatchResponse,
    RiskAssessmentListResponse,
    RiskAssessmentResponse,
    TransactionRiskHistoryResponse,
)
from fraud_system.core.exceptions import ResourceNotFoundError
from fraud_system.db.models import RiskTier, RoutingDecision
from fraud_system.db.repositories import RiskAssessmentRepository, TransactionRepository
from fraud_system.risk.models import RiskScoringResult
from fraud_system.risk.scorer import HybridRiskScorer

router = APIRouter(prefix="/risk", tags=["Risk Scoring"])


def _result_to_response(result: RiskScoringResult) -> RiskAssessmentResponse:
    return RiskAssessmentResponse(
        id=result.assessment_id,
        transaction_id=result.transaction_id,
        model_version=result.model_version,
        fraud_probability=result.fraud_probability,
        anomaly_score=result.anomaly_score,
        rule_score=result.rule_score,
        risk_score=result.risk_score,
        risk_tier=result.risk_tier.value,
        routing_decision=result.routing_decision.value,
        score_breakdown=result.score_breakdown,
        reused_existing=result.reused_existing,
        assessed_at=result.assessed_at,
    )


@router.post(
    "/assessments/batch",
    response_model=RiskAssessmentBatchResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Score a batch of stored transactions",
    responses={
        404: {"model": ErrorResponse, "description": "One or more transactions not found."},
        503: {"model": ErrorResponse, "description": "ML model artifacts unavailable."},
    },
)
def assess_transactions_batch(
    payload: RiskAssessmentBatchRequest,
    scorer: HybridRiskScorer = Depends(get_risk_scorer),
) -> RiskAssessmentBatchResponse:
    """Run hybrid risk scoring for each transaction ID in deterministic order."""
    results = scorer.assess_batch(
        payload.transaction_ids,
        force_rescore=payload.force_rescore,
        actor="api",
    )
    reused = sum(1 for item in results if item.reused_existing)
    return RiskAssessmentBatchResponse(
        assessed_count=len(results),
        reused_count=reused,
        assessments=[_result_to_response(item) for item in results],
    )


@router.post(
    "/assessments/{transaction_id}",
    response_model=RiskAssessmentResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Score a stored transaction with the Hybrid Risk Engine",
    responses={
        200: {"model": RiskAssessmentResponse, "description": "Reused existing assessment."},
        404: {"model": ErrorResponse, "description": "Transaction not found."},
        503: {"model": ErrorResponse, "description": "ML model artifacts unavailable."},
    },
)
def assess_transaction(
    transaction_id: str,
    response: Response,
    force_rescore: bool = Query(
        default=False,
        description="Recompute and store a new assessment for the active model version.",
    ),
    scorer: HybridRiskScorer = Depends(get_risk_scorer),
) -> RiskAssessmentResponse:
    """Compute ML + anomaly + SQL rule risk score and persist to risk_assessments."""
    result = scorer.assess_transaction(
        transaction_id,
        force_rescore=force_rescore,
        actor="api",
    )
    if result.reused_existing:
        response.status_code = status.HTTP_200_OK
    return _result_to_response(result)


@router.get(
    "/assessments/{assessment_id}",
    response_model=RiskAssessmentResponse,
    summary="Fetch a persisted risk assessment by UUID",
    responses={404: {"model": ErrorResponse, "description": "Assessment not found."}},
)
def get_risk_assessment(
    assessment_id: str,
    risk_repo: RiskAssessmentRepository = Depends(get_risk_repository),
) -> RiskAssessmentResponse:
    """Return a stored risk assessment with full rule/ML score breakdown."""
    record = risk_repo.get_by_id(assessment_id)
    if record is None:
        raise ResourceNotFoundError(
            f"Risk assessment '{assessment_id}' was not found.",
            details=[{"field": "assessment_id", "value": assessment_id}],
        )
    return RiskAssessmentResponse.model_validate(record)


@router.get(
    "/assessments",
    response_model=RiskAssessmentListResponse,
    summary="List risk assessments with optional filters",
)
def list_risk_assessments(
    risk_tier: RiskTier | None = Query(default=None, description="Filter by risk tier."),
    routing_decision: RoutingDecision | None = Query(
        default=None, description="Filter by routing decision."
    ),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    risk_repo: RiskAssessmentRepository = Depends(get_risk_repository),
) -> RiskAssessmentListResponse:
    """Return paginated risk assessments ordered newest first."""
    items, total = risk_repo.list_assessments(
        risk_tier=risk_tier,
        routing_decision=routing_decision,
        limit=limit,
        offset=offset,
    )
    return RiskAssessmentListResponse(
        total=total,
        limit=limit,
        offset=offset,
        items=[RiskAssessmentResponse.model_validate(item) for item in items],
    )


@router.get(
    "/transactions/{transaction_id}",
    response_model=TransactionRiskHistoryResponse,
    summary="Get latest risk assessment and scoring history for a transaction",
    responses={404: {"model": ErrorResponse, "description": "Transaction not found."}},
)
def get_transaction_risk_history(
    transaction_id: str,
    tx_repo: TransactionRepository = Depends(get_transaction_repository),
    risk_repo: RiskAssessmentRepository = Depends(get_risk_repository),
) -> TransactionRiskHistoryResponse:
    """Return all risk assessments persisted for a transaction."""
    if tx_repo.get_by_id(transaction_id) is None:
        raise ResourceNotFoundError(
            f"Transaction '{transaction_id}' was not found.",
            details=[{"field": "transaction_id", "value": transaction_id}],
        )
    history = risk_repo.list_for_transaction(transaction_id)
    serialized = [RiskAssessmentResponse.model_validate(item) for item in history]
    return TransactionRiskHistoryResponse(
        transaction_id=transaction_id,
        latest=serialized[0] if serialized else None,
        history=serialized,
    )

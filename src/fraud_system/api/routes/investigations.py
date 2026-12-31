"""Investigation trigger, report retrieval, and case management endpoints."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends, Query, Response, status
from fastapi.responses import JSONResponse, PlainTextResponse

from fraud_system.agent.investigator import FraudInvestigationAgent
from fraud_system.api.dependencies import (
    get_audit_repository,
    get_case_repository,
    get_investigation_agent,
)
from fraud_system.api.schemas import (
    CaseReviewRequest,
    ErrorResponse,
    InvestigationBatchRequest,
    InvestigationBatchResponse,
    InvestigationCaseDetailResponse,
    InvestigationCaseListResponse,
    InvestigationCaseSummaryResponse,
)
from fraud_system.core.exceptions import ResourceNotFoundError
from fraud_system.db.models import (
    AnalystDecision,
    AuditEntityType,
    CaseStatus,
    RecommendedAction,
)
from fraud_system.db.repositories import AuditLogRepository, InvestigationCaseRepository

router = APIRouter(prefix="/investigations", tags=["Investigations"])


def _load_case_or_404(
    case_repo: InvestigationCaseRepository, case_id: str, *, load_evidence: bool = True
):
    case = case_repo.get_by_id(case_id, load_evidence=load_evidence)
    if case is None:
        raise ResourceNotFoundError(
            f"Investigation case '{case_id}' was not found.",
            details=[{"field": "case_id", "value": case_id}],
        )
    return case


@router.post(
    "/batch",
    response_model=InvestigationBatchResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Investigate eligible HIGH/CRITICAL assessments or explicit transactions",
)
def run_investigation_batch(
    payload: InvestigationBatchRequest,
    agent: FraudInvestigationAgent = Depends(get_investigation_agent),
    case_repo: InvestigationCaseRepository = Depends(get_case_repository),
) -> InvestigationBatchResponse:
    """Trigger autonomous read-only investigations for a batch of transactions."""
    if payload.transaction_ids is not None:
        results = agent.investigate_transactions_batch(
            payload.transaction_ids,
            require_eligible_tier=payload.require_eligible_tier,
            force_reinvestigate=payload.force_reinvestigate,
            actor="api",
        )
    else:
        results = agent.investigate_eligible_batch(
            limit=payload.limit,
            force_reinvestigate=payload.force_reinvestigate,
            actor="api",
        )

    reused_count = sum(1 for r in results if r.reused_existing)
    summaries = [
        InvestigationCaseSummaryResponse.model_validate(
            _load_case_or_404(case_repo, r.case_id, load_evidence=False)
        )
        for r in results
    ]
    return InvestigationBatchResponse(
        investigated_count=len(results),
        reused_count=reused_count,
        cases=summaries,
    )


@router.post(
    "/transactions/{transaction_id}",
    response_model=InvestigationCaseDetailResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Trigger an autonomous forensic investigation for a transaction",
    responses={
        200: {"model": InvestigationCaseDetailResponse, "description": "Reused existing case."},
        404: {"model": ErrorResponse, "description": "Transaction or assessment not found."},
        422: {"model": ErrorResponse, "description": "Transaction not eligible for tier check."},
    },
)
def investigate_transaction(
    transaction_id: str,
    response: Response,
    risk_assessment_id: str | None = Query(default=None),
    require_eligible_tier: bool = Query(
        default=False,
        description="Enforce that the linked risk assessment tier is HIGH or CRITICAL.",
    ),
    force_reinvestigate: bool = Query(
        default=False,
        description="Run a fresh investigation even if a case already exists for this assessment.",
    ),
    agent: FraudInvestigationAgent = Depends(get_investigation_agent),
    case_repo: InvestigationCaseRepository = Depends(get_case_repository),
) -> InvestigationCaseDetailResponse:
    """Run read-only forensic tools, persist evidence & advisory report, and route for review."""
    result = agent.investigate_transaction(
        transaction_id,
        risk_assessment_id=risk_assessment_id,
        require_eligible_tier=require_eligible_tier,
        force_reinvestigate=force_reinvestigate,
        actor="api",
    )
    if result.reused_existing:
        response.status_code = status.HTTP_200_OK
    case = _load_case_or_404(case_repo, result.case_id, load_evidence=True)
    detail = InvestigationCaseDetailResponse.model_validate(case)
    detail.reused_existing = result.reused_existing
    return detail


@router.get(
    "/cases",
    response_model=InvestigationCaseListResponse,
    summary="Query investigation cases with filters and pagination",
)
def list_investigation_cases(
    case_status: CaseStatus | None = Query(default=None, alias="status"),
    recommended_action: RecommendedAction | None = Query(default=None),
    analyst_decision: AnalystDecision | None = Query(default=None),
    transaction_id: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    case_repo: InvestigationCaseRepository = Depends(get_case_repository),
) -> InvestigationCaseListResponse:
    """Return paginated investigation cases ordered newest first."""
    items, total = case_repo.list_cases(
        status=case_status,
        recommended_action=recommended_action,
        analyst_decision=analyst_decision,
        transaction_id=transaction_id,
        limit=limit,
        offset=offset,
    )
    return InvestigationCaseListResponse(
        total=total,
        limit=limit,
        offset=offset,
        items=[InvestigationCaseSummaryResponse.model_validate(item) for item in items],
    )


@router.get(
    "/cases/{case_id}",
    response_model=InvestigationCaseDetailResponse,
    summary="Fetch full investigation case detail including evidence and reports",
    responses={404: {"model": ErrorResponse, "description": "Case not found."}},
)
def get_investigation_case(
    case_id: str,
    case_repo: InvestigationCaseRepository = Depends(get_case_repository),
) -> InvestigationCaseDetailResponse:
    """Return a persisted investigation case with all attached evidence items."""
    case = _load_case_or_404(case_repo, case_id, load_evidence=True)
    return InvestigationCaseDetailResponse.model_validate(case)


@router.get(
    "/cases/{case_id}/report",
    summary="Retrieve an investigation report in JSON or Markdown format",
    responses={404: {"model": ErrorResponse, "description": "Case not found."}},
)
def get_investigation_report(
    case_id: str,
    report_format: Literal["json", "markdown"] = Query(default="json", alias="format"),
    case_repo: InvestigationCaseRepository = Depends(get_case_repository),
) -> Response:
    """Return structured JSON or human-readable Markdown report for a case."""
    case = _load_case_or_404(case_repo, case_id, load_evidence=False)
    if report_format == "markdown":
        return PlainTextResponse(
            content=case.report_markdown or "",
            media_type="text/markdown; charset=utf-8",
        )
    return JSONResponse(content=case.report_json or {})


@router.patch(
    "/cases/{case_id}/review",
    response_model=InvestigationCaseDetailResponse,
    summary="Record human analyst review disposition for an investigation case",
    responses={404: {"model": ErrorResponse, "description": "Case not found."}},
)
def review_investigation_case(
    case_id: str,
    payload: CaseReviewRequest,
    case_repo: InvestigationCaseRepository = Depends(get_case_repository),
    audit_repo: AuditLogRepository = Depends(get_audit_repository),
) -> InvestigationCaseDetailResponse:
    """Record human-in-the-loop disposition and append an audit log entry."""
    decision = AnalystDecision(payload.decision)
    case = case_repo.record_analyst_review(
        case_id,
        decision=decision,
        notes=payload.notes,
        close_case=payload.close_case,
    )
    audit_repo.log_event(
        AuditEntityType.INVESTIGATION_CASE,
        case.id,
        "ANALYST_REVIEWED_CASE",
        actor=payload.actor,
        payload={
            "decision": decision.value,
            "closed": payload.close_case,
            "has_notes": bool(payload.notes),
        },
    )
    reloaded = _load_case_or_404(case_repo, case.id, load_evidence=True)
    return InvestigationCaseDetailResponse.model_validate(reloaded)

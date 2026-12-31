"""Read-only append-only audit log query endpoint under /api/v1/audit-logs."""

from __future__ import annotations

from datetime import UTC, datetime

from fastapi import APIRouter, Depends, Query

from fraud_system.api.dependencies import get_audit_repository
from fraud_system.api.schemas import AuditLogListResponse, AuditLogResponse, ErrorResponse
from fraud_system.core.exceptions import DomainValidationError
from fraud_system.db.models import AuditEntityType
from fraud_system.db.repositories import AuditLogRepository

router = APIRouter(prefix="/audit-logs", tags=["Audit Logs"])


@router.get(
    "",
    response_model=AuditLogListResponse,
    summary="Query immutable append-only audit logs with filters and pagination",
    responses={422: {"model": ErrorResponse, "description": "Invalid filter parameter."}},
)
def list_audit_logs(
    entity_type: AuditEntityType | None = Query(
        default=None, description="Filter by audited entity category."
    ),
    entity_id: str | None = Query(
        default=None, max_length=64, description="Filter by exact entity UUID."
    ),
    action: str | None = Query(
        default=None, max_length=64, description="Filter by exact audit action name."
    ),
    actor: str | None = Query(
        default=None, max_length=64, description="Filter by actor identifier."
    ),
    start_time: datetime | None = Query(default=None, description="Inclusive start timestamp."),
    end_time: datetime | None = Query(default=None, description="Inclusive end timestamp."),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    audit_repo: AuditLogRepository = Depends(get_audit_repository),
) -> AuditLogListResponse:
    """Return read-only audit events ordered newest first. No write/delete routes exist."""
    if start_time is not None and end_time is not None:
        st = start_time.replace(tzinfo=UTC) if start_time.tzinfo is None else start_time
        et = end_time.replace(tzinfo=UTC) if end_time.tzinfo is None else end_time
        if st > et:
            raise DomainValidationError("start_time must be earlier than or equal to end_time.")

    items, total = audit_repo.list_filtered(
        entity_type=entity_type,
        entity_id=entity_id.strip() if entity_id else None,
        action=action.strip() if action else None,
        actor=actor.strip() if actor else None,
        start_time=start_time,
        end_time=end_time,
        limit=limit,
        offset=offset,
    )
    return AuditLogListResponse(
        total=total,
        limit=limit,
        offset=offset,
        items=[AuditLogResponse.model_validate(item) for item in items],
    )

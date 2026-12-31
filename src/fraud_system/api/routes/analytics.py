"""Fraud operations KPI analytics endpoint under /api/v1/analytics."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Literal

from fastapi import APIRouter, Depends, Query

from fraud_system.api.dependencies import get_analytics_repository
from fraud_system.api.schemas import AnalyticsSummaryResponse, ErrorResponse
from fraud_system.core.exceptions import DomainValidationError
from fraud_system.db.repositories import AnalyticsRepository

router = APIRouter(prefix="/analytics", tags=["Analytics"])


@router.get(
    "/summary",
    response_model=AnalyticsSummaryResponse,
    summary="Retrieve fraud operations KPIs, distributions, and time trends",
    responses={422: {"model": ErrorResponse, "description": "Invalid time window or bucket."}},
)
def get_analytics_summary(
    start_time: datetime | None = Query(
        default=None, description="Inclusive UTC start timestamp filter."
    ),
    end_time: datetime | None = Query(
        default=None, description="Inclusive UTC end timestamp filter."
    ),
    bucket: Literal["day", "week"] = Query(
        default="day", description="Aggregation bucket granularity for trends ('day' or 'week')."
    ),
    analytics_repo: AnalyticsRepository = Depends(get_analytics_repository),
) -> AnalyticsSummaryResponse:
    """Return grounded KPIs computed directly from persisted SQL records.

    Explicitly separates model/rule-assessed high-risk transactions from human
    analyst-confirmed fraud cases.
    """
    if start_time is not None and end_time is not None:
        st = start_time.replace(tzinfo=UTC) if start_time.tzinfo is None else start_time
        et = end_time.replace(tzinfo=UTC) if end_time.tzinfo is None else end_time
        if st > et:
            raise DomainValidationError("start_time must be earlier than or equal to end_time.")

    data = analytics_repo.get_summary(start_time=start_time, end_time=end_time, bucket=bucket)
    return AnalyticsSummaryResponse(**data)

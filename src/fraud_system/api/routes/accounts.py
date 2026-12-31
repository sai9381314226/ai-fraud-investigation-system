"""Account history, summary, velocity, burst, and balance integrity endpoints."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from decimal import Decimal
from typing import Literal

from fastapi import APIRouter, Depends, Query

from fraud_system.api.dependencies import get_transaction_repository
from fraud_system.api.schemas import (
    AccountBalanceIntegrityResponse,
    AccountBurstResponse,
    AccountHistoryItemResponse,
    AccountHistoryResponse,
    AccountSummaryResponse,
    AccountVelocityResponse,
    BalanceIntegrityFindingResponse,
    ErrorResponse,
)
from fraud_system.core.exceptions import DomainValidationError
from fraud_system.db.models import TransactionType
from fraud_system.db.repositories import TransactionRepository

router = APIRouter(prefix="/accounts", tags=["Accounts"])

_ACCOUNT_ID_PATTERN = re.compile(r"^[A-Za-z][A-Za-z0-9_-]{3,63}$")


def _validate_account_id(account_id: str) -> str:
    cleaned = account_id.strip()
    if not _ACCOUNT_ID_PATTERN.match(cleaned):
        raise DomainValidationError(
            "account_id must start with a letter and be 4-64 characters "
            "using letters, digits, '_' or '-'.",
            details=[{"field": "account_id", "value": account_id}],
        )
    return cleaned


def _validate_time_range(start_time: datetime | None, end_time: datetime | None) -> None:
    if start_time is not None and end_time is not None:
        st = start_time.replace(tzinfo=UTC) if start_time.tzinfo is None else start_time
        et = end_time.replace(tzinfo=UTC) if end_time.tzinfo is None else end_time
        if st > et:
            raise DomainValidationError(
                "start_time must be earlier than or equal to end_time.",
                details=[{"field": "start_time", "value": start_time.isoformat()}],
            )


def _resolve_reference_time(
    account_id: str,
    repo: TransactionRepository,
    explicit_time: datetime | None,
) -> datetime:
    if explicit_time is not None:
        return (
            explicit_time.replace(tzinfo=UTC)
            if explicit_time.tzinfo is None
            else explicit_time.astimezone(UTC)
        )
    latest, _ = repo.get_account_history(account_id, direction="all", limit=1)
    if latest:
        ts = latest[0].timestamp
        return ts.replace(tzinfo=UTC) if ts.tzinfo is None else ts.astimezone(UTC)
    return datetime.now(UTC)


@router.get(
    "/{account_id}/history",
    response_model=AccountHistoryResponse,
    summary="Retrieve paginated directional transaction history for an account",
    responses={422: {"model": ErrorResponse, "description": "Invalid account ID or filter."}},
)
def get_account_history(
    account_id: str,
    direction: Literal["all", "sent", "received"] = Query(
        default="all", description="Filter by transaction direction."
    ),
    tx_type: TransactionType | None = Query(default=None, description="Filter by tx type."),
    start_time: datetime | None = Query(default=None, description="Inclusive start ISO timestamp."),
    end_time: datetime | None = Query(default=None, description="Inclusive end ISO timestamp."),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    repo: TransactionRepository = Depends(get_transaction_repository),
) -> AccountHistoryResponse:
    """Return transactions involving `account_id`, annotated with direction and counterparty."""
    acct = _validate_account_id(account_id)
    _validate_time_range(start_time, end_time)
    records, total = repo.get_account_history(
        acct,
        direction=direction,
        tx_type=tx_type,
        start_time=start_time,
        end_time=end_time,
        limit=limit,
        offset=offset,
    )
    items = [
        AccountHistoryItemResponse(
            transaction_id=tx.id,
            external_tx_id=tx.external_tx_id,
            direction="SENT" if tx.name_orig == acct else "RECEIVED",
            counterparty_id=tx.name_dest if tx.name_orig == acct else tx.name_orig,
            tx_type=TransactionType(tx.tx_type),
            amount=tx.amount,
            currency=tx.currency,
            old_balance_orig=tx.old_balance_orig,
            new_balance_orig=tx.new_balance_orig,
            old_balance_dest=tx.old_balance_dest,
            new_balance_dest=tx.new_balance_dest,
            step=tx.step,
            timestamp=tx.timestamp,
            description=tx.description,
        )
        for tx in records
    ]
    return AccountHistoryResponse(
        account_id=acct,
        direction=direction,
        total=total,
        limit=limit,
        offset=offset,
        items=items,
    )


@router.get(
    "/{account_id}/summary",
    response_model=AccountSummaryResponse,
    summary="Retrieve SQL-aggregated behavioral summary for an account",
    responses={422: {"model": ErrorResponse, "description": "Invalid account ID or range."}},
)
def get_account_summary(
    account_id: str,
    start_time: datetime | None = Query(default=None),
    end_time: datetime | None = Query(default=None),
    repo: TransactionRepository = Depends(get_transaction_repository),
) -> AccountSummaryResponse:
    """Return transaction counts, incoming/outgoing totals, avg/min/max/std, and activity span."""
    acct = _validate_account_id(account_id)
    _validate_time_range(start_time, end_time)
    summary = repo.get_account_summary(acct, start_time=start_time, end_time=end_time)
    return AccountSummaryResponse(
        account_id=summary.account_id,
        transaction_count=summary.transaction_count,
        sent_count=summary.sent_count,
        received_count=summary.received_count,
        total_incoming=summary.total_received,
        total_outgoing=summary.total_sent,
        avg_amount=summary.avg_amount,
        min_amount=summary.min_amount,
        max_amount=summary.max_amount,
        std_amount=summary.std_amount,
        unique_counterparties=summary.unique_counterparties,
        tx_type_breakdown=summary.tx_type_breakdown,
        first_transaction_at=summary.first_seen_at,
        last_transaction_at=summary.last_seen_at,
    )


@router.get(
    "/{account_id}/velocity",
    response_model=AccountVelocityResponse,
    summary="Measure sliding-window transaction velocity for an account",
    responses={422: {"model": ErrorResponse, "description": "Invalid query parameter."}},
)
def get_account_velocity(
    account_id: str,
    direction: Literal["all", "sent", "received"] = Query(default="sent"),
    window_minutes: int = Query(default=60, ge=1, le=1440),
    reference_time: datetime | None = Query(
        default=None,
        description="End of window (defaults to account's latest recorded transaction time).",
    ),
    repo: TransactionRepository = Depends(get_transaction_repository),
) -> AccountVelocityResponse:
    """Compute frequency, volume, unique recipients, and inter-arrival gaps in a window."""
    acct = _validate_account_id(account_id)
    ref_time = _resolve_reference_time(acct, repo, reference_time)
    metrics = repo.get_velocity_metrics(
        acct,
        reference_time=ref_time,
        window_minutes=window_minutes,
        direction=direction,
    )
    return AccountVelocityResponse(
        account_id=metrics.account_id,
        direction=direction,
        reference_time=metrics.reference_time,
        window_minutes=metrics.window_minutes,
        window_start=metrics.window_start,
        tx_count=metrics.tx_count,
        sent_count=metrics.sent_count,
        received_count=metrics.received_count,
        total_amount=metrics.total_amount,
        unique_recipients=metrics.unique_recipients,
        tx_per_hour=metrics.tx_per_hour,
        avg_gap_seconds=metrics.avg_gap_seconds,
        min_gap_seconds=metrics.min_gap_seconds,
    )


@router.get(
    "/{account_id}/burst",
    response_model=AccountBurstResponse,
    summary="Detect velocity or volume bursts against prior baseline activity",
    responses={422: {"model": ErrorResponse, "description": "Invalid query parameter."}},
)
def get_account_burst(
    account_id: str,
    direction: Literal["all", "sent", "received"] = Query(default="sent"),
    window_minutes: int = Query(default=60, ge=1, le=1440),
    baseline_window_hours: int = Query(default=24, ge=1, le=720),
    count_threshold: int = Query(default=3, ge=1, le=100),
    ratio_threshold: float = Query(default=3.0, ge=1.0, le=100.0),
    amount_ratio_threshold: float = Query(default=3.0, ge=1.0, le=100.0),
    reference_time: datetime | None = Query(
        default=None,
        description="End of window (defaults to account's latest recorded transaction time).",
    ),
    repo: TransactionRepository = Depends(get_transaction_repository),
) -> AccountBurstResponse:
    """Compare recent sliding-window activity against a strictly preceding baseline period."""
    acct = _validate_account_id(account_id)
    ref_time = _resolve_reference_time(acct, repo, reference_time)
    result = repo.detect_velocity_burst(
        acct,
        reference_time=ref_time,
        window_minutes=window_minutes,
        baseline_window_hours=baseline_window_hours,
        count_threshold=count_threshold,
        ratio_threshold=ratio_threshold,
        amount_ratio_threshold=amount_ratio_threshold,
        direction=direction,
    )
    return AccountBurstResponse(
        account_id=result.account_id,
        direction=direction,
        reference_time=result.reference_time,
        window_minutes=result.window_minutes,
        baseline_window_hours=result.baseline_window_hours,
        current_count=result.current_count,
        current_total_amount=result.current_total_amount,
        baseline_count=result.baseline_count,
        baseline_avg_count_per_window=result.baseline_avg_count_per_window,
        baseline_avg_amount_per_window=result.baseline_avg_amount_per_window,
        velocity_ratio=result.velocity_ratio,
        amount_ratio=result.amount_ratio,
        is_burst=result.is_burst,
        reasons=list(result.reasons),
    )


@router.get(
    "/{account_id}/balance-integrity",
    response_model=AccountBalanceIntegrityResponse,
    summary="Run PaySim-aware balance integrity analysis for an account",
    responses={422: {"model": ErrorResponse, "description": "Invalid account ID or filter."}},
)
def get_account_balance_integrity(
    account_id: str,
    start_time: datetime | None = Query(default=None),
    end_time: datetime | None = Query(default=None),
    tolerance: Decimal = Query(default=Decimal("0.01"), ge=Decimal("0"), le=Decimal("100.00")),
    include_drains: bool = Query(default=True),
    limit: int = Query(default=100, ge=1, le=200),
    repo: TransactionRepository = Depends(get_transaction_repository),
) -> AccountBalanceIntegrityResponse:
    """Scan transactions involving `account_id` for ledger mismatches and drain anomalies."""
    acct = _validate_account_id(account_id)
    _validate_time_range(start_time, end_time)
    _, total_checked = repo.get_account_history(
        acct,
        direction="all",
        start_time=start_time,
        end_time=end_time,
        limit=1,
    )
    checked_count = min(total_checked, limit)
    findings = repo.find_balance_anomalies(
        account_id=acct,
        start_time=start_time,
        end_time=end_time,
        tolerance=tolerance,
        include_drains=include_drains,
        limit=limit,
    )
    serialized = [
        BalanceIntegrityFindingResponse(
            transaction_id=item.transaction_id,
            external_tx_id=item.external_tx_id,
            tx_type=item.tx_type,
            amount=item.amount,
            orig_balances_present=item.orig_balances_present,
            dest_balances_present=item.dest_balances_present,
            expected_new_balance_orig=item.expected_new_balance_orig,
            actual_new_balance_orig=item.actual_new_balance_orig,
            orig_discrepancy=item.orig_discrepancy,
            expected_new_balance_dest=item.expected_new_balance_dest,
            actual_new_balance_dest=item.actual_new_balance_dest,
            dest_discrepancy=item.dest_discrepancy,
            is_orig_consistent=item.is_orig_consistent,
            is_dest_consistent=item.is_dest_consistent,
            is_orig_drained=item.is_orig_drained,
            is_dest_zero_balance_anomaly=item.is_dest_zero_balance_anomaly,
            is_insufficient_orig_balance=item.is_insufficient_orig_balance,
            is_consistent=item.is_consistent,
            anomalies=list(item.anomalies),
        )
        for item in findings
    ]
    return AccountBalanceIntegrityResponse(
        account_id=acct,
        checked_count=checked_count,
        anomaly_count=len(serialized),
        drain_count=sum(1 for f in findings if f.is_orig_drained),
        tolerance=tolerance,
        include_drains=include_drains,
        findings=serialized,
    )

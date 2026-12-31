"""Transaction ingestion and query endpoints under /api/v1/transactions."""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal

from fastapi import APIRouter, Depends, Query, status

from fraud_system.api.dependencies import get_transaction_service
from fraud_system.api.schemas import (
    ErrorResponse,
    TransactionBatchRequest,
    TransactionBatchResponse,
    TransactionCreate,
    TransactionListResponse,
    TransactionResponse,
)
from fraud_system.db.models import TransactionType
from fraud_system.services.transaction_service import TransactionService

router = APIRouter(prefix="/transactions", tags=["Transactions"])


@router.post(
    "",
    response_model=TransactionResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Ingest a single financial transaction",
    responses={
        409: {"model": ErrorResponse, "description": "Duplicate external_tx_id."},
        422: {"model": ErrorResponse, "description": "Validation failed."},
    },
)
def ingest_transaction(
    payload: TransactionCreate,
    service: TransactionService = Depends(get_transaction_service),
) -> TransactionResponse:
    """Validate and persist a single financial transaction into SQLite."""
    record = service.ingest_transaction(payload)
    return TransactionResponse.model_validate(record)


@router.post(
    "/batch",
    response_model=TransactionBatchResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Atomically ingest a batch of transactions",
    responses={
        409: {"model": ErrorResponse, "description": "Duplicate external_tx_id in batch or DB."},
        422: {"model": ErrorResponse, "description": "Validation failed."},
    },
)
def ingest_transactions_batch(
    payload: TransactionBatchRequest,
    service: TransactionService = Depends(get_transaction_service),
) -> TransactionBatchResponse:
    """Validate and persist multiple transactions atomically."""
    records = service.ingest_batch(payload.transactions)
    return TransactionBatchResponse(
        ingested_count=len(records),
        transactions=[TransactionResponse.model_validate(tx) for tx in records],
    )


@router.get(
    "/{transaction_id}",
    response_model=TransactionResponse,
    summary="Fetch a single transaction by UUID",
    responses={404: {"model": ErrorResponse, "description": "Transaction not found."}},
)
def get_transaction(
    transaction_id: str,
    service: TransactionService = Depends(get_transaction_service),
) -> TransactionResponse:
    """Return a stored transaction record by its internal UUID."""
    record = service.get_transaction(transaction_id)
    return TransactionResponse.model_validate(record)


@router.get(
    "",
    response_model=TransactionListResponse,
    summary="List transactions with pagination and filters",
)
def list_transactions(
    tx_type: TransactionType | None = Query(
        default=None, description="Filter by transaction type."
    ),
    name_orig: str | None = Query(default=None, description="Filter by sender account ID."),
    name_dest: str | None = Query(default=None, description="Filter by recipient account ID."),
    min_amount: Decimal | None = Query(
        default=None, ge=0, description="Minimum transaction amount."
    ),
    max_amount: Decimal | None = Query(
        default=None, ge=0, description="Maximum transaction amount."
    ),
    start_time: datetime | None = Query(default=None, description="Inclusive start ISO timestamp."),
    end_time: datetime | None = Query(default=None, description="Inclusive end ISO timestamp."),
    limit: int = Query(default=50, ge=1, le=200, description="Maximum records to return."),
    offset: int = Query(default=0, ge=0, description="Number of records to skip."),
    service: TransactionService = Depends(get_transaction_service),
) -> TransactionListResponse:
    """Query persisted transactions ordered newest first."""
    items, total = service.list_transactions(
        tx_type=tx_type,
        name_orig=name_orig,
        name_dest=name_dest,
        min_amount=min_amount,
        max_amount=max_amount,
        start_time=start_time,
        end_time=end_time,
        limit=limit,
        offset=offset,
    )
    return TransactionListResponse(
        total=total,
        limit=limit,
        offset=offset,
        items=[TransactionResponse.model_validate(tx) for tx in items],
    )

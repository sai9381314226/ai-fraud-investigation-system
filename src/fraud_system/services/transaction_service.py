"""Business logic service for transaction ingestion and retrieval (Phase 1)."""

from __future__ import annotations

import logging
import uuid
from datetime import datetime
from decimal import Decimal

from fraud_system.api.schemas import TransactionCreate
from fraud_system.core.exceptions import DuplicateTransactionError, ResourceNotFoundError
from fraud_system.db.models import Transaction, TransactionType
from fraud_system.db.repositories import TransactionRepository

logger = logging.getLogger(__name__)


class TransactionService:
    """Handles validation-to-persistence orchestration for financial transactions."""

    def __init__(self, repository: TransactionRepository) -> None:
        self.repository = repository

    @staticmethod
    def _to_model(payload: TransactionCreate) -> Transaction:
        external_id = payload.external_tx_id or f"TX-{uuid.uuid4().hex[:16].upper()}"
        return Transaction(
            external_tx_id=external_id,
            tx_type=payload.tx_type.value,
            amount=payload.amount,
            currency=payload.currency,
            name_orig=payload.name_orig,
            old_balance_orig=payload.old_balance_orig,
            new_balance_orig=payload.new_balance_orig,
            name_dest=payload.name_dest,
            old_balance_dest=payload.old_balance_dest,
            new_balance_dest=payload.new_balance_dest,
            step=payload.step,
            timestamp=payload.timestamp,
            description=payload.description,
        )

    def ingest_transaction(self, payload: TransactionCreate) -> Transaction:
        """Validate uniqueness and store a single transaction."""
        model = self._to_model(payload)
        created = self.repository.create(model)
        logger.info(
            "Transaction ingested",
            extra={
                "transaction_id": created.id,
                "external_tx_id": created.external_tx_id,
                "tx_type": created.tx_type,
                "amount": str(created.amount),
                "currency": created.currency,
                "name_orig": created.name_orig,
                "name_dest": created.name_dest,
            },
        )
        return created

    def ingest_batch(self, payloads: list[TransactionCreate]) -> list[Transaction]:
        """Atomically persist a batch of validated transactions."""
        seen_external_ids: set[str] = set()
        models: list[Transaction] = []

        for payload in payloads:
            if payload.external_tx_id is not None:
                if payload.external_tx_id in seen_external_ids:
                    raise DuplicateTransactionError(
                        f"Duplicate external_tx_id '{payload.external_tx_id}' found inside batch."
                    )
                seen_external_ids.add(payload.external_tx_id)
            models.append(self._to_model(payload))

        created = self.repository.create_many(models)
        logger.info("Transaction batch ingested", extra={"count": len(created)})
        return created

    def get_transaction(self, transaction_id: str) -> Transaction:
        """Retrieve a transaction by ID or raise ResourceNotFoundError."""
        transaction = self.repository.get_by_id(transaction_id)
        if transaction is None:
            raise ResourceNotFoundError(
                f"Transaction '{transaction_id}' was not found.",
                details=[{"field": "transaction_id", "value": transaction_id}],
            )
        return transaction

    def list_transactions(
        self,
        *,
        tx_type: TransactionType | None = None,
        name_orig: str | None = None,
        name_dest: str | None = None,
        min_amount: Decimal | None = None,
        max_amount: Decimal | None = None,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[Transaction], int]:
        """List stored transactions with pagination and optional filters."""
        return self.repository.list_transactions(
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

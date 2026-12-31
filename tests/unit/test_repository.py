"""Unit tests for TransactionRepository persistence, filtering, and money precision."""

from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest
from sqlalchemy.orm import Session

from fraud_system.core.exceptions import DuplicateTransactionError
from fraud_system.db.models import Transaction, TransactionType
from fraud_system.db.repositories import TransactionRepository


def _make_tx(
    external_id: str,
    *,
    tx_type: str = TransactionType.TRANSFER.value,
    amount: str = "100.00",
    name_orig: str = "C1000001",
    name_dest: str = "C2000001",
    minutes_ago: int = 10,
) -> Transaction:
    return Transaction(
        external_tx_id=external_id,
        tx_type=tx_type,
        amount=Decimal(amount),
        currency="USD",
        name_orig=name_orig,
        old_balance_orig=Decimal("500.00"),
        new_balance_orig=Decimal("400.00"),
        name_dest=name_dest,
        timestamp=datetime.now(UTC) - timedelta(minutes=minutes_ago),
    )


def test_repository_create_and_fetch_exact_decimal(db_session: Session) -> None:
    repo = TransactionRepository(db_session)
    created = repo.create(_make_tx("REPO-TX-01", amount="1999.99"))

    fetched = repo.get_by_id(created.id)
    assert fetched is not None
    assert fetched.amount == Decimal("1999.99")
    assert fetched.timestamp.tzinfo == UTC
    assert repo.get_by_external_id("REPO-TX-01") is not None


def test_repository_rejects_duplicate_external_id(db_session: Session) -> None:
    repo = TransactionRepository(db_session)
    repo.create(_make_tx("REPO-DUP-01"))

    with pytest.raises(DuplicateTransactionError):
        repo.create(_make_tx("REPO-DUP-01"))


def test_repository_numeric_amount_filter_and_pagination(db_session: Session) -> None:
    repo = TransactionRepository(db_session)
    repo.create_many(
        [
            _make_tx("REPO-NUM-01", amount="90.00", tx_type="PAYMENT", minutes_ago=30),
            _make_tx("REPO-NUM-02", amount="100.00", tx_type="TRANSFER", minutes_ago=20),
            _make_tx("REPO-NUM-03", amount="1500.50", tx_type="TRANSFER", minutes_ago=10),
        ]
    )

    items, total = repo.list_transactions(
        tx_type=TransactionType.TRANSFER,
        min_amount=Decimal("100.00"),
        limit=1,
        offset=0,
    )
    assert total == 2
    assert len(items) == 1
    assert items[0].external_tx_id == "REPO-NUM-03"
    assert items[0].amount == Decimal("1500.50")


def test_repository_batch_rolls_back_on_conflict(db_session: Session) -> None:
    repo = TransactionRepository(db_session)
    repo.create(_make_tx("REPO-EXIST-01"))

    with pytest.raises(DuplicateTransactionError):
        repo.create_many([_make_tx("REPO-NEW-01"), _make_tx("REPO-EXIST-01")])

    assert repo.get_by_external_id("REPO-NEW-01") is None

"""Unit tests for account history, velocity metrics, and burst detection SQL queries."""

from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest
from sqlalchemy.orm import Session

from fraud_system.core.exceptions import DomainValidationError, ResourceNotFoundError
from fraud_system.db.models import Transaction, TransactionType
from fraud_system.db.repositories import TransactionRepository

BASE_TIME = datetime(2026, 12, 20, 12, 0, 0, tzinfo=UTC)


def _make_tx(
    ext_id: str,
    *,
    name_orig: str = "C_ALICE",
    name_dest: str = "C_BOB",
    tx_type: TransactionType = TransactionType.TRANSFER,
    amount: str = "100.00",
    at: datetime = BASE_TIME,
    old_orig: str | None = "1000.00",
    new_orig: str | None = "900.00",
    old_dest: str | None = "200.00",
    new_dest: str | None = "300.00",
) -> Transaction:
    return Transaction(
        external_tx_id=ext_id,
        tx_type=tx_type.value,
        amount=Decimal(amount),
        currency="USD",
        name_orig=name_orig,
        old_balance_orig=Decimal(old_orig) if old_orig is not None else None,
        new_balance_orig=Decimal(new_orig) if new_orig is not None else None,
        name_dest=name_dest,
        old_balance_dest=Decimal(old_dest) if old_dest is not None else None,
        new_balance_dest=Decimal(new_dest) if new_dest is not None else None,
        timestamp=at,
    )


def test_account_history_direction_filters_and_counterparties(db_session: Session) -> None:
    repo = TransactionRepository(db_session)
    repo.create_many(
        [
            _make_tx("H-1", name_orig="C_ALICE", name_dest="C_BOB", amount="100.00", at=BASE_TIME),
            _make_tx(
                "H-2",
                name_orig="C_ALICE",
                name_dest="M_SHOP",
                tx_type=TransactionType.PAYMENT,
                amount="50.00",
                at=BASE_TIME + timedelta(minutes=10),
                old_dest="0.00",
                new_dest="0.00",
            ),
            _make_tx(
                "H-3",
                name_orig="C_CAROL",
                name_dest="C_ALICE",
                tx_type=TransactionType.CASH_IN,
                amount="300.00",
                at=BASE_TIME + timedelta(minutes=20),
            ),
        ]
    )

    all_items, total_all = repo.get_account_history("C_ALICE", direction="all")
    assert total_all == 3
    assert [t.external_tx_id for t in all_items] == ["H-3", "H-2", "H-1"]

    sent_items, total_sent = repo.get_account_history("C_ALICE", direction="sent")
    assert total_sent == 2
    assert all(t.name_orig == "C_ALICE" for t in sent_items)

    recv_items, total_recv = repo.get_account_history("C_ALICE", direction="received")
    assert total_recv == 1
    assert recv_items[0].external_tx_id == "H-3"

    assert repo.get_unique_counterparties("C_ALICE") == ["C_BOB", "C_CAROL", "M_SHOP"]
    assert repo.has_seen_counterparty("C_ALICE", "C_BOB") is True
    assert repo.has_seen_counterparty("C_ALICE", "C_BOB", before_time=BASE_TIME) is False
    assert (
        repo.has_seen_counterparty("C_ALICE", "C_BOB", before_time=BASE_TIME + timedelta(minutes=1))
        is True
    )

    with pytest.raises(DomainValidationError):
        repo.get_account_history("C_ALICE", direction="sideways")  # type: ignore[arg-type]


def test_account_summary_aggregates_and_empty_account(db_session: Session) -> None:
    repo = TransactionRepository(db_session)
    empty = repo.get_account_summary("C_NOBODY")
    assert empty.transaction_count == 0
    assert empty.total_sent == Decimal("0.00")
    assert empty.avg_amount is None
    assert empty.std_amount is None

    repo.create_many(
        [
            _make_tx("S-1", name_orig="C_ALICE", name_dest="C_BOB", amount="100.00", at=BASE_TIME),
            _make_tx(
                "S-2",
                name_orig="C_ALICE",
                name_dest="C_DAVE",
                tx_type=TransactionType.CASH_OUT,
                amount="200.00",
                at=BASE_TIME + timedelta(hours=1),
            ),
            _make_tx(
                "S-3",
                name_orig="C_CAROL",
                name_dest="C_ALICE",
                amount="300.00",
                at=BASE_TIME + timedelta(hours=2),
            ),
        ]
    )

    summary = repo.get_account_summary("C_ALICE")
    assert summary.transaction_count == 3
    assert summary.sent_count == 2
    assert summary.received_count == 1
    assert summary.total_sent == Decimal("300.00")
    assert summary.total_received == Decimal("300.00")
    assert summary.avg_amount == Decimal("200.00")
    assert summary.min_amount == Decimal("100.00")
    assert summary.max_amount == Decimal("300.00")
    assert summary.std_amount == Decimal("100.00")
    assert summary.unique_counterparties == 3
    assert summary.tx_type_breakdown == {"TRANSFER": 2, "CASH_OUT": 1}
    assert summary.first_seen_at == BASE_TIME
    assert summary.last_seen_at == BASE_TIME + timedelta(hours=2)


def test_velocity_metrics_and_inter_arrival_gaps(db_session: Session) -> None:
    repo = TransactionRepository(db_session)
    repo.create_many(
        [
            _make_tx("V-1", name_dest="C_R1", amount="100.00", at=BASE_TIME),
            _make_tx("V-2", name_dest="C_R2", amount="150.00", at=BASE_TIME + timedelta(minutes=5)),
            _make_tx(
                "V-3", name_dest="C_R1", amount="250.00", at=BASE_TIME + timedelta(minutes=15)
            ),
            # Outside 30m window ending at BASE_TIME + 20m
            _make_tx("V-OLD", name_dest="C_R9", amount="999.00", at=BASE_TIME - timedelta(hours=2)),
        ]
    )

    metrics = repo.get_velocity_metrics(
        "C_ALICE",
        reference_time=BASE_TIME + timedelta(minutes=20),
        window_minutes=30,
        direction="sent",
    )
    assert metrics.tx_count == 3
    assert metrics.sent_count == 3
    assert metrics.received_count == 0
    assert metrics.total_amount == Decimal("500.00")
    assert metrics.unique_recipients == 2
    assert metrics.tx_per_hour == 6.0
    assert metrics.min_gap_seconds == 300.0
    assert metrics.avg_gap_seconds == 450.0


def test_burst_detection_identifies_spike_and_no_baseline_burst(db_session: Session) -> None:
    repo = TransactionRepository(db_session)
    # Historical baseline: 2 small transactions in the prior 24h (avg = 2/24 = 0.0833 per hour)
    repo.create_many(
        [
            _make_tx("B-BASE-1", amount="50.00", at=BASE_TIME - timedelta(hours=10)),
            _make_tx("B-BASE-2", amount="50.00", at=BASE_TIME - timedelta(hours=5)),
            # Current burst: 4 large transactions in the last hour
            _make_tx("B-CUR-1", amount="500.00", at=BASE_TIME - timedelta(minutes=40)),
            _make_tx("B-CUR-2", amount="500.00", at=BASE_TIME - timedelta(minutes=25)),
            _make_tx("B-CUR-3", amount="500.00", at=BASE_TIME - timedelta(minutes=10)),
            _make_tx("B-CUR-4", amount="500.00", at=BASE_TIME - timedelta(minutes=2)),
        ]
    )

    result = repo.detect_velocity_burst(
        "C_ALICE",
        reference_time=BASE_TIME,
        window_minutes=60,
        baseline_window_hours=24,
        count_threshold=3,
        ratio_threshold=3.0,
    )
    assert result.is_burst is True
    assert result.current_count == 4
    assert result.baseline_count == 2
    assert result.velocity_ratio is not None and result.velocity_ratio > 40.0
    assert any("velocity_spike" in reason for reason in result.reasons)
    assert any("volume_spike" in reason for reason in result.reasons)

    # Fresh account with zero baseline and 3 rapid transfers
    repo.create_many(
        [
            _make_tx("NB-1", name_orig="C_NEW", at=BASE_TIME - timedelta(minutes=12)),
            _make_tx("NB-2", name_orig="C_NEW", at=BASE_TIME - timedelta(minutes=6)),
            _make_tx("NB-3", name_orig="C_NEW", at=BASE_TIME - timedelta(minutes=1)),
        ]
    )
    no_base = repo.detect_velocity_burst(
        "C_NEW",
        reference_time=BASE_TIME,
        window_minutes=60,
        baseline_window_hours=24,
        count_threshold=3,
    )
    assert no_base.is_burst is True
    assert no_base.baseline_count == 0
    assert no_base.velocity_ratio is None
    assert any("high_activity_no_baseline" in reason for reason in no_base.reasons)


def test_burst_detection_returns_false_for_normal_activity(db_session: Session) -> None:
    repo = TransactionRepository(db_session)
    repo.create(_make_tx("NORM-1", at=BASE_TIME - timedelta(minutes=10)))

    result = repo.detect_velocity_burst("C_ALICE", reference_time=BASE_TIME)
    assert result.is_burst is False
    assert result.reasons == ()


def test_repository_balance_anomaly_scan_and_missing_tx(db_session: Session) -> None:
    repo = TransactionRepository(db_session)
    repo.create_many(
        [
            _make_tx(
                "OK-1",
                old_orig="500.00",
                new_orig="400.00",
                old_dest="100.00",
                new_dest="200.00",
            ),
            _make_tx(
                "BAD-1",
                amount="400.00",
                old_orig="400.00",
                new_orig="0.00",
                old_dest="0.00",
                new_dest="0.00",
            ),
        ]
    )
    anomalies = repo.find_balance_anomalies()
    assert len(anomalies) == 1
    assert anomalies[0].external_tx_id == "BAD-1"

    with pytest.raises(ResourceNotFoundError):
        repo.analyze_transaction_balance_integrity("non-existent-id")

"""Unit tests for PaySim-aware balance integrity diagnostics."""

from datetime import UTC, datetime
from decimal import Decimal

import pytest

from fraud_system.db.analysis import analyze_balance_integrity
from fraud_system.db.models import Transaction, TransactionType


def _tx(
    *,
    tx_type: TransactionType = TransactionType.TRANSFER,
    amount: str = "100.00",
    name_orig: str = "C1000001",
    old_orig: str | None = "500.00",
    new_orig: str | None = "400.00",
    name_dest: str = "C2000001",
    old_dest: str | None = "200.00",
    new_dest: str | None = "300.00",
) -> Transaction:
    return Transaction(
        id="tx-test-id",
        external_tx_id="BAL-TEST-1",
        tx_type=tx_type.value,
        amount=Decimal(amount),
        currency="USD",
        name_orig=name_orig,
        old_balance_orig=Decimal(old_orig) if old_orig is not None else None,
        new_balance_orig=Decimal(new_orig) if new_orig is not None else None,
        name_dest=name_dest,
        old_balance_dest=Decimal(old_dest) if old_dest is not None else None,
        new_balance_dest=Decimal(new_dest) if new_dest is not None else None,
        timestamp=datetime(2026, 12, 20, 12, 0, tzinfo=UTC),
    )


def test_consistent_transfer_passes_all_checks() -> None:
    result = analyze_balance_integrity(_tx())
    assert result.is_consistent is True
    assert result.is_orig_consistent is True
    assert result.is_dest_consistent is True
    assert result.is_orig_drained is False
    assert result.is_dest_zero_balance_anomaly is False
    assert result.anomalies == ()


def test_merchant_payment_skips_dest_balance_check() -> None:
    tx = _tx(
        tx_type=TransactionType.PAYMENT,
        amount="124.50",
        old_orig="2500.00",
        new_orig="2375.50",
        name_dest="M9001002001",
        old_dest="0.00",
        new_dest="0.00",
    )
    result = analyze_balance_integrity(tx)
    assert result.dest_balances_present is False
    assert result.is_dest_consistent is None
    assert result.is_dest_zero_balance_anomaly is False
    assert result.is_consistent is True


def test_cash_in_uses_reversed_credit_debit_polarity() -> None:
    tx = _tx(
        tx_type=TransactionType.CASH_IN,
        amount="300.00",
        old_orig="100.00",
        new_orig="400.00",
        old_dest="1000.00",
        new_dest="700.00",
    )
    result = analyze_balance_integrity(tx)
    assert result.is_consistent is True
    assert result.expected_new_balance_orig == Decimal("400.00")
    assert result.expected_new_balance_dest == Decimal("700.00")


def test_detects_account_drain_and_zero_balance_mule_dest() -> None:
    tx = _tx(
        tx_type=TransactionType.TRANSFER,
        amount="181000.00",
        old_orig="181000.00",
        new_orig="0.00",
        old_dest="0.00",
        new_dest="0.00",
    )
    result = analyze_balance_integrity(tx)
    assert result.is_orig_consistent is True
    assert result.is_orig_drained is True
    assert result.is_dest_consistent is False
    assert result.is_dest_zero_balance_anomaly is True
    assert result.dest_discrepancy == Decimal("-181000.00")
    assert result.is_consistent is False
    assert any("origin_account_drained" in msg for msg in result.anomalies)
    assert any("dest_zero_balance_anomaly" in msg for msg in result.anomalies)


def test_detects_insufficient_balance_and_orig_mismatch() -> None:
    tx = _tx(
        tx_type=TransactionType.CASH_OUT,
        amount="900.00",
        old_orig="500.00",
        new_orig="0.00",
        old_dest="100.00",
        new_dest="1000.00",
    )
    result = analyze_balance_integrity(tx)
    assert result.is_insufficient_orig_balance is True
    assert result.is_orig_consistent is False
    assert result.orig_discrepancy == Decimal("400.00")
    assert result.is_consistent is False


def test_exact_drain_to_consistent_dest_keeps_ledger_consistent_with_drain_flag() -> None:
    tx = _tx(
        tx_type=TransactionType.TRANSFER,
        amount="500.00",
        old_orig="500.00",
        new_orig="0.00",
        old_dest="100.00",
        new_dest="600.00",
    )
    result = analyze_balance_integrity(tx)
    assert result.is_orig_drained is True
    assert result.is_consistent is True


def test_missing_balances_handled_gracefully() -> None:
    tx = _tx(old_orig=None, new_orig=None, old_dest=None, new_dest=None)
    result = analyze_balance_integrity(tx)
    assert result.orig_balances_present is False
    assert result.dest_balances_present is False
    assert result.is_consistent is True
    assert result.anomalies == ()


def test_tolerance_and_negative_tolerance_validation() -> None:
    tx = _tx(old_orig="500.00", new_orig="400.02")
    assert analyze_balance_integrity(tx, tolerance=Decimal("0.01")).is_orig_consistent is False
    assert analyze_balance_integrity(tx, tolerance=Decimal("0.05")).is_orig_consistent is True

    with pytest.raises(ValueError, match="non-negative"):
        analyze_balance_integrity(tx, tolerance=Decimal("-0.01"))

"""Deterministic balance-integrity diagnostics aligned with PaySim accounting semantics."""

from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal

from fraud_system.db.models import Transaction, TransactionType
from fraud_system.db.query_models import BalanceIntegrityResult

_ZERO = Decimal("0.00")
_QUANT = Decimal("0.01")


def _q(value: Decimal) -> Decimal:
    return value.quantize(_QUANT, rounding=ROUND_HALF_UP)


def analyze_balance_integrity(
    transaction: Transaction,
    *,
    tolerance: Decimal = Decimal("0.01"),
) -> BalanceIntegrityResult:
    """Check pre/post balance arithmetic and detect account-drain / ledger anomalies.

    PaySim accounting rules:
    - Sender (`name_orig`): debited on PAYMENT/TRANSFER/CASH_OUT/DEBIT; credited on CASH_IN.
    - Recipient (`name_dest`): credited on outgoing types; debited on CASH_IN.
    - Merchant recipients (`M...`) omit balance reporting in PaySim, so destination balance
      checks are skipped (`is_dest_consistent=None`) rather than producing false positives.
    """
    if tolerance < _ZERO:
        raise ValueError("tolerance must be non-negative.")

    tx_type = transaction.tx_type
    amount = _q(transaction.amount)
    is_cash_in = tx_type == TransactionType.CASH_IN.value
    is_merchant_dest = transaction.name_dest.upper().startswith("M")

    anomalies: list[str] = []

    orig_present = (
        transaction.old_balance_orig is not None and transaction.new_balance_orig is not None
    )
    dest_present = (
        transaction.old_balance_dest is not None
        and transaction.new_balance_dest is not None
        and not is_merchant_dest
    )

    expected_orig: Decimal | None = None
    actual_orig: Decimal | None = None
    orig_discrepancy: Decimal | None = None
    is_orig_consistent: bool | None = None
    is_orig_drained = False
    is_insufficient_orig = False

    if orig_present:
        assert transaction.old_balance_orig is not None
        assert transaction.new_balance_orig is not None
        old_orig = _q(transaction.old_balance_orig)
        actual_orig = _q(transaction.new_balance_orig)
        expected_orig = _q(old_orig + amount if is_cash_in else old_orig - amount)
        orig_discrepancy = _q(actual_orig - expected_orig)
        is_orig_consistent = abs(orig_discrepancy) <= tolerance

        if not is_cash_in and amount > old_orig:
            is_insufficient_orig = True
            anomalies.append(
                f"insufficient_orig_balance: amount {amount} exceeds old_balance_orig {old_orig}"
            )
        if not is_cash_in and old_orig > _ZERO and actual_orig == _ZERO:
            is_orig_drained = True
            anomalies.append("origin_account_drained: sender balance reduced to 0.00")
        if not is_orig_consistent:
            anomalies.append(
                f"orig_balance_mismatch: expected {expected_orig}, actual {actual_orig} "
                f"(diff {orig_discrepancy})"
            )

    expected_dest: Decimal | None = None
    actual_dest: Decimal | None = None
    dest_discrepancy: Decimal | None = None
    is_dest_consistent: bool | None = None
    is_dest_zero_anomaly = False

    if dest_present:
        assert transaction.old_balance_dest is not None
        assert transaction.new_balance_dest is not None
        old_dest = _q(transaction.old_balance_dest)
        actual_dest = _q(transaction.new_balance_dest)
        expected_dest = _q(old_dest - amount if is_cash_in else old_dest + amount)
        dest_discrepancy = _q(actual_dest - expected_dest)
        is_dest_consistent = abs(dest_discrepancy) <= tolerance

        if not is_cash_in and amount > _ZERO and old_dest == _ZERO and actual_dest == _ZERO:
            is_dest_zero_anomaly = True
            anomalies.append(
                "dest_zero_balance_anomaly: customer recipient balance remained 0.00 after credit"
            )
        if not is_dest_consistent:
            anomalies.append(
                f"dest_balance_mismatch: expected {expected_dest}, actual {actual_dest} "
                f"(diff {dest_discrepancy})"
            )

    is_consistent = (
        (is_orig_consistent is not False)
        and (is_dest_consistent is not False)
        and not is_insufficient_orig
        and not is_dest_zero_anomaly
    )

    return BalanceIntegrityResult(
        transaction_id=transaction.id,
        external_tx_id=transaction.external_tx_id,
        tx_type=tx_type,
        amount=amount,
        orig_balances_present=orig_present,
        dest_balances_present=dest_present,
        expected_new_balance_orig=expected_orig,
        actual_new_balance_orig=actual_orig,
        orig_discrepancy=orig_discrepancy,
        expected_new_balance_dest=expected_dest,
        actual_new_balance_dest=actual_dest,
        dest_discrepancy=dest_discrepancy,
        is_orig_consistent=is_orig_consistent,
        is_dest_consistent=is_dest_consistent,
        is_orig_drained=is_orig_drained,
        is_dest_zero_balance_anomaly=is_dest_zero_anomaly,
        is_insufficient_orig_balance=is_insufficient_orig,
        is_consistent=is_consistent,
        anomalies=tuple(anomalies),
    )

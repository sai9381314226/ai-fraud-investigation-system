"""Immutable typed result objects returned by Phase 2 analytical SQL queries."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal


@dataclass(frozen=True)
class AccountHistorySummary:
    """Aggregated transaction statistics for a single account over an optional time range."""

    account_id: str
    transaction_count: int
    sent_count: int
    received_count: int
    total_sent: Decimal
    total_received: Decimal
    avg_amount: Decimal | None
    min_amount: Decimal | None
    max_amount: Decimal | None
    std_amount: Decimal | None
    unique_counterparties: int
    tx_type_breakdown: dict[str, int]
    first_seen_at: datetime | None
    last_seen_at: datetime | None


@dataclass(frozen=True)
class VelocityMetrics:
    """Sliding-window transaction frequency, volume, and inter-arrival gap metrics."""

    account_id: str
    reference_time: datetime
    window_minutes: int
    window_start: datetime
    tx_count: int
    sent_count: int
    received_count: int
    total_amount: Decimal
    unique_recipients: int
    tx_per_hour: float
    avg_gap_seconds: float | None
    min_gap_seconds: float | None


@dataclass(frozen=True)
class BurstDetectionResult:
    """Comparison of recent window activity against a historical baseline window."""

    account_id: str
    reference_time: datetime
    window_minutes: int
    baseline_window_hours: int
    current_count: int
    current_total_amount: Decimal
    baseline_count: int
    baseline_avg_count_per_window: float
    baseline_avg_amount_per_window: Decimal
    velocity_ratio: float | None
    amount_ratio: float | None
    is_burst: bool
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class BalanceIntegrityResult:
    """Ledger consistency and balance-anomaly diagnostics for a single transaction."""

    transaction_id: str
    external_tx_id: str
    tx_type: str
    amount: Decimal
    orig_balances_present: bool
    dest_balances_present: bool
    expected_new_balance_orig: Decimal | None
    actual_new_balance_orig: Decimal | None
    orig_discrepancy: Decimal | None
    expected_new_balance_dest: Decimal | None
    actual_new_balance_dest: Decimal | None
    dest_discrepancy: Decimal | None
    is_orig_consistent: bool | None
    is_dest_consistent: bool | None
    is_orig_drained: bool
    is_dest_zero_balance_anomaly: bool
    is_insufficient_orig_balance: bool
    is_consistent: bool
    anomalies: tuple[str, ...]

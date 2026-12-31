"""Independently testable deterministic fraud rules using Phase 2 SQL evidence."""

from __future__ import annotations

from datetime import UTC
from decimal import Decimal

from fraud_system.db.models import EvidenceSeverity, TransactionType
from fraud_system.risk.models import RiskConfig, RuleEvaluationContext, RuleResult

_HIGH_RISK_TYPES = frozenset({TransactionType.TRANSFER.value, TransactionType.CASH_OUT.value})
_ZERO = Decimal("0.00")


def _severity_from_score(score: float, *, triggered: bool) -> str:
    if not triggered or score <= 0.0:
        return EvidenceSeverity.INFO.value
    if score >= 0.85:
        return EvidenceSeverity.CRITICAL.value
    if score >= 0.65:
        return EvidenceSeverity.HIGH.value
    if score >= 0.35:
        return EvidenceSeverity.MEDIUM.value
    return EvidenceSeverity.LOW.value


def _make_result(
    *,
    rule_name: str,
    category: str,
    score: float,
    weight: float,
    explanation: str,
    metrics: dict[str, object],
    triggered: bool | None = None,
) -> RuleResult:
    clamped = round(min(1.0, max(0.0, score)), 6)
    is_triggered = clamped > 0.0 if triggered is None else triggered
    contribution = round(clamped * weight, 6)
    return RuleResult(
        rule_name=rule_name,
        category=category,
        triggered=is_triggered,
        score=clamped,
        weight=weight,
        weighted_contribution=contribution,
        severity=_severity_from_score(clamped, triggered=is_triggered),
        explanation=explanation,
        metrics=metrics,
    )


def evaluate_velocity_rule(ctx: RuleEvaluationContext, config: RiskConfig) -> RuleResult:
    """Flag elevated outgoing transaction frequency within the configured sliding window."""
    vel = ctx.velocity
    threshold = config.velocity_tx_threshold
    score = 0.0
    reasons: list[str] = []

    if vel.tx_count >= threshold:
        # Scales from 0.65 at threshold up to 1.0 at >= 2x threshold.
        ratio = vel.tx_count / threshold
        score = min(1.0, 0.65 + 0.35 * min(1.0, ratio - 1.0))
        reasons.append(
            f"{vel.tx_count} outgoing transactions in {vel.window_minutes}m "
            f"(threshold={threshold})"
        )
    elif (
        vel.tx_count >= 2
        and vel.min_gap_seconds is not None
        and vel.min_gap_seconds <= 600.0
        and ctx.transaction.tx_type in _HIGH_RISK_TYPES
        and ctx.transaction.amount >= Decimal("1000.00")
    ):
        # Subtle split-transaction indicator (e.g., 2 transfers within 10 minutes).
        score = 0.40
        reasons.append(
            f"{vel.tx_count} high-risk transactions within "
            f"{int(vel.min_gap_seconds)}s gap ({vel.window_minutes}m window)"
        )

    if vel.unique_recipients >= 3 and vel.tx_count >= threshold:
        score = min(1.0, score + 0.10)
        reasons.append(f"spread across {vel.unique_recipients} distinct recipients")

    explanation = (
        "; ".join(reasons)
        if reasons
        else f"Normal velocity ({vel.tx_count} outgoing tx in {vel.window_minutes}m window)."
    )
    return _make_result(
        rule_name="suspicious_velocity",
        category="VELOCITY",
        score=score,
        weight=config.weight_velocity,
        explanation=explanation,
        metrics={
            "window_minutes": vel.window_minutes,
            "tx_count": vel.tx_count,
            "threshold": threshold,
            "unique_recipients": vel.unique_recipients,
            "tx_per_hour": vel.tx_per_hour,
            "min_gap_seconds": vel.min_gap_seconds,
            "total_amount": str(vel.total_amount),
        },
    )


def evaluate_burst_rule(ctx: RuleEvaluationContext, config: RiskConfig) -> RuleResult:
    """Flag sudden activity/volume spikes compared with the strictly preceding baseline."""
    burst = ctx.burst
    score = 0.0
    if burst.is_burst:
        if (
            burst.velocity_ratio is not None
            and burst.velocity_ratio >= config.burst_ratio_threshold
        ):
            intensity = min(1.0, (burst.velocity_ratio - config.burst_ratio_threshold) / 5.0)
            score = max(score, 0.75 + 0.25 * intensity)
        else:
            # First-time activity burst with zero baseline.
            score = max(score, 0.70)

        if burst.amount_ratio is not None and burst.amount_ratio >= config.burst_ratio_threshold:
            score = min(1.0, score + 0.15)

        explanation = "; ".join(burst.reasons)
    else:
        explanation = (
            f"No activity burst ({burst.current_count} tx vs "
            f"{burst.baseline_avg_count_per_window:.2f} avg per {burst.window_minutes}m)."
        )

    return _make_result(
        rule_name="burst_activity",
        category="BURST",
        score=score,
        weight=config.weight_burst_activity,
        explanation=explanation,
        metrics={
            "current_count": burst.current_count,
            "baseline_count": burst.baseline_count,
            "baseline_avg_count_per_window": burst.baseline_avg_count_per_window,
            "velocity_ratio": burst.velocity_ratio,
            "amount_ratio": burst.amount_ratio,
            "is_burst": burst.is_burst,
        },
    )


def evaluate_balance_mismatch_rule(ctx: RuleEvaluationContext, config: RiskConfig) -> RuleResult:
    """Flag ledger arithmetic discrepancies, insufficient funds, and zero-bal customer dest."""
    bal = ctx.balance_integrity
    score = 0.0
    reasons: list[str] = []

    if bal.is_orig_consistent is False:
        score = max(score, 0.85)
        reasons.append(f"sender balance discrepancy of {bal.orig_discrepancy}")
    if bal.is_insufficient_orig_balance:
        score = max(score, 0.90)
        reasons.append("transaction amount exceeds available sender balance")
    if bal.is_dest_zero_balance_anomaly:
        score = max(score, 0.95)
        reasons.append("non-merchant recipient balance stayed 0.00 after incoming credit")
    elif bal.is_dest_consistent is False:
        score = max(score, 0.75)
        reasons.append(f"recipient balance discrepancy of {bal.dest_discrepancy}")

    if bal.is_orig_consistent is False and bal.is_dest_consistent is False:
        score = 1.0

    explanation = (
        "Ledger integrity anomalies: " + "; ".join(reasons)
        if reasons
        else "Transaction balance arithmetic is consistent with PaySim accounting rules."
    )
    return _make_result(
        rule_name="balance_mismatch",
        category="BALANCE",
        score=score,
        weight=config.weight_balance_mismatch,
        explanation=explanation,
        metrics={
            "is_orig_consistent": bal.is_orig_consistent,
            "is_dest_consistent": bal.is_dest_consistent,
            "orig_discrepancy": str(bal.orig_discrepancy)
            if bal.orig_discrepancy is not None
            else None,
            "dest_discrepancy": str(bal.dest_discrepancy)
            if bal.dest_discrepancy is not None
            else None,
            "is_dest_zero_balance_anomaly": bal.is_dest_zero_balance_anomaly,
            "is_insufficient_orig_balance": bal.is_insufficient_orig_balance,
        },
    )


def evaluate_account_drain_rule(ctx: RuleEvaluationContext, config: RiskConfig) -> RuleResult:
    """Flag full or near-full depletion of the originating account balance."""
    tx = ctx.transaction
    bal = ctx.balance_integrity
    is_cash_in = tx.tx_type == TransactionType.CASH_IN.value
    drain_ratio: float | None = None
    score = 0.0
    explanation = "No significant account balance depletion detected."

    if not is_cash_in and tx.old_balance_orig is not None and tx.old_balance_orig > _ZERO:
        drain_ratio = round(float(tx.amount / tx.old_balance_orig), 4)
        if bal.is_orig_drained:
            score = 1.0 if tx.tx_type in _HIGH_RISK_TYPES else 0.70
            explanation = (
                f"Full account drain: {tx.tx_type} of {tx.amount} reduced sender balance "
                f"from {tx.old_balance_orig} to 0.00."
            )
        elif drain_ratio >= config.high_drain_ratio:
            frac = (drain_ratio - config.high_drain_ratio) / max(
                1e-6, 1.0 - config.high_drain_ratio
            )
            base = 0.65 if tx.tx_type in _HIGH_RISK_TYPES else 0.40
            score = min(0.90, base + 0.25 * min(1.0, max(0.0, frac)))
            explanation = (
                f"High account depletion: {drain_ratio * 100:.1f}% of sender balance "
                f"moved in a single {tx.tx_type}."
            )

    return _make_result(
        rule_name="account_drain",
        category="BALANCE",
        score=score,
        weight=config.weight_account_drain,
        explanation=explanation,
        metrics={
            "is_orig_drained": bal.is_orig_drained,
            "drain_ratio": drain_ratio,
            "high_drain_threshold": config.high_drain_ratio,
            "tx_type": tx.tx_type,
            "old_balance_orig": str(tx.old_balance_orig)
            if tx.old_balance_orig is not None
            else None,
            "new_balance_orig": str(tx.new_balance_orig)
            if tx.new_balance_orig is not None
            else None,
        },
    )


def evaluate_new_counterparty_rule(ctx: RuleEvaluationContext, config: RiskConfig) -> RuleResult:
    """Flag first-time or unusual recipient counterparties on meaningful outgoing amounts."""
    tx = ctx.transaction
    is_merchant = tx.name_dest.upper().startswith("M")
    score = 0.0
    reasons: list[str] = []

    if (
        not ctx.seen_counterparty
        and not is_merchant
        and tx.tx_type != TransactionType.CASH_IN.value
        and tx.amount >= config.new_counterparty_amount_threshold
    ):
        if tx.tx_type in _HIGH_RISK_TYPES:
            score = 0.70
            reasons.append(
                f"first-time customer recipient '{tx.name_dest}' for {tx.tx_type} of {tx.amount}"
            )
        else:
            score = 0.40
            reasons.append(f"first-time recipient '{tx.name_dest}' for {tx.tx_type} of {tx.amount}")

        # Elevate further if the sender has established history (unusual deviation)
        # or if the amount is far above historical average.
        summary = ctx.account_summary
        if summary.transaction_count >= 1:
            if summary.avg_amount is not None and summary.avg_amount > _ZERO:
                mult = float(tx.amount / summary.avg_amount)
                if mult >= 2.5:
                    score = min(1.0, score + 0.30)
                    reasons.append(f"amount is {mult:.1f}x sender's prior average")
            else:
                score = min(1.0, score + 0.10)
        elif tx.amount >= config.new_counterparty_amount_threshold * Decimal("5"):
            score = min(1.0, score + 0.30)
            reasons.append("no prior sender history and high initial transfer amount")

    if reasons:
        explanation = "Unusual counterparty: " + "; ".join(reasons)
    elif is_merchant:
        explanation = "Merchant recipient payment; new-counterparty risk suppressed."
    elif ctx.seen_counterparty:
        explanation = f"Counterparty '{tx.name_dest}' seen in sender's prior history."
    else:
        explanation = "Low-value or cash-in transaction to unseen counterparty."

    return _make_result(
        rule_name="new_or_unusual_counterparty",
        category="COUNTERPARTY",
        score=score,
        weight=config.weight_new_counterparty,
        explanation=explanation,
        metrics={
            "seen_counterparty": ctx.seen_counterparty,
            "is_dest_merchant": is_merchant,
            "prior_account_tx_count": ctx.account_summary.transaction_count,
            "prior_avg_amount": str(ctx.account_summary.avg_amount)
            if ctx.account_summary.avg_amount is not None
            else None,
            "amount_threshold": str(config.new_counterparty_amount_threshold),
        },
    )


def evaluate_late_night_high_value_rule(
    ctx: RuleEvaluationContext, config: RiskConfig
) -> RuleResult:
    """Flag high-value transactions executed during configured off-hours (UTC)."""
    tx = ctx.transaction
    ts_utc = tx.timestamp.replace(tzinfo=UTC) if tx.timestamp.tzinfo is None else tx.timestamp
    hour = ts_utc.astimezone(UTC).hour

    start_h = config.late_night_start_hour
    end_h = config.late_night_end_hour
    is_late_night = (hour >= start_h or hour < end_h) if start_h > end_h else (
        start_h <= hour < end_h
    )

    score = 0.0
    if is_late_night and tx.amount >= config.late_night_amount_threshold:
        amount_ratio = float(tx.amount / config.late_night_amount_threshold)
        score = min(1.0, 0.70 + 0.30 * min(1.0, (amount_ratio - 1.0) / 3.0))
        if tx.tx_type not in _HIGH_RISK_TYPES:
            score = round(score * 0.70, 6)
        explanation = (
            f"Late-night high-value {tx.tx_type}: {tx.amount} at {hour:02d}:00 UTC "
            f"(threshold={config.late_night_amount_threshold})."
        )
    elif is_late_night:
        explanation = f"Late-night activity at {hour:02d}:00 UTC below high-value threshold."
    else:
        explanation = f"Transaction occurred during standard hours ({hour:02d}:00 UTC)."

    return _make_result(
        rule_name="late_night_high_value",
        category="TEMPORAL",
        score=score,
        weight=config.weight_late_night_high_value,
        explanation=explanation,
        metrics={
            "hour_utc": hour,
            "is_late_night": is_late_night,
            "amount": str(tx.amount),
            "threshold": str(config.late_night_amount_threshold),
        },
    )


def evaluate_all_rules(ctx: RuleEvaluationContext, config: RiskConfig) -> list[RuleResult]:
    """Run all deterministic fraud rules in fixed order for reproducible explanations."""
    return [
        evaluate_velocity_rule(ctx, config),
        evaluate_burst_rule(ctx, config),
        evaluate_balance_mismatch_rule(ctx, config),
        evaluate_account_drain_rule(ctx, config),
        evaluate_new_counterparty_rule(ctx, config),
        evaluate_late_night_high_value_rule(ctx, config),
    ]


def compute_rule_score(
    rule_results: list[RuleResult] | tuple[RuleResult, ...],
) -> tuple[float, float, bool]:
    """Aggregate weighted rule contributions into a capped [0.0, 1.0] score.

    Returns `(normalized_rule_score, raw_weighted_sum, was_capped)`.
    """
    raw_sum = round(sum(rule.weighted_contribution for rule in rule_results), 6)
    was_capped = raw_sum > 1.0
    return (round(min(1.0, max(0.0, raw_sum)), 6), raw_sum, was_capped)

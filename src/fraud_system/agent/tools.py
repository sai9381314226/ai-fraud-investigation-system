"""Strictly read-only forensic SQL tools backed by Phase 2 repositories.

SAFETY INVARIANT: No tool in this module performs writes, inserts, updates,
deletes, balance mutations, or external transaction execution.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

from fraud_system.agent.models import AgentConfig, EvidenceItem, ToolOutput
from fraud_system.db.analysis import analyze_balance_integrity
from fraud_system.db.models import EvidenceSeverity, Transaction, TransactionType
from fraud_system.db.repositories import TransactionRepository

_HIGH_RISK_TYPES = frozenset({TransactionType.TRANSFER.value, TransactionType.CASH_OUT.value})
_ZERO = Decimal("0.00")


def _to_utc(dt: datetime) -> datetime:
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)


def _amounts_match(a: Decimal, b: Decimal, *, rel_tol: float = 0.05) -> bool:
    """Return True when two positive amounts are within `rel_tol` (default 5%) of each other."""
    if a <= _ZERO or b <= _ZERO:
        return False
    high = max(a, b)
    return float(abs(a - b) / high) <= rel_tol


def run_account_history_tool(
    transaction: Transaction,
    repo: TransactionRepository,
    config: AgentConfig,
) -> ToolOutput:
    """Inspect prior sender and recipient account history using read-only SQL aggregations."""
    del config
    tx_time = _to_utc(transaction.timestamp)
    prior_cutoff = tx_time - timedelta(microseconds=1)

    orig_summary = repo.get_account_summary(transaction.name_orig, end_time=prior_cutoff)
    dest_summary = repo.get_account_summary(transaction.name_dest, end_time=prior_cutoff)

    orig_history, _ = repo.get_account_history(
        transaction.name_orig, end_time=prior_cutoff, limit=5
    )
    dest_history, _ = repo.get_account_history(
        transaction.name_dest, end_time=prior_cutoff, limit=5
    )
    refs = tuple(
        dict.fromkeys([transaction.external_tx_id, *(t.external_tx_id for t in orig_history)])
    )

    findings: list[EvidenceItem] = []
    limitations: list[str] = []

    if orig_summary.transaction_count == 0:
        limitations.append(
            f"Sender account '{transaction.name_orig}' has no prior transaction history "
            "before this event."
        )
        findings.append(
            EvidenceItem(
                tool_name="account_history_tool",
                category="HISTORY",
                severity=EvidenceSeverity.MEDIUM,
                title="No prior sender account history",
                detail=(
                    f"Account '{transaction.name_orig}' has 0 recorded transactions prior to "
                    f"{tx_time.isoformat()}. Behavioral baselines cannot be established."
                ),
                metrics={"account_id": transaction.name_orig, "prior_tx_count": 0},
                evidence_refs=(transaction.external_tx_id,),
            )
        )
    else:
        ratio = (
            round(float(transaction.amount / orig_summary.avg_amount), 2)
            if orig_summary.avg_amount and orig_summary.avg_amount > _ZERO
            else None
        )
        severity = EvidenceSeverity.INFO
        title = "Sender historical baseline retrieved"
        if ratio is not None and ratio >= 5.0:
            severity = EvidenceSeverity.HIGH
            title = "Transaction amount far exceeds sender baseline"
        elif ratio is not None and ratio >= 2.5:
            severity = EvidenceSeverity.MEDIUM
            title = "Transaction amount elevated above sender baseline"

        findings.append(
            EvidenceItem(
                tool_name="account_history_tool",
                category="HISTORY",
                severity=severity,
                title=title,
                detail=(
                    f"Sender '{transaction.name_orig}' had {orig_summary.transaction_count} prior "
                    f"transactions (avg={orig_summary.avg_amount}, max={orig_summary.max_amount}, "
                    f"total_sent={orig_summary.total_sent}). Current amount={transaction.amount}"
                    + (f" ({ratio:.2f}x prior avg)." if ratio is not None else ".")
                ),
                metrics={
                    "account_id": transaction.name_orig,
                    "prior_tx_count": orig_summary.transaction_count,
                    "sent_count": orig_summary.sent_count,
                    "received_count": orig_summary.received_count,
                    "avg_amount": str(orig_summary.avg_amount)
                    if orig_summary.avg_amount is not None
                    else None,
                    "max_amount": str(orig_summary.max_amount)
                    if orig_summary.max_amount is not None
                    else None,
                    "amount_to_avg_ratio": ratio,
                    "tx_type_breakdown": orig_summary.tx_type_breakdown,
                },
                evidence_refs=refs,
            )
        )

    if dest_summary.transaction_count == 0 and not transaction.name_dest.upper().startswith("M"):
        limitations.append(
            f"Recipient account '{transaction.name_dest}' has no prior transaction history "
            "before this event."
        )
        findings.append(
            EvidenceItem(
                tool_name="account_history_tool",
                category="HISTORY",
                severity=EvidenceSeverity.LOW,
                title="Recipient account has no prior history",
                detail=(
                    f"Customer recipient '{transaction.name_dest}' has 0 recorded transactions "
                    f"prior to {tx_time.isoformat()}."
                ),
                metrics={"account_id": transaction.name_dest, "prior_tx_count": 0},
                evidence_refs=(transaction.external_tx_id,),
            )
        )

    return ToolOutput(
        tool_name="account_history_tool",
        category="HISTORY",
        findings=tuple(findings),
        summary_metrics={
            "orig_prior_tx_count": orig_summary.transaction_count,
            "dest_prior_tx_count": dest_summary.transaction_count,
            "orig_avg_amount": str(orig_summary.avg_amount)
            if orig_summary.avg_amount is not None
            else None,
            "orig_max_amount": str(orig_summary.max_amount)
            if orig_summary.max_amount is not None
            else None,
        },
        limitations=tuple(limitations),
        referenced_tx_ids=tuple(
            dict.fromkeys(
                [
                    *(t.external_tx_id for t in orig_history),
                    *(t.external_tx_id for t in dest_history),
                ]
            )
        ),
    )


def run_velocity_burst_tool(
    transaction: Transaction,
    repo: TransactionRepository,
    config: AgentConfig,
) -> ToolOutput:
    """Measure sliding-window transaction velocity and compare against prior baseline."""
    tx_time = _to_utc(transaction.timestamp)
    window_txs = repo.get_transactions_in_window(
        transaction.name_orig,
        reference_time=tx_time,
        window_minutes=config.velocity_window_minutes,
        direction="sent",
    )
    velocity = repo.get_velocity_metrics(
        transaction.name_orig,
        reference_time=tx_time,
        window_minutes=config.velocity_window_minutes,
        direction="sent",
    )
    burst = repo.detect_velocity_burst(
        transaction.name_orig,
        reference_time=tx_time,
        window_minutes=config.velocity_window_minutes,
        baseline_window_hours=config.burst_baseline_hours,
        count_threshold=config.burst_count_threshold,
        ratio_threshold=config.burst_ratio_threshold,
        direction="sent",
    )
    refs = tuple(
        dict.fromkeys([transaction.external_tx_id, *(t.external_tx_id for t in window_txs)])
    )
    findings: list[EvidenceItem] = []

    if burst.is_burst:
        findings.append(
            EvidenceItem(
                tool_name="velocity_burst_tool",
                category="VELOCITY",
                severity=EvidenceSeverity.HIGH,
                title="Activity burst detected above baseline",
                detail="; ".join(burst.reasons),
                metrics={
                    "window_minutes": burst.window_minutes,
                    "baseline_hours": burst.baseline_window_hours,
                    "current_count": burst.current_count,
                    "current_total_amount": str(burst.current_total_amount),
                    "baseline_count": burst.baseline_count,
                    "baseline_avg_count_per_window": burst.baseline_avg_count_per_window,
                    "velocity_ratio": burst.velocity_ratio,
                    "amount_ratio": burst.amount_ratio,
                },
                evidence_refs=refs,
            )
        )
    elif velocity.tx_count >= config.velocity_tx_threshold:
        findings.append(
            EvidenceItem(
                tool_name="velocity_burst_tool",
                category="VELOCITY",
                severity=EvidenceSeverity.MEDIUM,
                title="Elevated outgoing transaction velocity",
                detail=(
                    f"Sender initiated {velocity.tx_count} outgoing transactions totaling "
                    f"{velocity.total_amount} across {velocity.unique_recipients} recipients "
                    f"in {velocity.window_minutes}m."
                ),
                metrics={
                    "tx_count": velocity.tx_count,
                    "total_amount": str(velocity.total_amount),
                    "unique_recipients": velocity.unique_recipients,
                    "min_gap_seconds": velocity.min_gap_seconds,
                    "tx_per_hour": velocity.tx_per_hour,
                },
                evidence_refs=refs,
            )
        )
    elif (
        velocity.tx_count >= 2
        and velocity.min_gap_seconds is not None
        and velocity.min_gap_seconds <= 600.0
    ):
        findings.append(
            EvidenceItem(
                tool_name="velocity_burst_tool",
                category="VELOCITY",
                severity=EvidenceSeverity.MEDIUM,
                title="Rapid consecutive outgoing transactions",
                detail=(
                    f"Sender executed {velocity.tx_count} outgoing transactions within "
                    f"{velocity.window_minutes}m with minimum gap {int(velocity.min_gap_seconds)}s "
                    f"(total={velocity.total_amount}, recipients={velocity.unique_recipients})."
                ),
                metrics={
                    "tx_count": velocity.tx_count,
                    "total_amount": str(velocity.total_amount),
                    "unique_recipients": velocity.unique_recipients,
                    "min_gap_seconds": velocity.min_gap_seconds,
                    "avg_gap_seconds": velocity.avg_gap_seconds,
                },
                evidence_refs=refs,
            )
        )
    else:
        findings.append(
            EvidenceItem(
                tool_name="velocity_burst_tool",
                category="VELOCITY",
                severity=EvidenceSeverity.INFO,
                title="Normal sender velocity",
                detail=(
                    f"Observed {velocity.tx_count} outgoing transaction(s) in "
                    f"{velocity.window_minutes}m window (no burst vs prior "
                    f"{burst.baseline_window_hours}h baseline)."
                ),
                metrics={
                    "tx_count": velocity.tx_count,
                    "baseline_count": burst.baseline_count,
                    "tx_per_hour": velocity.tx_per_hour,
                },
                evidence_refs=refs,
            )
        )

    return ToolOutput(
        tool_name="velocity_burst_tool",
        category="VELOCITY",
        findings=tuple(findings),
        summary_metrics={
            "window_tx_count": velocity.tx_count,
            "unique_recipients": velocity.unique_recipients,
            "min_gap_seconds": velocity.min_gap_seconds,
            "is_burst": burst.is_burst,
            "velocity_ratio": burst.velocity_ratio,
        },
        referenced_tx_ids=tuple(t.external_tx_id for t in window_txs),
    )


def run_balance_integrity_tool(
    transaction: Transaction,
    repo: TransactionRepository,
    config: AgentConfig,
) -> ToolOutput:
    """Verify PaySim-aware pre/post balance arithmetic and ledger anomalies."""
    del repo
    result = analyze_balance_integrity(transaction, tolerance=config.balance_tolerance)
    findings: list[EvidenceItem] = []
    limitations: list[str] = []

    if not result.orig_balances_present:
        limitations.append("Sender pre/post balances are missing; origin ledger check skipped.")
    if transaction.name_dest.upper().startswith("M"):
        limitations.append(
            "Destination is a merchant ('M...') account; PaySim omits merchant balance reporting."
        )
    elif not result.dest_balances_present:
        limitations.append(
            "Recipient pre/post balances are missing; destination ledger check skipped."
        )

    if result.is_dest_zero_balance_anomaly:
        findings.append(
            EvidenceItem(
                tool_name="balance_integrity_tool",
                category="BALANCE",
                severity=EvidenceSeverity.CRITICAL,
                title="Recipient zero-balance discrepancy anomaly",
                detail=(
                    f"Non-merchant recipient '{transaction.name_dest}' remained at 0.00 after "
                    f"{transaction.tx_type} of {transaction.amount} "
                    f"(expected {result.expected_new_balance_dest}, "
                    f"diff={result.dest_discrepancy})."
                ),
                metrics={
                    "expected_new_balance_dest": str(result.expected_new_balance_dest),
                    "actual_new_balance_dest": str(result.actual_new_balance_dest),
                    "dest_discrepancy": str(result.dest_discrepancy),
                },
                evidence_refs=(transaction.external_tx_id,),
            )
        )
    elif result.is_dest_consistent is False:
        findings.append(
            EvidenceItem(
                tool_name="balance_integrity_tool",
                category="BALANCE",
                severity=EvidenceSeverity.HIGH,
                title="Recipient ledger balance mismatch",
                detail=(
                    f"Recipient balance mismatch for '{transaction.name_dest}': expected "
                    f"{result.expected_new_balance_dest}, actual {result.actual_new_balance_dest} "
                    f"(diff={result.dest_discrepancy})."
                ),
                metrics={
                    "expected_new_balance_dest": str(result.expected_new_balance_dest),
                    "actual_new_balance_dest": str(result.actual_new_balance_dest),
                    "dest_discrepancy": str(result.dest_discrepancy),
                },
                evidence_refs=(transaction.external_tx_id,),
            )
        )

    if result.is_insufficient_orig_balance:
        findings.append(
            EvidenceItem(
                tool_name="balance_integrity_tool",
                category="BALANCE",
                severity=EvidenceSeverity.CRITICAL,
                title="Transaction exceeds available sender balance",
                detail=(
                    f"Amount {transaction.amount} exceeds sender old_balance_orig "
                    f"{transaction.old_balance_orig}."
                ),
                metrics={
                    "amount": str(transaction.amount),
                    "old_balance_orig": str(transaction.old_balance_orig),
                },
                evidence_refs=(transaction.external_tx_id,),
            )
        )
    if result.is_orig_consistent is False:
        findings.append(
            EvidenceItem(
                tool_name="balance_integrity_tool",
                category="BALANCE",
                severity=EvidenceSeverity.HIGH,
                title="Sender ledger balance mismatch",
                detail=(
                    f"Sender balance mismatch for '{transaction.name_orig}': expected "
                    f"{result.expected_new_balance_orig}, actual {result.actual_new_balance_orig} "
                    f"(diff={result.orig_discrepancy})."
                ),
                metrics={
                    "expected_new_balance_orig": str(result.expected_new_balance_orig),
                    "actual_new_balance_orig": str(result.actual_new_balance_orig),
                    "orig_discrepancy": str(result.orig_discrepancy),
                },
                evidence_refs=(transaction.external_tx_id,),
            )
        )

    if not findings:
        findings.append(
            EvidenceItem(
                tool_name="balance_integrity_tool",
                category="BALANCE",
                severity=EvidenceSeverity.INFO,
                title="Balance arithmetic consistent",
                detail="All available pre/post balances satisfy PaySim accounting checks.",
                metrics={
                    "is_orig_consistent": result.is_orig_consistent,
                    "is_dest_consistent": result.is_dest_consistent,
                },
                evidence_refs=(transaction.external_tx_id,),
            )
        )

    return ToolOutput(
        tool_name="balance_integrity_tool",
        category="BALANCE",
        findings=tuple(findings),
        summary_metrics={
            "is_consistent": result.is_consistent,
            "is_orig_consistent": result.is_orig_consistent,
            "is_dest_consistent": result.is_dest_consistent,
            "is_dest_zero_balance_anomaly": result.is_dest_zero_balance_anomaly,
            "is_insufficient_orig_balance": result.is_insufficient_orig_balance,
            "orig_discrepancy": str(result.orig_discrepancy)
            if result.orig_discrepancy is not None
            else None,
            "dest_discrepancy": str(result.dest_discrepancy)
            if result.dest_discrepancy is not None
            else None,
        },
        limitations=tuple(limitations),
    )


def run_counterparty_relationship_tool(
    transaction: Transaction,
    repo: TransactionRepository,
    config: AgentConfig,
) -> ToolOutput:
    """Analyze sender-recipient familiarity and recipient fan-in/fan-out hub indicators."""
    tx_time = _to_utc(transaction.timestamp)
    prior_cutoff = tx_time - timedelta(microseconds=1)
    is_merchant = transaction.name_dest.upper().startswith("M")
    seen_before = repo.has_seen_counterparty(
        transaction.name_orig, transaction.name_dest, before_time=tx_time
    )

    lookback_start = tx_time - timedelta(hours=config.sequence_lookback_hours)
    dest_fan_in_senders = repo.get_unique_counterparties(
        transaction.name_dest, direction="received", start_time=lookback_start, end_time=tx_time
    )
    dest_fan_out_recipients = repo.get_unique_counterparties(
        transaction.name_dest,
        direction="sent",
        start_time=lookback_start,
        end_time=tx_time + timedelta(hours=config.sequence_lookahead_hours),
    )
    orig_prior_counterparties = repo.get_unique_counterparties(
        transaction.name_orig, direction="sent", end_time=prior_cutoff
    )

    findings: list[EvidenceItem] = []
    if (
        not seen_before
        and not is_merchant
        and transaction.tx_type != TransactionType.CASH_IN.value
        and transaction.amount >= config.new_counterparty_amount_threshold
    ):
        severity = (
            EvidenceSeverity.HIGH
            if transaction.tx_type in _HIGH_RISK_TYPES
            and transaction.amount >= config.new_counterparty_amount_threshold * Decimal("5")
            else EvidenceSeverity.MEDIUM
        )
        findings.append(
            EvidenceItem(
                tool_name="counterparty_relationship_tool",
                category="COUNTERPARTY",
                severity=severity,
                title="First-time customer counterparty",
                detail=(
                    f"No prior transfer from '{transaction.name_orig}' to customer account "
                    f"'{transaction.name_dest}' before {tx_time.isoformat()}. "
                    f"Amount={transaction.amount} ({transaction.tx_type})."
                ),
                metrics={
                    "seen_before": False,
                    "is_dest_merchant": False,
                    "orig_prior_recipients": len(orig_prior_counterparties),
                    "amount": str(transaction.amount),
                },
                evidence_refs=(transaction.external_tx_id,),
            )
        )
    else:
        findings.append(
            EvidenceItem(
                tool_name="counterparty_relationship_tool",
                category="COUNTERPARTY",
                severity=EvidenceSeverity.INFO,
                title="Known or low-risk counterparty relationship",
                detail=(
                    f"Merchant={is_merchant}, previously_seen={seen_before}, "
                    f"orig_prior_recipients={len(orig_prior_counterparties)}."
                ),
                metrics={
                    "seen_before": seen_before,
                    "is_dest_merchant": is_merchant,
                    "orig_prior_recipients": len(orig_prior_counterparties),
                },
                evidence_refs=(transaction.external_tx_id,),
            )
        )

    if not is_merchant and (len(dest_fan_in_senders) >= 3 or len(dest_fan_out_recipients) >= 2):
        findings.append(
            EvidenceItem(
                tool_name="counterparty_relationship_tool",
                category="COUNTERPARTY",
                severity=EvidenceSeverity.HIGH,
                title="Destination fan-in / fan-out hub activity",
                detail=(
                    f"Recipient '{transaction.name_dest}' received from "
                    f"{len(dest_fan_in_senders)} distinct senders and forwarded to "
                    f"{len(dest_fan_out_recipients)} distinct recipients in window."
                ),
                metrics={
                    "dest_fan_in_senders": len(dest_fan_in_senders),
                    "dest_fan_out_recipients": len(dest_fan_out_recipients),
                },
                evidence_refs=(transaction.external_tx_id,),
            )
        )

    return ToolOutput(
        tool_name="counterparty_relationship_tool",
        category="COUNTERPARTY",
        findings=tuple(findings),
        summary_metrics={
            "seen_before": seen_before,
            "is_dest_merchant": is_merchant,
            "dest_fan_in_senders": len(dest_fan_in_senders),
            "dest_fan_out_recipients": len(dest_fan_out_recipients),
        },
    )


def run_account_drain_tool(
    transaction: Transaction,
    repo: TransactionRepository,
    config: AgentConfig,
) -> ToolOutput:
    """Detect full or near-full sender balance depletion and prior rapid funding."""
    tx_time = _to_utc(transaction.timestamp)
    bal = analyze_balance_integrity(transaction, tolerance=config.balance_tolerance)
    limitations: list[str] = []
    findings: list[EvidenceItem] = []

    is_cash_in = transaction.tx_type == TransactionType.CASH_IN.value
    drain_ratio: float | None = None
    rapid_funded = False
    refs: list[str] = [transaction.external_tx_id]

    if is_cash_in:
        findings.append(
            EvidenceItem(
                tool_name="account_drain_tool",
                category="DRAIN",
                severity=EvidenceSeverity.INFO,
                title="Cash-in transaction does not deplete sender",
                detail="Account drain check skipped for CASH_IN credit polarity.",
                metrics={"drain_ratio": None, "is_orig_drained": False},
                evidence_refs=(transaction.external_tx_id,),
            )
        )
    elif transaction.old_balance_orig is None or transaction.old_balance_orig <= _ZERO:
        limitations.append(
            "Sender pre-transaction balance unavailable or zero; drain ratio skipped."
        )
    else:
        drain_ratio = round(float(transaction.amount / transaction.old_balance_orig), 4)
        # Check whether sender was rapidly funded right before draining.
        inflows, _ = repo.get_account_history(
            transaction.name_orig,
            direction="received",
            start_time=tx_time - timedelta(hours=config.sequence_lookback_hours),
            end_time=tx_time - timedelta(microseconds=1),
            limit=5,
        )
        matching_inflow = next(
            (tx for tx in inflows if _amounts_match(tx.amount, transaction.amount)),
            None,
        )
        if matching_inflow is not None:
            rapid_funded = True
            refs.append(matching_inflow.external_tx_id)

        if bal.is_orig_drained:
            severity = (
                EvidenceSeverity.CRITICAL
                if transaction.tx_type in _HIGH_RISK_TYPES
                else EvidenceSeverity.MEDIUM
            )
            detail = (
                f"Full depletion: {transaction.tx_type} of {transaction.amount} reduced "
                f"'{transaction.name_orig}' from {transaction.old_balance_orig} to 0.00."
            )
            if rapid_funded and matching_inflow is not None:
                gap_s = int((tx_time - _to_utc(matching_inflow.timestamp)).total_seconds())
                detail += (
                    f" Preceded {gap_s}s earlier by matching inflow "
                    f"{matching_inflow.external_tx_id} ({matching_inflow.amount})."
                )
            findings.append(
                EvidenceItem(
                    tool_name="account_drain_tool",
                    category="DRAIN",
                    severity=severity,
                    title="Full origin account drain detected",
                    detail=detail,
                    metrics={
                        "drain_ratio": drain_ratio,
                        "is_orig_drained": True,
                        "rapid_funded": rapid_funded,
                        "old_balance_orig": str(transaction.old_balance_orig),
                        "new_balance_orig": str(transaction.new_balance_orig),
                    },
                    evidence_refs=tuple(dict.fromkeys(refs)),
                )
            )
        elif drain_ratio >= config.high_drain_ratio:
            findings.append(
                EvidenceItem(
                    tool_name="account_drain_tool",
                    category="DRAIN",
                    severity=EvidenceSeverity.HIGH,
                    title="High balance depletion ratio",
                    detail=(
                        f"{drain_ratio * 100:.1f}% of sender balance moved in single "
                        f"{transaction.tx_type} ({transaction.amount} of "
                        f"{transaction.old_balance_orig})."
                    ),
                    metrics={
                        "drain_ratio": drain_ratio,
                        "is_orig_drained": False,
                        "rapid_funded": rapid_funded,
                        "threshold": config.high_drain_ratio,
                    },
                    evidence_refs=tuple(dict.fromkeys(refs)),
                )
            )
        else:
            findings.append(
                EvidenceItem(
                    tool_name="account_drain_tool",
                    category="DRAIN",
                    severity=EvidenceSeverity.INFO,
                    title="No significant balance depletion",
                    detail=f"Sender moved {drain_ratio * 100:.1f}% of available balance.",
                    metrics={"drain_ratio": drain_ratio, "is_orig_drained": False},
                    evidence_refs=(transaction.external_tx_id,),
                )
            )

    return ToolOutput(
        tool_name="account_drain_tool",
        category="DRAIN",
        findings=tuple(findings),
        summary_metrics={
            "is_orig_drained": bal.is_orig_drained,
            "drain_ratio": drain_ratio,
            "rapid_funded": rapid_funded,
        },
        limitations=tuple(limitations),
        referenced_tx_ids=tuple(r for r in refs if r != transaction.external_tx_id),
    )


def run_transaction_sequence_tool(
    transaction: Transaction,
    repo: TransactionRepository,
    config: AgentConfig,
) -> ToolOutput:
    """Identify SQL-grounded upstream inflows, downstream cash-outs, and split sequences."""
    tx_time = _to_utc(transaction.timestamp)
    lookback_start = tx_time - timedelta(hours=config.sequence_lookback_hours)
    lookahead_end = tx_time + timedelta(hours=config.sequence_lookahead_hours)

    findings: list[EvidenceItem] = []
    linked_ids: list[str] = []

    # 1. Upstream inflow -> target (sender acting as pass-through / cash-out node).
    upstream, _ = repo.get_account_history(
        transaction.name_orig,
        direction="received",
        start_time=lookback_start,
        end_time=tx_time - timedelta(microseconds=1),
        limit=10,
    )
    matched_upstream = [
        tx for tx in upstream if _amounts_match(tx.amount, transaction.amount, rel_tol=0.05)
    ]
    if matched_upstream:
        inflow = matched_upstream[0]
        gap_seconds = int((tx_time - _to_utc(inflow.timestamp)).total_seconds())
        linked_ids.append(inflow.external_tx_id)
        is_cashout_chain = (
            inflow.tx_type == TransactionType.TRANSFER.value
            and transaction.tx_type == TransactionType.CASH_OUT.value
        )
        findings.append(
            EvidenceItem(
                tool_name="transaction_sequence_tool",
                category="SEQUENCE",
                severity=EvidenceSeverity.CRITICAL if is_cashout_chain else EvidenceSeverity.HIGH,
                title=(
                    "Pass-through transfer-to-cash-out sequence"
                    if is_cashout_chain
                    else "Rapid inflow-to-outflow sequence"
                ),
                detail=(
                    f"Sender '{transaction.name_orig}' received {inflow.amount} "
                    f"({inflow.tx_type} {inflow.external_tx_id}) from '{inflow.name_orig}' "
                    f"{gap_seconds}s before executing {transaction.tx_type} {transaction.amount}."
                ),
                metrics={
                    "pattern": "upstream_passthrough",
                    "linked_external_tx_id": inflow.external_tx_id,
                    "linked_type": inflow.tx_type,
                    "linked_amount": str(inflow.amount),
                    "gap_seconds": gap_seconds,
                    "is_transfer_to_cashout": is_cashout_chain,
                },
                evidence_refs=(inflow.external_tx_id, transaction.external_tx_id),
            )
        )

    # 2. Target -> downstream outflow (recipient rapidly forwarding/cashing out funds).
    downstream, _ = repo.get_account_history(
        transaction.name_dest,
        direction="sent",
        start_time=tx_time + timedelta(microseconds=1),
        end_time=lookahead_end,
        limit=10,
    )
    matched_downstream = [
        tx for tx in downstream if _amounts_match(tx.amount, transaction.amount, rel_tol=0.05)
    ]
    if matched_downstream:
        outflow = sorted(matched_downstream, key=lambda t: _to_utc(t.timestamp))[0]
        gap_seconds = int((_to_utc(outflow.timestamp) - tx_time).total_seconds())
        linked_ids.append(outflow.external_tx_id)
        is_cashout_chain = (
            transaction.tx_type == TransactionType.TRANSFER.value
            and outflow.tx_type == TransactionType.CASH_OUT.value
        )
        findings.append(
            EvidenceItem(
                tool_name="transaction_sequence_tool",
                category="SEQUENCE",
                severity=EvidenceSeverity.CRITICAL if is_cashout_chain else EvidenceSeverity.HIGH,
                title=(
                    "Downstream transfer-to-cash-out chain detected"
                    if is_cashout_chain
                    else "Rapid downstream forwarding sequence"
                ),
                detail=(
                    f"Recipient '{transaction.name_dest}' executed {outflow.tx_type} of "
                    f"{outflow.amount} ({outflow.external_tx_id}) to '{outflow.name_dest}' "
                    f"{gap_seconds}s after receiving {transaction.external_tx_id}."
                ),
                metrics={
                    "pattern": "downstream_forwarding",
                    "linked_external_tx_id": outflow.external_tx_id,
                    "linked_type": outflow.tx_type,
                    "linked_amount": str(outflow.amount),
                    "gap_seconds": gap_seconds,
                    "is_transfer_to_cashout": is_cashout_chain,
                },
                evidence_refs=(transaction.external_tx_id, outflow.external_tx_id),
            )
        )

    # 3. Same-sender split / structuring cluster inside velocity window.
    window_txs = repo.get_transactions_in_window(
        transaction.name_orig,
        reference_time=tx_time + timedelta(minutes=config.velocity_window_minutes),
        window_minutes=config.velocity_window_minutes * 2,
        direction="sent",
    )
    high_risk_cluster = [
        tx
        for tx in window_txs
        if tx.tx_type in _HIGH_RISK_TYPES
        and config.structuring_amount_min <= tx.amount < config.structuring_reporting_threshold
    ]
    structuring_detected = len(high_risk_cluster) >= 2
    if structuring_detected:
        cluster_refs = tuple(tx.external_tx_id for tx in high_risk_cluster)
        cluster_total = sum((tx.amount for tx in high_risk_cluster), _ZERO)
        linked_ids.extend(r for r in cluster_refs if r != transaction.external_tx_id)
        findings.append(
            EvidenceItem(
                tool_name="transaction_sequence_tool",
                category="SEQUENCE",
                severity=EvidenceSeverity.HIGH,
                title="Possible structuring / split-transfer cluster",
                detail=(
                    f"Sender '{transaction.name_orig}' initiated {len(high_risk_cluster)} "
                    f"high-risk transactions just below {config.structuring_reporting_threshold} "
                    f"(combined total={cluster_total}): {', '.join(cluster_refs)}."
                ),
                metrics={
                    "pattern": "structuring_cluster",
                    "cluster_count": len(high_risk_cluster),
                    "cluster_total": str(cluster_total),
                    "reporting_threshold": str(config.structuring_reporting_threshold),
                },
                evidence_refs=cluster_refs,
            )
        )

    if not findings:
        findings.append(
            EvidenceItem(
                tool_name="transaction_sequence_tool",
                category="SEQUENCE",
                severity=EvidenceSeverity.INFO,
                title="No linked suspicious transaction sequence",
                detail=(
                    f"No matching pass-through, cash-out chain, or sub-threshold split cluster "
                    f"found in SQL within -{config.sequence_lookback_hours}h / "
                    f"+{config.sequence_lookahead_hours}h."
                ),
                metrics={"linked_count": 0},
                evidence_refs=(transaction.external_tx_id,),
            )
        )

    summary_metrics: dict[str, Any] = {
        "upstream_passthrough_found": bool(matched_upstream),
        "downstream_forwarding_found": bool(matched_downstream),
        "structuring_detected": structuring_detected,
        "linked_tx_count": len(set(linked_ids)),
    }
    return ToolOutput(
        tool_name="transaction_sequence_tool",
        category="SEQUENCE",
        findings=tuple(findings),
        summary_metrics=summary_metrics,
        referenced_tx_ids=tuple(dict.fromkeys(linked_ids)),
    )


def run_all_forensic_tools(
    transaction: Transaction,
    repo: TransactionRepository,
    config: AgentConfig,
) -> list[ToolOutput]:
    """Execute all 6 read-only forensic SQL tools in deterministic order."""
    return [
        run_account_history_tool(transaction, repo, config),
        run_velocity_burst_tool(transaction, repo, config),
        run_balance_integrity_tool(transaction, repo, config),
        run_counterparty_relationship_tool(transaction, repo, config),
        run_account_drain_tool(transaction, repo, config),
        run_transaction_sequence_tool(transaction, repo, config),
    ]

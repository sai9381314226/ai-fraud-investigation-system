"""Evidence-grounded fraud typology matcher.

Every matched typology MUST cite concrete tool outputs and SQL/ML evidence refs.
"""

from __future__ import annotations

from fraud_system.agent.models import ToolOutput, TypologyMatch
from fraud_system.db.models import EvidenceSeverity, RiskAssessment, Transaction, TransactionType

_HIGH_RISK_TYPES = frozenset({TransactionType.TRANSFER.value, TransactionType.CASH_OUT.value})


def _by_tool(tool_outputs: list[ToolOutput]) -> dict[str, ToolOutput]:
    return {output.tool_name: output for output in tool_outputs}


def _collect_refs(outputs: list[ToolOutput], subject_ref: str) -> tuple[str, ...]:
    refs: list[str] = [subject_ref]
    for output in outputs:
        for finding in output.findings:
            refs.extend(finding.evidence_refs)
    return tuple(dict.fromkeys(refs))


def match_typologies(
    *,
    transaction: Transaction,
    risk_assessment: RiskAssessment | None,
    tool_outputs: list[ToolOutput],
) -> tuple[TypologyMatch, ...]:
    """Evaluate 5 canonical fraud typologies strictly from collected tool & ML evidence."""
    tools = _by_tool(tool_outputs)
    history = tools.get("account_history_tool")
    velocity = tools.get("velocity_burst_tool")
    balance = tools.get("balance_integrity_tool")
    counterparty = tools.get("counterparty_relationship_tool")
    drain = tools.get("account_drain_tool")
    sequence = tools.get("transaction_sequence_tool")

    matches: list[TypologyMatch] = []
    subject_ref = transaction.external_tx_id

    is_high_risk_tx = transaction.tx_type in _HIGH_RISK_TYPES
    is_drained = bool(drain and drain.summary_metrics.get("is_orig_drained"))
    drain_ratio = drain.summary_metrics.get("drain_ratio") if drain else None
    high_drain = drain_ratio is not None and float(drain_ratio) >= 0.85
    zero_dest = bool(balance and balance.summary_metrics.get("is_dest_zero_balance_anomaly"))
    dest_mismatch = bool(balance and balance.summary_metrics.get("is_dest_consistent") is False)
    seen_before = bool(counterparty and counterparty.summary_metrics.get("seen_before"))
    is_merchant = bool(counterparty and counterparty.summary_metrics.get("is_dest_merchant"))
    upstream_pass = bool(sequence and sequence.summary_metrics.get("upstream_passthrough_found"))
    downstream_fwd = bool(sequence and sequence.summary_metrics.get("downstream_forwarding_found"))
    structuring = bool(sequence and sequence.summary_metrics.get("structuring_detected"))
    is_burst = bool(velocity and velocity.summary_metrics.get("is_burst"))
    fan_in = int(counterparty.summary_metrics.get("dest_fan_in_senders", 0)) if counterparty else 0
    fan_out = (
        int(counterparty.summary_metrics.get("dest_fan_out_recipients", 0)) if counterparty else 0
    )
    high_ml = bool(risk_assessment and risk_assessment.fraud_probability >= 0.70)

    # 1. Account Takeover and Rapid Drain
    if (
        is_high_risk_tx
        and is_drained
        and (not seen_before or zero_dest or dest_mismatch or high_ml)
    ):
        support: list[ToolOutput] = [t for t in (drain, balance, counterparty) if t is not None]
        conf = 0.65
        if not seen_before and not is_merchant:
            conf += 0.12
        if zero_dest or dest_mismatch:
            conf += 0.13
        if high_ml:
            conf += 0.08
        matches.append(
            TypologyMatch(
                typology_id="account_takeover_and_rapid_drain",
                name="Account Takeover and Rapid Drain",
                confidence=min(0.98, conf),
                severity=EvidenceSeverity.CRITICAL,
                rationale=(
                    f"Full balance drain via {transaction.tx_type} of {transaction.amount} "
                    "combined with counterparty/ledger/ML risk corroboration."
                ),
                supporting_tools=tuple(t.tool_name for t in support),
                evidence_refs=_collect_refs(support, subject_ref),
            )
        )

    # 2. Structuring or Split Transfers
    if structuring or (is_burst and is_high_risk_tx):
        support = [t for t in (sequence, velocity) if t is not None]
        conf = 0.72 if structuring else 0.62
        if structuring and is_burst:
            conf = 0.88
        rationale = (
            "Multiple sub-reporting-threshold high-risk transactions detected from the same sender."
            if structuring
            else "Burst of high-risk outgoing transactions exceeded historical baseline velocity."
        )
        matches.append(
            TypologyMatch(
                typology_id="structuring_or_split_transfers",
                name="Structuring or Split Transfers",
                confidence=conf,
                severity=EvidenceSeverity.HIGH,
                rationale=rationale,
                supporting_tools=tuple(t.tool_name for t in support),
                evidence_refs=_collect_refs(support, subject_ref),
            )
        )

    # 3. Mule Account Behavior
    if not is_merchant and (
        zero_dest or upstream_pass or downstream_fwd or fan_in >= 3 or fan_out >= 2
    ):
        support = [t for t in (balance, sequence, counterparty) if t is not None]
        signals = 0
        details: list[str] = []
        if zero_dest:
            signals += 1
            details.append("zero-balance recipient anomaly")
        if upstream_pass or downstream_fwd:
            signals += 1
            details.append("rapid pass-through fund movement")
        if fan_in >= 3 or fan_out >= 2:
            signals += 1
            details.append(f"hub activity (fan_in={fan_in}, fan_out={fan_out})")
        conf = min(0.95, 0.52 + 0.14 * signals + (0.08 if high_ml else 0.0))
        matches.append(
            TypologyMatch(
                typology_id="mule_account_behavior",
                name="Mule Account Behavior",
                confidence=conf,
                severity=EvidenceSeverity.CRITICAL if signals >= 2 else EvidenceSeverity.HIGH,
                rationale=f"Mule indicators observed: {', '.join(details)}.",
                supporting_tools=tuple(t.tool_name for t in support),
                evidence_refs=_collect_refs(support, subject_ref),
            )
        )

    # 4. Suspicious Cash-Out Sequence
    if upstream_pass or downstream_fwd:
        support = [t for t in (sequence, drain) if t is not None]
        seq_findings = [
            f for f in (sequence.findings if sequence else ()) if f.category == "SEQUENCE"
        ]
        is_exact_chain = any(
            bool(f.metrics.get("is_transfer_to_cashout")) for f in seq_findings
        )
        conf = 0.90 if is_exact_chain else 0.74
        matches.append(
            TypologyMatch(
                typology_id="suspicious_cash_out_sequence",
                name="Suspicious Cash-Out Sequence",
                confidence=conf,
                severity=EvidenceSeverity.CRITICAL if is_exact_chain else EvidenceSeverity.HIGH,
                rationale=(
                    "SQL-linked TRANSFER -> CASH_OUT sequence with matching amounts detected."
                    if is_exact_chain
                    else "SQL-linked rapid inflow/outflow forwarding chain detected."
                ),
                supporting_tools=tuple(t.tool_name for t in support),
                evidence_refs=_collect_refs(support, subject_ref),
            )
        )

    # 5. Unusual Counterparty Activity
    if not is_merchant and not seen_before and transaction.tx_type != TransactionType.CASH_IN.value:
        cp_flagged = any(
            f.severity
            in (EvidenceSeverity.MEDIUM, EvidenceSeverity.HIGH, EvidenceSeverity.CRITICAL)
            for f in (counterparty.findings if counterparty else ())
        )
        if cp_flagged:
            support = [t for t in (counterparty, history) if t is not None]
            conf = 0.62 + (0.12 if high_drain else 0.0) + (0.10 if high_ml else 0.0)
            matches.append(
                TypologyMatch(
                    typology_id="unusual_counterparty_activity",
                    name="Unusual Counterparty Activity",
                    confidence=min(0.92, conf),
                    severity=EvidenceSeverity.HIGH if high_drain else EvidenceSeverity.MEDIUM,
                    rationale=(
                        f"First-time customer counterparty '{transaction.name_dest}' received "
                        f"{transaction.tx_type} of {transaction.amount}."
                    ),
                    supporting_tools=tuple(t.tool_name for t in support),
                    evidence_refs=_collect_refs(support, subject_ref),
                )
            )

    return tuple(matches)

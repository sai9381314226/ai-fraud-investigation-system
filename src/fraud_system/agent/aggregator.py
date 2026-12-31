"""Deterministic evidence aggregator and advisory disposition calculator."""

from __future__ import annotations

from fraud_system.agent.models import (
    AgentConfig,
    AggregatedEvidence,
    EvidenceItem,
    ToolOutput,
    TypologyMatch,
)
from fraud_system.db.models import (
    EvidenceSeverity,
    RecommendedAction,
    RiskAssessment,
    RiskTier,
)

_SEVERITY_ORDER: dict[EvidenceSeverity, int] = {
    EvidenceSeverity.CRITICAL: 0,
    EvidenceSeverity.HIGH: 1,
    EvidenceSeverity.MEDIUM: 2,
    EvidenceSeverity.LOW: 3,
    EvidenceSeverity.INFO: 4,
}


def aggregate_evidence(
    *,
    risk_assessment: RiskAssessment | None,
    tool_outputs: list[ToolOutput],
    config: AgentConfig,
) -> AggregatedEvidence:
    """Combine ML/risk context and tool findings into a deterministic, auditable bundle."""
    raw_items: list[EvidenceItem] = []
    limitations: list[str] = []

    if risk_assessment is not None:
        breakdown = risk_assessment.score_breakdown or {}
        ml_available = bool(breakdown.get("ml_available", True))
        severity = EvidenceSeverity.INFO
        if risk_assessment.risk_tier == RiskTier.CRITICAL.value:
            severity = EvidenceSeverity.CRITICAL
        elif risk_assessment.risk_tier == RiskTier.HIGH.value:
            severity = EvidenceSeverity.HIGH
        elif risk_assessment.risk_tier == RiskTier.MEDIUM.value:
            severity = EvidenceSeverity.MEDIUM

        raw_items.append(
            EvidenceItem(
                tool_name="risk_assessment_context",
                category="RISK",
                severity=severity,
                title=f"Hybrid risk score {risk_assessment.risk_score:.2f}/100 "
                f"({risk_assessment.risk_tier})",
                detail=(
                    f"Model version '{risk_assessment.model_version}' produced "
                    f"fraud_probability={risk_assessment.fraud_probability:.4f}, "
                    f"anomaly_score={risk_assessment.anomaly_score:.4f}, "
                    f"rule_score={risk_assessment.rule_score:.4f}, "
                    f"routing={risk_assessment.routing_decision}."
                ),
                metrics={
                    "risk_score": risk_assessment.risk_score,
                    "risk_tier": risk_assessment.risk_tier,
                    "fraud_probability": risk_assessment.fraud_probability,
                    "anomaly_score": risk_assessment.anomaly_score,
                    "rule_score": risk_assessment.rule_score,
                    "model_version": risk_assessment.model_version,
                    "ml_available": ml_available,
                },
                evidence_refs=(risk_assessment.id, risk_assessment.transaction_id),
            )
        )
        if not ml_available:
            limitations.append(
                "Risk assessment used rules-only fallback because ML artifacts were unavailable."
            )
        elif risk_assessment.model_version.startswith("paysim-ml"):
            limitations.append(
                f"ML model '{risk_assessment.model_version}' was trained on synthetic PaySim-like "
                "data with balanced class weights; raw probabilities are not production-calibrated."
            )
    else:
        limitations.append("No persisted RiskAssessment was linked to this investigation.")

    for output in tool_outputs:
        raw_items.extend(output.findings)
        limitations.extend(output.limitations)

    limitations.append(
        "Temporal heuristics evaluate UTC hours only; account timezones are not modeled."
    )
    if not config.llm_enabled:
        limitations.append(
            "Narrative generation used deterministic evidence templates (LLM hook disabled)."
        )

    # Sort deterministically by severity descending, then tool name and title.
    ordered_items = tuple(
        sorted(
            raw_items,
            key=lambda item: (_SEVERITY_ORDER[item.severity], item.tool_name, item.title),
        )
    )

    counts: dict[str, int] = {sev.value: 0 for sev in EvidenceSeverity}
    indicators: list[str] = []
    refs: list[str] = []
    for item in ordered_items:
        counts[item.severity.value] += 1
        if item.severity in (
            EvidenceSeverity.CRITICAL,
            EvidenceSeverity.HIGH,
            EvidenceSeverity.MEDIUM,
        ):
            indicators.append(f"[{item.severity.value}] {item.title}")
        refs.extend(item.evidence_refs)

    # Transparent data completeness score starting at 1.0.
    completeness = 1.0
    if risk_assessment is None:
        completeness -= 0.25
    for output in tool_outputs:
        if output.tool_name == "balance_integrity_tool" and output.limitations:
            completeness -= 0.15
        if output.tool_name == "account_history_tool":
            if output.summary_metrics.get("orig_prior_tx_count", 0) == 0:
                completeness -= 0.15
            if output.summary_metrics.get("dest_prior_tx_count", 0) == 0:
                completeness -= 0.05
    completeness = round(min(1.0, max(0.2, completeness)), 4)

    return AggregatedEvidence(
        items=ordered_items,
        counts_by_severity=counts,
        risk_indicators=tuple(dict.fromkeys(indicators)),
        evidence_refs=tuple(dict.fromkeys(refs)),
        limitations=tuple(dict.fromkeys(limitations)),
        completeness_score=completeness,
    )


def compute_advisory_recommendation(
    *,
    risk_assessment: RiskAssessment | None,
    typologies: tuple[TypologyMatch, ...],
    aggregated: AggregatedEvidence,
) -> tuple[RecommendedAction, float]:
    """Derive an advisory-only recommended action and grounded confidence score.

    NOTE: This never blocks, approves, or executes financial transactions. Human
    analysts remain responsible for final disposition.
    """
    crit_count = aggregated.counts_by_severity.get(EvidenceSeverity.CRITICAL.value, 0)
    high_count = aggregated.counts_by_severity.get(EvidenceSeverity.HIGH.value, 0)
    med_count = aggregated.counts_by_severity.get(EvidenceSeverity.MEDIUM.value, 0)
    tier = risk_assessment.risk_tier if risk_assessment is not None else None
    risk_score = risk_assessment.risk_score if risk_assessment is not None else 0.0

    typology_ids = {t.typology_id for t in typologies}
    severe_typology = bool(
        typology_ids
        & {
            "account_takeover_and_rapid_drain",
            "suspicious_cash_out_sequence",
            "mule_account_behavior",
        }
    )

    if (tier == RiskTier.CRITICAL.value and (crit_count >= 2 or severe_typology)) or (
        crit_count >= 3 and severe_typology
    ):
        action = RecommendedAction.BLOCK
    elif tier in (RiskTier.HIGH.value, RiskTier.CRITICAL.value) or high_count >= 1:
        action = RecommendedAction.HOLD
    elif med_count >= 1 or typologies:
        action = RecommendedAction.ESCALATE
    else:
        action = RecommendedAction.APPROVE

    # Ground confidence in actual evidence strength and data completeness.
    base_conf = 0.45 + 0.08 * min(crit_count, 3) + 0.05 * min(high_count, 3)
    if typologies:
        avg_typology = sum(t.confidence for t in typologies) / len(typologies)
        base_conf = 0.55 * base_conf + 0.45 * avg_typology
    if tier == RiskTier.CRITICAL.value and risk_score >= 85.0:
        base_conf += 0.06
    # Modest penalty when underlying account history or balances are missing.
    confidence = base_conf * (0.75 + 0.25 * aggregated.completeness_score)
    return action, round(min(0.98, max(0.25, confidence)), 4)

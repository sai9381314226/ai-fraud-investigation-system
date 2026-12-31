"""Structured JSON and Markdown fraud investigation report generator."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from fraud_system.agent.models import AggregatedEvidence, TypologyMatch
from fraud_system.db.models import RecommendedAction, RiskAssessment, Transaction


def build_report_context(
    *,
    case_number: str,
    transaction: Transaction,
    risk_assessment: RiskAssessment | None,
    typologies: tuple[TypologyMatch, ...],
    aggregated: AggregatedEvidence,
    recommended_action: RecommendedAction,
    confidence: float,
    llm_enabled: bool,
    narrative_mode: str,
) -> dict[str, Any]:
    """Assemble strictly grounded report context shared by JSON, Markdown, and LLM hook."""
    tx_dict = {
        "id": transaction.id,
        "external_tx_id": transaction.external_tx_id,
        "tx_type": transaction.tx_type,
        "amount": str(transaction.amount),
        "currency": transaction.currency,
        "name_orig": transaction.name_orig,
        "old_balance_orig": str(transaction.old_balance_orig)
        if transaction.old_balance_orig is not None
        else None,
        "new_balance_orig": str(transaction.new_balance_orig)
        if transaction.new_balance_orig is not None
        else None,
        "name_dest": transaction.name_dest,
        "old_balance_dest": str(transaction.old_balance_dest)
        if transaction.old_balance_dest is not None
        else None,
        "new_balance_dest": str(transaction.new_balance_dest)
        if transaction.new_balance_dest is not None
        else None,
        "step": transaction.step,
        "timestamp": transaction.timestamp.astimezone(UTC).isoformat()
        if transaction.timestamp.tzinfo
        else transaction.timestamp.replace(tzinfo=UTC).isoformat(),
        "description": transaction.description,
    }

    risk_dict: dict[str, Any] | None = None
    if risk_assessment is not None:
        risk_dict = {
            "id": risk_assessment.id,
            "model_version": risk_assessment.model_version,
            "fraud_probability": risk_assessment.fraud_probability,
            "anomaly_score": risk_assessment.anomaly_score,
            "rule_score": risk_assessment.rule_score,
            "risk_score": risk_assessment.risk_score,
            "risk_tier": risk_assessment.risk_tier,
            "routing_decision": risk_assessment.routing_decision,
            "triggered_rules": (risk_assessment.score_breakdown or {}).get("triggered_rules", []),
        }

    return {
        "schema_version": "1.0",
        "case_number": case_number,
        "advisory_only": True,
        "subject_transaction": tx_dict,
        "risk_assessment": risk_dict,
        "detected_typologies": [t.to_dict() for t in typologies],
        "risk_indicators": list(aggregated.risk_indicators),
        "evidence": [item.to_dict() for item in aggregated.items],
        "counts_by_severity": aggregated.counts_by_severity,
        "evidence_references": list(aggregated.evidence_refs),
        "completeness_score": aggregated.completeness_score,
        "recommended_action": recommended_action.value,
        "confidence": confidence,
        "limitations": list(aggregated.limitations),
        "audit_metadata": {
            "llm_enabled": llm_enabled,
            "narrative_mode": narrative_mode,
        },
    }


def render_investigation_reports(
    *,
    context: dict[str, Any],
    summary: str,
    generated_at: datetime | None = None,
) -> tuple[dict[str, Any], str]:
    """Produce paired `(report_json, report_markdown)` artifacts from verified context."""
    stamp = (generated_at or datetime.now(UTC)).astimezone(UTC).isoformat()
    report_json: dict[str, Any] = {
        **context,
        "summary": summary,
        "generated_at": stamp,
    }

    tx = context["subject_transaction"]
    risk = context["risk_assessment"]
    typologies = context["detected_typologies"]
    evidence = context["evidence"]
    indicators = context["risk_indicators"]
    limitations = context["limitations"]
    refs = context["evidence_references"]

    lines: list[str] = [
        f"# Fraud Investigation Report — {context['case_number']}",
        "",
        "> **ADVISORY ONLY:** This automated report summarizes SQL and ML evidence for "
        "human analyst review. No account balance was modified and no funds were blocked, "
        "approved, or transferred.",
        "",
        "## Executive Summary",
        summary,
        "",
        "## Case Overview",
        "| Field | Value |",
        "| :--- | :--- |",
        f"| Case Number | `{context['case_number']}` |",
        f"| Subject Transaction | `{tx['external_tx_id']}` (`{tx['id']}`) |",
        f"| Type / Amount | `{tx['tx_type']}` — `{tx['amount']} {tx['currency']}` |",
        f"| Route | `{tx['name_orig']}` → `{tx['name_dest']}` |",
        f"| Timestamp (UTC) | `{tx['timestamp']}` |",
        f"| Recommended Action | **`{context['recommended_action']}`** (advisory) |",
        f"| Investigation Confidence | `{context['confidence']:.2f}` |",
        f"| Evidence Completeness | `{context['completeness_score']:.2f}` |",
        f"| Narrative Mode | `{context['audit_metadata']['narrative_mode']}` |",
        "",
    ]

    if risk is not None:
        triggered = ", ".join(f"`{r}`" for r in risk["triggered_rules"]) or "None"
        lines.extend(
            [
                "## Risk Assessment Snapshot",
                f"- **Risk Score:** `{risk['risk_score']:.2f} / 100` (`{risk['risk_tier']}`)",
                f"- **Routing Decision:** `{risk['routing_decision']}`",
                f"- **ML Fraud Probability:** `{risk['fraud_probability']:.4f}` "
                f"(`{risk['model_version']}`)",
                f"- **IsolationForest Anomaly Score:** `{risk['anomaly_score']:.4f}`",
                f"- **Rule Score:** `{risk['rule_score']:.4f}`",
                f"- **Triggered Rules:** {triggered}",
                "",
            ]
        )

    lines.append("## Detected Fraud Typologies")
    if typologies:
        for typ in typologies:
            lines.append(
                f"- **{typ['name']}** (`{typ['severity']}`, confidence `{typ['confidence']:.2f}`): "
                f"{typ['rationale']} *(tools: {', '.join(typ['supporting_tools'])}; "
                f"refs: {', '.join(typ['evidence_refs'])})*"
            )
    else:
        lines.append("- None matched above evidence thresholds.")
    lines.append("")

    lines.append("## Key Risk Indicators")
    if indicators:
        for indicator in indicators:
            lines.append(f"- {indicator}")
    else:
        lines.append("- No elevated risk indicators observed.")
    lines.append("")

    lines.extend(
        [
            "## Collected Evidence",
            "| Severity | Tool | Finding | References |",
            "| :--- | :--- | :--- | :--- |",
        ]
    )
    for item in evidence:
        safe_detail = str(item["detail"]).replace("|", "\\|")
        ref_text = ", ".join(f"`{r}`" for r in item["evidence_refs"])
        lines.append(
            f"| `{item['severity']}` | `{item['tool_name']}` | "
            f"**{item['title']}**: {safe_detail} | {ref_text} |"
        )
    lines.append("")

    lines.extend(
        [
            "## Evidence References",
            ", ".join(f"`{r}`" for r in refs) if refs else "None",
            "",
            "## Limitations & Missing Evidence",
        ]
    )
    for note in limitations:
        lines.append(f"- {note}")
    lines.append("")
    return report_json, "\n".join(lines)

"""Typed dataclasses and configuration for the AI Fraud Investigation Agent."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
from decimal import Decimal
from typing import Any

from fraud_system.core.config import Settings
from fraud_system.db.models import (
    CaseStatus,
    EvidenceSeverity,
    RecommendedAction,
)


@dataclass(frozen=True)
class AgentConfig:
    """Configuration controlling read-only forensic tool windows and optional LLM hook."""

    velocity_window_minutes: int = 60
    velocity_tx_threshold: int = 3
    burst_baseline_hours: int = 24
    burst_count_threshold: int = 3
    burst_ratio_threshold: float = 3.0
    high_drain_ratio: float = 0.85
    balance_tolerance: Decimal = Decimal("0.01")
    sequence_lookback_hours: int = 24
    sequence_lookahead_hours: int = 24
    structuring_amount_min: Decimal = Decimal("5000.00")
    structuring_reporting_threshold: Decimal = Decimal("10000.00")
    new_counterparty_amount_threshold: Decimal = Decimal("1000.00")
    late_night_start_hour: int = 22
    late_night_end_hour: int = 6
    late_night_amount_threshold: Decimal = Decimal("5000.00")

    # Optional pluggable LLM narrative hook — strictly disabled by default.
    llm_enabled: bool = False
    llm_provider: str | None = None

    @classmethod
    def from_settings(cls, settings: Settings) -> AgentConfig:
        """Build an AgentConfig from centralized application Settings."""
        return cls(
            velocity_window_minutes=settings.risk_velocity_window_minutes,
            velocity_tx_threshold=settings.risk_velocity_tx_threshold,
            burst_baseline_hours=settings.risk_burst_baseline_hours,
            burst_count_threshold=settings.risk_burst_count_threshold,
            burst_ratio_threshold=settings.risk_burst_ratio_threshold,
            high_drain_ratio=settings.risk_high_drain_ratio,
            sequence_lookback_hours=settings.agent_sequence_lookback_hours,
            sequence_lookahead_hours=settings.agent_sequence_lookahead_hours,
            structuring_amount_min=settings.agent_structuring_amount_min,
            structuring_reporting_threshold=settings.agent_structuring_reporting_threshold,
            new_counterparty_amount_threshold=settings.risk_new_counterparty_amount_threshold,
            late_night_start_hour=settings.risk_late_night_start_hour,
            late_night_end_hour=settings.risk_late_night_end_hour,
            late_night_amount_threshold=settings.risk_late_night_amount_threshold,
            llm_enabled=settings.agent_llm_enabled,
            llm_provider=settings.agent_llm_provider,
        )


@dataclass(frozen=True)
class EvidenceItem:
    """Single evidence finding strictly grounded in SQL or ML/risk outputs."""

    tool_name: str
    category: str
    severity: EvidenceSeverity
    title: str
    detail: str
    metrics: dict[str, Any] = field(default_factory=dict)
    evidence_refs: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["severity"] = self.severity.value
        payload["evidence_refs"] = list(self.evidence_refs)
        return payload


@dataclass(frozen=True)
class ToolOutput:
    """Standardized output produced by every read-only forensic tool."""

    tool_name: str
    category: str
    findings: tuple[EvidenceItem, ...]
    summary_metrics: dict[str, Any]
    limitations: tuple[str, ...] = ()
    referenced_tx_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class TypologyMatch:
    """Evidence-backed fraud typology hypothesis detected during investigation."""

    typology_id: str
    name: str
    confidence: float  # 0.0..1.0
    severity: EvidenceSeverity
    rationale: str
    supporting_tools: tuple[str, ...]
    evidence_refs: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "typology_id": self.typology_id,
            "name": self.name,
            "confidence": round(self.confidence, 4),
            "severity": self.severity.value,
            "rationale": self.rationale,
            "supporting_tools": list(self.supporting_tools),
            "evidence_refs": list(self.evidence_refs),
        }


@dataclass(frozen=True)
class AggregatedEvidence:
    """Deterministic synthesis of all forensic findings and known blind spots."""

    items: tuple[EvidenceItem, ...]
    counts_by_severity: dict[str, int]
    risk_indicators: tuple[str, ...]
    evidence_refs: tuple[str, ...]
    limitations: tuple[str, ...]
    completeness_score: float  # 0.0..1.0


@dataclass(frozen=True)
class InvestigationResult:
    """Final persisted outcome returned by `FraudInvestigationAgent`."""

    case_id: str
    case_number: str
    transaction_id: str
    external_tx_id: str
    risk_assessment_id: str | None
    status: CaseStatus
    recommended_action: RecommendedAction
    confidence: float
    detected_typologies: tuple[str, ...]
    evidence_count: int
    summary: str
    report_markdown: str
    report_json: dict[str, Any]
    reused_existing: bool
    created_at: datetime
    updated_at: datetime

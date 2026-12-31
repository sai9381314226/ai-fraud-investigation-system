"""Typed dataclasses and validated configuration for the Hybrid Risk Scoring Engine."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from datetime import datetime
from decimal import Decimal
from typing import Any

from fraud_system.core.config import Settings
from fraud_system.db.models import RiskTier, RoutingDecision, Transaction
from fraud_system.db.query_models import (
    AccountHistorySummary,
    BalanceIntegrityResult,
    BurstDetectionResult,
    VelocityMetrics,
)


@dataclass(frozen=True)
class RiskConfig:
    """Configurable weights, tier cutoffs, and rule thresholds for risk scoring."""

    # Hybrid fusion weights (must sum to 1.0)
    ml_weight: float = 0.50
    anomaly_weight: float = 0.15
    rule_weight: float = 0.35

    # Normalized 0..100 risk tier boundaries
    tier_medium_min: float = 30.0
    tier_high_min: float = 60.0
    tier_critical_min: float = 80.0

    # Individual rule weights (additive & capped at 1.0 to avoid single-signal dilution)
    weight_balance_mismatch: float = 0.40
    weight_account_drain: float = 0.35
    weight_burst_activity: float = 0.30
    weight_velocity: float = 0.25
    weight_late_night_high_value: float = 0.20
    weight_new_counterparty: float = 0.15

    # Deterministic rule thresholds
    velocity_window_minutes: int = 60
    velocity_tx_threshold: int = 3
    burst_baseline_hours: int = 24
    burst_count_threshold: int = 3
    burst_ratio_threshold: float = 3.0
    high_drain_ratio: float = 0.85
    late_night_start_hour: int = 22
    late_night_end_hour: int = 6
    late_night_amount_threshold: Decimal = Decimal("5000.00")
    new_counterparty_amount_threshold: Decimal = Decimal("1000.00")
    balance_tolerance: Decimal = Decimal("0.01")

    # Missing ML artifact behavior
    allow_missing_model: bool = False

    def __post_init__(self) -> None:
        weights = (self.ml_weight, self.anomaly_weight, self.rule_weight)
        if any(not math.isfinite(w) or w < 0.0 for w in weights):
            raise ValueError("Hybrid fusion weights must be finite and non-negative.")
        weight_sum = sum(weights)
        if abs(weight_sum - 1.0) > 1e-6:
            raise ValueError(
                f"Hybrid fusion weights must sum to 1.0 (got {weight_sum:.6f})."
            )
        if not (0.0 < self.tier_medium_min < self.tier_high_min <= self.tier_critical_min <= 100.0):
            raise ValueError(
                "Risk tier thresholds must satisfy "
                "0 < tier_medium_min < tier_high_min <= tier_critical_min <= 100."
            )
        if self.velocity_window_minutes < 1 or self.velocity_tx_threshold < 1:
            raise ValueError("Velocity window and threshold must be at least 1.")
        if self.burst_baseline_hours < 1 or self.burst_count_threshold < 1:
            raise ValueError("Burst baseline hours and count threshold must be at least 1.")
        if not (0.0 < self.high_drain_ratio <= 1.0):
            raise ValueError("high_drain_ratio must be in (0.0, 1.0].")

    @classmethod
    def from_settings(cls, settings: Settings) -> RiskConfig:
        """Construct a validated RiskConfig from application Settings."""
        return cls(
            ml_weight=settings.risk_ml_weight,
            anomaly_weight=settings.risk_anomaly_weight,
            rule_weight=settings.risk_rule_weight,
            tier_medium_min=settings.risk_tier_medium_min,
            tier_high_min=settings.risk_tier_high_min,
            tier_critical_min=settings.risk_tier_critical_min,
            velocity_window_minutes=settings.risk_velocity_window_minutes,
            velocity_tx_threshold=settings.risk_velocity_tx_threshold,
            burst_baseline_hours=settings.risk_burst_baseline_hours,
            burst_count_threshold=settings.risk_burst_count_threshold,
            burst_ratio_threshold=settings.risk_burst_ratio_threshold,
            high_drain_ratio=settings.risk_high_drain_ratio,
            late_night_start_hour=settings.risk_late_night_start_hour,
            late_night_end_hour=settings.risk_late_night_end_hour,
            late_night_amount_threshold=settings.risk_late_night_amount_threshold,
            new_counterparty_amount_threshold=settings.risk_new_counterparty_amount_threshold,
            allow_missing_model=settings.risk_allow_missing_model,
        )


@dataclass(frozen=True)
class RuleEvaluationContext:
    """Immutable bundle of SQL-derived evidence evaluated deterministically by rules."""

    transaction: Transaction
    balance_integrity: BalanceIntegrityResult
    velocity: VelocityMetrics
    burst: BurstDetectionResult
    account_summary: AccountHistorySummary
    seen_counterparty: bool


@dataclass(frozen=True)
class RuleResult:
    """Explainable outcome of a single deterministic fraud rule."""

    rule_name: str
    category: str
    triggered: bool
    score: float  # normalized 0.0..1.0 rule intensity
    weight: float
    weighted_contribution: float  # score * weight
    severity: str
    explanation: str
    metrics: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RiskScoringResult:
    """Full explainable output returned by the Hybrid Risk Scoring Engine."""

    assessment_id: str
    transaction_id: str
    external_tx_id: str
    model_version: str
    fraud_probability: float
    anomaly_score: float
    rule_score: float
    risk_score: float
    risk_tier: RiskTier
    routing_decision: RoutingDecision
    rule_results: tuple[RuleResult, ...]
    score_breakdown: dict[str, Any]
    explanations: tuple[str, ...]
    reused_existing: bool
    assessed_at: datetime

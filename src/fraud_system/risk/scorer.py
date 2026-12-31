"""Hybrid Risk Scoring Engine fusing ML predictions, anomaly scores, and SQL rules."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from typing import Any

from fraud_system.core.exceptions import ModelNotLoadedError, ResourceNotFoundError
from fraud_system.db.analysis import analyze_balance_integrity
from fraud_system.db.models import (
    AuditEntityType,
    RiskAssessment,
    RiskTier,
    RoutingDecision,
    Transaction,
)
from fraud_system.db.repositories import (
    AuditLogRepository,
    RiskAssessmentRepository,
    TransactionRepository,
)
from fraud_system.ml.predictor import FraudModelPredictor, MLPrediction
from fraud_system.risk.models import (
    RiskConfig,
    RiskScoringResult,
    RuleEvaluationContext,
    RuleResult,
)
from fraud_system.risk.rules import compute_rule_score, evaluate_all_rules

logger = logging.getLogger(__name__)

RULES_ONLY_MODEL_VERSION = "rules-only-fallback"

_ROUTING_AUDIT_ACTION: dict[RoutingDecision, str] = {
    RoutingDecision.AUTO_APPROVE: "RISK_AUTO_APPROVED",
    RoutingDecision.QUEUE_REVIEW: "RISK_QUEUED_REVIEW",
    RoutingDecision.AUTO_INVESTIGATE: "RISK_QUEUED_INVESTIGATION",
}


def classify_risk_tier(risk_score: float, config: RiskConfig) -> RiskTier:
    """Map a normalized 0..100 risk score into a configured RiskTier."""
    if risk_score >= config.tier_critical_min:
        return RiskTier.CRITICAL
    if risk_score >= config.tier_high_min:
        return RiskTier.HIGH
    if risk_score >= config.tier_medium_min:
        return RiskTier.MEDIUM
    return RiskTier.LOW


def decide_routing(risk_tier: RiskTier) -> RoutingDecision:
    """Translate a RiskTier into an automated routing decision."""
    if risk_tier == RiskTier.LOW:
        return RoutingDecision.AUTO_APPROVE
    if risk_tier == RiskTier.MEDIUM:
        return RoutingDecision.QUEUE_REVIEW
    return RoutingDecision.AUTO_INVESTIGATE


def compute_hybrid_score(
    *,
    fraud_probability: float,
    anomaly_score: float,
    rule_score: float,
    config: RiskConfig,
    ml_available: bool = True,
) -> float:
    """Compute a deterministic normalized 0..100 hybrid risk score.

    When ML artifacts are unavailable under explicit fallback mode (`ml_available=False`),
    the score equals `100 * rule_score` rather than silently diluting rules with zero ML scores.
    """
    if not ml_available:
        return round(min(100.0, max(0.0, 100.0 * rule_score)), 2)

    raw = 100.0 * (
        config.ml_weight * fraud_probability
        + config.anomaly_weight * anomaly_score
        + config.rule_weight * rule_score
    )
    return round(min(100.0, max(0.0, raw)), 2)


class HybridRiskScorer:
    """Orchestrates ML inference, SQL evidence gathering, rule scoring, and DB persistence."""

    def __init__(
        self,
        *,
        transaction_repo: TransactionRepository,
        risk_repo: RiskAssessmentRepository,
        audit_repo: AuditLogRepository,
        predictor: FraudModelPredictor | None = None,
        config: RiskConfig | None = None,
    ) -> None:
        self.transaction_repo = transaction_repo
        self.risk_repo = risk_repo
        self.audit_repo = audit_repo
        self.predictor = predictor
        self.config = config or RiskConfig()

    def _resolve_model_version_and_prediction(
        self, transaction: Transaction
    ) -> tuple[MLPrediction | None, str, str | None]:
        """Return `(prediction, model_version, fallback_reason)` with explicit error handling."""
        if self.predictor is None:
            if not self.config.allow_missing_model:
                raise ModelNotLoadedError(
                    "ML predictor is not configured and rules-only fallback is disabled."
                )
            return None, RULES_ONLY_MODEL_VERSION, "ML predictor not configured"

        try:
            prediction = self.predictor.predict_transaction(transaction)
            return prediction, prediction.model_version, None
        except ModelNotLoadedError as exc:
            if not self.config.allow_missing_model:
                raise
            logger.warning(
                "Falling back to rules-only risk scoring because ML artifacts are unavailable",
                extra={"transaction_id": transaction.id, "reason": exc.message},
            )
            return None, RULES_ONLY_MODEL_VERSION, exc.message

    def _active_model_version(self) -> str | None:
        """Peek at the loaded model version without triggering scoring."""
        if self.predictor is None:
            return RULES_ONLY_MODEL_VERSION if self.config.allow_missing_model else None
        if not self.predictor.is_loaded:
            try:
                self.predictor.load()
            except ModelNotLoadedError:
                return RULES_ONLY_MODEL_VERSION if self.config.allow_missing_model else None
        return str(self.predictor.metadata["model_version"])

    def build_rule_context(self, transaction: Transaction) -> RuleEvaluationContext:
        """Collect point-in-time SQL evidence strictly at or before `transaction.timestamp`."""
        tx_time = (
            transaction.timestamp.replace(tzinfo=UTC)
            if transaction.timestamp.tzinfo is None
            else transaction.timestamp.astimezone(UTC)
        )
        prior_cutoff = tx_time - timedelta(microseconds=1)

        balance_integrity = analyze_balance_integrity(
            transaction, tolerance=self.config.balance_tolerance
        )
        velocity = self.transaction_repo.get_velocity_metrics(
            transaction.name_orig,
            reference_time=tx_time,
            window_minutes=self.config.velocity_window_minutes,
            direction="sent",
        )
        burst = self.transaction_repo.detect_velocity_burst(
            transaction.name_orig,
            reference_time=tx_time,
            window_minutes=self.config.velocity_window_minutes,
            baseline_window_hours=self.config.burst_baseline_hours,
            count_threshold=self.config.burst_count_threshold,
            ratio_threshold=self.config.burst_ratio_threshold,
            direction="sent",
        )
        account_summary = self.transaction_repo.get_account_summary(
            transaction.name_orig,
            end_time=prior_cutoff,
        )
        seen_counterparty = self.transaction_repo.has_seen_counterparty(
            transaction.name_orig,
            transaction.name_dest,
            before_time=tx_time,
        )
        return RuleEvaluationContext(
            transaction=transaction,
            balance_integrity=balance_integrity,
            velocity=velocity,
            burst=burst,
            account_summary=account_summary,
            seen_counterparty=seen_counterparty,
        )

    def _to_scoring_result(
        self,
        assessment: RiskAssessment,
        transaction: Transaction,
        *,
        reused_existing: bool,
    ) -> RiskScoringResult:
        breakdown = assessment.score_breakdown or {}
        rule_dicts = breakdown.get("rules", [])
        rule_results = tuple(
            RuleResult(
                rule_name=str(item["rule_name"]),
                category=str(item["category"]),
                triggered=bool(item["triggered"]),
                score=float(item["score"]),
                weight=float(item["weight"]),
                weighted_contribution=float(item["weighted_contribution"]),
                severity=str(item["severity"]),
                explanation=str(item["explanation"]),
                metrics=dict(item.get("metrics", {})),
            )
            for item in rule_dicts
        )
        explanations = tuple(str(msg) for msg in breakdown.get("explanations", []))
        return RiskScoringResult(
            assessment_id=assessment.id,
            transaction_id=transaction.id,
            external_tx_id=transaction.external_tx_id,
            model_version=assessment.model_version,
            fraud_probability=assessment.fraud_probability,
            anomaly_score=assessment.anomaly_score,
            rule_score=assessment.rule_score,
            risk_score=assessment.risk_score,
            risk_tier=RiskTier(assessment.risk_tier),
            routing_decision=RoutingDecision(assessment.routing_decision),
            rule_results=rule_results,
            score_breakdown=breakdown,
            explanations=explanations,
            reused_existing=reused_existing,
            assessed_at=assessment.assessed_at,
        )

    def assess_transaction(
        self,
        transaction_id: str,
        *,
        force_rescore: bool = False,
        actor: str = "risk_engine",
    ) -> RiskScoringResult:
        """Score a stored transaction, deduplicating against existing same-version assessments."""
        transaction = self.transaction_repo.get_by_id(transaction_id)
        if transaction is None:
            raise ResourceNotFoundError(
                f"Transaction '{transaction_id}' was not found.",
                details=[{"field": "transaction_id", "value": transaction_id}],
            )

        active_version = self._active_model_version()
        if not force_rescore and active_version is not None:
            existing = self.risk_repo.get_latest_for_transaction(transaction.id)
            if existing is not None and existing.model_version == active_version:
                logger.info(
                    "Reusing existing risk assessment",
                    extra={
                        "transaction_id": transaction.id,
                        "assessment_id": existing.id,
                        "model_version": existing.model_version,
                    },
                )
                return self._to_scoring_result(existing, transaction, reused_existing=True)

        prediction, model_version, fallback_reason = self._resolve_model_version_and_prediction(
            transaction
        )
        ml_available = prediction is not None
        fraud_prob = prediction.fraud_probability if prediction is not None else 0.0
        anomaly_score = prediction.anomaly_score if prediction is not None else 0.0

        rule_ctx = self.build_rule_context(transaction)
        rule_results = evaluate_all_rules(rule_ctx, self.config)
        rule_score, rule_raw_sum, rule_capped = compute_rule_score(rule_results)

        risk_score = compute_hybrid_score(
            fraud_probability=fraud_prob,
            anomaly_score=anomaly_score,
            rule_score=rule_score,
            config=self.config,
            ml_available=ml_available,
        )
        risk_tier = classify_risk_tier(risk_score, self.config)
        routing_decision = decide_routing(risk_tier)

        triggered_rules = [r.rule_name for r in rule_results if r.triggered]
        explanations = self._build_explanations(
            prediction=prediction,
            rule_results=rule_results,
            risk_score=risk_score,
            risk_tier=risk_tier,
            routing_decision=routing_decision,
            fallback_reason=fallback_reason,
        )

        if ml_available:
            components: dict[str, Any] = {
                "ml_probability": {
                    "raw": round(fraud_prob, 6),
                    "weight": self.config.ml_weight,
                    "contribution_points": round(100.0 * self.config.ml_weight * fraud_prob, 2),
                },
                "anomaly_score": {
                    "raw": round(anomaly_score, 6),
                    "weight": self.config.anomaly_weight,
                    "contribution_points": round(
                        100.0 * self.config.anomaly_weight * anomaly_score, 2
                    ),
                },
                "rule_score": {
                    "raw": round(rule_score, 6),
                    "weight": self.config.rule_weight,
                    "contribution_points": round(100.0 * self.config.rule_weight * rule_score, 2),
                },
            }
        else:
            components = {
                "ml_probability": {"raw": 0.0, "weight": 0.0, "contribution_points": 0.0},
                "anomaly_score": {"raw": 0.0, "weight": 0.0, "contribution_points": 0.0},
                "rule_score": {
                    "raw": round(rule_score, 6),
                    "weight": 1.0,
                    "contribution_points": round(100.0 * rule_score, 2),
                },
            }

        score_breakdown: dict[str, Any] = {
            "weights": {
                "ml_probability": self.config.ml_weight,
                "anomaly_score": self.config.anomaly_weight,
                "rule_score": self.config.rule_weight,
            },
            "components": components,
            "ml_available": ml_available,
            "ml_model_name": prediction.model_name if prediction is not None else None,
            "ml_threshold": prediction.threshold if prediction is not None else None,
            "ml_predicted_fraud": prediction.predicted_fraud if prediction is not None else None,
            "anomaly_threshold": prediction.anomaly_threshold if prediction is not None else None,
            "is_anomaly": prediction.is_anomaly if prediction is not None else None,
            "rule_raw_sum": rule_raw_sum,
            "rule_capped": rule_capped,
            "triggered_rules": triggered_rules,
            "rules": [rule.to_dict() for rule in rule_results],
            "explanations": explanations,
            "tier_thresholds": {
                "medium": self.config.tier_medium_min,
                "high": self.config.tier_high_min,
                "critical": self.config.tier_critical_min,
            },
            "fallback_reason": fallback_reason,
        }

        assessment = self.risk_repo.create(
            RiskAssessment(
                transaction_id=transaction.id,
                model_version=model_version,
                fraud_probability=fraud_prob,
                anomaly_score=anomaly_score,
                rule_score=rule_score,
                risk_score=risk_score,
                risk_tier=risk_tier.value,
                routing_decision=routing_decision.value,
                score_breakdown=score_breakdown,
                assessed_at=datetime.now(UTC),
            )
        )

        self.audit_repo.log_event(
            AuditEntityType.RISK_ASSESSMENT,
            assessment.id,
            _ROUTING_AUDIT_ACTION[routing_decision],
            actor=actor,
            payload={
                "transaction_id": transaction.id,
                "external_tx_id": transaction.external_tx_id,
                "model_version": model_version,
                "risk_score": risk_score,
                "risk_tier": risk_tier.value,
                "routing_decision": routing_decision.value,
                "triggered_rules": triggered_rules,
                "ml_available": ml_available,
            },
        )

        logger.info(
            "Risk assessment persisted",
            extra={
                "assessment_id": assessment.id,
                "transaction_id": transaction.id,
                "risk_score": risk_score,
                "risk_tier": risk_tier.value,
                "routing_decision": routing_decision.value,
                "triggered_rules": triggered_rules,
            },
        )
        return self._to_scoring_result(assessment, transaction, reused_existing=False)

    def assess_batch(
        self,
        transaction_ids: Sequence[str],
        *,
        force_rescore: bool = False,
        actor: str = "risk_engine",
    ) -> list[RiskScoringResult]:
        """Score multiple stored transactions in deterministic input order."""
        return [
            self.assess_transaction(tx_id, force_rescore=force_rescore, actor=actor)
            for tx_id in transaction_ids
        ]

    @staticmethod
    def _build_explanations(
        *,
        prediction: MLPrediction | None,
        rule_results: list[RuleResult],
        risk_score: float,
        risk_tier: RiskTier,
        routing_decision: RoutingDecision,
        fallback_reason: str | None,
    ) -> list[str]:
        messages: list[str] = []
        if prediction is not None:
            messages.append(
                f"ML model '{prediction.model_name}' ({prediction.model_version}) estimated "
                f"fraud probability {prediction.fraud_probability:.4f} "
                f"(threshold={prediction.threshold:.4f}, flagged={prediction.predicted_fraud})."
            )
            messages.append(
                f"IsolationForest anomaly score is {prediction.anomaly_score:.4f} "
                f"(threshold={prediction.anomaly_threshold:.4f}, "
                f"anomalous={prediction.is_anomaly})."
            )
        else:
            messages.append(
                f"Rules-only fallback scoring active ({fallback_reason or 'model unavailable'})."
            )

        for rule in rule_results:
            if rule.triggered:
                messages.append(f"[{rule.rule_name}] {rule.explanation}")

        messages.append(
            f"Final hybrid risk score: {risk_score:.2f}/100 ({risk_tier.value}) -> "
            f"{routing_decision.value}."
        )
        return messages

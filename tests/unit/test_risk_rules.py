"""Unit tests for RiskConfig validation and all 6 deterministic fraud rules."""

from datetime import UTC, datetime
from decimal import Decimal

import pytest

from fraud_system.db.analysis import analyze_balance_integrity
from fraud_system.db.models import RiskTier, RoutingDecision, Transaction, TransactionType
from fraud_system.db.query_models import (
    AccountHistorySummary,
    BurstDetectionResult,
    VelocityMetrics,
)
from fraud_system.risk.models import RiskConfig, RuleEvaluationContext
from fraud_system.risk.rules import (
    compute_rule_score,
    evaluate_account_drain_rule,
    evaluate_all_rules,
    evaluate_balance_mismatch_rule,
    evaluate_burst_rule,
    evaluate_late_night_high_value_rule,
    evaluate_new_counterparty_rule,
    evaluate_velocity_rule,
)
from fraud_system.risk.scorer import classify_risk_tier, compute_hybrid_score, decide_routing

BASE_TS = datetime(2026, 12, 20, 14, 0, 0, tzinfo=UTC)


def _tx(
    *,
    tx_type: TransactionType = TransactionType.TRANSFER,
    amount: str = "500.00",
    name_orig: str = "C1001001",
    old_orig: str = "5000.00",
    new_orig: str = "4500.00",
    name_dest: str = "C2002002",
    old_dest: str = "1000.00",
    new_dest: str = "1500.00",
    at: datetime = BASE_TS,
) -> Transaction:
    return Transaction(
        id="tx-rule-1",
        external_tx_id="RULE-TX-1",
        tx_type=tx_type.value,
        amount=Decimal(amount),
        currency="USD",
        name_orig=name_orig,
        old_balance_orig=Decimal(old_orig),
        new_balance_orig=Decimal(new_orig),
        name_dest=name_dest,
        old_balance_dest=Decimal(old_dest),
        new_balance_dest=Decimal(new_dest),
        timestamp=at,
    )


def _ctx(
    tx: Transaction,
    *,
    vel_count: int = 1,
    vel_recipients: int = 1,
    min_gap: float | None = None,
    is_burst: bool = False,
    velocity_ratio: float | None = None,
    amount_ratio: float | None = None,
    baseline_count: int = 1,
    seen_counterparty: bool = True,
    prior_tx_count: int = 5,
    prior_avg_amount: str | None = "400.00",
) -> RuleEvaluationContext:
    reasons = ()
    if is_burst:
        reasons = (f"burst_detected: count={vel_count}",)
    return RuleEvaluationContext(
        transaction=tx,
        balance_integrity=analyze_balance_integrity(tx),
        velocity=VelocityMetrics(
            account_id=tx.name_orig,
            reference_time=tx.timestamp,
            window_minutes=60,
            window_start=tx.timestamp,
            tx_count=vel_count,
            sent_count=vel_count,
            received_count=0,
            total_amount=tx.amount * vel_count,
            unique_recipients=vel_recipients,
            tx_per_hour=float(vel_count),
            avg_gap_seconds=min_gap,
            min_gap_seconds=min_gap,
        ),
        burst=BurstDetectionResult(
            account_id=tx.name_orig,
            reference_time=tx.timestamp,
            window_minutes=60,
            baseline_window_hours=24,
            current_count=vel_count,
            current_total_amount=tx.amount * vel_count,
            baseline_count=baseline_count,
            baseline_avg_count_per_window=0.25,
            baseline_avg_amount_per_window=Decimal("100.00"),
            velocity_ratio=velocity_ratio,
            amount_ratio=amount_ratio,
            is_burst=is_burst,
            reasons=reasons,
        ),
        account_summary=AccountHistorySummary(
            account_id=tx.name_orig,
            transaction_count=prior_tx_count,
            sent_count=prior_tx_count,
            received_count=0,
            total_sent=Decimal("2000.00"),
            total_received=Decimal("0.00"),
            avg_amount=Decimal(prior_avg_amount) if prior_avg_amount is not None else None,
            min_amount=Decimal("50.00"),
            max_amount=Decimal("900.00"),
            std_amount=Decimal("100.00"),
            unique_counterparties=2,
            tx_type_breakdown={"TRANSFER": prior_tx_count},
            first_seen_at=BASE_TS,
            last_seen_at=BASE_TS,
        ),
        seen_counterparty=seen_counterparty,
    )


def test_risk_config_validation() -> None:
    cfg = RiskConfig()
    assert cfg.ml_weight + cfg.anomaly_weight + cfg.rule_weight == pytest.approx(1.0)

    with pytest.raises(ValueError, match="sum to 1.0"):
        RiskConfig(ml_weight=0.8, anomaly_weight=0.2, rule_weight=0.2)

    with pytest.raises(ValueError, match="tier thresholds"):
        RiskConfig(tier_medium_min=70.0, tier_high_min=60.0)


def test_velocity_rule_thresholds_and_split_gap() -> None:
    cfg = RiskConfig(velocity_tx_threshold=3)
    normal = evaluate_velocity_rule(_ctx(_tx(), vel_count=1), cfg)
    assert normal.triggered is False

    split = evaluate_velocity_rule(
        _ctx(_tx(amount="2000.00"), vel_count=2, min_gap=300.0), cfg
    )
    assert split.triggered is True
    assert split.score == pytest.approx(0.40)

    high = evaluate_velocity_rule(_ctx(_tx(), vel_count=5, vel_recipients=4), cfg)
    assert high.triggered is True
    assert high.score >= 0.90


def test_burst_rule_scoring() -> None:
    cfg = RiskConfig()
    quiet = evaluate_burst_rule(_ctx(_tx(), is_burst=False), cfg)
    assert quiet.triggered is False

    spike = evaluate_burst_rule(
        _ctx(_tx(), is_burst=True, velocity_ratio=6.0, amount_ratio=4.5), cfg
    )
    assert spike.triggered is True
    assert spike.score >= 0.90

    no_base = evaluate_burst_rule(
        _ctx(_tx(), is_burst=True, velocity_ratio=None, baseline_count=0), cfg
    )
    assert no_base.triggered is True
    assert no_base.score == pytest.approx(0.70)


def test_balance_mismatch_and_account_drain_rules() -> None:
    cfg = RiskConfig()
    merchant_tx = _tx(
        tx_type=TransactionType.PAYMENT,
        amount="100.00",
        old_orig="500.00",
        new_orig="400.00",
        name_dest="M9001002",
        old_dest="0.00",
        new_dest="0.00",
    )
    assert evaluate_balance_mismatch_rule(_ctx(merchant_tx), cfg).triggered is False
    assert evaluate_account_drain_rule(_ctx(merchant_tx), cfg).triggered is False

    drain_tx = _tx(
        tx_type=TransactionType.TRANSFER,
        amount="10000.00",
        old_orig="10000.00",
        new_orig="0.00",
        old_dest="0.00",
        new_dest="0.00",
    )
    bal_res = evaluate_balance_mismatch_rule(_ctx(drain_tx), cfg)
    drain_res = evaluate_account_drain_rule(_ctx(drain_tx), cfg)
    assert bal_res.triggered is True
    assert bal_res.score >= 0.95
    assert drain_res.triggered is True
    assert drain_res.score == 1.0

    # Partial high drain (90% of balance)
    partial_tx = _tx(amount="900.00", old_orig="1000.00", new_orig="100.00")
    partial_res = evaluate_account_drain_rule(_ctx(partial_tx), cfg)
    assert partial_res.triggered is True
    assert 0.65 <= partial_res.score <= 0.90


def test_new_counterparty_and_late_night_rules() -> None:
    cfg = RiskConfig()
    night_ts = datetime(2026, 12, 20, 2, 15, 0, tzinfo=UTC)
    tx = _tx(amount="9500.00", old_orig="10000.00", new_orig="500.00", at=night_ts)

    cp_seen = evaluate_new_counterparty_rule(_ctx(tx, seen_counterparty=True), cfg)
    assert cp_seen.triggered is False

    cp_new = evaluate_new_counterparty_rule(
        _ctx(tx, seen_counterparty=False, prior_tx_count=4, prior_avg_amount="500.00"), cfg
    )
    assert cp_new.triggered is True
    assert cp_new.score == 1.0

    night_res = evaluate_late_night_high_value_rule(_ctx(tx), cfg)
    assert night_res.triggered is True
    assert night_res.score >= 0.70

    day_res = evaluate_late_night_high_value_rule(_ctx(_tx(amount="9500.00", at=BASE_TS)), cfg)
    assert day_res.triggered is False


def test_rule_score_capping_and_tier_routing() -> None:
    cfg = RiskConfig()
    night_ts = datetime(2026, 12, 20, 2, 0, 0, tzinfo=UTC)
    extreme_tx = _tx(
        amount="180000.00",
        old_orig="180000.00",
        new_orig="0.00",
        old_dest="0.00",
        new_dest="0.00",
        at=night_ts,
    )
    results = evaluate_all_rules(
        _ctx(
            extreme_tx,
            vel_count=5,
            vel_recipients=4,
            is_burst=True,
            velocity_ratio=8.0,
            amount_ratio=6.0,
            seen_counterparty=False,
        ),
        cfg,
    )
    rule_score, raw_sum, was_capped = compute_rule_score(results)
    assert was_capped is True
    assert raw_sum > 1.0
    assert rule_score == 1.0

    assert classify_risk_tier(12.0, cfg) is RiskTier.LOW
    assert decide_routing(RiskTier.LOW) is RoutingDecision.AUTO_APPROVE
    assert classify_risk_tier(45.0, cfg) is RiskTier.MEDIUM
    assert decide_routing(RiskTier.MEDIUM) is RoutingDecision.QUEUE_REVIEW
    assert classify_risk_tier(65.0, cfg) is RiskTier.HIGH
    assert decide_routing(RiskTier.HIGH) is RoutingDecision.AUTO_INVESTIGATE
    assert classify_risk_tier(90.0, cfg) is RiskTier.CRITICAL
    assert decide_routing(RiskTier.CRITICAL) is RoutingDecision.AUTO_INVESTIGATE

    assert (
        compute_hybrid_score(
            fraud_probability=0.0,
            anomaly_score=0.0,
            rule_score=0.55,
            config=cfg,
            ml_available=False,
        )
        == 55.0
    )

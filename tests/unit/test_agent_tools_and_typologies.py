"""Unit tests for read-only forensic tools, typology matcher, aggregator, and LLM guardrails."""

from __future__ import annotations

import json
from datetime import datetime
from decimal import Decimal
from pathlib import Path

from sqlalchemy.orm import Session

from fraud_system.agent.aggregator import aggregate_evidence, compute_advisory_recommendation
from fraud_system.agent.models import AgentConfig
from fraud_system.agent.narrative import (
    DeterministicNarrativeGenerator,
    GuardedLLMNarrativeHook,
    create_narrative_generator,
)
from fraud_system.agent.tools import run_all_forensic_tools
from fraud_system.agent.typologies import match_typologies
from fraud_system.db.models import EvidenceSeverity, RecommendedAction, Transaction
from fraud_system.db.repositories import TransactionRepository

SAMPLE_FILE = Path(__file__).resolve().parents[2] / "data" / "sample" / "sample_transactions.json"


def _load_sample(session: Session) -> dict[str, Transaction]:
    repo = TransactionRepository(session)
    raw_items = json.loads(SAMPLE_FILE.read_text(encoding="utf-8"))
    created = repo.create_many(
        [
            Transaction(
                external_tx_id=item["external_tx_id"],
                tx_type=item["tx_type"],
                amount=Decimal(item["amount"]),
                currency=item["currency"],
                name_orig=item["name_orig"],
                old_balance_orig=Decimal(item["old_balance_orig"]),
                new_balance_orig=Decimal(item["new_balance_orig"]),
                name_dest=item["name_dest"],
                old_balance_dest=Decimal(item["old_balance_dest"]),
                new_balance_dest=Decimal(item["new_balance_dest"]),
                step=item["step"],
                timestamp=datetime.fromisoformat(item["timestamp"]),
                description=item["description"],
            )
            for item in raw_items
        ]
    )
    return {tx.external_tx_id: tx for tx in created}


def test_forensic_tools_are_read_only_and_detect_paired_chain(db_session: Session) -> None:
    tx_map = _load_sample(db_session)
    repo = TransactionRepository(db_session)
    cfg = AgentConfig()

    before_txs, before_total = repo.list_transactions(limit=50)
    tx5 = tx_map["SAMPLE-TX-0005"]
    outputs = run_all_forensic_tools(tx5, repo, cfg)
    after_txs, after_total = repo.list_transactions(limit=50)

    # Read-only invariant: identical row count and unchanged balances.
    assert after_total == before_total
    assert {t.id: t.new_balance_orig for t in before_txs} == {
        t.id: t.new_balance_orig for t in after_txs
    }
    assert len(outputs) == 6

    seq_tool = next(o for o in outputs if o.tool_name == "transaction_sequence_tool")
    assert seq_tool.summary_metrics["downstream_forwarding_found"] is True
    assert "SAMPLE-TX-0006" in seq_tool.referenced_tx_ids

    typologies = match_typologies(transaction=tx5, risk_assessment=None, tool_outputs=outputs)
    ids = {t.typology_id for t in typologies}
    assert "account_takeover_and_rapid_drain" in ids
    assert "suspicious_cash_out_sequence" in ids
    assert "mule_account_behavior" in ids

    agg = aggregate_evidence(risk_assessment=None, tool_outputs=outputs, config=cfg)
    assert "SAMPLE-TX-0005" in agg.evidence_refs
    assert "SAMPLE-TX-0006" in agg.evidence_refs
    assert agg.counts_by_severity[EvidenceSeverity.CRITICAL.value] >= 2
    assert agg.completeness_score < 1.0  # missing prior history & risk assessment penalized

    action, conf = compute_advisory_recommendation(
        risk_assessment=None, typologies=typologies, aggregated=agg
    )
    assert action in (RecommendedAction.BLOCK, RecommendedAction.HOLD)
    assert 0.5 <= conf <= 0.98


def test_structuring_cluster_detected_on_late_night_split_transfers(db_session: Session) -> None:
    tx_map = _load_sample(db_session)
    repo = TransactionRepository(db_session)
    tx9 = tx_map["SAMPLE-TX-0009"]
    outputs = run_all_forensic_tools(tx9, repo, AgentConfig())

    seq_tool = next(o for o in outputs if o.tool_name == "transaction_sequence_tool")
    assert seq_tool.summary_metrics["structuring_detected"] is True
    assert "SAMPLE-TX-0010" in seq_tool.referenced_tx_ids

    typologies = match_typologies(transaction=tx9, risk_assessment=None, tool_outputs=outputs)
    assert "structuring_or_split_transfers" in {t.typology_id for t in typologies}


def test_merchant_payment_records_limitation_without_false_typologies(db_session: Session) -> None:
    tx_map = _load_sample(db_session)
    repo = TransactionRepository(db_session)
    tx1 = tx_map["SAMPLE-TX-0001"]
    outputs = run_all_forensic_tools(tx1, repo, AgentConfig())

    bal_tool = next(o for o in outputs if o.tool_name == "balance_integrity_tool")
    assert bal_tool.summary_metrics["is_consistent"] is True
    assert any("merchant" in note.lower() for note in bal_tool.limitations)

    typologies = match_typologies(transaction=tx1, risk_assessment=None, tool_outputs=outputs)
    assert typologies == ()


def test_llm_hook_disabled_by_default_and_guarded_against_violations() -> None:
    default_gen = create_narrative_generator(llm_enabled=False)
    assert isinstance(default_gen, DeterministicNarrativeGenerator)
    assert default_gen.mode == "deterministic_template"

    sample_ctx = {
        "subject_transaction": {
            "tx_type": "TRANSFER",
            "external_tx_id": "TX-1",
            "amount": "1000.00",
            "currency": "USD",
            "name_orig": "C1",
            "name_dest": "C2",
        },
        "risk_assessment": None,
        "detected_typologies": [],
        "counts_by_severity": {"CRITICAL": 0, "HIGH": 1, "MEDIUM": 0, "LOW": 0, "INFO": 0},
        "recommended_action": "HOLD",
        "confidence": 0.72,
    }
    fallback_text = default_gen.generate_summary(sample_ctx)

    # Policy violation (claims autonomous fund blocking) -> falls back to template.
    bad_hook = GuardedLLMNarrativeHook(lambda _sys, _ctx: "Funds have been blocked automatically.")
    assert bad_hook.generate_summary(sample_ctx) == fallback_text

    # Exception in LLM callable -> falls back cleanly.
    err_hook = GuardedLLMNarrativeHook(
        lambda _sys, _ctx: (_ for _ in ()).throw(RuntimeError("boom"))
    )
    assert err_hook.generate_summary(sample_ctx) == fallback_text

    # Valid advisory-only summary passes through.
    good_hook = GuardedLLMNarrativeHook(
        lambda _sys, _ctx: "Advisory summary: review transfer TX-1 with analyst."
    )
    assert "Advisory summary" in good_hook.generate_summary(sample_ctx)

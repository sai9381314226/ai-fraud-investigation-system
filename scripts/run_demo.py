"""Repeatable, non-destructive one-command demo for the AI Fraud Investigation System.

Flow:
1. Initialize SQL database schema safely (never drops or resets existing data).
2. Seed sample transactions idempotently (skips existing external_tx_id values).
3. Load persisted ML artifacts (optionally train synthetic artifacts with --auto-train).
4. Run hybrid risk scoring with deduplication for the active model version.
5. Run read-only autonomous investigations for eligible HIGH/CRITICAL assessments.
6. Write generated JSON & Markdown investigation reports to disk.
7. Compute and print grounded KPI analytics from the SQL database.
8. Print API server startup and interactive docs URLs.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

from fraud_system.agent.investigator import FraudInvestigationAgent
from fraud_system.agent.models import AgentConfig
from fraud_system.api.schemas import TransactionCreate
from fraud_system.core.config import get_settings
from fraud_system.core.exceptions import DuplicateTransactionError, ModelNotLoadedError
from fraud_system.core.logging import configure_logging
from fraud_system.db.repositories import (
    AnalyticsRepository,
    AuditLogRepository,
    InvestigationCaseRepository,
    InvestigationEvidenceRepository,
    RiskAssessmentRepository,
    TransactionRepository,
)
from fraud_system.db.session import create_db_engine, create_session_factory, init_db
from fraud_system.ml.data_generator import PaySimGeneratorConfig, generate_paysim_dataset
from fraud_system.ml.predictor import FraudModelPredictor
from fraud_system.ml.train import TrainingConfig, train_fraud_pipeline
from fraud_system.risk.models import RiskConfig
from fraud_system.risk.scorer import HybridRiskScorer
from fraud_system.services.transaction_service import TransactionService

logger = logging.getLogger("run_demo")

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SAMPLE_PATH = REPO_ROOT / "data" / "sample" / "sample_transactions.json"
DEFAULT_REPORTS_DIR = REPO_ROOT / "docs" / "demo_reports"


def run_demo(
    *,
    database_url: str | None = None,
    model_dir: Path | None = None,
    sample_path: Path = DEFAULT_SAMPLE_PATH,
    reports_dir: Path = DEFAULT_REPORTS_DIR,
    auto_train: bool = False,
    api_host: str = "localhost",
    api_port: int = 8000,
) -> dict[str, Any]:
    """Execute the full idempotent Phase 1–6 demonstration workflow and return summary data."""
    settings = get_settings()
    db_url = database_url or settings.database_url
    target_model_dir = model_dir or Path(settings.model_dir)

    if not sample_path.exists():
        raise FileNotFoundError(f"Sample data file not found: {sample_path}")

    raw_records = json.loads(sample_path.read_text(encoding="utf-8"))
    if not isinstance(raw_records, list):
        raise ValueError("Sample data JSON must contain a list of transaction objects.")

    # 1. Safe, non-destructive schema initialization
    engine = create_db_engine(db_url)
    init_db(engine)
    session_factory = create_session_factory(engine)

    # 2. Load ML artifacts (or auto-train when explicitly requested)
    predictor = FraudModelPredictor(model_dir=target_model_dir)
    try:
        predictor.load()
    except ModelNotLoadedError:
        if not auto_train:
            engine.dispose()
            raise
        logger.info("ML artifacts missing in %s; training synthetic pipeline", target_model_dir)
        synthetic_df = generate_paysim_dataset(PaySimGeneratorConfig())
        train_fraud_pipeline(
            synthetic_df,
            TrainingConfig(output_dir=str(target_model_dir), random_state=42),
            dataset_description="demo_auto_trained_synthetic_paysim",
        )
        predictor.load()

    inserted = 0
    skipped = 0
    written_reports: list[Path] = []

    try:
        with session_factory() as session:
            tx_repo = TransactionRepository(session)
            risk_repo = RiskAssessmentRepository(session)
            case_repo = InvestigationCaseRepository(session)
            ev_repo = InvestigationEvidenceRepository(session)
            audit_repo = AuditLogRepository(session)
            analytics_repo = AnalyticsRepository(session)
            tx_service = TransactionService(tx_repo)

            # 3. Idempotent sample transaction seeding
            sample_tx_ids: list[str] = []
            for raw in raw_records:
                payload = TransactionCreate.model_validate(raw)
                try:
                    tx = tx_service.ingest_transaction(payload)
                    inserted += 1
                    sample_tx_ids.append(tx.id)
                except DuplicateTransactionError:
                    skipped += 1
                    assert payload.external_tx_id is not None
                    existing = tx_repo.get_by_external_id(payload.external_tx_id)
                    if existing is not None:
                        sample_tx_ids.append(existing.id)

            # 4. Deduplicated hybrid risk scoring
            scorer = HybridRiskScorer(
                transaction_repo=tx_repo,
                risk_repo=risk_repo,
                audit_repo=audit_repo,
                predictor=predictor,
                config=RiskConfig.from_settings(settings),
            )
            risk_results = scorer.assess_batch(sample_tx_ids, actor="demo_script")
            risk_new = sum(1 for r in risk_results if not r.reused_existing)
            risk_reused = sum(1 for r in risk_results if r.reused_existing)

            # 5. Deduplicated read-only investigation of eligible HIGH/CRITICAL assessments
            agent = FraudInvestigationAgent(
                transaction_repo=tx_repo,
                risk_repo=risk_repo,
                case_repo=case_repo,
                evidence_repo=ev_repo,
                audit_repo=audit_repo,
                config=AgentConfig.from_settings(settings),
            )
            inv_results = agent.investigate_eligible_batch(actor="demo_script")
            inv_new = sum(1 for r in inv_results if not r.reused_existing)
            inv_reused = sum(1 for r in inv_results if r.reused_existing)

            # 6. Persist readable report copies for demonstration
            reports_dir.mkdir(parents=True, exist_ok=True)
            for result in inv_results:
                md_path = reports_dir / f"{result.external_tx_id}_report.md"
                json_path = reports_dir / f"{result.external_tx_id}_report.json"
                md_path.write_text(result.report_markdown, encoding="utf-8")
                json_path.write_text(
                    json.dumps(result.report_json, indent=2, default=str), encoding="utf-8"
                )
                written_reports.extend([md_path, json_path])

            # 7. Grounded SQL analytics summary
            analytics = analytics_repo.get_summary(bucket="day")
    finally:
        engine.dispose()

    summary: dict[str, Any] = {
        "database_url": db_url,
        "model_version": str(predictor.metadata["model_version"]),
        "selected_model": str(predictor.metadata["selected_model"]),
        "seeding": {"inserted": inserted, "skipped": skipped},
        "risk_scoring": {
            "total": len(risk_results),
            "new": risk_new,
            "reused": risk_reused,
            "items": [
                {
                    "external_tx_id": r.external_tx_id,
                    "risk_score": r.risk_score,
                    "risk_tier": r.risk_tier.value,
                    "routing_decision": r.routing_decision.value,
                    "reused": r.reused_existing,
                }
                for r in sorted(risk_results, key=lambda x: x.external_tx_id)
            ],
        },
        "investigations": {
            "total": len(inv_results),
            "new": inv_new,
            "reused": inv_reused,
            "cases": [
                {
                    "case_number": r.case_number,
                    "external_tx_id": r.external_tx_id,
                    "status": r.status.value,
                    "recommended_action": r.recommended_action.value,
                    "confidence": r.confidence,
                    "evidence_count": r.evidence_count,
                    "typologies": list(r.detected_typologies),
                    "reused": r.reused_existing,
                }
                for r in sorted(inv_results, key=lambda x: x.external_tx_id)
            ],
        },
        "reports_written": [str(p) for p in written_reports],
        "analytics": analytics,
        "api_urls": {
            "swagger_ui": f"http://{api_host}:{api_port}/docs",
            "redoc": f"http://{api_host}:{api_port}/redoc",
            "health": f"http://{api_host}:{api_port}{settings.api_v1_prefix}/health",
            "analytics": f"http://{api_host}:{api_port}{settings.api_v1_prefix}/analytics/summary",
            "cases": f"http://{api_host}:{api_port}{settings.api_v1_prefix}/investigations/cases",
            "audit_logs": f"http://{api_host}:{api_port}{settings.api_v1_prefix}/audit-logs",
        },
    }
    return summary


def _print_report(summary: dict[str, Any]) -> None:
    print("\n=== AI Fraud Investigation System — End-to-End Demo ===")
    print(f"Database      : {summary['database_url']}")
    print(f"ML Model      : {summary['selected_model']} ({summary['model_version']})")
    seed = summary["seeding"]
    print(f"Transactions  : inserted={seed['inserted']}, skipped={seed['skipped']}")
    risk = summary["risk_scoring"]
    print(f"Risk Scoring  : total={risk['total']} (new={risk['new']}, reused={risk['reused']})")
    for item in risk["items"]:
        print(
            f"  - {item['external_tx_id']:14s} | score={item['risk_score']:5.2f} "
            f"| {item['risk_tier']:8s} | {item['routing_decision']:16s}"
            + (" [reused]" if item["reused"] else "")
        )
    inv = summary["investigations"]
    print(f"Investigations: total={inv['total']} (new={inv['new']}, reused={inv['reused']})")
    for case in inv["cases"]:
        print(
            f"  - {case['case_number']} | {case['external_tx_id']} | "
            f"{case['status']} | advisory={case['recommended_action']} "
            f"(conf={case['confidence']:.2f}, evidence={case['evidence_count']})"
            + (" [reused]" if case["reused"] else "")
        )

    tx_stats = summary["analytics"]["transactions"]
    ra_stats = summary["analytics"]["risk_assessments"]
    inv_stats = summary["analytics"]["investigations"]
    print("\n--- Analytics Snapshot ---")
    print(
        f"  Total transactions : {tx_stats['total_transactions']} "
        f"(vol={tx_stats['total_volume']})"
    )
    print(f"  Assessed high-risk : {ra_stats['assessed_high_risk_transactions']} distinct tx")
    print(f"  Confirmed fraud    : {inv_stats['confirmed_fraud_cases']} (analyst-confirmed)")
    print(f"  Pending review     : {inv_stats['status_distribution']['PENDING_REVIEW']} case(s)")

    print("\n--- Generated Reports ---")
    for path in summary["reports_written"]:
        print(f"  {path}")

    print("\n--- Start API Server & Explore ---")
    print("  uvicorn fraud_system.api.main:app --reload --host 0.0.0.0 --port 8000")
    for label, url in summary["api_urls"].items():
        print(f"  {label:12s}: {url}")
    print()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the repeatable, non-destructive end-to-end fraud investigation demo."
    )
    parser.add_argument("--database-url", type=str, default=None, help="Override DATABASE_URL.")
    parser.add_argument("--model-dir", type=Path, default=None, help="Override MODEL_DIR.")
    parser.add_argument(
        "--sample-path", type=Path, default=DEFAULT_SAMPLE_PATH, help="Sample JSON path."
    )
    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=DEFAULT_REPORTS_DIR,
        help="Directory for demo report copies.",
    )
    parser.add_argument(
        "--auto-train",
        action="store_true",
        help="Automatically train synthetic ML artifacts if missing from --model-dir.",
    )
    return parser.parse_args()


def main() -> int:
    configure_logging(log_level="WARNING", log_format="console")
    args = parse_args()
    try:
        summary = run_demo(
            database_url=args.database_url,
            model_dir=args.model_dir,
            sample_path=args.sample_path,
            reports_dir=args.reports_dir,
            auto_train=args.auto_train,
        )
    except ModelNotLoadedError as exc:
        print(f"ERROR: {exc.message}")
        print("Run `python scripts/train_model.py` or re-run with `--auto-train`.")
        return 1

    _print_report(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

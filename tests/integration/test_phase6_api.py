"""Integration and end-to-end tests for Phase 6 accounts, analytics, audit, and OpenAPI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from fraud_system.api.main import create_app
from fraud_system.core.config import Settings
from fraud_system.ml.data_generator import PaySimGeneratorConfig, generate_paysim_dataset
from fraud_system.ml.train import TrainingConfig, train_fraud_pipeline

SAMPLE_FILE = Path(__file__).resolve().parents[2] / "data" / "sample" / "sample_transactions.json"


@pytest.fixture(scope="module")
def phase6_model_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    model_dir = tmp_path_factory.mktemp("phase6_models")
    df = generate_paysim_dataset(
        PaySimGeneratorConfig(n_samples=2000, n_steps=100, fraud_rate=0.04, seed=42)
    )
    train_fraud_pipeline(
        df,
        TrainingConfig(output_dir=str(model_dir), model_version="phase6-test-v1", random_state=42),
    )
    return model_dir


def test_phase6_end_to_end_accounts_analytics_audit_and_openapi(
    tmp_path: Path, phase6_model_dir: Path
) -> None:
    settings = Settings(
        environment="test",
        database_url=f"sqlite:///{tmp_path / 'phase6_e2e.db'}",
        model_dir=str(phase6_model_dir),
        agent_llm_enabled=False,
    )
    sample_records: list[dict[str, Any]] = json.loads(SAMPLE_FILE.read_text(encoding="utf-8"))

    with TestClient(create_app(settings_override=settings)) as client:
        # 1. OpenAPI docs and security headers
        openapi = client.get("/openapi.json")
        assert openapi.status_code == 200
        assert openapi.headers["X-Content-Type-Options"] == "nosniff"
        assert openapi.headers["X-Frame-Options"] == "DENY"
        assert openapi.headers["Referrer-Policy"] == "no-referrer"
        tag_names = {tag["name"] for tag in openapi.json()["tags"]}
        assert {
            "Health",
            "Transactions",
            "Accounts",
            "Risk Scoring",
            "Investigations",
            "Analytics",
            "Audit Logs",
        }.issubset(tag_names)

        # 2. Ingest -> Score -> Investigate eligible -> Human review one case
        ingest = client.post("/api/v1/transactions/batch", json={"transactions": sample_records})
        assert ingest.status_code == 201
        tx_by_ext = {t["external_tx_id"]: t["id"] for t in ingest.json()["transactions"]}

        score = client.post(
            "/api/v1/risk/assessments/batch",
            json={"transaction_ids": list(tx_by_ext.values())},
        )
        assert score.status_code == 201

        investigate = client.post("/api/v1/investigations/batch", json={"limit": 10})
        assert investigate.status_code == 201
        cases_by_tx = {c["transaction_id"]: c["id"] for c in investigate.json()["cases"]}
        tx5_case_id = cases_by_tx[tx_by_ext["SAMPLE-TX-0005"]]

        review = client.patch(
            f"/api/v1/investigations/cases/{tx5_case_id}/review",
            json={
                "decision": "CONFIRM_FRAUD",
                "notes": "Confirmed mule cash-out sequence.",
                "actor": "senior_analyst",
                "close_case": True,
            },
        )
        assert review.status_code == 200

        # 3. Account history, pagination, validation
        hist = client.get(
            "/api/v1/accounts/C1001002001/history",
            params={"direction": "sent", "limit": 2, "offset": 0},
        )
        assert hist.status_code == 200
        hist_body = hist.json()
        assert hist_body["total"] == 3
        assert len(hist_body["items"]) == 2
        assert all(item["direction"] == "SENT" for item in hist_body["items"])

        assert client.get("/api/v1/accounts/bad;id/history").status_code == 422
        assert (
            client.get(
                "/api/v1/accounts/C1001002001/history",
                params={
                    "start_time": "2026-12-25T00:00:00Z",
                    "end_time": "2026-12-20T00:00:00Z",
                },
            ).status_code
            == 422
        )

        # 4. Account summary (existing and empty valid account)
        summary = client.get("/api/v1/accounts/C1001002001/summary")
        assert summary.status_code == 200
        s_body = summary.json()
        assert s_body["transaction_count"] == 3
        assert s_body["sent_count"] == 3
        assert s_body["total_outgoing"] == "1174.50"
        assert s_body["unique_counterparties"] == 3
        assert s_body["first_transaction_at"] is not None

        empty_summary = client.get("/api/v1/accounts/C999999999/summary")
        assert empty_summary.status_code == 200
        assert empty_summary.json()["transaction_count"] == 0

        # 5. Velocity & burst endpoints
        vel = client.get(
            "/api/v1/accounts/C8008009001/velocity",
            params={"window_minutes": 60, "direction": "sent"},
        )
        assert vel.status_code == 200
        assert vel.json()["tx_count"] == 2
        assert vel.json()["min_gap_seconds"] == 480.0

        burst = client.get(
            "/api/v1/accounts/C8008009001/burst",
            params={"window_minutes": 60, "baseline_window_hours": 24},
        )
        assert burst.status_code == 200
        assert "is_burst" in burst.json()

        # 6. Balance integrity endpoint
        bal_bad = client.get("/api/v1/accounts/C4004005001/balance-integrity")
        assert bal_bad.status_code == 200
        assert bal_bad.json()["anomaly_count"] == 1
        assert bal_bad.json()["drain_count"] == 1
        assert bal_bad.json()["findings"][0]["external_tx_id"] == "SAMPLE-TX-0005"

        bal_ok = client.get("/api/v1/accounts/C1001002001/balance-integrity")
        assert bal_ok.status_code == 200
        assert bal_ok.json()["anomaly_count"] == 0

        # 7. Analytics summary endpoint
        analytics = client.get("/api/v1/analytics/summary", params={"bucket": "day"})
        assert analytics.status_code == 200
        a_body = analytics.json()
        assert a_body["transactions"]["total_transactions"] == len(sample_records)
        assert a_body["risk_assessments"]["total_assessments"] == len(sample_records)
        assert a_body["risk_assessments"]["assessed_high_risk_transactions"] >= 2
        assert a_body["investigations"]["confirmed_fraud_cases"] == 1
        assert a_body["investigations"]["unreviewed_cases"] >= 1
        assert len(a_body["trends"]["risk_assessments"]) >= 1
        assert len(a_body["trends"]["investigation_cases"]) >= 1
        assert "NOT confirmed fraud" in a_body["kpi_definitions"]["assessed_high_risk_transactions"]

        assert (
            client.get(
                "/api/v1/analytics/summary",
                params={
                    "start_time": "2026-12-30T00:00:00Z",
                    "end_time": "2026-12-01T00:00:00Z",
                },
            ).status_code
            == 422
        )

        # 8. Audit logs read-only + append-only enforcement
        audit = client.get(
            "/api/v1/audit-logs",
            params={
                "entity_type": "INVESTIGATION_CASE",
                "entity_id": tx5_case_id,
                "actor": "senior_analyst",
            },
        )
        assert audit.status_code == 200
        assert audit.json()["total"] == 1
        assert audit.json()["items"][0]["action"] == "ANALYST_REVIEWED_CASE"
        # Ensure raw analyst notes text is not leaked inside audit payload.
        assert "notes" not in audit.json()["items"][0]["payload"]

        # Append-only: no mutation HTTP methods exist on /api/v1/audit-logs.
        assert client.post("/api/v1/audit-logs", json={}).status_code == 405
        assert client.delete("/api/v1/audit-logs").status_code == 405
        assert client.patch("/api/v1/audit-logs").status_code == 405

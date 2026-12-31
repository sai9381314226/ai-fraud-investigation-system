"""Integration tests for the FastAPI /api/v1 endpoints."""

import json
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

SAMPLE_FILE = Path(__file__).resolve().parents[2] / "data" / "sample" / "sample_transactions.json"


def test_root_returns_service_metadata(test_client: TestClient) -> None:
    response = test_client.get("/")
    assert response.status_code == 200
    body = response.json()
    assert body["dashboard"] == "/dashboard"
    assert body["docs"] == "/docs"
    assert body["health"] == "/api/v1/health"


def test_dashboard_returns_html(test_client: TestClient) -> None:
    response = test_client.get("/dashboard")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "AI Fraud Investigation System" in response.text
    assert "/api/v1/analytics/summary" in response.text


def test_health_check_reports_connected_db(test_client: TestClient) -> None:
    response = test_client.get("/api/v1/health", headers={"X-Request-ID": "health-req-1"})
    assert response.status_code == 200
    assert response.headers["X-Request-ID"] == "health-req-1"
    body = response.json()
    assert body["status"] == "ok"
    assert body["database"] == "connected"


def test_ingest_and_fetch_transaction(
    test_client: TestClient, sample_tx_payload: dict[str, Any]
) -> None:
    create_resp = test_client.post("/api/v1/transactions", json=sample_tx_payload)
    assert create_resp.status_code == 201
    created = create_resp.json()
    assert created["external_tx_id"] == sample_tx_payload["external_tx_id"]
    assert created["amount"] == "1250.50"
    assert created["tx_type"] == "TRANSFER"
    assert "X-Request-ID" in create_resp.headers

    tx_id = created["id"]
    get_resp = test_client.get(f"/api/v1/transactions/{tx_id}")
    assert get_resp.status_code == 200
    assert get_resp.json()["id"] == tx_id


def test_duplicate_transaction_returns_409(
    test_client: TestClient, sample_tx_payload: dict[str, Any]
) -> None:
    first = test_client.post("/api/v1/transactions", json=sample_tx_payload)
    assert first.status_code == 201

    second = test_client.post("/api/v1/transactions", json=sample_tx_payload)
    assert second.status_code == 409
    error = second.json()["error"]
    assert error["code"] == "DUPLICATE_TRANSACTION"
    assert error["request_id"] == second.headers["X-Request-ID"]


def test_invalid_transaction_returns_structured_422(
    test_client: TestClient, sample_tx_payload: dict[str, Any]
) -> None:
    bad_payload = {
        **sample_tx_payload,
        "amount": "-50.00",
        "tx_type": "NOT_A_TYPE",
    }
    response = test_client.post("/api/v1/transactions", json=bad_payload)
    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "VALIDATION_ERROR"
    assert len(error["details"]) >= 2
    assert error["request_id"] == response.headers["X-Request-ID"]


def test_get_missing_transaction_returns_404(test_client: TestClient) -> None:
    response = test_client.get("/api/v1/transactions/does-not-exist-id")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "RESOURCE_NOT_FOUND"


def test_batch_ingest_sample_dataset_and_filter(test_client: TestClient) -> None:
    sample_records = json.loads(SAMPLE_FILE.read_text(encoding="utf-8"))
    batch_resp = test_client.post(
        "/api/v1/transactions/batch",
        json={"transactions": sample_records},
    )
    assert batch_resp.status_code == 201
    assert batch_resp.json()["ingested_count"] == len(sample_records)

    list_resp = test_client.get(
        "/api/v1/transactions",
        params={"tx_type": "TRANSFER", "min_amount": "9000.00"},
    )
    assert list_resp.status_code == 200
    body = list_resp.json()
    assert body["total"] == 3
    assert all(item["tx_type"] == "TRANSFER" for item in body["items"])


def test_batch_ingest_with_internal_duplicate_returns_409(
    test_client: TestClient, sample_tx_payload: dict[str, Any]
) -> None:
    resp = test_client.post(
        "/api/v1/transactions/batch",
        json={"transactions": [sample_tx_payload, sample_tx_payload]},
    )
    assert resp.status_code == 409
    assert resp.json()["error"]["code"] == "DUPLICATE_TRANSACTION"

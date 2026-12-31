"""Unit tests for Pydantic v2 transaction input validation."""

from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

import pytest
from pydantic import ValidationError

from fraud_system.api.schemas import TransactionBatchRequest, TransactionCreate
from fraud_system.db.models import TransactionType


def test_valid_transaction_normalizes_fields(sample_tx_payload: dict[str, Any]) -> None:
    payload = {
        **sample_tx_payload,
        "tx_type": "  transfer ",
        "currency": " inr ",
        "amount": "250.5",
        "timestamp": "2026-12-20T12:00:00",  # naive -> UTC
    }
    tx = TransactionCreate.model_validate(payload)
    assert tx.tx_type is TransactionType.TRANSFER
    assert tx.currency == "INR"
    assert tx.amount == Decimal("250.50")
    assert tx.timestamp.tzinfo == UTC


@pytest.mark.parametrize("bad_amount", ["0", "0.00", "-10.50", "10.123", "NaN", "Infinity"])
def test_invalid_amount_rejected(sample_tx_payload: dict[str, Any], bad_amount: str) -> None:
    payload = {**sample_tx_payload, "amount": bad_amount}
    with pytest.raises(ValidationError):
        TransactionCreate.model_validate(payload)


def test_amount_above_configured_limit_rejected(sample_tx_payload: dict[str, Any]) -> None:
    payload = {**sample_tx_payload, "amount": "999999999.99"}
    with pytest.raises(ValidationError):
        TransactionCreate.model_validate(payload)


@pytest.mark.parametrize("bad_type", ["", "WIRE", "CRYPTO", "REFUND", 123])
def test_invalid_tx_type_rejected(sample_tx_payload: dict[str, Any], bad_type: Any) -> None:
    payload = {**sample_tx_payload, "tx_type": bad_type}
    with pytest.raises(ValidationError):
        TransactionCreate.model_validate(payload)


@pytest.mark.parametrize("bad_account", ["", "A1", "123456", "C123;DROP TABLE", "bad space"])
def test_invalid_account_ids_rejected(sample_tx_payload: dict[str, Any], bad_account: str) -> None:
    with pytest.raises(ValidationError):
        TransactionCreate.model_validate({**sample_tx_payload, "name_orig": bad_account})
    with pytest.raises(ValidationError):
        TransactionCreate.model_validate({**sample_tx_payload, "name_dest": bad_account})


def test_self_transfer_rejected(sample_tx_payload: dict[str, Any]) -> None:
    payload = {**sample_tx_payload, "name_dest": sample_tx_payload["name_orig"].lower()}
    with pytest.raises(ValidationError, match="different accounts"):
        TransactionCreate.model_validate(payload)


def test_future_timestamp_rejected(sample_tx_payload: dict[str, Any]) -> None:
    future_ts = (datetime.now(UTC) + timedelta(days=1)).isoformat()
    with pytest.raises(ValidationError, match="future"):
        TransactionCreate.model_validate({**sample_tx_payload, "timestamp": future_ts})


def test_pre_2000_timestamp_rejected(sample_tx_payload: dict[str, Any]) -> None:
    with pytest.raises(ValidationError, match="2000-01-01"):
        TransactionCreate.model_validate({**sample_tx_payload, "timestamp": "1999-12-31T23:59:59Z"})


def test_negative_balance_rejected(sample_tx_payload: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        TransactionCreate.model_validate({**sample_tx_payload, "old_balance_orig": "-1.00"})


def test_extra_unknown_field_rejected(sample_tx_payload: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        TransactionCreate.model_validate({**sample_tx_payload, "unexpected_field": "x"})


def test_empty_batch_rejected() -> None:
    with pytest.raises(ValidationError):
        TransactionBatchRequest.model_validate({"transactions": []})


def test_oversized_batch_rejected(sample_tx_payload: dict[str, Any]) -> None:
    items = [{**sample_tx_payload, "external_tx_id": f"BATCH-{i:04d}"} for i in range(101)]
    with pytest.raises(ValidationError, match="maximum limit"):
        TransactionBatchRequest.model_validate({"transactions": items})

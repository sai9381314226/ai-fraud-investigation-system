"""Unit tests for configuration and structured logging."""

import json
import logging

import pytest
from pydantic import ValidationError

from fraud_system.core.config import Settings
from fraud_system.core.logging import JsonLogFormatter, set_request_id


def test_settings_normalizes_api_prefix() -> None:
    settings = Settings(api_v1_prefix="/api/v1/")
    assert settings.api_v1_prefix == "/api/v1"


def test_settings_rejects_prefix_without_leading_slash() -> None:
    with pytest.raises(ValidationError):
        Settings(api_v1_prefix="api/v1")


def test_json_log_formatter_includes_request_id_and_context() -> None:
    formatter = JsonLogFormatter()
    set_request_id("req-abc-123")
    try:
        record = logging.LogRecord(
            name="fraud_system.test",
            level=logging.INFO,
            pathname=__file__,
            lineno=10,
            msg="Transaction processed",
            args=(),
            exc_info=None,
        )
        record.transaction_id = "tx-99"
        rendered = json.loads(formatter.format(record))
    finally:
        set_request_id(None)

    assert rendered["level"] == "INFO"
    assert rendered["message"] == "Transaction processed"
    assert rendered["request_id"] == "req-abc-123"
    assert rendered["context"]["transaction_id"] == "tx-99"
    assert "timestamp" in rendered

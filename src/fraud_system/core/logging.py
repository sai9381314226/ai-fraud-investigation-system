"""Structured JSON and console logging with correlation ID propagation."""

from __future__ import annotations

import json
import logging
import sys
from contextvars import ContextVar
from datetime import UTC, datetime
from typing import Any

# Stores the active HTTP request correlation ID across async/sync call stacks.
_request_id_ctx: ContextVar[str | None] = ContextVar("request_id", default=None)

# Standard LogRecord attributes excluded when copying custom `extra` fields.
_RESERVED_RECORD_ATTRS = frozenset(
    {
        "args",
        "asctime",
        "created",
        "exc_info",
        "exc_text",
        "filename",
        "funcName",
        "levelname",
        "levelno",
        "lineno",
        "module",
        "msecs",
        "message",
        "msg",
        "name",
        "pathname",
        "process",
        "processName",
        "relativeCreated",
        "stack_info",
        "thread",
        "threadName",
        "taskName",
    }
)


def set_request_id(request_id: str | None) -> None:
    """Bind a correlation/request ID to the current execution context."""
    _request_id_ctx.set(request_id)


def get_request_id() -> str | None:
    """Return the active correlation/request ID, if set."""
    return _request_id_ctx.get()


class JsonLogFormatter(logging.Formatter):
    """Formats log records as single-line JSON objects suitable for log aggregators."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }

        request_id = get_request_id()
        if request_id is not None:
            payload["request_id"] = request_id

        extra_fields = {
            key: value
            for key, value in record.__dict__.items()
            if key not in _RESERVED_RECORD_ATTRS and not key.startswith("_")
        }
        if extra_fields:
            payload["context"] = extra_fields

        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)

        return json.dumps(payload, default=str)


class ConsoleLogFormatter(logging.Formatter):
    """Human-readable log formatter for local development."""

    def format(self, record: logging.LogRecord) -> str:
        timestamp = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S")
        request_id = get_request_id()
        rid_part = f" [rid={request_id}]" if request_id else ""
        base = (
            f"{timestamp} | {record.levelname:<8} | {record.name}{rid_part} | {record.getMessage()}"
        )
        if record.exc_info:
            return f"{base}\n{self.formatException(record.exc_info)}"
        return base


def configure_logging(log_level: str = "INFO", log_format: str = "json") -> None:
    """Configure root application logging without duplicating handlers."""
    root_logger = logging.getLogger()
    root_logger.setLevel(log_level.upper())

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        ConsoleLogFormatter() if log_format.lower() == "console" else JsonLogFormatter()
    )

    root_logger.handlers.clear()
    root_logger.addHandler(handler)

    # Keep third-party access loggers aligned with the configured level.
    logging.getLogger("uvicorn.access").setLevel(log_level.upper())
    logging.getLogger("sqlalchemy.engine").setLevel("WARNING")

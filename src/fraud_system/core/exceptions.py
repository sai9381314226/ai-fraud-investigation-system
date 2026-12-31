"""Domain exception hierarchy mapped to consistent HTTP error responses."""

from __future__ import annotations

from typing import Any


class AppError(Exception):
    """Base class for all application-level domain errors."""

    status_code: int = 500
    error_code: str = "INTERNAL_ERROR"

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        error_code: str | None = None,
        details: list[dict[str, Any]] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        if status_code is not None:
            self.status_code = status_code
        if error_code is not None:
            self.error_code = error_code
        self.details = details or []


class DomainValidationError(AppError):
    """Raised when domain-level invariants or input constraints are violated."""

    status_code = 422
    error_code = "DOMAIN_VALIDATION_ERROR"


class ResourceNotFoundError(AppError):
    """Raised when a requested entity does not exist in storage."""

    status_code = 404
    error_code = "RESOURCE_NOT_FOUND"


class DuplicateTransactionError(AppError):
    """Raised when attempting to ingest a transaction with an existing external ID."""

    status_code = 409
    error_code = "DUPLICATE_TRANSACTION"


class DuplicateCaseError(AppError):
    """Raised when creating an investigation case that violates uniqueness constraints."""

    status_code = 409
    error_code = "DUPLICATE_CASE"


class InvalidStateTransitionError(AppError):
    """Raised when attempting an illegal workflow status transition on a case."""

    status_code = 409
    error_code = "INVALID_STATE_TRANSITION"


class DatabaseError(AppError):
    """Raised when an unexpected database failure occurs."""

    status_code = 500
    error_code = "DATABASE_ERROR"


class ModelNotLoadedError(AppError):
    """Raised when ML model artifacts are missing, invalid, or cannot be loaded."""

    status_code = 503
    error_code = "MODEL_NOT_LOADED"


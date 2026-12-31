"""Pydantic v2 request and response schemas with strict financial validation."""

from __future__ import annotations

import re
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from fraud_system.core.config import get_settings
from fraud_system.db.models import TransactionType

_ACCOUNT_ID_PATTERN = re.compile(r"^[A-Za-z][A-Za-z0-9_-]{3,63}$")
_EXTERNAL_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{3,63}$")
_CURRENCY_PATTERN = re.compile(r"^[A-Z]{3}$")
_MIN_TIMESTAMP = datetime(2000, 1, 1, tzinfo=UTC)


def _validate_money_value(value: Decimal, *, allow_zero: bool, field_name: str) -> Decimal:
    """Validate finiteness, sign, max precision (2 decimals), and configured upper bound."""
    if not value.is_finite():
        raise ValueError(f"{field_name} must be a finite decimal number.")
    if allow_zero:
        if value < Decimal("0"):
            raise ValueError(f"{field_name} cannot be negative.")
    elif value <= Decimal("0"):
        raise ValueError(f"{field_name} must be greater than zero.")

    # Reject excess fractional digits (e.g., 10.123) while allowing 10.50 or 10.
    exponent = value.normalize().as_tuple().exponent
    if isinstance(exponent, int) and exponent < -2:
        raise ValueError(f"{field_name} must have at most 2 decimal places.")

    max_amount = get_settings().max_transaction_amount
    if value > max_amount:
        raise ValueError(f"{field_name} exceeds maximum allowed value of {max_amount}.")

    return value.quantize(Decimal("0.01"))


class ErrorDetail(BaseModel):
    """Structured error body returned by all exception handlers."""

    code: str
    message: str
    request_id: str | None = None
    details: list[dict[str, Any]] = Field(default_factory=list)


class ErrorResponse(BaseModel):
    """Top-level error envelope."""

    error: ErrorDetail


class HealthResponse(BaseModel):
    """Service liveness and database connectivity response."""

    status: str
    app_name: str
    version: str
    environment: str
    database: str
    model_status: str = "unavailable"
    timestamp: datetime


class TransactionCreate(BaseModel):
    """Input payload for ingesting a financial transaction."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    external_tx_id: str | None = Field(
        default=None,
        description="Optional unique idempotency key from upstream payment system.",
        examples=["TXN-20261231-0001"],
    )
    tx_type: TransactionType = Field(
        ...,
        description="Transaction category: PAYMENT, TRANSFER, CASH_OUT, DEBIT, or CASH_IN.",
        examples=["TRANSFER"],
    )
    amount: Decimal = Field(
        ...,
        description="Positive monetary amount (max 2 decimal places).",
        examples=["1250.50"],
    )
    currency: str = Field(
        default="USD",
        description="3-letter ISO-4217 currency code.",
        examples=["USD"],
    )
    name_orig: str = Field(
        ...,
        description="Originating sender account identifier (e.g., PaySim 'C1231006815').",
        examples=["C1231006815"],
    )
    old_balance_orig: Decimal | None = Field(
        default=None,
        description="Sender balance before the transaction.",
        examples=["5000.00"],
    )
    new_balance_orig: Decimal | None = Field(
        default=None,
        description="Sender balance after the transaction.",
        examples=["3749.50"],
    )
    name_dest: str = Field(
        ...,
        description="Recipient account identifier (e.g., 'M1979787155' or 'C88990011').",
        examples=["C8899001122"],
    )
    old_balance_dest: Decimal | None = Field(
        default=None,
        description="Recipient balance before the transaction.",
        examples=["200.00"],
    )
    new_balance_dest: Decimal | None = Field(
        default=None,
        description="Recipient balance after the transaction.",
        examples=["1450.50"],
    )
    step: int | None = Field(
        default=None,
        ge=1,
        le=100_000,
        description="Optional PaySim simulation hour index (>= 1).",
        examples=[1],
    )
    timestamp: datetime = Field(
        ...,
        description="ISO-8601 transaction timestamp (normalized to UTC).",
        examples=["2026-12-30T10:15:00Z"],
    )
    description: str | None = Field(
        default=None,
        max_length=500,
        description="Optional human-readable memo or channel description.",
        examples=["Wire transfer to savings account"],
    )

    @field_validator("external_tx_id")
    @classmethod
    def validate_external_tx_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not _EXTERNAL_ID_PATTERN.match(value):
            raise ValueError(
                "external_tx_id must be 4-64 characters using letters, digits, '_' or '-'."
            )
        return value

    @field_validator("tx_type", mode="before")
    @classmethod
    def normalize_tx_type(cls, value: Any) -> Any:
        if isinstance(value, str):
            return value.strip().upper()
        return value

    @field_validator("amount")
    @classmethod
    def validate_amount(cls, value: Decimal) -> Decimal:
        return _validate_money_value(value, allow_zero=False, field_name="amount")

    @field_validator("old_balance_orig", "new_balance_orig", "old_balance_dest", "new_balance_dest")
    @classmethod
    def validate_balances(cls, value: Decimal | None, info: Any) -> Decimal | None:
        if value is None:
            return None
        return _validate_money_value(value, allow_zero=True, field_name=info.field_name)

    @field_validator("currency", mode="before")
    @classmethod
    def validate_currency(cls, value: Any) -> str:
        if not isinstance(value, str):
            raise ValueError("currency must be a 3-letter ISO currency code string.")
        normalized = value.strip().upper()
        if not _CURRENCY_PATTERN.match(normalized):
            raise ValueError("currency must be a valid 3-letter uppercase ISO code (e.g., 'USD').")
        return normalized

    @field_validator("name_orig", "name_dest")
    @classmethod
    def validate_account_id(cls, value: str, info: Any) -> str:
        if not _ACCOUNT_ID_PATTERN.match(value):
            raise ValueError(
                f"{info.field_name} must start with a letter and be 4-64 characters "
                "using letters, digits, '_' or '-'."
            )
        return value

    @field_validator("timestamp")
    @classmethod
    def validate_timestamp(cls, value: datetime) -> datetime:
        normalized = value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)
        if normalized < _MIN_TIMESTAMP:
            raise ValueError("timestamp cannot be earlier than 2000-01-01T00:00:00Z.")
        tolerance = timedelta(seconds=get_settings().future_timestamp_tolerance_seconds)
        if normalized > datetime.now(UTC) + tolerance:
            seconds = int(tolerance.total_seconds())
            raise ValueError(
                f"timestamp cannot be more than {seconds} seconds in the future."
            )
        return normalized

    @model_validator(mode="after")
    def validate_distinct_accounts(self) -> TransactionCreate:
        if self.name_orig.upper() == self.name_dest.upper():
            raise ValueError("name_orig and name_dest must be different accounts.")
        return self


class TransactionBatchRequest(BaseModel):
    """Input payload for atomic batch transaction ingestion."""

    model_config = ConfigDict(extra="forbid")

    transactions: list[TransactionCreate] = Field(..., min_length=1)

    @field_validator("transactions")
    @classmethod
    def validate_batch_limit(cls, value: list[TransactionCreate]) -> list[TransactionCreate]:
        max_batch = get_settings().max_batch_size
        if len(value) > max_batch:
            raise ValueError(f"Batch size {len(value)} exceeds maximum limit of {max_batch}.")
        return value


class TransactionResponse(BaseModel):
    """Serialized representation of a persisted transaction record."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    external_tx_id: str
    tx_type: TransactionType
    amount: Decimal
    currency: str
    name_orig: str
    old_balance_orig: Decimal | None
    new_balance_orig: Decimal | None
    name_dest: str
    old_balance_dest: Decimal | None
    new_balance_dest: Decimal | None
    step: int | None
    timestamp: datetime
    description: str | None
    created_at: datetime


class TransactionBatchResponse(BaseModel):
    """Response returned after atomic batch ingestion."""

    ingested_count: int
    transactions: list[TransactionResponse]


class TransactionListResponse(BaseModel):
    """Paginated list response for transaction queries."""

    total: int
    limit: int
    offset: int
    items: list[TransactionResponse]


class RiskAssessmentBatchRequest(BaseModel):
    """Input payload for scoring multiple stored transaction IDs."""

    model_config = ConfigDict(extra="forbid")

    transaction_ids: list[str] = Field(..., min_length=1)
    force_rescore: bool = Field(
        default=False,
        description="When false, reuses existing assessment for the active model version.",
    )

    @field_validator("transaction_ids")
    @classmethod
    def validate_batch_limit(cls, value: list[str]) -> list[str]:
        cleaned = [tx_id.strip() for tx_id in value]
        if any(not tx_id for tx_id in cleaned):
            raise ValueError("transaction_ids must not contain empty strings.")
        max_batch = get_settings().max_batch_size
        if len(cleaned) > max_batch:
            raise ValueError(f"Batch size {len(cleaned)} exceeds maximum limit of {max_batch}.")
        return cleaned


class RiskAssessmentResponse(BaseModel):
    """Serialized explainable risk assessment returned by the Hybrid Risk Scoring Engine."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    transaction_id: str
    model_version: str
    fraud_probability: float
    anomaly_score: float
    rule_score: float
    risk_score: float
    risk_tier: str
    routing_decision: str
    score_breakdown: dict[str, Any]
    reused_existing: bool = False
    assessed_at: datetime


class RiskAssessmentBatchResponse(BaseModel):
    """Response returned after scoring a batch of stored transactions."""

    assessed_count: int
    reused_count: int
    assessments: list[RiskAssessmentResponse]


class RiskAssessmentListResponse(BaseModel):
    """Paginated list response for persisted risk assessments."""

    total: int
    limit: int
    offset: int
    items: list[RiskAssessmentResponse]


class TransactionRiskHistoryResponse(BaseModel):
    """Latest risk assessment and full scoring history for a single transaction."""

    transaction_id: str
    latest: RiskAssessmentResponse | None
    history: list[RiskAssessmentResponse]


class InvestigationBatchRequest(BaseModel):
    """Trigger investigations for explicit transaction IDs or eligible HIGH/CRITICAL tiers."""

    model_config = ConfigDict(extra="forbid")

    transaction_ids: list[str] | None = Field(
        default=None,
        description="Optional explicit transaction UUIDs. When omitted, selects HIGH/CRITICAL.",
    )
    require_eligible_tier: bool = Field(
        default=True,
        description="Require HIGH or CRITICAL risk assessment tier when using explicit IDs.",
    )
    force_reinvestigate: bool = Field(default=False)
    limit: int = Field(default=50, ge=1, le=100)

    @field_validator("transaction_ids")
    @classmethod
    def validate_tx_ids(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return None
        cleaned = [item.strip() for item in value]
        if not cleaned:
            raise ValueError("transaction_ids cannot be an empty list; omit it to scan eligible.")
        if any(not item for item in cleaned):
            raise ValueError("transaction_ids must not contain empty strings.")
        max_batch = get_settings().max_batch_size
        if len(cleaned) > max_batch:
            raise ValueError(f"Batch size {len(cleaned)} exceeds maximum limit of {max_batch}.")
        return cleaned


class InvestigationEvidenceResponse(BaseModel):
    """Serialized forensic evidence item persisted for a case."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    case_id: str
    tool_name: str
    category: str
    severity: str
    title: str
    detail: str
    metrics: dict[str, Any]
    collected_at: datetime


class InvestigationCaseSummaryResponse(BaseModel):
    """Compact investigation case summary for list/queue views."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    case_number: str
    transaction_id: str
    risk_assessment_id: str | None
    status: str
    recommended_action: str | None
    confidence: float | None
    detected_typologies: list[str]
    analyst_decision: str | None
    summary: str | None
    closed_at: datetime | None
    created_at: datetime
    updated_at: datetime


class InvestigationCaseDetailResponse(InvestigationCaseSummaryResponse):
    """Full investigation case detail including evidence items and JSON/Markdown reports."""

    analyst_notes: str | None
    report_markdown: str | None
    report_json: dict[str, Any] | None
    evidence_items: list[InvestigationEvidenceResponse] = Field(default_factory=list)
    reused_existing: bool = False


class InvestigationBatchResponse(BaseModel):
    """Summary returned after batch investigation trigger."""

    investigated_count: int
    reused_count: int
    cases: list[InvestigationCaseSummaryResponse]


class InvestigationCaseListResponse(BaseModel):
    """Paginated investigation case queue."""

    total: int
    limit: int
    offset: int
    items: list[InvestigationCaseSummaryResponse]


class CaseReviewRequest(BaseModel):
    """Human-in-the-loop analyst disposition payload."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    decision: str = Field(
        ...,
        description="CONFIRM_FRAUD, FALSE_POSITIVE, ESCALATED, or INCONCLUSIVE.",
    )
    notes: str | None = Field(default=None, max_length=2000)
    actor: str = Field(default="analyst", min_length=2, max_length=64)
    close_case: bool = Field(default=True)

    @field_validator("decision", mode="before")
    @classmethod
    def normalize_decision(cls, value: Any) -> str:
        from fraud_system.db.models import AnalystDecision

        if not isinstance(value, str):
            raise ValueError("decision must be a string.")
        normalized = value.strip().upper()
        if normalized not in {member.value for member in AnalystDecision}:
            raise ValueError(
                f"Invalid decision '{value}'. Must be one of: "
                + ", ".join(m.value for m in AnalystDecision)
            )
        return normalized


class AccountHistoryItemResponse(BaseModel):
    """Transaction entry annotated with account-relative direction and counterparty."""

    transaction_id: str
    external_tx_id: str
    direction: str = Field(..., examples=["SENT"])
    counterparty_id: str = Field(..., examples=["C5005006009"])
    tx_type: TransactionType
    amount: Decimal
    currency: str
    old_balance_orig: Decimal | None
    new_balance_orig: Decimal | None
    old_balance_dest: Decimal | None
    new_balance_dest: Decimal | None
    step: int | None
    timestamp: datetime
    description: str | None


class AccountHistoryResponse(BaseModel):
    """Paginated directional transaction history for a single account."""

    account_id: str
    direction: str
    total: int
    limit: int
    offset: int
    items: list[AccountHistoryItemResponse]


class AccountSummaryResponse(BaseModel):
    """SQL-aggregated behavioral summary for an account."""

    account_id: str
    transaction_count: int
    sent_count: int
    received_count: int
    total_incoming: Decimal
    total_outgoing: Decimal
    avg_amount: Decimal | None
    min_amount: Decimal | None
    max_amount: Decimal | None
    std_amount: Decimal | None
    unique_counterparties: int
    tx_type_breakdown: dict[str, int]
    first_transaction_at: datetime | None
    last_transaction_at: datetime | None


class AccountVelocityResponse(BaseModel):
    """Sliding-window transaction velocity metrics for an account."""

    account_id: str
    direction: str
    reference_time: datetime
    window_minutes: int
    window_start: datetime
    tx_count: int
    sent_count: int
    received_count: int
    total_amount: Decimal
    unique_recipients: int
    tx_per_hour: float
    avg_gap_seconds: float | None
    min_gap_seconds: float | None


class AccountBurstResponse(BaseModel):
    """Burst-detection comparison against the strictly preceding baseline window."""

    account_id: str
    direction: str
    reference_time: datetime
    window_minutes: int
    baseline_window_hours: int
    current_count: int
    current_total_amount: Decimal
    baseline_count: int
    baseline_avg_count_per_window: float
    baseline_avg_amount_per_window: Decimal
    velocity_ratio: float | None
    amount_ratio: float | None
    is_burst: bool
    reasons: list[str]


class BalanceIntegrityFindingResponse(BaseModel):
    """Balance integrity diagnostic result for a single transaction."""

    transaction_id: str
    external_tx_id: str
    tx_type: str
    amount: Decimal
    orig_balances_present: bool
    dest_balances_present: bool
    expected_new_balance_orig: Decimal | None
    actual_new_balance_orig: Decimal | None
    orig_discrepancy: Decimal | None
    expected_new_balance_dest: Decimal | None
    actual_new_balance_dest: Decimal | None
    dest_discrepancy: Decimal | None
    is_orig_consistent: bool | None
    is_dest_consistent: bool | None
    is_orig_drained: bool
    is_dest_zero_balance_anomaly: bool
    is_insufficient_orig_balance: bool
    is_consistent: bool
    anomalies: list[str]


class AccountBalanceIntegrityResponse(BaseModel):
    """Account-scoped scan summarizing ledger mismatches and balance drains."""

    account_id: str
    checked_count: int
    anomaly_count: int
    drain_count: int
    tolerance: Decimal
    include_drains: bool
    findings: list[BalanceIntegrityFindingResponse]


class AnalyticsSummaryResponse(BaseModel):
    """Operations KPI summary distinguishing assessed risk from analyst-confirmed fraud."""

    time_window: dict[str, Any]
    transactions: dict[str, Any]
    risk_assessments: dict[str, Any]
    investigations: dict[str, Any]
    trends: dict[str, Any]
    kpi_definitions: dict[str, str]


class AuditLogResponse(BaseModel):
    """Immutable append-only audit log entry."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    entity_type: str
    entity_id: str
    action: str
    actor: str
    payload: dict[str, Any]
    created_at: datetime


class AuditLogListResponse(BaseModel):
    """Paginated read-only audit log query response."""

    total: int
    limit: int
    offset: int
    items: list[AuditLogResponse]




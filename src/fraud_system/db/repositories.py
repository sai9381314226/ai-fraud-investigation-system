"""Data access repositories and forensic SQL queries (Phases 1 & 2)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from decimal import ROUND_HALF_UP, Decimal
from typing import Any, Literal

from sqlalchemy import and_, func, or_, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, selectinload

from fraud_system.core.exceptions import (
    DomainValidationError,
    DuplicateCaseError,
    DuplicateTransactionError,
    InvalidStateTransitionError,
    ResourceNotFoundError,
)
from fraud_system.db.analysis import analyze_balance_integrity
from fraud_system.db.models import (
    ALLOWED_CASE_TRANSITIONS,
    AnalystDecision,
    AuditEntityType,
    AuditLog,
    CaseStatus,
    EvidenceSeverity,
    InvestigationCase,
    InvestigationEvidence,
    RecommendedAction,
    RiskAssessment,
    RiskTier,
    RoutingDecision,
    Transaction,
    TransactionType,
)
from fraud_system.db.query_models import (
    AccountHistorySummary,
    BalanceIntegrityResult,
    BurstDetectionResult,
    VelocityMetrics,
)

AccountDirection = Literal["all", "sent", "received"]

_ZERO = Decimal("0.00")
_QUANT = Decimal("0.01")
_VALID_DIRECTIONS = frozenset({"all", "sent", "received"})
_SEVERITY_RANK: dict[EvidenceSeverity, int] = {
    EvidenceSeverity.INFO: 0,
    EvidenceSeverity.LOW: 1,
    EvidenceSeverity.MEDIUM: 2,
    EvidenceSeverity.HIGH: 3,
    EvidenceSeverity.CRITICAL: 4,
}


def _to_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def _quantize_money(value: Decimal | int | float | None) -> Decimal:
    if value is None:
        return _ZERO
    dec = value if isinstance(value, Decimal) else Decimal(str(value))
    return dec.quantize(_QUANT, rounding=ROUND_HALF_UP)


def _validate_direction(direction: str) -> str:
    if direction not in _VALID_DIRECTIONS:
        raise DomainValidationError(
            f"Invalid direction '{direction}'. Must be one of: all, sent, received."
        )
    return direction


def _account_direction_clause(account_id: str, direction: str) -> Any:
    if direction == "sent":
        return Transaction.name_orig == account_id
    if direction == "received":
        return Transaction.name_dest == account_id
    return or_(Transaction.name_orig == account_id, Transaction.name_dest == account_id)


def _ensure_unit_interval(value: float, field_name: str) -> None:
    if not math.isfinite(value) or value < 0.0 or value > 1.0:
        raise DomainValidationError(f"{field_name} must be a finite float between 0.0 and 1.0.")


def _validate_risk_assessment(assessment: RiskAssessment) -> None:
    _ensure_unit_interval(assessment.fraud_probability, "fraud_probability")
    _ensure_unit_interval(assessment.anomaly_score, "anomaly_score")
    _ensure_unit_interval(assessment.rule_score, "rule_score")
    if (
        not math.isfinite(assessment.risk_score)
        or assessment.risk_score < 0.0
        or assessment.risk_score > 100.0
    ):
        raise DomainValidationError("risk_score must be a finite float between 0.0 and 100.0.")
    if assessment.risk_tier not in {member.value for member in RiskTier}:
        raise DomainValidationError(f"Invalid risk_tier '{assessment.risk_tier}'.")
    if assessment.routing_decision not in {member.value for member in RoutingDecision}:
        raise DomainValidationError(f"Invalid routing_decision '{assessment.routing_decision}'.")


class TransactionRepository:
    """Encapsulates transaction persistence plus history, velocity, and integrity queries."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def create(self, transaction: Transaction) -> Transaction:
        """Persist a single transaction and return the refreshed ORM record."""
        self.session.add(transaction)
        try:
            self.session.commit()
        except IntegrityError as exc:
            self.session.rollback()
            raise DuplicateTransactionError(
                f"Transaction with external_tx_id '{transaction.external_tx_id}' already exists."
            ) from exc
        self.session.refresh(transaction)
        return transaction

    def create_many(self, transactions: Sequence[Transaction]) -> list[Transaction]:
        """Persist a batch of transactions atomically; roll back all on conflict."""
        self.session.add_all(transactions)
        try:
            self.session.commit()
        except IntegrityError as exc:
            self.session.rollback()
            raise DuplicateTransactionError(
                "Batch contains one or more duplicate external_tx_id values; batch rolled back."
            ) from exc
        for tx in transactions:
            self.session.refresh(tx)
        return list(transactions)

    def get_by_id(self, transaction_id: str) -> Transaction | None:
        """Fetch a transaction by its internal UUID primary key."""
        return self.session.get(Transaction, transaction_id)

    def get_by_external_id(self, external_tx_id: str) -> Transaction | None:
        """Fetch a transaction by its idempotency external transaction ID."""
        stmt = select(Transaction).where(Transaction.external_tx_id == external_tx_id)
        return self.session.scalar(stmt)

    def list_transactions(
        self,
        *,
        tx_type: TransactionType | None = None,
        name_orig: str | None = None,
        name_dest: str | None = None,
        min_amount: Decimal | None = None,
        max_amount: Decimal | None = None,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[Transaction], int]:
        """Return a paginated list of transactions matching filters plus total count."""
        filters = []
        if tx_type is not None:
            filters.append(Transaction.tx_type == tx_type.value)
        if name_orig is not None:
            filters.append(Transaction.name_orig == name_orig)
        if name_dest is not None:
            filters.append(Transaction.name_dest == name_dest)
        if min_amount is not None:
            filters.append(Transaction.amount >= min_amount)
        if max_amount is not None:
            filters.append(Transaction.amount <= max_amount)
        if start_time is not None:
            filters.append(Transaction.timestamp >= _to_utc(start_time))
        if end_time is not None:
            filters.append(Transaction.timestamp <= _to_utc(end_time))

        count_stmt = select(func.count(Transaction.id)).where(*filters)
        total = int(self.session.scalar(count_stmt) or 0)

        items_stmt = (
            select(Transaction)
            .where(*filters)
            .order_by(Transaction.timestamp.desc(), Transaction.created_at.desc())
            .limit(limit)
            .offset(offset)
        )
        items = list(self.session.scalars(items_stmt).all())
        return items, total

    def get_account_history(
        self,
        account_id: str,
        *,
        direction: AccountDirection = "all",
        tx_type: TransactionType | None = None,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> tuple[list[Transaction], int]:
        """Return paginated transaction history involving an account, newest first."""
        _validate_direction(direction)
        filters: list[Any] = [_account_direction_clause(account_id, direction)]
        if tx_type is not None:
            filters.append(Transaction.tx_type == tx_type.value)
        if start_time is not None:
            filters.append(Transaction.timestamp >= _to_utc(start_time))
        if end_time is not None:
            filters.append(Transaction.timestamp <= _to_utc(end_time))

        total = int(self.session.scalar(select(func.count(Transaction.id)).where(*filters)) or 0)
        stmt = (
            select(Transaction)
            .where(*filters)
            .order_by(Transaction.timestamp.desc(), Transaction.created_at.desc())
            .limit(limit)
            .offset(offset)
        )
        return list(self.session.scalars(stmt).all()), total

    def get_account_summary(
        self,
        account_id: str,
        *,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
    ) -> AccountHistorySummary:
        """Compute historical summary statistics for an account using SQL aggregations."""
        time_filters: list[Any] = []
        if start_time is not None:
            time_filters.append(Transaction.timestamp >= _to_utc(start_time))
        if end_time is not None:
            time_filters.append(Transaction.timestamp <= _to_utc(end_time))

        sent_filters = [Transaction.name_orig == account_id, *time_filters]
        recv_filters = [Transaction.name_dest == account_id, *time_filters]
        all_filters = [_account_direction_clause(account_id, "all"), *time_filters]

        sent_count, total_sent_raw = self.session.execute(
            select(func.count(Transaction.id), func.sum(Transaction.amount)).where(*sent_filters)
        ).one()
        recv_count, total_recv_raw = self.session.execute(
            select(func.count(Transaction.id), func.sum(Transaction.amount)).where(*recv_filters)
        ).one()

        tx_count, min_raw, max_raw, first_seen, last_seen = self.session.execute(
            select(
                func.count(Transaction.id),
                func.min(Transaction.amount),
                func.max(Transaction.amount),
                func.min(Transaction.timestamp),
                func.max(Transaction.timestamp),
            ).where(*all_filters)
        ).one()

        tx_count = int(tx_count or 0)
        sent_count = int(sent_count or 0)
        recv_count = int(recv_count or 0)
        total_sent = _quantize_money(total_sent_raw)
        total_received = _quantize_money(total_recv_raw)

        type_rows = self.session.execute(
            select(Transaction.tx_type, func.count(Transaction.id))
            .where(*all_filters)
            .group_by(Transaction.tx_type)
        ).all()
        tx_type_breakdown = {str(tx_type): int(count) for tx_type, count in type_rows}

        unique_counterparties = len(
            self.get_unique_counterparties(
                account_id,
                direction="all",
                start_time=start_time,
                end_time=end_time,
            )
        )

        avg_amount: Decimal | None = None
        min_amount: Decimal | None = None
        max_amount: Decimal | None = None
        std_amount: Decimal | None = None

        if tx_count > 0:
            avg_amount = _quantize_money((total_sent + total_received) / Decimal(tx_count))
            min_amount = _quantize_money(min_raw)
            max_amount = _quantize_money(max_raw)

            if tx_count >= 2:
                # Sample std dev computed in Python for identical SQLite/PostgreSQL behavior.
                amounts = list(
                    self.session.scalars(select(Transaction.amount).where(*all_filters)).all()
                )
                mean_f = float(avg_amount)
                variance = sum((float(a) - mean_f) ** 2 for a in amounts) / (len(amounts) - 1)
                std_amount = _quantize_money(math.sqrt(variance))

        return AccountHistorySummary(
            account_id=account_id,
            transaction_count=tx_count,
            sent_count=sent_count,
            received_count=recv_count,
            total_sent=total_sent,
            total_received=total_received,
            avg_amount=avg_amount,
            min_amount=min_amount,
            max_amount=max_amount,
            std_amount=std_amount,
            unique_counterparties=unique_counterparties,
            tx_type_breakdown=tx_type_breakdown,
            first_seen_at=_to_utc(first_seen) if first_seen is not None else None,
            last_seen_at=_to_utc(last_seen) if last_seen is not None else None,
        )

    def get_unique_counterparties(
        self,
        account_id: str,
        *,
        direction: AccountDirection = "all",
        start_time: datetime | None = None,
        end_time: datetime | None = None,
    ) -> list[str]:
        """Return sorted distinct counterparty account IDs transacted with."""
        _validate_direction(direction)
        time_filters: list[Any] = []
        if start_time is not None:
            time_filters.append(Transaction.timestamp >= _to_utc(start_time))
        if end_time is not None:
            time_filters.append(Transaction.timestamp <= _to_utc(end_time))

        counterparties: set[str] = set()
        if direction in ("all", "sent"):
            dest_rows = self.session.scalars(
                select(Transaction.name_dest)
                .where(Transaction.name_orig == account_id, *time_filters)
                .distinct()
            ).all()
            counterparties.update(dest_rows)
        if direction in ("all", "received"):
            orig_rows = self.session.scalars(
                select(Transaction.name_orig)
                .where(Transaction.name_dest == account_id, *time_filters)
                .distinct()
            ).all()
            counterparties.update(orig_rows)

        return sorted(counterparties)

    def has_seen_counterparty(
        self,
        name_orig: str,
        name_dest: str,
        *,
        before_time: datetime | None = None,
    ) -> bool:
        """Check whether sender has previously transacted with the same recipient."""
        filters: list[Any] = [
            Transaction.name_orig == name_orig,
            Transaction.name_dest == name_dest,
        ]
        if before_time is not None:
            filters.append(Transaction.timestamp < _to_utc(before_time))
        stmt = select(Transaction.id).where(*filters).limit(1)
        return self.session.scalar(stmt) is not None

    def get_transactions_in_window(
        self,
        account_id: str,
        *,
        reference_time: datetime,
        window_minutes: int,
        direction: AccountDirection = "all",
        include_end: bool = True,
    ) -> list[Transaction]:
        """Return chronological transactions inside [ref - window_minutes, ref] (or exclusive)."""
        _validate_direction(direction)
        if window_minutes < 1:
            raise DomainValidationError("window_minutes must be at least 1.")

        ref_utc = _to_utc(reference_time)
        window_start = ref_utc - timedelta(minutes=window_minutes)
        upper_bound = (
            Transaction.timestamp <= ref_utc if include_end else Transaction.timestamp < ref_utc
        )
        stmt = (
            select(Transaction)
            .where(
                _account_direction_clause(account_id, direction),
                Transaction.timestamp >= window_start,
                upper_bound,
            )
            .order_by(Transaction.timestamp.asc(), Transaction.created_at.asc())
        )
        return list(self.session.scalars(stmt).all())

    def get_velocity_metrics(
        self,
        account_id: str,
        *,
        reference_time: datetime,
        window_minutes: int = 60,
        direction: AccountDirection = "all",
    ) -> VelocityMetrics:
        """Measure transaction frequency, volume, unique recipients, and inter-tx gaps."""
        txs = self.get_transactions_in_window(
            account_id,
            reference_time=reference_time,
            window_minutes=window_minutes,
            direction=direction,
        )
        ref_utc = _to_utc(reference_time)
        window_start = ref_utc - timedelta(minutes=window_minutes)

        sent_count = sum(1 for tx in txs if tx.name_orig == account_id)
        received_count = sum(1 for tx in txs if tx.name_dest == account_id)
        total_amount = _quantize_money(sum((tx.amount for tx in txs), _ZERO))
        unique_recipients = len({tx.name_dest for tx in txs if tx.name_orig == account_id})
        tx_per_hour = round(len(txs) * (60.0 / window_minutes), 2)

        avg_gap: float | None = None
        min_gap: float | None = None
        if len(txs) >= 2:
            gaps = [
                (_to_utc(txs[idx].timestamp) - _to_utc(txs[idx - 1].timestamp)).total_seconds()
                for idx in range(1, len(txs))
            ]
            avg_gap = round(sum(gaps) / len(gaps), 2)
            min_gap = round(min(gaps), 2)

        return VelocityMetrics(
            account_id=account_id,
            reference_time=ref_utc,
            window_minutes=window_minutes,
            window_start=window_start,
            tx_count=len(txs),
            sent_count=sent_count,
            received_count=received_count,
            total_amount=total_amount,
            unique_recipients=unique_recipients,
            tx_per_hour=tx_per_hour,
            avg_gap_seconds=avg_gap,
            min_gap_seconds=min_gap,
        )

    def detect_velocity_burst(
        self,
        account_id: str,
        *,
        reference_time: datetime,
        window_minutes: int = 60,
        baseline_window_hours: int = 24,
        count_threshold: int = 3,
        ratio_threshold: float = 3.0,
        amount_ratio_threshold: float = 3.0,
        direction: AccountDirection = "sent",
    ) -> BurstDetectionResult:
        """Compare recent sliding-window activity against the strictly preceding baseline period."""
        _validate_direction(direction)
        if window_minutes < 1:
            raise DomainValidationError("window_minutes must be at least 1.")
        if baseline_window_hours < 1:
            raise DomainValidationError("baseline_window_hours must be at least 1.")
        if count_threshold < 1:
            raise DomainValidationError("count_threshold must be at least 1.")

        ref_utc = _to_utc(reference_time)
        current_start = ref_utc - timedelta(minutes=window_minutes)
        baseline_start = current_start - timedelta(hours=baseline_window_hours)

        current_txs = self.get_transactions_in_window(
            account_id,
            reference_time=ref_utc,
            window_minutes=window_minutes,
            direction=direction,
            include_end=True,
        )
        current_count = len(current_txs)
        current_total = _quantize_money(sum((tx.amount for tx in current_txs), _ZERO))

        baseline_count_raw, baseline_total_raw = self.session.execute(
            select(func.count(Transaction.id), func.sum(Transaction.amount)).where(
                and_(
                    _account_direction_clause(account_id, direction),
                    Transaction.timestamp >= baseline_start,
                    Transaction.timestamp < current_start,
                )
            )
        ).one()
        baseline_count = int(baseline_count_raw or 0)
        baseline_total = _quantize_money(baseline_total_raw)

        windows_in_baseline = (baseline_window_hours * 60.0) / window_minutes
        baseline_avg_count = round(baseline_count / windows_in_baseline, 4)
        baseline_avg_amount = _quantize_money(
            baseline_total / Decimal(str(windows_in_baseline))
        )

        velocity_ratio: float | None = None
        if baseline_avg_count > 0:
            velocity_ratio = round(current_count / baseline_avg_count, 2)

        amount_ratio: float | None = None
        if baseline_avg_amount > _ZERO:
            amount_ratio = round(float(current_total / baseline_avg_amount), 2)

        reasons: list[str] = []
        if current_count >= count_threshold and baseline_count == 0:
            reasons.append(
                f"high_activity_no_baseline: {current_count} transactions in {window_minutes}m "
                f"with zero activity in prior {baseline_window_hours}h"
            )
        elif (
            current_count >= count_threshold
            and velocity_ratio is not None
            and velocity_ratio >= ratio_threshold
        ):
            reasons.append(
                f"velocity_spike: {current_count} transactions in {window_minutes}m "
                f"({velocity_ratio}x baseline average)"
            )

        if (
            current_count >= 2
            and amount_ratio is not None
            and amount_ratio >= amount_ratio_threshold
        ):
            reasons.append(
                f"volume_spike: {current_total} in {window_minutes}m "
                f"({amount_ratio}x baseline average)"
            )

        return BurstDetectionResult(
            account_id=account_id,
            reference_time=ref_utc,
            window_minutes=window_minutes,
            baseline_window_hours=baseline_window_hours,
            current_count=current_count,
            current_total_amount=current_total,
            baseline_count=baseline_count,
            baseline_avg_count_per_window=baseline_avg_count,
            baseline_avg_amount_per_window=baseline_avg_amount,
            velocity_ratio=velocity_ratio,
            amount_ratio=amount_ratio,
            is_burst=bool(reasons),
            reasons=tuple(reasons),
        )

    def analyze_transaction_balance_integrity(
        self,
        transaction_id: str,
        *,
        tolerance: Decimal = Decimal("0.01"),
    ) -> BalanceIntegrityResult:
        """Analyze balance consistency and account-drain signals for a stored transaction."""
        transaction = self.get_by_id(transaction_id)
        if transaction is None:
            raise ResourceNotFoundError(
                f"Transaction '{transaction_id}' was not found.",
                details=[{"field": "transaction_id", "value": transaction_id}],
            )
        return analyze_balance_integrity(transaction, tolerance=tolerance)

    def find_balance_anomalies(
        self,
        *,
        account_id: str | None = None,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
        tolerance: Decimal = Decimal("0.01"),
        include_drains: bool = True,
        limit: int = 100,
    ) -> list[BalanceIntegrityResult]:
        """Scan transactions matching filters and return those with integrity/drain anomalies."""
        filters: list[Any] = []
        if account_id is not None:
            filters.append(_account_direction_clause(account_id, "all"))
        if start_time is not None:
            filters.append(Transaction.timestamp >= _to_utc(start_time))
        if end_time is not None:
            filters.append(Transaction.timestamp <= _to_utc(end_time))

        stmt = (
            select(Transaction)
            .where(*filters)
            .order_by(Transaction.timestamp.desc())
            .limit(limit)
        )
        results: list[BalanceIntegrityResult] = []
        for tx in self.session.scalars(stmt).all():
            report = analyze_balance_integrity(tx, tolerance=tolerance)
            if not report.is_consistent or (include_drains and report.is_orig_drained):
                results.append(report)
        return results


class RiskAssessmentRepository:
    """Persistence and query repository for transaction risk assessments."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def create(self, assessment: RiskAssessment) -> RiskAssessment:
        """Validate domain ranges and persist a new risk assessment record."""
        _validate_risk_assessment(assessment)
        self.session.add(assessment)
        try:
            self.session.commit()
        except IntegrityError as exc:
            self.session.rollback()
            raise ResourceNotFoundError(
                f"Cannot create risk assessment: transaction '{assessment.transaction_id}' "
                "does not exist or constraint failed."
            ) from exc
        self.session.refresh(assessment)
        return assessment

    def get_by_id(self, assessment_id: str) -> RiskAssessment | None:
        return self.session.get(RiskAssessment, assessment_id)

    def get_latest_for_transaction(self, transaction_id: str) -> RiskAssessment | None:
        stmt = (
            select(RiskAssessment)
            .where(RiskAssessment.transaction_id == transaction_id)
            .order_by(RiskAssessment.assessed_at.desc())
            .limit(1)
        )
        return self.session.scalar(stmt)

    def list_for_transaction(self, transaction_id: str) -> list[RiskAssessment]:
        stmt = (
            select(RiskAssessment)
            .where(RiskAssessment.transaction_id == transaction_id)
            .order_by(RiskAssessment.assessed_at.desc())
        )
        return list(self.session.scalars(stmt).all())

    def list_by_tier(
        self,
        risk_tier: RiskTier,
        *,
        routing_decision: RoutingDecision | None = None,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[RiskAssessment], int]:
        filters: list[Any] = [RiskAssessment.risk_tier == risk_tier.value]
        if routing_decision is not None:
            filters.append(RiskAssessment.routing_decision == routing_decision.value)
        if start_time is not None:
            filters.append(RiskAssessment.assessed_at >= _to_utc(start_time))
        if end_time is not None:
            filters.append(RiskAssessment.assessed_at <= _to_utc(end_time))

        total = int(
            self.session.scalar(select(func.count(RiskAssessment.id)).where(*filters)) or 0
        )
        stmt = (
            select(RiskAssessment)
            .where(*filters)
            .order_by(RiskAssessment.assessed_at.desc())
            .limit(limit)
            .offset(offset)
        )
        return list(self.session.scalars(stmt).all()), total

    def list_assessments(
        self,
        *,
        risk_tier: RiskTier | None = None,
        routing_decision: RoutingDecision | None = None,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[RiskAssessment], int]:
        """List risk assessments with optional tier, routing, and time-range filters."""
        filters: list[Any] = []
        if risk_tier is not None:
            filters.append(RiskAssessment.risk_tier == risk_tier.value)
        if routing_decision is not None:
            filters.append(RiskAssessment.routing_decision == routing_decision.value)
        if start_time is not None:
            filters.append(RiskAssessment.assessed_at >= _to_utc(start_time))
        if end_time is not None:
            filters.append(RiskAssessment.assessed_at <= _to_utc(end_time))

        total = int(
            self.session.scalar(select(func.count(RiskAssessment.id)).where(*filters)) or 0
        )
        stmt = (
            select(RiskAssessment)
            .where(*filters)
            .order_by(RiskAssessment.assessed_at.desc())
            .limit(limit)
            .offset(offset)
        )
        return list(self.session.scalars(stmt).all()), total


class InvestigationCaseRepository:
    """Lifecycle persistence and query repository for fraud investigation cases."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def create(self, case: InvestigationCase) -> InvestigationCase:
        """Persist a new investigation case, enforcing unique case_number/assessment links."""
        if case.confidence is not None:
            _ensure_unit_interval(case.confidence, "confidence")
        if case.status is None:
            case.status = CaseStatus.OPEN.value
        elif case.status not in {member.value for member in CaseStatus}:
            raise DomainValidationError(f"Invalid case status '{case.status}'.")
        if (
            case.recommended_action is not None
            and case.recommended_action not in {member.value for member in RecommendedAction}
        ):
            raise DomainValidationError(
                f"Invalid recommended_action '{case.recommended_action}'."
            )

        self.session.add(case)
        try:
            self.session.commit()
        except IntegrityError as exc:
            self.session.rollback()
            raise DuplicateCaseError(
                "Investigation case violates a uniqueness or foreign-key constraint."
            ) from exc
        self.session.refresh(case)
        return case

    def get_by_id(
        self, case_id: str, *, load_evidence: bool = False
    ) -> InvestigationCase | None:
        if not load_evidence:
            return self.session.get(InvestigationCase, case_id)
        stmt = (
            select(InvestigationCase)
            .options(selectinload(InvestigationCase.evidence_items))
            .where(InvestigationCase.id == case_id)
        )
        return self.session.scalar(stmt)

    def get_by_case_number(
        self, case_number: str, *, load_evidence: bool = False
    ) -> InvestigationCase | None:
        stmt = select(InvestigationCase).where(InvestigationCase.case_number == case_number)
        if load_evidence:
            stmt = stmt.options(selectinload(InvestigationCase.evidence_items))
        return self.session.scalar(stmt)

    def list_cases(
        self,
        *,
        status: CaseStatus | None = None,
        recommended_action: RecommendedAction | None = None,
        analyst_decision: AnalystDecision | None = None,
        transaction_id: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[InvestigationCase], int]:
        filters: list[Any] = []
        if status is not None:
            filters.append(InvestigationCase.status == status.value)
        if recommended_action is not None:
            filters.append(InvestigationCase.recommended_action == recommended_action.value)
        if analyst_decision is not None:
            filters.append(InvestigationCase.analyst_decision == analyst_decision.value)
        if transaction_id is not None:
            filters.append(InvestigationCase.transaction_id == transaction_id)

        total = int(
            self.session.scalar(select(func.count(InvestigationCase.id)).where(*filters)) or 0
        )
        stmt = (
            select(InvestigationCase)
            .where(*filters)
            .order_by(InvestigationCase.created_at.desc())
            .limit(limit)
            .offset(offset)
        )
        return list(self.session.scalars(stmt).all()), total

    def update_status(self, case_id: str, new_status: CaseStatus) -> InvestigationCase:
        """Transition a case status while enforcing ALLOWED_CASE_TRANSITIONS."""
        case = self._require_case(case_id)
        current = CaseStatus(case.status)
        if new_status == current:
            return case
        allowed = ALLOWED_CASE_TRANSITIONS[current]
        if new_status not in allowed:
            raise InvalidStateTransitionError(
                f"Cannot transition case '{case.case_number}' from {current.value} "
                f"to {new_status.value}."
            )
        case.status = new_status.value
        case.closed_at = datetime.now(UTC) if new_status == CaseStatus.CLOSED else None
        self.session.commit()
        self.session.refresh(case)
        return case

    def record_report(
        self,
        case_id: str,
        *,
        summary: str,
        report_markdown: str,
        report_json: dict[str, Any],
        recommended_action: RecommendedAction | None = None,
        confidence: float | None = None,
        detected_typologies: list[str] | None = None,
    ) -> InvestigationCase:
        """Persist investigation report outputs onto an existing case."""
        case = self._require_case(case_id)
        if confidence is not None:
            _ensure_unit_interval(confidence, "confidence")
        case.summary = summary
        case.report_markdown = report_markdown
        case.report_json = report_json
        if recommended_action is not None:
            case.recommended_action = recommended_action.value
        if confidence is not None:
            case.confidence = confidence
        if detected_typologies is not None:
            case.detected_typologies = list(detected_typologies)
        self.session.commit()
        self.session.refresh(case)
        return case

    def record_analyst_review(
        self,
        case_id: str,
        *,
        decision: AnalystDecision,
        notes: str | None = None,
        close_case: bool = True,
    ) -> InvestigationCase:
        """Store human analyst feedback and optionally close the case."""
        case = self._require_case(case_id)
        case.analyst_decision = decision.value
        case.analyst_notes = notes
        if close_case and case.status != CaseStatus.CLOSED.value:
            case.status = CaseStatus.CLOSED.value
            case.closed_at = datetime.now(UTC)
        self.session.commit()
        self.session.refresh(case)
        return case

    def _require_case(self, case_id: str) -> InvestigationCase:
        case = self.session.get(InvestigationCase, case_id)
        if case is None:
            raise ResourceNotFoundError(
                f"Investigation case '{case_id}' was not found.",
                details=[{"field": "case_id", "value": case_id}],
            )
        return case


class InvestigationEvidenceRepository:
    """Persistence and query repository for structured investigation evidence items."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def add(self, evidence: InvestigationEvidence) -> InvestigationEvidence:
        if evidence.severity not in {member.value for member in EvidenceSeverity}:
            raise DomainValidationError(f"Invalid evidence severity '{evidence.severity}'.")
        self.session.add(evidence)
        try:
            self.session.commit()
        except IntegrityError as exc:
            self.session.rollback()
            raise ResourceNotFoundError(
                f"Cannot attach evidence: case '{evidence.case_id}' does not exist."
            ) from exc
        self.session.refresh(evidence)
        return evidence

    def add_many(
        self, evidence_items: Sequence[InvestigationEvidence]
    ) -> list[InvestigationEvidence]:
        for item in evidence_items:
            if item.severity not in {member.value for member in EvidenceSeverity}:
                raise DomainValidationError(f"Invalid evidence severity '{item.severity}'.")
        self.session.add_all(evidence_items)
        try:
            self.session.commit()
        except IntegrityError as exc:
            self.session.rollback()
            raise ResourceNotFoundError(
                "Cannot attach evidence batch: one or more case_id references do not exist."
            ) from exc
        for item in evidence_items:
            self.session.refresh(item)
        return list(evidence_items)

    def list_for_case(
        self,
        case_id: str,
        *,
        min_severity: EvidenceSeverity | None = None,
        category: str | None = None,
    ) -> list[InvestigationEvidence]:
        filters: list[Any] = [InvestigationEvidence.case_id == case_id]
        if category is not None:
            filters.append(InvestigationEvidence.category == category)
        if min_severity is not None:
            min_rank = _SEVERITY_RANK[min_severity]
            allowed_values = [
                sev.value for sev, rank in _SEVERITY_RANK.items() if rank >= min_rank
            ]
            filters.append(InvestigationEvidence.severity.in_(allowed_values))

        stmt = (
            select(InvestigationEvidence)
            .where(*filters)
            .order_by(InvestigationEvidence.collected_at.asc())
        )
        return list(self.session.scalars(stmt).all())

    def count_by_severity(self, case_id: str) -> dict[str, int]:
        rows = self.session.execute(
            select(InvestigationEvidence.severity, func.count(InvestigationEvidence.id))
            .where(InvestigationEvidence.case_id == case_id)
            .group_by(InvestigationEvidence.severity)
        ).all()
        return {str(severity): int(count) for severity, count in rows}


class AuditLogRepository:
    """Append-only persistence and lookup repository for audit log entries."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def record(self, entry: AuditLog) -> AuditLog:
        if entry.entity_type not in {member.value for member in AuditEntityType}:
            raise DomainValidationError(f"Invalid audit entity_type '{entry.entity_type}'.")
        self.session.add(entry)
        self.session.commit()
        self.session.refresh(entry)
        return entry

    def log_event(
        self,
        entity_type: AuditEntityType,
        entity_id: str,
        action: str,
        *,
        actor: str = "system",
        payload: dict[str, Any] | None = None,
    ) -> AuditLog:
        """Convenience helper to append a strongly typed audit record."""
        entry = AuditLog(
            entity_type=entity_type.value,
            entity_id=entity_id,
            action=action,
            actor=actor,
            payload=dict(payload) if payload is not None else {},
        )
        return self.record(entry)

    def list_for_entity(
        self,
        entity_type: AuditEntityType,
        entity_id: str,
        *,
        limit: int = 100,
        offset: int = 0,
    ) -> tuple[list[AuditLog], int]:
        filters = [
            AuditLog.entity_type == entity_type.value,
            AuditLog.entity_id == entity_id,
        ]
        total = int(self.session.scalar(select(func.count(AuditLog.id)).where(*filters)) or 0)
        stmt = (
            select(AuditLog)
            .where(*filters)
            .order_by(AuditLog.created_at.desc())
            .limit(limit)
            .offset(offset)
        )
        return list(self.session.scalars(stmt).all()), total

    def list_recent(
        self,
        *,
        action: str | None = None,
        actor: str | None = None,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[AuditLog], int]:
        return self.list_filtered(
            action=action,
            actor=actor,
            start_time=start_time,
            end_time=end_time,
            limit=limit,
            offset=offset,
        )

    def list_filtered(
        self,
        *,
        entity_type: AuditEntityType | None = None,
        entity_id: str | None = None,
        action: str | None = None,
        actor: str | None = None,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[AuditLog], int]:
        """Query append-only audit logs with indexed filters and pagination."""
        filters: list[Any] = []
        if entity_type is not None:
            filters.append(AuditLog.entity_type == entity_type.value)
        if entity_id is not None:
            filters.append(AuditLog.entity_id == entity_id)
        if action is not None:
            filters.append(AuditLog.action == action)
        if actor is not None:
            filters.append(AuditLog.actor == actor)
        if start_time is not None:
            filters.append(AuditLog.created_at >= _to_utc(start_time))
        if end_time is not None:
            filters.append(AuditLog.created_at <= _to_utc(end_time))

        total = int(self.session.scalar(select(func.count(AuditLog.id)).where(*filters)) or 0)
        stmt = (
            select(AuditLog)
            .where(*filters)
            .order_by(AuditLog.created_at.desc())
            .limit(limit)
            .offset(offset)
        )
        return list(self.session.scalars(stmt).all()), total


class AnalyticsRepository:
    """Read-only SQL aggregation repository for fraud operations KPIs and trends."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def get_summary(
        self,
        *,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
        bucket: Literal["day", "week"] = "day",
    ) -> dict[str, Any]:
        """Compute grounded KPIs and chronological trends without full-entity hydration."""
        if bucket not in ("day", "week"):
            raise DomainValidationError("bucket must be either 'day' or 'week'.")

        tx_filters: list[Any] = []
        risk_filters: list[Any] = []
        case_filters: list[Any] = []
        if start_time is not None:
            st = _to_utc(start_time)
            tx_filters.append(Transaction.timestamp >= st)
            risk_filters.append(RiskAssessment.assessed_at >= st)
            case_filters.append(InvestigationCase.created_at >= st)
        if end_time is not None:
            et = _to_utc(end_time)
            tx_filters.append(Transaction.timestamp <= et)
            risk_filters.append(RiskAssessment.assessed_at <= et)
            case_filters.append(InvestigationCase.created_at <= et)

        # Transaction totals & type distribution
        total_tx, total_vol_raw = self.session.execute(
            select(func.count(Transaction.id), func.sum(Transaction.amount)).where(*tx_filters)
        ).one()
        total_transactions = int(total_tx or 0)
        total_volume = _quantize_money(total_vol_raw)

        tx_by_type = {member.value: 0 for member in TransactionType}
        for tx_type_val, count in self.session.execute(
            select(Transaction.tx_type, func.count(Transaction.id))
            .where(*tx_filters)
            .group_by(Transaction.tx_type)
        ).all():
            tx_by_type[str(tx_type_val)] = int(count)

        # Risk assessments: distribution & distinct assessed transaction counts
        total_assessments = int(
            self.session.scalar(select(func.count(RiskAssessment.id)).where(*risk_filters)) or 0
        )
        risk_tier_dist = {member.value: 0 for member in RiskTier}
        for tier_val, count in self.session.execute(
            select(RiskAssessment.risk_tier, func.count(RiskAssessment.id))
            .where(*risk_filters)
            .group_by(RiskAssessment.risk_tier)
        ).all():
            risk_tier_dist[str(tier_val)] = int(count)

        routing_dist = {member.value: 0 for member in RoutingDecision}
        for route_val, count in self.session.execute(
            select(RiskAssessment.routing_decision, func.count(RiskAssessment.id))
            .where(*risk_filters)
            .group_by(RiskAssessment.routing_decision)
        ).all():
            routing_dist[str(route_val)] = int(count)

        distinct_assessed_txs = int(
            self.session.scalar(
                select(func.count(func.distinct(RiskAssessment.transaction_id))).where(
                    *risk_filters
                )
            )
            or 0
        )
        distinct_high_risk_txs = int(
            self.session.scalar(
                select(func.count(func.distinct(RiskAssessment.transaction_id))).where(
                    *risk_filters,
                    RiskAssessment.risk_tier.in_([RiskTier.HIGH.value, RiskTier.CRITICAL.value]),
                )
            )
            or 0
        )
        distinct_suspicious_txs = int(
            self.session.scalar(
                select(func.count(func.distinct(RiskAssessment.transaction_id))).where(
                    *risk_filters,
                    RiskAssessment.risk_tier.in_(
                        [RiskTier.MEDIUM.value, RiskTier.HIGH.value, RiskTier.CRITICAL.value]
                    ),
                )
            )
            or 0
        )
        assessed_high_risk_assessments = (
            risk_tier_dist[RiskTier.HIGH.value] + risk_tier_dist[RiskTier.CRITICAL.value]
        )

        # Investigation case lifecycle, advisory recommendations & analyst-confirmed outcomes
        total_cases = int(
            self.session.scalar(select(func.count(InvestigationCase.id)).where(*case_filters)) or 0
        )
        case_status_dist = {member.value: 0 for member in CaseStatus}
        for status_val, count in self.session.execute(
            select(InvestigationCase.status, func.count(InvestigationCase.id))
            .where(*case_filters)
            .group_by(InvestigationCase.status)
        ).all():
            case_status_dist[str(status_val)] = int(count)

        rec_dist = {member.value: 0 for member in RecommendedAction}
        rec_dist["UNASSIGNED"] = 0
        for rec_val, count in self.session.execute(
            select(InvestigationCase.recommended_action, func.count(InvestigationCase.id))
            .where(*case_filters)
            .group_by(InvestigationCase.recommended_action)
        ).all():
            key = str(rec_val) if rec_val is not None else "UNASSIGNED"
            rec_dist[key] = int(count)

        decision_dist = {member.value: 0 for member in AnalystDecision}
        decision_dist["UNREVIEWED"] = 0
        for dec_val, count in self.session.execute(
            select(InvestigationCase.analyst_decision, func.count(InvestigationCase.id))
            .where(*case_filters)
            .group_by(InvestigationCase.analyst_decision)
        ).all():
            key = str(dec_val) if dec_val is not None else "UNREVIEWED"
            decision_dist[key] = int(count)

        # Cross-dialect trends using lightweight column projections (no ORM hydration).
        risk_trend_buckets: dict[str, dict[str, Any]] = {}
        for assessed_at, tier_val, score_val in self.session.execute(
            select(
                RiskAssessment.assessed_at,
                RiskAssessment.risk_tier,
                RiskAssessment.risk_score,
            )
            .where(*risk_filters)
            .order_by(RiskAssessment.assessed_at.asc())
        ).all():
            dt = _to_utc(assessed_at)
            key = _bucket_key(dt, bucket)
            entry = risk_trend_buckets.setdefault(
                key, {"count": 0, "high_risk_count": 0, "score_sum": 0.0}
            )
            entry["count"] += 1
            if tier_val in (RiskTier.HIGH.value, RiskTier.CRITICAL.value):
                entry["high_risk_count"] += 1
            entry["score_sum"] += float(score_val)

        risk_trends = [
            {
                "bucket": key,
                "assessment_count": data["count"],
                "high_risk_count": data["high_risk_count"],
                "avg_risk_score": round(data["score_sum"] / data["count"], 2),
            }
            for key, data in sorted(risk_trend_buckets.items())
        ]

        case_trend_buckets: dict[str, dict[str, int]] = {}
        for created_at, status_val, decision_val in self.session.execute(
            select(
                InvestigationCase.created_at,
                InvestigationCase.status,
                InvestigationCase.analyst_decision,
            )
            .where(*case_filters)
            .order_by(InvestigationCase.created_at.asc())
        ).all():
            dt = _to_utc(created_at)
            key = _bucket_key(dt, bucket)
            entry = case_trend_buckets.setdefault(
                key, {"case_count": 0, "closed_count": 0, "confirmed_fraud_count": 0}
            )
            entry["case_count"] += 1
            if status_val == CaseStatus.CLOSED.value:
                entry["closed_count"] += 1
            if decision_val == AnalystDecision.CONFIRM_FRAUD.value:
                entry["confirmed_fraud_count"] += 1

        case_trends = [
            {"bucket": key, **data} for key, data in sorted(case_trend_buckets.items())
        ]

        assessed_high_risk_rate = (
            round(distinct_high_risk_txs / total_transactions, 6)
            if total_transactions > 0
            else 0.0
        )

        return {
            "time_window": {
                "start_time": _to_utc(start_time) if start_time is not None else None,
                "end_time": _to_utc(end_time) if end_time is not None else None,
                "trend_bucket": bucket,
            },
            "transactions": {
                "total_transactions": total_transactions,
                "total_volume": total_volume,
                "by_type": tx_by_type,
            },
            "risk_assessments": {
                "total_assessments": total_assessments,
                "distinct_transactions_assessed": distinct_assessed_txs,
                "assessed_suspicious_transactions": distinct_suspicious_txs,
                "assessed_high_risk_transactions": distinct_high_risk_txs,
                "assessed_high_risk_assessments": assessed_high_risk_assessments,
                "assessed_high_risk_rate": assessed_high_risk_rate,
                "risk_tier_distribution": risk_tier_dist,
                "routing_decision_distribution": routing_dist,
            },
            "investigations": {
                "total_cases": total_cases,
                "status_distribution": case_status_dist,
                "advisory_recommendation_distribution": rec_dist,
                "analyst_decision_distribution": decision_dist,
                "confirmed_fraud_cases": decision_dist[AnalystDecision.CONFIRM_FRAUD.value],
                "false_positive_cases": decision_dist[AnalystDecision.FALSE_POSITIVE.value],
                "unreviewed_cases": decision_dist["UNREVIEWED"],
            },
            "trends": {
                "risk_assessments": risk_trends,
                "investigation_cases": case_trends,
            },
            "kpi_definitions": {
                "assessed_suspicious_transactions": (
                    "Distinct transactions with at least one MEDIUM, HIGH, or CRITICAL assessment."
                ),
                "assessed_high_risk_transactions": (
                    "Distinct transactions with at least one HIGH or CRITICAL assessment "
                    "(model/rule assessed, NOT confirmed fraud)."
                ),
                "confirmed_fraud_cases": (
                    "Investigation cases explicitly labeled CONFIRM_FRAUD by a human analyst."
                ),
                "advisory_recommendation_distribution": (
                    "Automated advisory recommendations only; no funds are blocked automatically."
                ),
            },
        }


def _bucket_key(dt: datetime, bucket: Literal["day", "week"]) -> str:
    """Format a UTC datetime into an ISO day (`YYYY-MM-DD`) or ISO week-start date."""
    utc_dt = _to_utc(dt)
    if bucket == "week":
        week_start = utc_dt - timedelta(days=utc_dt.weekday())
        return week_start.strftime("%Y-%m-%d")
    return utc_dt.strftime("%Y-%m-%d")


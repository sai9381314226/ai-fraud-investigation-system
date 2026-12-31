"""Autonomous, read-only forensic fraud investigation agent orchestrator."""

from __future__ import annotations

import logging
from collections.abc import Sequence

from fraud_system.agent.aggregator import aggregate_evidence, compute_advisory_recommendation
from fraud_system.agent.models import AgentConfig, InvestigationResult
from fraud_system.agent.narrative import NarrativeGenerator, create_narrative_generator
from fraud_system.agent.reporter import build_report_context, render_investigation_reports
from fraud_system.agent.tools import run_all_forensic_tools
from fraud_system.agent.typologies import match_typologies
from fraud_system.core.exceptions import DomainValidationError, ResourceNotFoundError
from fraud_system.db.models import (
    AuditEntityType,
    CaseStatus,
    InvestigationCase,
    InvestigationEvidence,
    RecommendedAction,
    RiskAssessment,
    RiskTier,
)
from fraud_system.db.repositories import (
    AuditLogRepository,
    InvestigationCaseRepository,
    InvestigationEvidenceRepository,
    RiskAssessmentRepository,
    TransactionRepository,
)

logger = logging.getLogger(__name__)


class FraudInvestigationAgent:
    """Executes read-only forensic tools, synthesizes evidence, and persists case reports.

    Safety invariants:
    - Never modifies transactions or account balances.
    - Never auto-approves, auto-blocks, or executes financial transfers.
    - Moves completed investigations to `PENDING_REVIEW` for human analyst disposition.
    """

    def __init__(
        self,
        *,
        transaction_repo: TransactionRepository,
        risk_repo: RiskAssessmentRepository,
        case_repo: InvestigationCaseRepository,
        evidence_repo: InvestigationEvidenceRepository,
        audit_repo: AuditLogRepository,
        config: AgentConfig | None = None,
        narrative_generator: NarrativeGenerator | None = None,
    ) -> None:
        self.transaction_repo = transaction_repo
        self.risk_repo = risk_repo
        self.case_repo = case_repo
        self.evidence_repo = evidence_repo
        self.audit_repo = audit_repo
        self.config = config or AgentConfig()
        self.narrative_generator = narrative_generator or create_narrative_generator(
            llm_enabled=self.config.llm_enabled
        )

    def _find_existing_case(
        self, transaction_id: str, risk_assessment: RiskAssessment | None
    ) -> InvestigationCase | None:
        if risk_assessment is not None and risk_assessment.investigation_case is not None:
            return self.case_repo.get_by_id(
                risk_assessment.investigation_case.id, load_evidence=True
            )
        cases, _ = self.case_repo.list_cases(transaction_id=transaction_id, limit=5)
        for case in cases:
            if risk_assessment is not None and case.risk_assessment_id == risk_assessment.id:
                return self.case_repo.get_by_id(case.id, load_evidence=True)
        return None

    def _to_result(
        self,
        case: InvestigationCase,
        external_tx_id: str,
        *,
        reused_existing: bool,
    ) -> InvestigationResult:
        action = (
            RecommendedAction(case.recommended_action)
            if case.recommended_action is not None
            else RecommendedAction.ESCALATE
        )
        return InvestigationResult(
            case_id=case.id,
            case_number=case.case_number,
            transaction_id=case.transaction_id,
            external_tx_id=external_tx_id,
            risk_assessment_id=case.risk_assessment_id,
            status=CaseStatus(case.status),
            recommended_action=action,
            confidence=float(case.confidence or 0.0),
            detected_typologies=tuple(case.detected_typologies or ()),
            evidence_count=len(case.evidence_items),
            summary=case.summary or "",
            report_markdown=case.report_markdown or "",
            report_json=dict(case.report_json or {}),
            reused_existing=reused_existing,
            created_at=case.created_at,
            updated_at=case.updated_at,
        )

    def investigate_transaction(
        self,
        transaction_id: str,
        *,
        risk_assessment_id: str | None = None,
        require_eligible_tier: bool = False,
        force_reinvestigate: bool = False,
        actor: str = "ai_investigation_agent",
    ) -> InvestigationResult:
        """Run a full grounded forensic investigation and persist case, evidence, and audit logs."""
        transaction = self.transaction_repo.get_by_id(transaction_id)
        if transaction is None:
            raise ResourceNotFoundError(
                f"Transaction '{transaction_id}' was not found.",
                details=[{"field": "transaction_id", "value": transaction_id}],
            )

        risk_assessment: RiskAssessment | None
        if risk_assessment_id is not None:
            risk_assessment = self.risk_repo.get_by_id(risk_assessment_id)
            if risk_assessment is None or risk_assessment.transaction_id != transaction.id:
                raise ResourceNotFoundError(
                    f"Risk assessment '{risk_assessment_id}' not found for transaction "
                    f"'{transaction.id}'."
                )
        else:
            risk_assessment = self.risk_repo.get_latest_for_transaction(transaction.id)

        if require_eligible_tier:
            if risk_assessment is None:
                raise DomainValidationError(
                    f"Transaction '{transaction.id}' has no risk assessment; "
                    "score it before requiring HIGH/CRITICAL eligibility."
                )
            eligible_tiers = {RiskTier.HIGH.value, RiskTier.CRITICAL.value}
            if risk_assessment.risk_tier not in eligible_tiers:
                raise DomainValidationError(
                    f"Transaction '{transaction.id}' has tier '{risk_assessment.risk_tier}', "
                    "which is not eligible for auto-investigation (requires HIGH or CRITICAL)."
                )

        if not force_reinvestigate:
            existing = self._find_existing_case(transaction.id, risk_assessment)
            if existing is not None:
                logger.info(
                    "Reusing existing investigation case",
                    extra={"case_id": existing.id, "case_number": existing.case_number},
                )
                return self._to_result(existing, transaction.external_tx_id, reused_existing=True)

        # Unique constraint protects risk_assessment_id from duplicate links; detach when forcing.
        linked_assessment_id = risk_assessment.id if risk_assessment is not None else None
        if force_reinvestigate and linked_assessment_id is not None:
            existing_link = self._find_existing_case(transaction.id, risk_assessment)
            if existing_link is not None:
                linked_assessment_id = None

        case = self.case_repo.create(
            InvestigationCase(
                transaction_id=transaction.id,
                risk_assessment_id=linked_assessment_id,
                status=CaseStatus.OPEN.value,
            )
        )
        self.audit_repo.log_event(
            AuditEntityType.INVESTIGATION_CASE,
            case.id,
            "CASE_CREATED",
            actor=actor,
            payload={
                "case_number": case.case_number,
                "transaction_id": transaction.id,
                "risk_assessment_id": linked_assessment_id,
            },
        )

        case = self.case_repo.update_status(case.id, CaseStatus.INVESTIGATING)
        self.audit_repo.log_event(
            AuditEntityType.INVESTIGATION_CASE,
            case.id,
            "CASE_INVESTIGATION_STARTED",
            actor=actor,
            payload={"narrative_mode": self.narrative_generator.mode},
        )

        try:
            tool_outputs = run_all_forensic_tools(transaction, self.transaction_repo, self.config)
            typologies = match_typologies(
                transaction=transaction,
                risk_assessment=risk_assessment,
                tool_outputs=tool_outputs,
            )
            aggregated = aggregate_evidence(
                risk_assessment=risk_assessment,
                tool_outputs=tool_outputs,
                config=self.config,
            )
            recommended_action, confidence = compute_advisory_recommendation(
                risk_assessment=risk_assessment,
                typologies=typologies,
                aggregated=aggregated,
            )

            report_context = build_report_context(
                case_number=case.case_number,
                transaction=transaction,
                risk_assessment=risk_assessment,
                typologies=typologies,
                aggregated=aggregated,
                recommended_action=recommended_action,
                confidence=confidence,
                llm_enabled=self.config.llm_enabled,
                narrative_mode=self.narrative_generator.mode,
            )
            summary = self.narrative_generator.generate_summary(report_context)
            report_json, report_markdown = render_investigation_reports(
                context=report_context,
                summary=summary,
            )

            evidence_models = [
                InvestigationEvidence(
                    case_id=case.id,
                    tool_name=item.tool_name,
                    category=item.category,
                    severity=item.severity.value,
                    title=item.title,
                    detail=item.detail,
                    metrics={**item.metrics, "evidence_refs": list(item.evidence_refs)},
                )
                for item in aggregated.items
            ]
            self.evidence_repo.add_many(evidence_models)
            self.audit_repo.log_event(
                AuditEntityType.INVESTIGATION_CASE,
                case.id,
                "EVIDENCE_COLLECTED",
                actor=actor,
                payload={
                    "evidence_count": len(evidence_models),
                    "counts_by_severity": aggregated.counts_by_severity,
                },
            )

            typology_ids = [t.typology_id for t in typologies]
            case = self.case_repo.record_report(
                case.id,
                summary=summary,
                report_markdown=report_markdown,
                report_json=report_json,
                recommended_action=recommended_action,
                confidence=confidence,
                detected_typologies=typology_ids,
            )
            self.audit_repo.log_event(
                AuditEntityType.INVESTIGATION_CASE,
                case.id,
                "REPORT_GENERATED",
                actor=actor,
                payload={
                    "recommended_action": recommended_action.value,
                    "confidence": confidence,
                    "detected_typologies": typology_ids,
                },
            )

            # Always route to human review — never auto-close or mutate funds.
            case = self.case_repo.update_status(case.id, CaseStatus.PENDING_REVIEW)
            self.audit_repo.log_event(
                AuditEntityType.INVESTIGATION_CASE,
                case.id,
                "CASE_PENDING_REVIEW",
                actor=actor,
                payload={"advisory_only": True},
            )
        except Exception as exc:
            logger.exception("Investigation failed", extra={"case_id": case.id})
            self.audit_repo.log_event(
                AuditEntityType.INVESTIGATION_CASE,
                case.id,
                "INVESTIGATION_FAILED",
                actor=actor,
                payload={"error": str(exc)},
            )
            raise

        reloaded = self.case_repo.get_by_id(case.id, load_evidence=True)
        assert reloaded is not None
        return self._to_result(reloaded, transaction.external_tx_id, reused_existing=False)

    def investigate_transactions_batch(
        self,
        transaction_ids: Sequence[str],
        *,
        require_eligible_tier: bool = False,
        force_reinvestigate: bool = False,
        actor: str = "ai_investigation_agent",
    ) -> list[InvestigationResult]:
        """Investigate an explicit list of transaction IDs in deterministic order."""
        return [
            self.investigate_transaction(
                tx_id,
                require_eligible_tier=require_eligible_tier,
                force_reinvestigate=force_reinvestigate,
                actor=actor,
            )
            for tx_id in transaction_ids
        ]

    def investigate_eligible_batch(
        self,
        *,
        risk_tiers: Sequence[RiskTier] = (RiskTier.HIGH, RiskTier.CRITICAL),
        limit: int = 50,
        force_reinvestigate: bool = False,
        actor: str = "ai_investigation_agent",
    ) -> list[InvestigationResult]:
        """Find and investigate persisted HIGH/CRITICAL risk assessments."""
        results: list[InvestigationResult] = []
        seen_tx_ids: set[str] = set()
        remaining = max(1, limit)

        for tier in risk_tiers:
            if remaining <= 0:
                break
            assessments, _ = self.risk_repo.list_assessments(
                risk_tier=tier,
                limit=remaining,
            )
            for assessment in assessments:
                if assessment.transaction_id in seen_tx_ids:
                    continue
                seen_tx_ids.add(assessment.transaction_id)
                results.append(
                    self.investigate_transaction(
                        assessment.transaction_id,
                        risk_assessment_id=assessment.id,
                        require_eligible_tier=True,
                        force_reinvestigate=force_reinvestigate,
                        actor=actor,
                    )
                )
                remaining -= 1
                if remaining <= 0:
                    break
        return results

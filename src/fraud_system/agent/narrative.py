"""Executive narrative generator with an optional guarded LLM hook (disabled by default)."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any, Protocol

logger = logging.getLogger(__name__)

# Guardrail: an optional LLM summary may NEVER claim autonomous fund execution.
_FORBIDDEN_ACTION_PHRASES = (
    "funds have been blocked",
    "transaction was blocked automatically",
    "account has been frozen",
    "transaction approved automatically",
    "we transferred",
    "i have approved",
    "i have blocked",
)


class NarrativeGenerator(Protocol):
    """Pluggable protocol for summarizing already-collected investigation evidence."""

    mode: str

    def generate_summary(self, context: dict[str, Any]) -> str:
        """Produce a grounded executive summary strictly from `context`."""


class DeterministicNarrativeGenerator:
    """Default offline, zero-dependency, reproducible evidence summary generator."""

    mode = "deterministic_template"

    def generate_summary(self, context: dict[str, Any]) -> str:
        tx = context["subject_transaction"]
        risk = context.get("risk_assessment")
        typologies = context.get("detected_typologies", [])
        counts = context.get("counts_by_severity", {})
        action = context["recommended_action"]
        confidence = context["confidence"]

        risk_clause = (
            f"Hybrid risk score was {risk['risk_score']:.2f}/100 ({risk['risk_tier']})"
            if risk is not None
            else "No prior risk assessment was attached"
        )
        typology_names = [t["name"] for t in typologies]
        typology_clause = (
            f"Evidence matched {len(typology_names)} fraud typology pattern(s): "
            f"{', '.join(typology_names)}."
            if typology_names
            else "No canonical fraud typology thresholds were fully satisfied."
        )
        evidence_clause = (
            f"Collected evidence counts: CRITICAL={counts.get('CRITICAL', 0)}, "
            f"HIGH={counts.get('HIGH', 0)}, MEDIUM={counts.get('MEDIUM', 0)}, "
            f"LOW={counts.get('LOW', 0)}, INFO={counts.get('INFO', 0)}."
        )
        return (
            f"Automated forensic review of {tx['tx_type']} transaction {tx['external_tx_id']} "
            f"({tx['amount']} {tx['currency']} from {tx['name_orig']} to {tx['name_dest']}). "
            f"{risk_clause}. {typology_clause} {evidence_clause} "
            f"Advisory recommendation for analyst review: {action} "
            f"(confidence {confidence:.2f}; no automated fund action was executed)."
        )


class GuardedLLMNarrativeHook:
    """Optional wrapper allowing an external LLM callable strictly to summarize evidence.

    Safety guarantees:
    - Receives only serialized JSON evidence (no DB handles or action tools).
    - System instruction forbids inventing facts or approving/blocking transactions.
    - Output is validated and falls back to `DeterministicNarrativeGenerator` on error
      or policy violation.
    """

    mode = "guarded_llm_hook"
    SYSTEM_INSTRUCTION = (
        "You are a fraud investigation summarization assistant. Summarize ONLY the supplied "
        "SQL/ML evidence JSON. Do NOT invent transactions, metrics, or findings. "
        "Do NOT approve, block, or execute financial actions; recommendations are advisory only."
    )

    def __init__(
        self,
        llm_callable: Callable[[str, dict[str, Any]], str],
        *,
        fallback: NarrativeGenerator | None = None,
        max_chars: int = 1200,
    ) -> None:
        self._llm_callable = llm_callable
        self._fallback = fallback or DeterministicNarrativeGenerator()
        self._max_chars = max_chars

    def generate_summary(self, context: dict[str, Any]) -> str:
        try:
            candidate = self._llm_callable(self.SYSTEM_INSTRUCTION, context)
        except Exception:
            logger.exception("Optional LLM narrative hook failed; falling back to template")
            return self._fallback.generate_summary(context)

        if not isinstance(candidate, str) or not candidate.strip():
            logger.warning("LLM narrative returned empty output; falling back to template")
            return self._fallback.generate_summary(context)

        cleaned = candidate.strip()
        lowered = cleaned.lower()
        if any(phrase in lowered for phrase in _FORBIDDEN_ACTION_PHRASES):
            logger.warning(
                "LLM narrative violated advisory-only guardrail; falling back to template"
            )
            return self._fallback.generate_summary(context)

        if len(cleaned) > self._max_chars:
            cleaned = cleaned[: self._max_chars].rstrip() + "..."
        return cleaned


def create_narrative_generator(
    *,
    llm_enabled: bool = False,
    llm_callable: Callable[[str, dict[str, Any]], str] | None = None,
) -> NarrativeGenerator:
    """Return deterministic generator unless LLM is explicitly enabled and provided."""
    if llm_enabled and llm_callable is not None:
        return GuardedLLMNarrativeHook(llm_callable)
    return DeterministicNarrativeGenerator()

"""Phase 5 Autonomous AI Fraud Investigation Agent exports."""

from fraud_system.agent.aggregator import aggregate_evidence, compute_advisory_recommendation
from fraud_system.agent.investigator import FraudInvestigationAgent
from fraud_system.agent.models import (
    AgentConfig,
    AggregatedEvidence,
    EvidenceItem,
    InvestigationResult,
    ToolOutput,
    TypologyMatch,
)
from fraud_system.agent.narrative import (
    DeterministicNarrativeGenerator,
    GuardedLLMNarrativeHook,
    NarrativeGenerator,
    create_narrative_generator,
)
from fraud_system.agent.tools import run_all_forensic_tools
from fraud_system.agent.typologies import match_typologies

__all__ = [
    "AggregatedEvidence",
    "AgentConfig",
    "DeterministicNarrativeGenerator",
    "EvidenceItem",
    "FraudInvestigationAgent",
    "GuardedLLMNarrativeHook",
    "InvestigationResult",
    "NarrativeGenerator",
    "ToolOutput",
    "TypologyMatch",
    "aggregate_evidence",
    "compute_advisory_recommendation",
    "create_narrative_generator",
    "match_typologies",
    "run_all_forensic_tools",
]

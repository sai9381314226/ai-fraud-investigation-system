# System Architecture — AI Fraud Investigation System

This document describes the architecture, module responsibilities, data model, ML and risk scoring pipelines, autonomous investigation agent workflow, API layer, and trust boundaries of the AI Fraud Investigation System.

> **Important Scope Notice:** This is a portfolio and engineering reference implementation trained on **synthetic PaySim-compatible data**. It does **not** include authentication, RBAC, rate limiting, or production-calibrated fraud models, and all investigation recommendations are **advisory only**.

---

## 1. High-Level System Architecture

```mermaid
flowchart TD
    Client["Client / Analyst / Demo Script"] --> API["FastAPI REST API (/api/v1)\nMiddleware: Request ID, Security Headers, Global Error Envelope"]

    subgraph Services["Application & Domain Layers"]
        Ingest["TransactionService\n(Pydantic v2 Validation + Idempotency)"]
        Risk["HybridRiskScorer\n(ML + IsolationForest + 6 SQL Rules)"]
        Agent["FraudInvestigationAgent\n(Read-Only Tools + Typologies + Reports)"]
        Analytics["AnalyticsRepository\n(SQL KPIs & Cross-Dialect Trends)"]
    end

    subgraph ML["ML Artifacts (models/)"]
        Clf["classifier.joblib\n(HistGradientBoosting Pipeline)"]
        Anom["anomaly_detector.joblib\n(Calibrated IsolationForest)"]
        Meta["metadata.json & metrics.json"]
    end

    DB[("SQL Database\nSQLite (dev) / PostgreSQL (prod)\n5 Normalized Tables")]

    API --> Ingest --> DB
    API --> Risk
    Risk --> Clf & Anom & Meta
    Risk --> DB
    Risk -->|"HIGH / CRITICAL"| Agent
    Agent --> DB
    API --> Analytics --> DB
    API --> Accounts["Accounts & Audit Read APIs"] --> DB
```

---

## 2. Phase 1–6 Module Responsibilities

| Package / Module | Phase | Responsibility |
| :--- | :--- | :--- |
| `fraud_system/core/config.py` | 1–5 | Centralized Pydantic Settings loader (`get_settings()`), validation bounds, fusion weights, tier cutoffs, rule/agent parameters, LLM disable flag. |
| `fraud_system/core/logging.py` | 1 | Structured JSON and console log formatters with `ContextVar` `request_id` propagation. |
| `fraud_system/core/exceptions.py` | 1–3 | Domain exception hierarchy mapped cleanly to HTTP `404`/`409`/`422`/`500`/`503`. |
| `fraud_system/db/base.py` | 1 | SQLAlchemy declarative `Base`, `UTCDateTime` (cross-dialect UTC enforcement), and `MoneyCents` (lossless integer-cent monetary storage). |
| `fraud_system/db/models.py` | 1–2 | 5 ORM models (`Transaction`, `RiskAssessment`, `InvestigationCase`, `InvestigationEvidence`, `AuditLog`), enums, `CHECK` constraints, foreign keys, cascades, and composite indexes. |
| `fraud_system/db/query_models.py` | 2 | Immutable frozen dataclasses for history summaries, velocity metrics, burst results, and balance integrity diagnostics. |
| `fraud_system/db/analysis.py` | 2 | PaySim-aware balance integrity analyzer (`CASH_IN` polarity reversal, merchant `M...` skipping, account-drain vs. ledger-consistency separation). |
| `fraud_system/db/session.py` | 1 | Engine builder (SQLite WAL + foreign keys; PostgreSQL pooling), `init_db()`, and `check_db_health()`. |
| `fraud_system/db/repositories.py` | 1–6 | Data access repositories: `TransactionRepository`, `RiskAssessmentRepository`, `InvestigationCaseRepository`, `InvestigationEvidenceRepository`, append-only `AuditLogRepository`, and `AnalyticsRepository`. |
| `fraud_system/services/transaction_service.py` | 1 | Single and atomic batch transaction ingestion with intra-batch duplicate detection. |
| `fraud_system/ml/features.py` | 3 | Shared `23`-feature engineering pipeline converting both raw PaySim CSVs and SQLAlchemy `Transaction` ORM rows identically. |
| `fraud_system/ml/data_generator.py` | 3 | Seeded PaySim-compatible synthetic dataset generator with hard negatives and multi-pattern fraud. |
| `fraud_system/ml/evaluation.py` | 3 | Zero-overlap chronological `time_aware_split`, validation F1 threshold tuning, PR-AUC/ROC-AUC/precision/recall/F1/confusion-matrix metrics, legacy rule baseline. |
| `fraud_system/ml/anomaly.py` | 3 | `AnomalyDetectorPipeline` (`IsolationForest` fit on normal training rows, percentile-calibrated `[0.0, 1.0]` scores). |
| `fraud_system/ml/train.py` | 3 | Benchmarks `LogisticRegression`, `RandomForestClassifier`, and `HistGradientBoostingClassifier`, selects winner by validation PR-AUC, persists artifacts. |
| `fraud_system/ml/predictor.py` | 3 | Thread-safe `FraudModelPredictor` supporting DataFrame, single ORM, batch ORM, and `predict_from_db()`. |
| `fraud_system/risk/models.py` | 4 | Validated `RiskConfig` (weight sum = `1.0`, ordered tier bounds), `RuleEvaluationContext`, `RuleResult`, `RiskScoringResult`. |
| `fraud_system/risk/rules.py` | 4 | 6 independently testable deterministic SQL/balance/temporal fraud rules + capped additive `compute_rule_score()`. |
| `fraud_system/risk/scorer.py` | 4 | `HybridRiskScorer` fusing ML + anomaly + rules → `0–100` score, tier, routing decision, deduplicated persistence, and audit logging. |
| `fraud_system/agent/models.py` | 5 | `AgentConfig`, `EvidenceItem`, `ToolOutput`, `TypologyMatch`, `AggregatedEvidence`, `InvestigationResult`. |
| `fraud_system/agent/tools.py` | 5 | 6 strictly read-only forensic SQL tools returning database-grounded evidence references. |
| `fraud_system/agent/typologies.py` | 5 | 5 evidence-grounded fraud typology matchers. |
| `fraud_system/agent/aggregator.py` | 5 | Severity-ranked evidence aggregation, completeness score, limitations, and advisory-only recommendation/confidence derivation. |
| `fraud_system/agent/narrative.py` | 5 | `DeterministicNarrativeGenerator` (default) and optional `GuardedLLMNarrativeHook` (disabled by default, policy-validated). |
| `fraud_system/agent/reporter.py` | 5 | Paired JSON + GitHub-flavored Markdown report renderer. |
| `fraud_system/agent/investigator.py` | 5 | `FraudInvestigationAgent` managing case lifecycle transitions, deduplication, persistence, and audit logs. |
| `fraud_system/api/` | 1,4–6 | FastAPI app factory, dependency injection, middleware (request ID + security headers), error handlers, Pydantic v2 schemas, and 7 route modules (`health`, `transactions`, `accounts`, `risk`, `investigations`, `analytics`, `audit`). |

---

## 3. Database Schema & Relationships

```mermaid
erDiagram
    transactions ||--o{ risk_assessments : "scored by (CASCADE)"
    transactions ||--o{ investigation_cases : "triggers (CASCADE)"
    risk_assessments ||--o| investigation_cases : "links to (SET NULL)"
    investigation_cases ||--o{ investigation_evidence : "collects (CASCADE)"

    transactions {
        string id PK
        string external_tx_id UK
        string tx_type "CHECK enum"
        bigint amount "MoneyCents > 0"
        string currency
        string name_orig
        bigint old_balance_orig "nullable >= 0"
        bigint new_balance_orig "nullable >= 0"
        string name_dest
        bigint old_balance_dest "nullable >= 0"
        bigint new_balance_dest "nullable >= 0"
        int step "nullable"
        datetime timestamp "UTC"
        datetime created_at "UTC"
    }

    risk_assessments {
        string id PK
        string transaction_id FK
        string model_version
        float fraud_probability "0..1"
        float anomaly_score "0..1"
        float rule_score "0..1"
        float risk_score "0..100"
        string risk_tier "CHECK enum"
        string routing_decision "CHECK enum"
        json score_breakdown
        datetime assessed_at "UTC"
    }

    investigation_cases {
        string id PK
        string case_number UK
        string transaction_id FK
        string risk_assessment_id FK "nullable UK"
        string status "CHECK enum"
        string recommended_action "nullable CHECK"
        float confidence "nullable 0..1"
        json detected_typologies
        text summary "nullable"
        text report_markdown "nullable"
        json report_json "nullable"
        string analyst_decision "nullable CHECK"
        text analyst_notes "nullable"
        datetime closed_at "nullable"
        datetime created_at "UTC"
        datetime updated_at "UTC"
    }

    investigation_evidence {
        string id PK
        string case_id FK
        string tool_name
        string category
        string severity "CHECK enum"
        string title
        text detail
        json metrics
        datetime collected_at "UTC"
    }

    audit_logs {
        string id PK
        string entity_type "CHECK enum"
        string entity_id
        string action
        string actor
        json payload
        datetime created_at "UTC"
    }
```

### Cross-Dialect Design Notes
- **`MoneyCents`** stores monetary amounts as `BIGINT` minor units (cents), preventing floating-point rounding drift and SQLite `Decimal` warnings while preserving exact SQL numeric filtering and sorting on both SQLite and PostgreSQL.
- **`UTCDateTime`** guarantees timezone-aware UTC round-trips on SQLite (which strips `tzinfo` natively) and PostgreSQL.
- **No dialect-specific SQL**: Trend bucketing in `AnalyticsRepository` projects lightweight `(timestamp, tier/status, score/decision)` columns inside the requested window and buckets in Python rather than using `DATE_TRUNC` or `strftime`.

---

## 4. Transaction Ingestion Workflow

1. Client calls `POST /api/v1/transactions` or `POST /api/v1/transactions/batch` (max `100` records).
2. `RequestContextMiddleware` assigns/echoes `X-Request-ID`, binds it to logging context, and adds HTTP security headers.
3. Pydantic v2 `TransactionCreate` validates:
   - Positive finite `amount` (≤ 2 decimal places, ≤ configured ceiling).
   - Non-negative optional balances.
   - Safe account IDs (`^[A-Za-z][A-Za-z0-9_-]{3,63}$`) with distinct `name_orig` and `name_dest`.
   - Case-insensitive `tx_type` mapped to PaySim categories (`PAYMENT`, `TRANSFER`, `CASH_OUT`, `DEBIT`, `CASH_IN`).
   - UTC-normalized timestamps bounded between `2000-01-01T00:00:00Z` and `now + 300s`.
   - Rejects unknown fields (`extra="forbid"`).
4. `TransactionService` assigns a fallback `external_tx_id` if omitted and rejects intra-batch duplicates.
5. `TransactionRepository` commits atomically; unique conflicts roll back cleanly and map to HTTP `409 Conflict` via global error handlers.

---

## 5. ML Feature Engineering & Inference Pipeline

- **Zero training/serving skew**: `transactions_to_raw_dataframe()` maps ORM `Transaction` rows to the exact PaySim raw column schema consumed by `engineer_features()`.
- **Feature groups (`23` total)**: `15` numeric (amounts, balances, deltas, ledger errors, ratio, hour/day), `7` binary (night flag, merchant flag, full drain, zero-balance dest anomaly, insufficient balance, missingness flags), and `1` categorical (`type`).
- **Temporal integrity**: `time_aware_split()` partitions strictly by unique sorted `step` values (`max(train.step) < min(val.step) < min(test.step)`).
- **Model selection & calibration**: Classifiers use imbalanced `class_weight`. Winning model and F1 threshold are chosen **strictly on the validation fold**; `IsolationForest` is fit **only on normal training rows** and scaled via training percentile bounds to `[0.0, 1.0]`.
- **Persistence & loading**: Artifacts saved to `models/` (`classifier.joblib`, `anomaly_detector.joblib`, `metadata.json`, `metrics.json`) and loaded under a thread lock by `FraudModelPredictor`.

---

## 6. Hybrid Risk Scoring Methodology

```text
rule_score = min(1.0, sum(rule.score × rule.weight))
risk_score = clip(100 × (0.50 × ml_probability + 0.15 × anomaly_score + 0.35 × rule_score), 0, 100)
```

- **6 deterministic point-in-time rules** (anchored to `tx.timestamp` so historical re-scoring stays deterministic): `balance_mismatch` (`0.40`), `account_drain` (`0.35`), `burst_activity` (`0.30`), `suspicious_velocity` (`0.25`), `late_night_high_value` (`0.20`), `new_or_unusual_counterparty` (`0.15`).
- **Risk Tiers & Routing**: `LOW` (`0–29.99`) → `AUTO_APPROVE`; `MEDIUM` (`30–59.99`) → `QUEUE_REVIEW`; `HIGH` (`60–79.99`) & `CRITICAL` (`80–100`) → `AUTO_INVESTIGATE`.
- **Deduplication**: Existing assessments for the active `model_version` are reused unless `force_rescore=true`.
- **Missing ML Artifacts**: Fails explicitly with HTTP `503` by default (`RISK_ALLOW_MISSING_MODEL=false`), or falls back transparently to `rules-only-fallback` (`100 × rule_score`) when enabled.

---

## 7. Autonomous Investigation Agent Workflow

```mermaid
sequenceDiagram
    participant API as Caller / API
    participant Agent as FraudInvestigationAgent
    participant Tools as 6 Read-Only SQL Tools
    participant Typ as Typology Matcher
    participant Agg as Evidence Aggregator
    participant Rep as Report Generator
    participant DB as SQL Database

    API->>Agent: investigate_transaction(tx_id)
    Agent->>DB: Create InvestigationCase (OPEN -> INVESTIGATING) + AuditLog
    Agent->>Tools: Execute history, velocity, balance, counterparty, drain, sequence tools
    Tools->>DB: Read-only SELECT queries (no writes)
    Tools-->>Agent: Grounded ToolOutputs + external_tx_id refs
    Agent->>Typ: Match 5 fraud typologies from ToolOutputs + RiskAssessment
    Agent->>Agg: Aggregate findings, completeness_score, limitations, advisory action
    Agent->>Rep: Generate summary (deterministic or guarded LLM hook) + JSON + Markdown
    Agent->>DB: Persist InvestigationEvidence + reports + status PENDING_REVIEW + AuditLogs
    Agent-->>API: InvestigationResult (advisory_only=true)
```

- **Safety Invariants**: Tools never mutate data; the agent never blocks/approves/transfers funds; finished investigations stop at `PENDING_REVIEW` awaiting human analyst disposition via `PATCH /api/v1/investigations/cases/{case_id}/review`.
- **Optional LLM Guardrail**: Disabled by default (`AGENT_LLM_ENABLED=false`). When enabled with a custom `llm_callable`, `GuardedLLMNarrativeHook` supplies serialized JSON evidence only, forbids autonomous action claims, and falls back to `DeterministicNarrativeGenerator` on error or guardrail violation.

---

## 8. Analytics, Account APIs & Audit Layer

- **Account APIs (`/api/v1/accounts`)**: Expose directional history, SQL-aggregated summary, velocity metrics, burst detection, and balance integrity scans with strict `account_id` regex validation and time-range checks.
- **Analytics KPI API (`/api/v1/analytics/summary`)**: Computes counts, volumes, distributions, and `day`/`week` trends from SQL, explicitly separating **distinct assessed high-risk transactions** from **human analyst-confirmed fraud cases**.
- **Audit API (`/api/v1/audit-logs`)**: Read-only `GET` endpoint (mutation methods return `405 Method Not Allowed`) with indexed filtering; raw analyst review notes are omitted from audit payloads.

---

## 9. Data Flow & System Boundaries

- **Read/Write Separation**:
  - *Write paths*: Transaction ingestion, risk assessment persistence, investigation case/evidence persistence, human analyst review, and append-only audit logging.
  - *Strictly read-only paths*: All 6 forensic agent tools, ML inference, account analysis APIs, analytics KPI API, and audit log query API.
- **Out-of-Scope / External Boundaries (for production deployment)**: Authentication/OAuth2/RBAC, API rate limiting, TLS termination, secrets management, database migrations (e.g., Alembic), real-time streaming (e.g., Kafka), live core-banking ledger integration, and real-data ML calibration/monitoring.

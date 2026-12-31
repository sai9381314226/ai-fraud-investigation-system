# AI Fraud Investigation System

A modular, portfolio-ready Python backend that detects suspicious financial transactions with Machine Learning, fuses ML signals with SQL-based forensic rules into an explainable `0–100` risk score, runs an autonomous **read-only** investigation agent to produce grounded JSON/Markdown reports, and exposes analytics, account investigation, and immutable audit-log REST APIs.

> **Portfolio / Reference Implementation Notice:** Models are trained on **synthetic PaySim-compatible data** for reproducible offline demonstrations. All investigation recommendations are **advisory only** (no funds are automatically blocked, approved, or moved). Do **not** deploy directly to production without adding authentication, RBAC, rate limiting, TLS, database migrations, and real-data calibration.

---

## Live Dashboard Preview (`/dashboard`)

Built-in interactive web UI served directly by FastAPI (no separate frontend build or external CDN required):

### Overview — KPIs, Risk Tiers & Pipeline Actions
![AI Fraud Investigation System — Overview Dashboard](docs/screenshots/dashboard_overview.png)

### Investigation Case Detail — Grounded SQL & ML Evidence
![AI Fraud Investigation System — Cases & Reports](docs/screenshots/dashboard_cases.png)

---

## Problem Statement & Objectives

Financial fraud teams face two competing failures: simple static rules miss subtle multi-step fraud (e.g., split transfers or pass-through cash-out chains), while black-box ML scores alone do not give analysts auditable evidence explaining *why* a transaction was flagged.

This project demonstrates a clean, end-to-end engineering architecture that addresses both:
- **Validate & persist** financial transactions with strict Pydantic v2 contracts and lossless SQL storage.
- **Score** transactions with imbalanced-aware Scikit-learn classifiers + `IsolationForest` anomaly detection + deterministic SQL rules.
- **Investigate** `HIGH`/`CRITICAL` transactions autonomously using strictly read-only forensic SQL tools that never fabricate evidence.
- **Report & review** via reproducible JSON/Markdown investigation reports, human-in-the-loop analyst dispositions, and append-only audit logs.
- **Monitor** operations with KPI analytics separating *model-assessed risk* from *analyst-confirmed fraud*.

---

## Architecture Overview

```mermaid
flowchart LR
    API["FastAPI (/api/v1)\n7 OpenAPI Tags + Security Headers"] --> Ingest["Transactions API\n(Pydantic v2 + Idempotency)"]
    Ingest --> DB[("SQLite (dev) / PostgreSQL (prod)\n5 Normalized Tables")]
    API --> Accounts["Accounts API\n(History, Summary, Velocity, Burst, Integrity)"]
    API --> Risk["Hybrid Risk Engine\n(ML + IsolationForest + 6 SQL Rules)"]
    Risk -->|"HIGH / CRITICAL"| Agent["FraudInvestigationAgent\n(6 Read-Only Tools, 5 Typologies)"]
    Agent --> DB
    Accounts --> DB
    DB --> Analytics["Analytics KPI API\n(Assessed vs Confirmed Fraud)"]
    DB --> Audit["Read-Only Audit Log API\n(Append-Only Trail)"]
```

For full ER diagrams, sequence diagrams, module responsibilities, and trust boundaries, see **[docs/architecture.md](docs/architecture.md)**.

---

## Technology Stack

- **Backend API:** Python 3.11+, FastAPI, Uvicorn, Pydantic v2, Pydantic Settings
- **Database:** SQLAlchemy 2.x, SQLite (default zero-setup), PostgreSQL-compatible (`DATABASE_URL`)
- **ML & Data:** Pandas, NumPy, Scikit-learn (`LogisticRegression`, `RandomForestClassifier`, `HistGradientBoostingClassifier`, `IsolationForest`), Joblib
- **Quality & Testing:** Pytest, HTTPX (`TestClient`), Ruff

---

## Key Features

- **Strict Financial Ingestion (`POST /api/v1/transactions`, `/batch`):** Positive finite amounts (`MoneyCents` lossless integer storage), account ID regex checks, self-transfer rejection, UTC-normalized timestamps, PaySim-aligned categories (`PAYMENT`, `TRANSFER`, `CASH_OUT`, `DEBIT`, `CASH_IN`), and `409 Conflict` idempotency.
- **Forensic SQL Layer:** Account directional history, SQL-aggregated behavioral summaries, sliding-window velocity & gap analysis, baseline-isolated burst detection, and PaySim-aware balance integrity checks (honors `CASH_IN` polarity and skips merchant `M...` balances).
- **Reproducible ML Pipeline (`src/fraud_system/ml/`):** Shared `23`-feature pipeline across CSV training and ORM inference, seeded PaySim-compatible synthetic generator, zero-overlap chronological `time_aware_split`, validation-only threshold tuning, and percentile-calibrated `IsolationForest`.
- **Explainable Hybrid Risk Engine (`src/fraud_system/risk/`):**
  `risk_score = clip(100 × (0.50 × ml_prob + 0.15 × anomaly + 0.35 × rule_score), 0, 100)`
  combining 6 deterministic point-in-time rules into `LOW` / `MEDIUM` / `HIGH` / `CRITICAL` tiers with deduplication and explicit `rules-only-fallback` handling when ML artifacts are missing.
- **Autonomous Read-Only Investigation Agent (`src/fraud_system/agent/`):** 6 read-only forensic SQL tools, 5 evidence-grounded fraud typologies (*Account Takeover & Rapid Drain*, *Structuring / Split Transfers*, *Mule Account Behavior*, *Suspicious Cash-Out Sequence*, *Unusual Counterparty Activity*), completeness scoring, JSON/Markdown reports, and an optional **disabled-by-default** guarded LLM narrative hook.
- **Operations Analytics & Hardening:** `/api/v1/analytics/summary` separating assessed risk from confirmed fraud, read-only `/api/v1/audit-logs` (`405` on write methods), `X-Request-ID` correlation logging, and HTTP security headers (`X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`).

---

## Project Structure

```text
ai-fraud-investigation-system/
├── pyproject.toml                  # Dependencies, pytest & ruff config
├── .env.example                    # Safe environment variable template
├── .gitignore
├── README.md
├── docs/
│   ├── architecture.md             # Full architecture, ER & sequence diagrams
│   └── sample_investigation_report.md
├── data/
│   ├── raw/                        # Raw or generated PaySim CSV (git-ignored)
│   └── sample/
│       └── sample_transactions.json
├── models/                         # Persisted ML artifacts (git-ignored)
├── scripts/
│   ├── generate_paysim_data.py     # Seeded PaySim-compatible CSV generator
│   ├── train_model.py              # Train, compare, evaluate & persist models
│   ├── seed_sample_data.py         # Idempotent sample transaction loader
│   └── run_demo.py                 # One-command repeatable end-to-end demo
├── src/fraud_system/
│   ├── core/                       # Config, structured JSON logging, exceptions
│   ├── db/                         # ORM models, custom types, analysis, repositories
│   ├── services/                   # Transaction ingestion service
│   ├── ml/                         # Features, generator, eval, anomaly, train, predictor
│   ├── risk/                       # Config, 6 deterministic rules, HybridRiskScorer
│   ├── agent/                      # Tools, typologies, aggregator, narrative, reporter
│   └── api/                        # FastAPI factory, schemas, middleware, 7 route modules
└── tests/
    ├── conftest.py
    ├── unit/                       # Config, schemas, repos, balance, velocity, ML, risk, agent
    └── integration/                # API, DB schema, ML pipeline, risk, agent, phase 6, demo
```

---

## Setup & Installation

Requires **Python 3.11+**.

```bash
git clone <your-repo-url>
cd ai-fraud-investigation-system
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[dev]"
cp .env.example .env
```

---

## Train ML Artifacts

```bash
# Default: generate 30,000 synthetic PaySim-compatible rows (seed=42) & train
python scripts/train_model.py

# Or train on the real Kaggle PaySim CSV
python scripts/train_model.py --data-path data/raw/PS_20174392719_1491204439457_log.csv
```

### Verified Synthetic Benchmark (`models/metrics.json`)
Chronological split (zero `step` overlap): **Train** `1–432` (`17,911` rows, `285` fraud) | **Val** `433–576` (`6,108` rows, `82` fraud) | **Test** `577–720` (`5,981` rows, `83` fraud).

| Model | Val-Tuned Thr | Val PR-AUC | Test PR-AUC | Test ROC-AUC | Test Precision | Test Recall | Test F1 | Confusion Matrix (`tn/fp/fn/tp`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| Legacy Rule (`TRANSFER > 200k`) | `0.5000` | — | `0.0216` | `0.5117` | `0.3333` | `0.0241` | `0.0449` | `5894 / 4 / 81 / 2` |
| `IsolationForest` (normal-only) | `0.8213` | `0.4525` | `0.3227` | `0.9409` | `0.4000` | `0.4578` | `0.4270` | `5841 / 57 / 45 / 38` |
| `LogisticRegression` (balanced) | `0.9874` | `0.7162` | `0.7654` | `0.9901` | `0.7703` | `0.6867` | `0.7261` | `5881 / 17 / 26 / 57` |
| `RandomForestClassifier` (balanced) | `0.6849` | `0.8669` | `0.8379` | `0.9843` | `0.8533` | `0.7711` | `0.8101` | `5887 / 11 / 19 / 64` |
| **`HistGradientBoosting` (selected)** | **`0.9524`** | **`0.8690`** | **`0.8319`** | **`0.9891`** | **`0.9394`** | **`0.7470`** | **`0.8322`** | **`5894 / 4 / 21 / 62`** |

---

## One-Command End-to-End Demo

`scripts/run_demo.py` is **non-destructive and idempotent** — it initializes tables safely, seeds sample transactions without duplicating existing rows, loads ML artifacts (use `--auto-train` on a fresh clone if `models/` is empty), runs deduplicated hybrid risk scoring, investigates eligible `HIGH`/`CRITICAL` transactions, writes report copies to `docs/demo_reports/` (git-ignored), prints analytics KPIs, and lists API URLs:

```bash
# Run end-to-end demo (auto-trains synthetic artifacts if missing)
python scripts/run_demo.py --auto-train

# Re-running is safe — existing transactions, assessments, and cases are reused
python scripts/run_demo.py

# Start the API server and explore interactive docs
uvicorn fraud_system.api.main:app --reload --host 0.0.0.0 --port 8000
```

Interactive UI & documentation: **`http://localhost:8000/dashboard`** (live visual web dashboard), **`http://localhost:8000/docs`** (Swagger UI), and **`http://localhost:8000/redoc`** (ReDoc).

---

## REST API Overview (`/api/v1`)

| Tag | Endpoints | Purpose |
| :--- | :--- | :--- |
| **Dashboard** | `GET /dashboard` | Built-in live visual web UI (`Overview`, `Transactions`, `Cases & Reports`, `Account Lookup`, `Audit Trail`) |
| **Health** | `GET /api/v1/health` | Liveness, SQL connectivity, `model_status` |
| **Transactions** | `POST /transactions`, `POST /transactions/batch`, `GET /transactions/{id}`, `GET /transactions` | Validated single/batch ingestion & filtered queries |
| **Accounts** | `GET /accounts/{id}/history`, `/summary`, `/velocity`, `/burst`, `/balance-integrity` | Account forensics & behavioral profiling |
| **Risk Scoring** | `POST /risk/assessments/{tx_id}`, `POST /risk/assessments/batch`, `GET /risk/assessments/{id}`, `GET /risk/assessments`, `GET /risk/transactions/{tx_id}` | Hybrid ML + anomaly + rule scoring with `score_breakdown` |
| **Investigations** | `POST /investigations/transactions/{tx_id}`, `POST /investigations/batch`, `GET /investigations/cases`, `GET /investigations/cases/{id}`, `GET /investigations/cases/{id}/report`, `PATCH /investigations/cases/{id}/review` | Autonomous read-only investigation, JSON/Markdown reports, human review |
| **Analytics** | `GET /analytics/summary` | Grounded KPIs, distributions, `day`/`week` trends |
| **Audit Logs** | `GET /audit-logs` | Immutable, read-only audit trail (`405` on writes) |

---

## Sample Investigation Report

From the real SQLite database (`SAMPLE-TX-0005`, `TRANSFER 181000.00 USD`), the agent automatically discovered the linked `SAMPLE-TX-0006` cash-out occurring **`180s`** later through `C5005006009`, matched **4 fraud typologies**, scored **`95.52 / 100` (`CRITICAL`)**, assigned advisory action **`BLOCK`** (`confidence 0.83`, `completeness_score 0.80`), and explicitly documented missing prior history and synthetic model limitations.

See the complete generated report: **[docs/sample_investigation_report.md](docs/sample_investigation_report.md)**.

---

## Sample Analytics Output (`GET /api/v1/analytics/summary`)

```json
{
  "transactions": {
    "total_transactions": 10,
    "total_volume": "385389.74",
    "by_type": { "PAYMENT": 2, "TRANSFER": 4, "CASH_OUT": 2, "DEBIT": 1, "CASH_IN": 1 }
  },
  "risk_assessments": {
    "total_assessments": 10,
    "distinct_transactions_assessed": 10,
    "assessed_suspicious_transactions": 4,
    "assessed_high_risk_transactions": 2,
    "assessed_high_risk_rate": 0.2,
    "risk_tier_distribution": { "LOW": 6, "MEDIUM": 2, "HIGH": 0, "CRITICAL": 2 },
    "routing_decision_distribution": { "AUTO_APPROVE": 6, "QUEUE_REVIEW": 2, "AUTO_INVESTIGATE": 2 }
  },
  "investigations": {
    "total_cases": 2,
    "status_distribution": { "OPEN": 0, "INVESTIGATING": 0, "PENDING_REVIEW": 2, "CLOSED": 0 },
    "advisory_recommendation_distribution": { "APPROVE": 0, "HOLD": 0, "BLOCK": 2, "ESCALATE": 0, "UNASSIGNED": 0 },
    "confirmed_fraud_cases": 0,
    "false_positive_cases": 0,
    "unreviewed_cases": 2
  }
}
```

---

## Testing & Verification

```bash
# Run full unit, integration, and end-to-end test suite
pytest -v

# Run linter across source, tests, and scripts
ruff check src tests scripts
```

---

## Developer Notes & Troubleshooting

- **`503 MODEL_NOT_LOADED` on `/api/v1/risk/assessments/...`:** Run `python scripts/train_model.py` (or `python scripts/run_demo.py --auto-train`) to generate artifacts in `models/`. Ingestion and `/api/v1/health` remain available even without models.
- **Switching to PostgreSQL:** Install a PostgreSQL driver (e.g., `psycopg[binary]`) and set `DATABASE_URL=postgresql+psycopg://user:pass@localhost:5432/fraud_investigation` in `.env`. All column types (`UTCDateTime`, `MoneyCents`, `JSON`) and SQL queries work across both dialects.
- **Running against a clean local DB:** Delete `data/fraud_investigation.db` manually (never done automatically by scripts) and run `python scripts/run_demo.py`.
- **Enabling the optional LLM summary hook:** Keep `AGENT_LLM_ENABLED=false` for deterministic offline execution. To integrate an LLM, pass a custom `llm_callable(system_instruction, evidence_context) -> str` into `create_narrative_generator(llm_enabled=True, llm_callable=...)` and supply it to `FraudInvestigationAgent`.

---

## Limitations & Production Hardening Checklist

- **Synthetic data only:** Metrics validate pipeline correctness, **not** production fraud detection performance (real PaySim has `~0.13%` fraud vs. the `1.5%` synthetic default).
- **Probability calibration:** `class_weight="balanced"` shifts predicted probabilities upward; calibrate on real labeled data (e.g., `CalibratedClassifierCV`) before deploying thresholds.
- **Security controls not yet included:** Add OAuth2/JWT authentication, RBAC, rate limiting, TLS termination, and audit-log immutability triggers before external exposure.
- **Database migrations & scale:** Adopt Alembic migrations for schema evolution and PostgreSQL `DATE_TRUNC` materialized views for multi-million-row analytics trends.
- **Advisory-only design:** All automated recommendations require human analyst review.
- **UTC-only temporal rules:** Off-hours heuristics and trend buckets use UTC timestamps.

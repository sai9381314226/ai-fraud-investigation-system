# Fraud Investigation Report — CASE-20261231-5FC4F5E1

> **ADVISORY ONLY:** This automated report summarizes SQL and ML evidence for human analyst review. No account balance was modified and no funds were blocked, approved, or transferred.

## Executive Summary
Automated forensic review of TRANSFER transaction SAMPLE-TX-0005 (181000.00 USD from C4004005001 to C5005006009). Hybrid risk score was 95.52/100 (CRITICAL). Evidence matched 4 fraud typology pattern(s): Account Takeover and Rapid Drain, Mule Account Behavior, Suspicious Cash-Out Sequence, Unusual Counterparty Activity. Collected evidence counts: CRITICAL=4, HIGH=1, MEDIUM=1, LOW=1, INFO=1. Advisory recommendation for analyst review: BLOCK (confidence 0.83; no automated fund action was executed).

## Case Overview
| Field | Value |
| :--- | :--- |
| Case Number | `CASE-20261231-5FC4F5E1` |
| Subject Transaction | `SAMPLE-TX-0005` (`0596414e-b3a2-4712-9a0b-57ce0b75b709`) |
| Type / Amount | `TRANSFER` — `181000.00 USD` |
| Route | `C4004005001` → `C5005006009` |
| Timestamp (UTC) | `2026-12-20T18:02:00+00:00` |
| Recommended Action | **`BLOCK`** (advisory) |
| Investigation Confidence | `0.83` |
| Evidence Completeness | `0.80` |
| Narrative Mode | `deterministic_template` |

## Risk Assessment Snapshot
- **Risk Score:** `95.52 / 100` (`CRITICAL`)
- **Routing Decision:** `AUTO_INVESTIGATE`
- **ML Fraud Probability:** `0.9945` (`paysim-ml-v1`)
- **IsolationForest Anomaly Score:** `1.0000`
- **Rule Score:** `0.8800`
- **Triggered Rules:** `balance_mismatch`, `account_drain`, `new_or_unusual_counterparty`

## Detected Fraud Typologies
- **Account Takeover and Rapid Drain** (`CRITICAL`, confidence `0.98`): Full balance drain via TRANSFER of 181000.00 combined with counterparty/ledger/ML risk corroboration. *(tools: account_drain_tool, balance_integrity_tool, counterparty_relationship_tool; refs: SAMPLE-TX-0005)*
- **Mule Account Behavior** (`CRITICAL`, confidence `0.88`): Mule indicators observed: zero-balance recipient anomaly, rapid pass-through fund movement. *(tools: balance_integrity_tool, transaction_sequence_tool, counterparty_relationship_tool; refs: SAMPLE-TX-0005, SAMPLE-TX-0006)*
- **Suspicious Cash-Out Sequence** (`CRITICAL`, confidence `0.90`): SQL-linked TRANSFER -> CASH_OUT sequence with matching amounts detected. *(tools: transaction_sequence_tool, account_drain_tool; refs: SAMPLE-TX-0005, SAMPLE-TX-0006)*
- **Unusual Counterparty Activity** (`HIGH`, confidence `0.84`): First-time customer counterparty 'C5005006009' received TRANSFER of 181000.00. *(tools: counterparty_relationship_tool, account_history_tool; refs: SAMPLE-TX-0005)*

## Key Risk Indicators
- [CRITICAL] Full origin account drain detected
- [CRITICAL] Recipient zero-balance discrepancy anomaly
- [CRITICAL] Hybrid risk score 95.52/100 (CRITICAL)
- [CRITICAL] Downstream transfer-to-cash-out chain detected
- [HIGH] First-time customer counterparty
- [MEDIUM] No prior sender account history

## Collected Evidence
| Severity | Tool | Finding | References |
| :--- | :--- | :--- | :--- |
| `CRITICAL` | `account_drain_tool` | **Full origin account drain detected**: Full depletion: TRANSFER of 181000.00 reduced 'C4004005001' from 181000.00 to 0.00. | `SAMPLE-TX-0005` |
| `CRITICAL` | `balance_integrity_tool` | **Recipient zero-balance discrepancy anomaly**: Non-merchant recipient 'C5005006009' remained at 0.00 after TRANSFER of 181000.00 (expected 181000.00, diff=-181000.00). | `SAMPLE-TX-0005` |
| `CRITICAL` | `risk_assessment_context` | **Hybrid risk score 95.52/100 (CRITICAL)**: Model version 'paysim-ml-v1' produced fraud_probability=0.9945, anomaly_score=1.0000, rule_score=0.8800, routing=AUTO_INVESTIGATE. | `7e540243-11da-4c44-bc52-02e0e95e6e7b`, `0596414e-b3a2-4712-9a0b-57ce0b75b709` |
| `CRITICAL` | `transaction_sequence_tool` | **Downstream transfer-to-cash-out chain detected**: Recipient 'C5005006009' executed CASH_OUT of 181000.00 (SAMPLE-TX-0006) to 'C6006007001' 180s after receiving SAMPLE-TX-0005. | `SAMPLE-TX-0005`, `SAMPLE-TX-0006` |
| `HIGH` | `counterparty_relationship_tool` | **First-time customer counterparty**: No prior transfer from 'C4004005001' to customer account 'C5005006009' before 2026-12-20T18:02:00+00:00. Amount=181000.00 (TRANSFER). | `SAMPLE-TX-0005` |
| `MEDIUM` | `account_history_tool` | **No prior sender account history**: Account 'C4004005001' has 0 recorded transactions prior to 2026-12-20T18:02:00+00:00. Behavioral baselines cannot be established. | `SAMPLE-TX-0005` |
| `LOW` | `account_history_tool` | **Recipient account has no prior history**: Customer recipient 'C5005006009' has 0 recorded transactions prior to 2026-12-20T18:02:00+00:00. | `SAMPLE-TX-0005` |
| `INFO` | `velocity_burst_tool` | **Normal sender velocity**: Observed 1 outgoing transaction(s) in 60m window (no burst vs prior 24h baseline). | `SAMPLE-TX-0005` |

## Evidence References
`SAMPLE-TX-0005`, `7e540243-11da-4c44-bc52-02e0e95e6e7b`, `0596414e-b3a2-4712-9a0b-57ce0b75b709`, `SAMPLE-TX-0006`

## Limitations & Missing Evidence
- ML model 'paysim-ml-v1' was trained on synthetic PaySim-like data with balanced class weights; raw probabilities are not production-calibrated.
- Sender account 'C4004005001' has no prior transaction history before this event.
- Recipient account 'C5005006009' has no prior transaction history before this event.
- Temporal heuristics evaluate UTC hours only; account timezones are not modeled.
- Narrative generation used deterministic evidence templates (LLM hook disabled).

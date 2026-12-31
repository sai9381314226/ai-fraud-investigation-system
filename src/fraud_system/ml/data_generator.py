"""Reproducible synthetic PaySim-compatible fraud dataset generator.

NOTE: This generates realistic synthetic data for reproducible offline training,
testing, and benchmarking when the full Kaggle PaySim CSV is not present.
Model metrics on synthetic data validate the pipeline and do NOT represent
production fraud-detection performance.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from fraud_system.ml.features import LEGACY_FLAG_COLUMN, TARGET_COLUMN


@dataclass(frozen=True)
class PaySimGeneratorConfig:
    """Configuration controlling synthetic dataset size, horizon, and imbalance."""

    n_samples: int = 30_000
    n_steps: int = 720  # 30 days at 1-hour steps
    fraud_rate: float = 0.015
    seed: int = 42


def _make_ids(rng: np.random.Generator, prefix: str, count: int, pool_size: int) -> list[str]:
    nums = rng.integers(1_000_000, 1_000_000 + pool_size, size=count)
    return [f"{prefix}{n}" for n in nums]


def _generate_legitimate(
    rng: np.random.Generator, count: int, n_steps: int
) -> pd.DataFrame:
    """Generate realistic legitimate transactions including hard-negative noise."""
    types = rng.choice(
        ["PAYMENT", "CASH_OUT", "CASH_IN", "TRANSFER", "DEBIT"],
        size=count,
        p=[0.34, 0.34, 0.22, 0.09, 0.01],
    )
    # Business-hour bias for normal traffic with realistic overnight activity.
    steps = rng.integers(1, n_steps + 1, size=count)

    # Log-normal amounts differentiated by transaction type.
    amounts = np.empty(count, dtype=np.float64)
    old_orig = np.empty(count, dtype=np.float64)
    new_orig = np.empty(count, dtype=np.float64)
    old_dest = np.empty(count, dtype=np.float64)
    new_dest = np.empty(count, dtype=np.float64)
    name_orig = _make_ids(rng, "C", count, pool_size=max(2000, count // 3))
    name_dest: list[str] = []

    merchant_pool = max(1000, count // 5)
    customer_pool = max(2000, count // 3)
    merchant_nums = rng.integers(1_000_000, 1_000_000 + merchant_pool, size=count)
    customer_nums = rng.integers(1_000_000, 1_000_000 + customer_pool, size=count)

    # Ensure sender != recipient for every generated row.
    for idx in range(count):
        tx_t = types[idx]
        if tx_t == "PAYMENT":
            amt = float(np.clip(rng.lognormal(mean=4.8, sigma=1.1), 5.0, 25_000.0))
            bal_o = float(amt + rng.lognormal(mean=7.5, sigma=1.5))
            new_o = bal_o - amt
            bal_d = 0.0
            new_d = 0.0
            dest_id = f"M{merchant_nums[idx]}"
        elif tx_t == "CASH_IN":
            amt = float(np.clip(rng.lognormal(mean=6.8, sigma=1.3), 25.0, 350_000.0))
            bal_o = float(rng.lognormal(mean=7.6, sigma=1.6))
            new_o = bal_o + amt
            bal_d = float(amt + rng.lognormal(mean=8.0, sigma=1.5))
            new_d = bal_d - amt
            dest_id = f"C{customer_nums[idx]}"
        elif tx_t == "DEBIT":
            amt = float(np.clip(rng.lognormal(mean=5.1, sigma=1.1), 5.0, 15_000.0))
            bal_o = float(amt + rng.lognormal(mean=7.0, sigma=1.3))
            new_o = bal_o - amt
            bal_d = float(rng.lognormal(mean=8.0, sigma=1.4))
            new_d = bal_d + amt
            dest_id = f"C{customer_nums[idx]}"
        elif tx_t == "TRANSFER":
            amt = float(np.clip(rng.lognormal(mean=8.5, sigma=1.6), 20.0, 600_000.0))
            bal_o = float(amt + rng.lognormal(mean=8.2, sigma=1.7))
            # Hard negatives: ~6% legitimate full-balance transfers.
            if rng.random() < 0.06:
                bal_o = amt
                new_o = 0.0
            else:
                new_o = bal_o - amt
            bal_d = float(rng.lognormal(mean=8.5, sigma=1.8))
            # Hard negatives: ~4% settlement lag / zero-balance reporting quirk.
            if rng.random() < 0.04:
                lag_ratio = float(rng.uniform(0.0, 0.7))
                new_d = bal_d + amt * lag_ratio
            else:
                new_d = bal_d + amt
            dest_id = f"C{customer_nums[idx]}"
        else:  # CASH_OUT
            amt = float(np.clip(rng.lognormal(mean=7.4, sigma=1.4), 10.0, 400_000.0))
            bal_o = float(amt + rng.lognormal(mean=7.9, sigma=1.6))
            if rng.random() < 0.05:
                bal_o = amt
                new_o = 0.0
            else:
                new_o = bal_o - amt
            bal_d = float(rng.lognormal(mean=8.3, sigma=1.7))
            new_d = bal_d if rng.random() < 0.03 else bal_d + amt
            dest_id = f"C{customer_nums[idx]}"

        if dest_id == name_orig[idx]:
            dest_id = f"{dest_id}X"

        amounts[idx] = round(amt, 2)
        old_orig[idx] = round(bal_o, 2)
        new_orig[idx] = round(max(new_o, 0.0), 2)
        old_dest[idx] = round(bal_d, 2)
        new_dest[idx] = round(max(new_d, 0.0), 2)
        name_dest.append(dest_id)

    return pd.DataFrame(
        {
            "step": steps,
            "type": types,
            "amount": amounts,
            "nameOrig": name_orig,
            "oldbalanceOrg": old_orig,
            "newbalanceOrig": new_orig,
            "nameDest": name_dest,
            "oldbalanceDest": old_dest,
            "newbalanceDest": new_dest,
            TARGET_COLUMN: np.zeros(count, dtype=np.int64),
        }
    )


def _generate_fraud(
    rng: np.random.Generator, count: int, n_steps: int
) -> pd.DataFrame:
    """Generate realistic multi-pattern PaySim fraud (only TRANSFER and CASH_OUT)."""
    rows: list[dict[str, object]] = []
    idx = 0
    while idx < count:
        pattern = rng.choice(
            ["takeover_drain", "subtle_partial", "paired_cashout"],
            p=[0.45, 0.30, 0.25],
        )
        step = int(rng.integers(1, n_steps + 1))

        if pattern == "paired_cashout" and (count - idx) >= 2:
            # Transfer from victim -> mule, followed by cash-out from mule -> exit account.
            amt = round(float(np.clip(rng.lognormal(mean=10.6, sigma=1.1), 5_000.0, 800_000.0)), 2)
            victim = f"C{int(rng.integers(8_000_000, 9_999_999))}"
            mule = f"C{int(rng.integers(5_000_000, 6_999_999))}"
            exit_acc = f"C{int(rng.integers(7_000_000, 7_999_999))}"

            # Leg 1: TRANSFER (often leaves zero balance at mule)
            mule_zero = rng.random() < 0.60
            rows.append(
                {
                    "step": step,
                    "type": "TRANSFER",
                    "amount": amt,
                    "nameOrig": victim,
                    "oldbalanceOrg": amt,
                    "newbalanceOrig": 0.0,
                    "nameDest": mule,
                    "oldbalanceDest": 0.0,
                    "newbalanceDest": 0.0 if mule_zero else amt,
                    TARGET_COLUMN: 1,
                }
            )
            # Leg 2: CASH_OUT at same or next step
            exit_step = min(n_steps, step + int(rng.integers(0, 2)))
            exit_old = round(float(rng.uniform(0.0, 50_000.0)), 2)
            exit_new = 0.0 if rng.random() < 0.35 else round(exit_old + amt, 2)
            rows.append(
                {
                    "step": exit_step,
                    "type": "CASH_OUT",
                    "amount": amt,
                    "nameOrig": mule,
                    "oldbalanceOrg": amt,
                    "newbalanceOrig": 0.0,
                    "nameDest": exit_acc,
                    "oldbalanceDest": exit_old,
                    "newbalanceDest": exit_new,
                    TARGET_COLUMN: 1,
                }
            )
            idx += 2
        elif pattern == "takeover_drain":
            tx_t = str(rng.choice(["TRANSFER", "CASH_OUT"]))
            amt = round(float(np.clip(rng.lognormal(mean=10.2, sigma=1.2), 2_000.0, 750_000.0)), 2)
            bal_d = (
                0.0
                if rng.random() < 0.65
                else round(float(rng.lognormal(mean=7.5, sigma=1.5)), 2)
            )
            # Realistic overlap: ~35% of fraud credits dest cleanly without zero-balance clue.
            if rng.random() < 0.35:
                new_d = round(bal_d + amt, 2)
            elif rng.random() < 0.7:
                new_d = 0.0
            else:
                new_d = round(bal_d + amt * float(rng.uniform(0.0, 0.5)), 2)
            orig_id = f"C{int(rng.integers(8_000_000, 9_999_999))}"
            dest_id = f"C{int(rng.integers(5_000_000, 7_999_999))}"
            rows.append(
                {
                    "step": step,
                    "type": tx_t,
                    "amount": amt,
                    "nameOrig": orig_id,
                    "oldbalanceOrg": amt,
                    "newbalanceOrig": 0.0,
                    "nameDest": dest_id,
                    "oldbalanceDest": bal_d,
                    "newbalanceDest": new_d,
                    TARGET_COLUMN: 1,
                }
            )
            idx += 1
        else:
            # Subtle partial drain overlapping with normal customer behavior.
            tx_t = str(rng.choice(["TRANSFER", "CASH_OUT"], p=[0.6, 0.4]))
            bal_o = round(float(np.clip(rng.lognormal(mean=9.8, sigma=1.3), 1_500.0, 500_000.0)), 2)
            drain_frac = float(rng.uniform(0.55, 0.99))
            amt = round(bal_o * drain_frac, 2)
            new_o = round(max(bal_o - amt, 0.0), 2)
            bal_d = round(float(rng.lognormal(mean=7.8, sigma=1.6)), 2)
            new_d = round(bal_d + amt, 2) if rng.random() < 0.55 else 0.0
            orig_id = f"C{int(rng.integers(8_000_000, 9_999_999))}"
            dest_id = f"C{int(rng.integers(5_000_000, 7_999_999))}"
            rows.append(
                {
                    "step": step,
                    "type": tx_t,
                    "amount": amt,
                    "nameOrig": orig_id,
                    "oldbalanceOrg": bal_o,
                    "newbalanceOrig": new_o,
                    "nameDest": dest_id,
                    "oldbalanceDest": bal_d,
                    "newbalanceDest": new_d,
                    TARGET_COLUMN: 1,
                }
            )
            idx += 1

    return pd.DataFrame(rows)


def generate_paysim_dataset(config: PaySimGeneratorConfig | None = None) -> pd.DataFrame:
    """Generate a reproducible PaySim-compatible synthetic DataFrame sorted by `step`."""
    cfg = config or PaySimGeneratorConfig()
    if cfg.n_samples < 100:
        raise ValueError("n_samples must be at least 100.")
    if cfg.n_steps < 5:
        raise ValueError("n_steps must be at least 5.")
    if not (0.0 < cfg.fraud_rate < 0.5):
        raise ValueError("fraud_rate must be strictly between 0.0 and 0.5.")

    rng = np.random.default_rng(cfg.seed)
    n_fraud = max(10, int(round(cfg.n_samples * cfg.fraud_rate)))
    n_legit = cfg.n_samples - n_fraud

    legit_df = _generate_legitimate(rng, n_legit, cfg.n_steps)
    fraud_df = _generate_fraud(rng, n_fraud, cfg.n_steps)

    combined = pd.concat([legit_df, fraud_df], ignore_index=True)
    # Match PaySim's built-in legacy rule flag for baseline benchmarking.
    combined[LEGACY_FLAG_COLUMN] = (
        (combined["type"] == "TRANSFER") & (combined["amount"] > 200_000.0)
    ).astype(np.int64)

    # Sort chronologically by step with deterministic tie-breaking shuffle.
    combined["_tie"] = rng.random(len(combined))
    combined = combined.sort_values(["step", "_tie"]).drop(columns=["_tie"]).reset_index(drop=True)
    return combined


def save_dataset_csv(df: pd.DataFrame, output_path: str | Path) -> Path:
    """Persist a generated dataset to CSV, creating parent directories if missing."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path

"""Transaction feature engineering shared identically across training and inference."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime

import numpy as np
import pandas as pd

from fraud_system.db.models import Transaction, TransactionType

TARGET_COLUMN = "isFraud"
LEGACY_FLAG_COLUMN = "isFlaggedFraud"

RAW_REQUIRED_COLUMNS: tuple[str, ...] = (
    "step",
    "type",
    "amount",
    "nameOrig",
    "oldbalanceOrg",
    "newbalanceOrig",
    "nameDest",
    "oldbalanceDest",
    "newbalanceDest",
)

NUMERIC_FEATURES: tuple[str, ...] = (
    "amount",
    "log_amount",
    "old_balance_orig",
    "new_balance_orig",
    "old_balance_dest",
    "new_balance_dest",
    "balance_delta_orig",
    "balance_delta_dest",
    "balance_error_orig",
    "balance_error_dest",
    "abs_balance_error_orig",
    "abs_balance_error_dest",
    "amount_to_orig_balance_ratio",
    "hour_of_day",
    "day_index",
)

BINARY_FEATURES: tuple[str, ...] = (
    "is_night_tx",
    "is_dest_merchant",
    "is_orig_drained",
    "is_dest_zero_balance_anomaly",
    "is_insufficient_orig_balance",
    "orig_balance_missing",
    "dest_balance_missing",
)

CATEGORICAL_FEATURES: tuple[str, ...] = ("type",)

KNOWN_TX_TYPES: tuple[str, ...] = tuple(member.value for member in TransactionType)

ALL_MODEL_FEATURES: tuple[str, ...] = (
    *NUMERIC_FEATURES,
    *BINARY_FEATURES,
    *CATEGORICAL_FEATURES,
)


def _derive_step_from_timestamp(timestamp: datetime) -> int:
    """Fallback PaySim-like hour index when an ingested transaction omits `step`."""
    utc_ts = (
        timestamp.replace(tzinfo=UTC) if timestamp.tzinfo is None else timestamp.astimezone(UTC)
    )
    return max(1, int(utc_ts.hour) + 1)


def transactions_to_raw_dataframe(transactions: Sequence[Transaction]) -> pd.DataFrame:
    """Convert ORM `Transaction` records into the canonical PaySim raw DataFrame schema."""
    rows = [
        {
            "step": tx.step if tx.step is not None else _derive_step_from_timestamp(tx.timestamp),
            "type": tx.tx_type,
            "amount": float(tx.amount),
            "nameOrig": tx.name_orig,
            "oldbalanceOrg": float(tx.old_balance_orig)
            if tx.old_balance_orig is not None
            else np.nan,
            "newbalanceOrig": float(tx.new_balance_orig)
            if tx.new_balance_orig is not None
            else np.nan,
            "nameDest": tx.name_dest,
            "oldbalanceDest": float(tx.old_balance_dest)
            if tx.old_balance_dest is not None
            else np.nan,
            "newbalanceDest": float(tx.new_balance_dest)
            if tx.new_balance_dest is not None
            else np.nan,
        }
        for tx in transactions
    ]
    if not rows:
        return pd.DataFrame(columns=list(RAW_REQUIRED_COLUMNS))
    return pd.DataFrame(rows, columns=list(RAW_REQUIRED_COLUMNS))


def validate_raw_dataframe(df: pd.DataFrame) -> None:
    """Verify required PaySim-compatible raw columns are present."""
    missing = [col for col in RAW_REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required transaction columns: {missing}")


def engineer_features(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Compute leak-free, PaySim-aware features for training and inference.

    Accounting polarity matches `fraud_system.db.analysis.analyze_balance_integrity`:
    - `CASH_IN` credits `nameOrig` and debits `nameDest`.
    - All other types debit `nameOrig` and credit `nameDest`.
    - Merchant recipients (`M...`) omit balance reporting in PaySim, so destination
      balance errors and zero-balance anomalies are zeroed to avoid false positives.
    """
    validate_raw_dataframe(raw_df)
    if raw_df.empty:
        return pd.DataFrame(columns=list(ALL_MODEL_FEATURES))

    tx_type = raw_df["type"].astype(str).str.strip().str.upper()
    is_cash_in = (tx_type == TransactionType.CASH_IN.value).to_numpy()
    is_dest_merchant = raw_df["nameDest"].astype(str).str.upper().str.startswith("M").to_numpy()

    step = pd.to_numeric(raw_df["step"], errors="coerce").fillna(1).astype(np.int64)
    amount = pd.to_numeric(raw_df["amount"], errors="coerce").fillna(0.0).astype(np.float64)
    amount = np.maximum(amount, 0.0)

    old_orig_raw = pd.to_numeric(raw_df["oldbalanceOrg"], errors="coerce").astype(np.float64)
    new_orig_raw = pd.to_numeric(raw_df["newbalanceOrig"], errors="coerce").astype(np.float64)
    old_dest_raw = pd.to_numeric(raw_df["oldbalanceDest"], errors="coerce").astype(np.float64)
    new_dest_raw = pd.to_numeric(raw_df["newbalanceDest"], errors="coerce").astype(np.float64)

    orig_missing = (old_orig_raw.isna() | new_orig_raw.isna()).to_numpy()
    dest_missing = ((old_dest_raw.isna() | new_dest_raw.isna()) & ~is_dest_merchant).to_numpy()

    old_orig = old_orig_raw.fillna(0.0).to_numpy()
    new_orig = new_orig_raw.fillna(0.0).to_numpy()
    old_dest = old_dest_raw.fillna(0.0).to_numpy()
    new_dest = new_dest_raw.fillna(0.0).to_numpy()
    amount_np = amount.to_numpy()

    balance_delta_orig = new_orig - old_orig
    balance_delta_dest = new_dest - old_dest

    expected_orig = np.where(is_cash_in, old_orig + amount_np, old_orig - amount_np)
    balance_error_orig = np.where(orig_missing, 0.0, new_orig - expected_orig)

    expected_dest = np.where(is_cash_in, old_dest - amount_np, old_dest + amount_np)
    skip_dest = is_dest_merchant | dest_missing
    balance_error_dest = np.where(skip_dest, 0.0, new_dest - expected_dest)

    hour_of_day = (step % 24).to_numpy().astype(np.float64)
    day_index = (step // 24).to_numpy().astype(np.float64)
    is_night_tx = ((hour_of_day < 6) | (hour_of_day >= 22)).astype(np.float64)

    is_orig_drained = (~orig_missing & ~is_cash_in & (old_orig > 0.0) & (new_orig == 0.0)).astype(
        np.float64
    )
    is_dest_zero_anomaly = (
        ~skip_dest
        & ~is_cash_in
        & (amount_np > 0.0)
        & (old_dest == 0.0)
        & (new_dest == 0.0)
    ).astype(np.float64)
    is_insufficient_orig = (~orig_missing & ~is_cash_in & (amount_np > old_orig)).astype(np.float64)

    ratio = np.where(orig_missing, 0.0, amount_np / (np.maximum(old_orig, 0.0) + 1.0))
    ratio = np.clip(ratio, 0.0, 100.0)

    features = pd.DataFrame(
        {
            "amount": amount_np,
            "log_amount": np.log1p(amount_np),
            "old_balance_orig": old_orig,
            "new_balance_orig": new_orig,
            "old_balance_dest": old_dest,
            "new_balance_dest": new_dest,
            "balance_delta_orig": balance_delta_orig,
            "balance_delta_dest": balance_delta_dest,
            "balance_error_orig": balance_error_orig,
            "balance_error_dest": balance_error_dest,
            "abs_balance_error_orig": np.abs(balance_error_orig),
            "abs_balance_error_dest": np.abs(balance_error_dest),
            "amount_to_orig_balance_ratio": ratio,
            "hour_of_day": hour_of_day,
            "day_index": day_index,
            "is_night_tx": is_night_tx,
            "is_dest_merchant": is_dest_merchant.astype(np.float64),
            "is_orig_drained": is_orig_drained,
            "is_dest_zero_balance_anomaly": is_dest_zero_anomaly,
            "is_insufficient_orig_balance": is_insufficient_orig,
            "orig_balance_missing": orig_missing.astype(np.float64),
            "dest_balance_missing": dest_missing.astype(np.float64),
            "type": tx_type.to_numpy(),
        },
        index=raw_df.index,
    )
    return features[list(ALL_MODEL_FEATURES)]

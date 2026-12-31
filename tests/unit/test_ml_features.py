"""Unit tests for shared PaySim-aware feature engineering."""

from datetime import UTC, datetime
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from fraud_system.db.models import Transaction, TransactionType
from fraud_system.ml.features import (
    ALL_MODEL_FEATURES,
    engineer_features,
    transactions_to_raw_dataframe,
)


def _orm_tx(
    *,
    tx_type: TransactionType = TransactionType.TRANSFER,
    amount: str = "1000.00",
    name_orig: str = "C1000001",
    old_orig: str | None = "5000.00",
    new_orig: str | None = "4000.00",
    name_dest: str = "C2000001",
    old_dest: str | None = "200.00",
    new_dest: str | None = "1200.00",
    step: int | None = 25,
) -> Transaction:
    return Transaction(
        id="tx-ml-1",
        external_tx_id="ML-FEAT-1",
        tx_type=tx_type.value,
        amount=Decimal(amount),
        currency="USD",
        name_orig=name_orig,
        old_balance_orig=Decimal(old_orig) if old_orig is not None else None,
        new_balance_orig=Decimal(new_orig) if new_orig is not None else None,
        name_dest=name_dest,
        old_balance_dest=Decimal(old_dest) if old_dest is not None else None,
        new_balance_dest=Decimal(new_dest) if new_dest is not None else None,
        step=step,
        timestamp=datetime(2026, 12, 20, 2, 0, tzinfo=UTC),
    )


def test_orm_to_raw_dataframe_parity_with_csv_features() -> None:
    tx = _orm_tx()
    raw_from_orm = transactions_to_raw_dataframe([tx])
    raw_from_csv = pd.DataFrame(
        [
            {
                "step": 25,
                "type": "TRANSFER",
                "amount": 1000.0,
                "nameOrig": "C1000001",
                "oldbalanceOrg": 5000.0,
                "newbalanceOrig": 4000.0,
                "nameDest": "C2000001",
                "oldbalanceDest": 200.0,
                "newbalanceDest": 1200.0,
            }
        ]
    )

    f_orm = engineer_features(raw_from_orm)
    f_csv = engineer_features(raw_from_csv)
    assert list(f_orm.columns) == list(ALL_MODEL_FEATURES)
    pd.testing.assert_frame_equal(f_orm, f_csv)
    assert f_orm.loc[0, "hour_of_day"] == 1.0
    assert f_orm.loc[0, "day_index"] == 1.0
    assert f_orm.loc[0, "is_night_tx"] == 1.0
    assert f_orm.loc[0, "balance_error_orig"] == 0.0
    assert f_orm.loc[0, "balance_error_dest"] == 0.0


def test_cash_in_polarity_and_merchant_dest_handling() -> None:
    cash_in = _orm_tx(
        tx_type=TransactionType.CASH_IN,
        amount="300.00",
        old_orig="100.00",
        new_orig="400.00",
        old_dest="1000.00",
        new_dest="700.00",
    )
    merchant = _orm_tx(
        tx_type=TransactionType.PAYMENT,
        amount="120.00",
        old_orig="500.00",
        new_orig="380.00",
        name_dest="M9001002",
        old_dest="0.00",
        new_dest="0.00",
        step=14,
    )
    features = engineer_features(transactions_to_raw_dataframe([cash_in, merchant]))

    # CASH_IN accounting is exact (zero error on both sides).
    assert features.loc[0, "balance_error_orig"] == 0.0
    assert features.loc[0, "balance_error_dest"] == 0.0
    assert features.loc[0, "is_orig_drained"] == 0.0

    # Merchant payment skips dest balance error & zero-balance anomaly.
    assert features.loc[1, "is_dest_merchant"] == 1.0
    assert features.loc[1, "balance_error_dest"] == 0.0
    assert features.loc[1, "is_dest_zero_balance_anomaly"] == 0.0
    assert features.loc[1, "is_night_tx"] == 0.0


def test_drain_zero_dest_and_missing_balances_flagged() -> None:
    fraud_like = _orm_tx(
        amount="5000.00",
        old_orig="5000.00",
        new_orig="0.00",
        old_dest="0.00",
        new_dest="0.00",
    )
    missing_bal = _orm_tx(
        old_orig=None,
        new_orig=None,
        old_dest=None,
        new_dest=None,
        step=None,  # derived from timestamp hour (2 -> 3)
    )
    features = engineer_features(transactions_to_raw_dataframe([fraud_like, missing_bal]))

    assert features.loc[0, "is_orig_drained"] == 1.0
    assert features.loc[0, "is_dest_zero_balance_anomaly"] == 1.0
    assert features.loc[0, "balance_error_dest"] == -5000.0

    assert features.loc[1, "orig_balance_missing"] == 1.0
    assert features.loc[1, "dest_balance_missing"] == 1.0
    assert features.loc[1, "balance_error_orig"] == 0.0
    assert not np.isnan(features.to_numpy(dtype=object)[:, :-1].astype(float)).any()


def test_missing_required_columns_and_empty_input() -> None:
    with pytest.raises(ValueError, match="Missing required"):
        engineer_features(pd.DataFrame({"amount": [10.0]}))

    empty = engineer_features(transactions_to_raw_dataframe([]))
    assert empty.empty
    assert list(empty.columns) == list(ALL_MODEL_FEATURES)

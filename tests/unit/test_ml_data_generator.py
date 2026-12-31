"""Unit tests for the reproducible synthetic PaySim-compatible data generator."""

import pandas as pd
import pytest

from fraud_system.ml.data_generator import PaySimGeneratorConfig, generate_paysim_dataset
from fraud_system.ml.features import LEGACY_FLAG_COLUMN, RAW_REQUIRED_COLUMNS, TARGET_COLUMN


def test_generator_is_reproducible_with_fixed_seed() -> None:
    cfg = PaySimGeneratorConfig(n_samples=600, n_steps=60, fraud_rate=0.05, seed=123)
    df1 = generate_paysim_dataset(cfg)
    df2 = generate_paysim_dataset(cfg)
    pd.testing.assert_frame_equal(df1, df2)

    df_other = generate_paysim_dataset(
        PaySimGeneratorConfig(n_samples=600, n_steps=60, fraud_rate=0.05, seed=456)
    )
    assert not df1["amount"].equals(df_other["amount"])


def test_generator_respects_paysim_schema_and_invariants() -> None:
    df = generate_paysim_dataset(
        PaySimGeneratorConfig(n_samples=1200, n_steps=120, fraud_rate=0.05, seed=7)
    )
    expected_cols = {*RAW_REQUIRED_COLUMNS, TARGET_COLUMN, LEGACY_FLAG_COLUMN}
    assert expected_cols.issubset(set(df.columns))
    assert len(df) == 1200
    assert df["step"].is_monotonic_increasing
    assert (df["amount"] > 0).all()
    assert (df["nameOrig"] != df["nameDest"]).all()
    assert (df["oldbalanceOrg"] >= 0).all()
    assert (df["newbalanceOrig"] >= 0).all()
    assert (df["oldbalanceDest"] >= 0).all()
    assert (df["newbalanceDest"] >= 0).all()

    fraud_types = set(df.loc[df[TARGET_COLUMN] == 1, "type"].unique())
    assert fraud_types.issubset({"TRANSFER", "CASH_OUT"})
    assert int(df[TARGET_COLUMN].sum()) == 60


def test_generator_rejects_invalid_configs() -> None:
    with pytest.raises(ValueError, match="n_samples"):
        generate_paysim_dataset(PaySimGeneratorConfig(n_samples=10))
    with pytest.raises(ValueError, match="n_steps"):
        generate_paysim_dataset(PaySimGeneratorConfig(n_steps=2))
    with pytest.raises(ValueError, match="fraud_rate"):
        generate_paysim_dataset(PaySimGeneratorConfig(fraud_rate=0.8))

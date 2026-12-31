"""Integration tests for the repeatable, non-destructive scripts/run_demo.py workflow."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from fraud_system.core.exceptions import ModelNotLoadedError
from fraud_system.ml.data_generator import PaySimGeneratorConfig, generate_paysim_dataset
from fraud_system.ml.train import TrainingConfig, train_fraud_pipeline

DEMO_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "run_demo.py"


def _load_run_demo():
    spec = importlib.util.spec_from_file_location("run_demo", DEMO_SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.run_demo


def test_run_demo_clean_db_and_idempotent_rerun(tmp_path: Path) -> None:
    run_demo = _load_run_demo()
    model_dir = tmp_path / "demo_models"
    df = generate_paysim_dataset(
        PaySimGeneratorConfig(n_samples=1500, n_steps=90, fraud_rate=0.04, seed=42)
    )
    train_fraud_pipeline(
        df, TrainingConfig(output_dir=str(model_dir), model_version="demo-test-v1", random_state=42)
    )

    db_url = f"sqlite:///{tmp_path / 'clean_demo.db'}"
    reports_dir = tmp_path / "demo_reports"

    first = run_demo(database_url=db_url, model_dir=model_dir, reports_dir=reports_dir)
    assert first["seeding"] == {"inserted": 10, "skipped": 0}
    assert first["risk_scoring"]["new"] == 10
    assert first["risk_scoring"]["reused"] == 0
    assert first["investigations"]["new"] >= 2
    assert first["analytics"]["transactions"]["total_transactions"] == 10
    assert first["analytics"]["investigations"]["confirmed_fraud_cases"] == 0
    assert len(first["reports_written"]) >= 4
    assert all(Path(p).exists() for p in first["reports_written"])

    # Repeat run must NOT duplicate transactions, assessments, or investigation cases.
    second = run_demo(database_url=db_url, model_dir=model_dir, reports_dir=reports_dir)
    assert second["seeding"] == {"inserted": 0, "skipped": 10}
    assert second["risk_scoring"]["new"] == 0
    assert second["risk_scoring"]["reused"] == 10
    assert second["investigations"]["new"] == 0
    assert second["investigations"]["reused"] == first["investigations"]["total"]


def test_run_demo_fails_cleanly_when_models_missing_without_auto_train(tmp_path: Path) -> None:
    run_demo = _load_run_demo()
    with pytest.raises(ModelNotLoadedError):
        run_demo(
            database_url=f"sqlite:///{tmp_path / 'nomod.db'}",
            model_dir=tmp_path / "missing_models",
            reports_dir=tmp_path / "reports",
            auto_train=False,
        )

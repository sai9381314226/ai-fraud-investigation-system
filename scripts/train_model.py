"""CLI script to train, benchmark, and persist the PaySim ML fraud detection pipeline."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import pandas as pd

from fraud_system.core.config import get_settings
from fraud_system.core.logging import configure_logging
from fraud_system.ml.data_generator import (
    PaySimGeneratorConfig,
    generate_paysim_dataset,
    save_dataset_csv,
)
from fraud_system.ml.train import TrainingConfig, train_fraud_pipeline

logger = logging.getLogger("train_model")


def parse_args() -> argparse.Namespace:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Train PaySim ML fraud detection models.")
    parser.add_argument(
        "--data-path",
        type=Path,
        default=None,
        help="Path to an existing PaySim CSV (uses synthetic generator if omitted).",
    )
    parser.add_argument(
        "--save-generated",
        type=Path,
        default=Path("data/raw/paysim_synthetic.csv"),
        help="Where to cache generated synthetic CSV when --data-path is omitted.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(settings.model_dir),
        help="Directory for persisted model artifacts and metrics.",
    )
    parser.add_argument("--samples", type=int, default=30_000, help="Synthetic sample count.")
    parser.add_argument("--steps", type=int, default=720, help="Synthetic step horizon.")
    parser.add_argument("--fraud-rate", type=float, default=0.015, help="Synthetic fraud rate.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--model-version", type=str, default="paysim-ml-v1", help="Model version.")
    return parser.parse_args()


def main() -> int:
    configure_logging(log_level="INFO", log_format="console")
    args = parse_args()

    if args.data_path is not None:
        if not args.data_path.exists():
            raise FileNotFoundError(f"Training CSV not found: {args.data_path}")
        raw_df = pd.read_csv(args.data_path)
        description = f"csv:{args.data_path}"
        logger.info("Loaded %d rows from %s", len(raw_df), args.data_path)
    else:
        gen_cfg = PaySimGeneratorConfig(
            n_samples=args.samples,
            n_steps=args.steps,
            fraud_rate=args.fraud_rate,
            seed=args.seed,
        )
        raw_df = generate_paysim_dataset(gen_cfg)
        save_dataset_csv(raw_df, args.save_generated)
        description = (
            f"synthetic_paysim(n={gen_cfg.n_samples}, steps={gen_cfg.n_steps}, "
            f"fraud_rate={gen_cfg.fraud_rate}, seed={gen_cfg.seed})"
        )
        logger.info("Generated synthetic dataset -> %s", args.save_generated)

    train_cfg = TrainingConfig(
        output_dir=str(args.output_dir),
        model_version=args.model_version,
        random_state=args.seed,
    )
    result = train_fraud_pipeline(raw_df, train_cfg, dataset_description=description)

    summary = {
        "selected_model": result.selected_model,
        "classifier_threshold": result.classifier_threshold,
        "anomaly_threshold": result.anomaly_threshold,
        "output_dir": str(result.output_dir),
        "test_metrics_selected": result.metrics["classifiers"][result.selected_model]["test_tuned"],
        "isolation_forest_test": result.metrics["isolation_forest"]["test_tuned"],
        "legacy_rule_baseline_test": result.metrics["legacy_rule_baseline_test"],
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

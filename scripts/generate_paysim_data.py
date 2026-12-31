"""CLI script to generate a reproducible PaySim-compatible synthetic CSV dataset."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from fraud_system.core.logging import configure_logging
from fraud_system.ml.data_generator import (
    PaySimGeneratorConfig,
    generate_paysim_dataset,
    save_dataset_csv,
)

logger = logging.getLogger("generate_paysim_data")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate synthetic PaySim-compatible fraud data.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/raw/paysim_synthetic.csv"),
        help="Destination CSV path.",
    )
    parser.add_argument("--samples", type=int, default=30_000, help="Number of transactions.")
    parser.add_argument("--steps", type=int, default=720, help="Simulation horizon in hours.")
    parser.add_argument("--fraud-rate", type=float, default=0.015, help="Fraction of fraud rows.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    return parser.parse_args()


def main() -> int:
    configure_logging(log_level="INFO", log_format="console")
    args = parse_args()
    cfg = PaySimGeneratorConfig(
        n_samples=args.samples,
        n_steps=args.steps,
        fraud_rate=args.fraud_rate,
        seed=args.seed,
    )
    df = generate_paysim_dataset(cfg)
    output_path = save_dataset_csv(df, args.output)
    fraud_count = int(df["isFraud"].sum())
    logger.info(
        "Generated %d transactions (%d fraud, %.2f%%) -> %s",
        len(df),
        fraud_count,
        100.0 * fraud_count / len(df),
        output_path,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

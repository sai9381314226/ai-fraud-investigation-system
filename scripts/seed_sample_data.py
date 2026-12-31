"""Idempotently load sample transactions from JSON into the SQLite database."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

from fraud_system.api.schemas import TransactionCreate
from fraud_system.core.config import get_settings
from fraud_system.core.exceptions import DuplicateTransactionError
from fraud_system.core.logging import configure_logging
from fraud_system.db.repositories import TransactionRepository
from fraud_system.db.session import create_db_engine, create_session_factory, init_db
from fraud_system.services.transaction_service import TransactionService

logger = logging.getLogger("seed_sample_data")

DEFAULT_SAMPLE_PATH = (
    Path(__file__).resolve().parent.parent / "data" / "sample" / "sample_transactions.json"
)


def seed_transactions(sample_path: Path = DEFAULT_SAMPLE_PATH) -> tuple[int, int]:
    """Insert sample transactions into the configured database, skipping duplicates."""
    settings = get_settings()
    configure_logging(log_level=settings.log_level, log_format="console")

    if not sample_path.exists():
        raise FileNotFoundError(f"Sample data file not found: {sample_path}")

    raw_records = json.loads(sample_path.read_text(encoding="utf-8"))
    if not isinstance(raw_records, list):
        raise ValueError("Sample data JSON must contain a list of transaction objects.")

    engine = create_db_engine(settings.database_url)
    init_db(engine)
    session_factory = create_session_factory(engine)

    inserted = 0
    skipped = 0

    with session_factory() as session:
        service = TransactionService(TransactionRepository(session))
        for raw in raw_records:
            payload = TransactionCreate.model_validate(raw)
            try:
                service.ingest_transaction(payload)
                inserted += 1
            except DuplicateTransactionError:
                skipped += 1

    engine.dispose()
    logger.info("Seeding complete: inserted=%d skipped=%d", inserted, skipped)
    return inserted, skipped


def main() -> int:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_SAMPLE_PATH
    seed_transactions(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

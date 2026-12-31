"""Shared pytest fixtures for unit and integration tests."""

from __future__ import annotations

from collections.abc import Generator
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine, create_engine, event
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from fraud_system.api.main import create_app
from fraud_system.core.config import Settings
from fraud_system.db.base import Base
from fraud_system.db.session import init_db


@pytest.fixture()
def db_engine() -> Generator[Engine, None, None]:
    """Isolated in-memory SQLite engine shared across connections via StaticPool."""
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
        future=True,
    )

    @event.listens_for(engine, "connect")
    def _enable_fk(dbapi_connection: Any, _connection_record: Any) -> None:
        cursor = dbapi_connection.cursor()
        try:
            cursor.execute("PRAGMA foreign_keys=ON;")
        finally:
            cursor.close()

    init_db(engine)
    try:
        yield engine
    finally:
        Base.metadata.drop_all(bind=engine)
        engine.dispose()


@pytest.fixture()
def db_session(db_engine: Engine) -> Generator[Session, None, None]:
    """Scoped SQLAlchemy session bound to the isolated test engine."""
    factory = sessionmaker(
        bind=db_engine, autoflush=False, autocommit=False, expire_on_commit=False
    )
    with factory() as session:
        yield session


@pytest.fixture()
def test_client(tmp_path) -> Generator[TestClient, None, None]:
    """FastAPI TestClient configured against an isolated temporary SQLite database file."""
    db_file = tmp_path / "test_fraud.db"
    settings = Settings(
        environment="test",
        database_url=f"sqlite:///{db_file}",
        log_level="INFO",
        log_format="json",
    )
    app = create_app(settings_override=settings)
    with TestClient(app) as client:
        yield client


@pytest.fixture()
def sample_tx_payload() -> dict[str, Any]:
    """Valid PaySim-aligned transaction payload with a timestamp safely in the past."""
    ts = (datetime.now(UTC) - timedelta(hours=2)).replace(microsecond=0).isoformat()
    return {
        "external_tx_id": "TEST-TX-1001",
        "tx_type": "TRANSFER",
        "amount": "1250.50",
        "currency": "USD",
        "name_orig": "C1231006815",
        "old_balance_orig": "5000.00",
        "new_balance_orig": "3749.50",
        "name_dest": "C8899001122",
        "old_balance_dest": "200.00",
        "new_balance_dest": "1450.50",
        "step": 1,
        "timestamp": ts,
        "description": "Test wire transfer",
    }

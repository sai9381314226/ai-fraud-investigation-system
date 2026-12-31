"""FastAPI application factory and entrypoint."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import APIRouter, FastAPI

from fraud_system.api.error_handlers import register_exception_handlers
from fraud_system.api.middleware import RequestContextMiddleware
from fraud_system.api.routes import (
    accounts,
    analytics,
    audit,
    dashboard,
    health,
    investigations,
    risk,
    transactions,
)
from fraud_system.core.config import Settings, get_settings
from fraud_system.core.exceptions import ModelNotLoadedError
from fraud_system.core.logging import configure_logging
from fraud_system.db.session import create_db_engine, create_session_factory, init_db
from fraud_system.ml.predictor import FraudModelPredictor

logger = logging.getLogger(__name__)

OPENAPI_TAGS = [
    {"name": "Dashboard", "description": "Interactive visual web dashboard UI."},
    {"name": "Health", "description": "Service liveness, DB connectivity, and ML load probes."},
    {"name": "Transactions", "description": "Validated single and atomic batch ingestion."},
    {
        "name": "Accounts",
        "description": "Account history, summaries, velocity, burst, and balance integrity.",
    },
    {"name": "Risk Scoring", "description": "Hybrid ML + anomaly + SQL rule scoring."},
    {
        "name": "Investigations",
        "description": "Autonomous read-only forensic investigations, reports, and review.",
    },
    {
        "name": "Analytics",
        "description": "Operations KPIs distinguishing assessed risk from confirmed fraud.",
    },
    {
        "name": "Audit Logs",
        "description": "Read-only query access to the immutable append-only audit trail.",
    },
]


def create_app(settings_override: Settings | None = None) -> FastAPI:
    """Create and configure a FastAPI instance (supports isolated test overrides)."""
    settings = settings_override or get_settings()
    configure_logging(log_level=settings.log_level, log_format=settings.log_format)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        engine = create_db_engine(settings.database_url, echo=settings.debug)
        init_db(engine)
        app.state.settings = settings
        app.state.engine = engine
        app.state.session_factory = create_session_factory(engine)

        predictor = FraudModelPredictor(model_dir=settings.model_dir)
        try:
            predictor.load()
        except ModelNotLoadedError as exc:
            logger.warning(
                "Starting API without loaded ML artifacts",
                extra={"model_dir": settings.model_dir, "reason": exc.message},
            )
        app.state.model_predictor = predictor

        logger.info(
            "Application started",
            extra={
                "app_name": settings.app_name,
                "version": settings.app_version,
                "environment": settings.environment,
                "api_prefix": settings.api_v1_prefix,
                "model_loaded": predictor.is_loaded,
            },
        )
        try:
            yield
        finally:
            engine.dispose()
            logger.info("Application shut down cleanly")

    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=(
            "REST API for financial transaction ingestion, ML + SQL Hybrid Risk Scoring, "
            "autonomous read-only AI Fraud Investigations, operations KPIs, and audit logs."
        ),
        openapi_tags=OPENAPI_TAGS,
        lifespan=lifespan,
    )

    app.add_middleware(RequestContextMiddleware)
    register_exception_handlers(app)

    app.include_router(dashboard.router)

    api_v1_router = APIRouter(prefix=settings.api_v1_prefix)
    api_v1_router.include_router(health.router)
    api_v1_router.include_router(transactions.router)
    api_v1_router.include_router(accounts.router)
    api_v1_router.include_router(risk.router)
    api_v1_router.include_router(investigations.router)
    api_v1_router.include_router(analytics.router)
    api_v1_router.include_router(audit.router)
    app.include_router(api_v1_router)

    @app.get("/", tags=["Root"], include_in_schema=False)
    def root() -> dict[str, str]:
        return {
            "service": settings.app_name,
            "version": settings.app_version,
            "dashboard": "/dashboard",
            "docs": "/docs",
            "health": f"{settings.api_v1_prefix}/health",
        }

    return app


app = create_app()

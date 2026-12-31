"""Health and readiness probe endpoint."""

from datetime import UTC, datetime

from fastapi import APIRouter, Depends, Request, Response, status
from sqlalchemy.orm import Session

from fraud_system.api.dependencies import get_db_session
from fraud_system.api.schemas import HealthResponse
from fraud_system.core.config import Settings, get_settings
from fraud_system.db.session import check_db_health

router = APIRouter(tags=["Health"])


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Check service and database health",
)
def health_check(
    request: Request,
    response: Response,
    session: Session = Depends(get_db_session),
    settings: Settings = Depends(get_settings),
) -> HealthResponse:
    """Verify API responsiveness, SQL connectivity, and ML model availability."""
    db_ok = check_db_health(session)
    if not db_ok:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    predictor = getattr(request.app.state, "model_predictor", None)
    model_status = "loaded" if (predictor is not None and predictor.is_loaded) else "unavailable"
    return HealthResponse(
        status="ok" if db_ok else "degraded",
        app_name=settings.app_name,
        version=settings.app_version,
        environment=settings.environment,
        database="connected" if db_ok else "unreachable",
        model_status=model_status,
        timestamp=datetime.now(UTC),
    )

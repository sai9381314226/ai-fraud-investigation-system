"""Serves the built-in interactive visual fraud investigation dashboard."""

from pathlib import Path

from fastapi import APIRouter
from fastapi.responses import HTMLResponse

router = APIRouter(tags=["Dashboard"])

_DASHBOARD_PATH = Path(__file__).resolve().parent.parent / "static" / "dashboard.html"


@router.get(
    "/dashboard",
    response_class=HTMLResponse,
    summary="Open the interactive AI Fraud Investigation Dashboard UI",
    include_in_schema=True,
)
def serve_dashboard() -> HTMLResponse:
    """Return the self-contained visual dashboard wired to live /api/v1 endpoints."""
    return HTMLResponse(content=_DASHBOARD_PATH.read_text(encoding="utf-8"))

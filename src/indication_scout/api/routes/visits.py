"""Visit-report routes: log what the browser reports about a page visit and which report view it has open."""

import logging

from fastapi import APIRouter, Response

from indication_scout.api.schemas.visits import ViewReport, VisitReport

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["visits"])


@router.post("/visits", status_code=204)
async def report_visit(report: VisitReport) -> Response:
    """Log one visit report; returns 204 with no body."""
    logger.info(
        "Visit report",
        extra={"event_name": "http.visit_report", "visit_report": report.model_dump()},
    )
    return Response(status_code=204)


@router.post("/views", status_code=204)
async def report_view(report: ViewReport) -> Response:
    """Log one report-view report; returns 204 with no body."""
    logger.info(
        "View report",
        extra={"event_name": "http.view_report", "view_report": report.model_dump()},
    )
    return Response(status_code=204)

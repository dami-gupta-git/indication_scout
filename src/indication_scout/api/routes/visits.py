"""Visit-report route: logs what the browser reports about a page visit."""

import logging

from fastapi import APIRouter, Response

from indication_scout.api.schemas.visits import VisitReport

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

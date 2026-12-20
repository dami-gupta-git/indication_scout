"""App-config route: tells the UI whether it is running as the demo."""

from fastapi import APIRouter

from indication_scout.api.schemas.app_config import AppConfigResponse
from indication_scout.config import get_settings
from indication_scout.constants import EXAMPLE_DRUGS

router = APIRouter(prefix="/api", tags=["config"])


@router.get("/config")
async def get_app_config() -> AppConfigResponse:
    """Return demo mode and the drugs it allows."""
    return AppConfigResponse(
        demo_mode=get_settings().demo_mode, demo_drugs=list(EXAMPLE_DRUGS)
    )

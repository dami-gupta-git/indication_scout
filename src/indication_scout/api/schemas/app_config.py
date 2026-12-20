"""Schema for the app-config route the browser reads on load."""

from pydantic import BaseModel


class AppConfigResponse(BaseModel):
    """Server settings the UI needs: whether demo mode is on and which drugs it allows."""

    demo_mode: bool
    demo_drugs: list[str]

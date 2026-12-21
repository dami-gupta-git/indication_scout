"""Schema for the browser-sent visit report."""

from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from indication_scout.constants import VISIT_REPORT_MAX_STR_LEN


class VisitReport(BaseModel):
    """What a browser reports about one page visit, sent once on load and once on leave."""

    visit_id: str = Field(max_length=VISIT_REPORT_MAX_STR_LEN)
    phase: Literal["load", "leave"]
    path: str | None = Field(default=None, max_length=VISIT_REPORT_MAX_STR_LEN)
    referrer: str | None = Field(default=None, max_length=VISIT_REPORT_MAX_STR_LEN)
    time_zone: str | None = Field(default=None, max_length=VISIT_REPORT_MAX_STR_LEN)
    languages: list[str] = Field(default=[], max_length=20)
    screen_width: int | None = None
    screen_height: int | None = None
    viewport_width: int | None = None
    viewport_height: int | None = None
    device_pixel_ratio: float | None = None
    webdriver: bool | None = None
    visibility_state: str | None = Field(
        default=None, max_length=VISIT_REPORT_MAX_STR_LEN
    )
    has_focus: bool | None = None
    ever_visible: bool | None = None
    visible_ms: int | None = None
    dwell_ms: int | None = None
    interactions: int | None = None

    @model_validator(mode="before")
    @classmethod
    def coerce_nones(cls, values: Any) -> Any:
        if not isinstance(values, dict):
            return values
        for field_name, field_info in cls.model_fields.items():
            if values.get(field_name) is None and field_info.default is not None:
                values[field_name] = field_info.default
        return values


class ViewReport(BaseModel):
    """Which report tab, and which disease within it, a visitor has open."""

    visit_id: str = Field(max_length=VISIT_REPORT_MAX_STR_LEN)
    drug: str = Field(max_length=VISIT_REPORT_MAX_STR_LEN)
    tab: str = Field(max_length=VISIT_REPORT_MAX_STR_LEN)
    disease: str | None = Field(default=None, max_length=VISIT_REPORT_MAX_STR_LEN)

    @model_validator(mode="before")
    @classmethod
    def coerce_nones(cls, values: Any) -> Any:
        if not isinstance(values, dict):
            return values
        for field_name, field_info in cls.model_fields.items():
            if values.get(field_name) is None and field_info.default is not None:
                values[field_name] = field_info.default
        return values

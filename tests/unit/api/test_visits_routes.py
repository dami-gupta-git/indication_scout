"""Unit tests for api/routes/visits and the page-view log in api/main."""

import logging
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

from indication_scout.api.main import app


@pytest.fixture
def client():
    with patch(
        "indication_scout.api.main._geolocate", AsyncMock(return_value=("", False))
    ):
        yield TestClient(app)


def _records(
    caplog: pytest.LogCaptureFixture, event_name: str
) -> list[logging.LogRecord]:
    return [r for r in caplog.records if getattr(r, "event_name", None) == event_name]


def test_report_visit_load_logs_all_fields(client, caplog):
    body = {
        "visit_id": "v-1",
        "phase": "load",
        "path": "/",
        "referrer": "https://mail.google.com/",
        "time_zone": "America/New_York",
        "languages": ["en-US", "en"],
        "screen_width": 1512,
        "screen_height": 982,
        "viewport_width": 1400,
        "viewport_height": 800,
        "device_pixel_ratio": 2.0,
        "webdriver": False,
        "visibility_state": "visible",
        "has_focus": True,
    }
    with caplog.at_level(logging.INFO):
        resp = client.post("/api/visits", json=body)

    assert resp.status_code == 204
    records = _records(caplog, "http.visit_report")
    assert len(records) == 1
    assert records[0].visit_report == {
        **body,
        "ever_visible": None,
        "visible_ms": None,
        "dwell_ms": None,
        "interactions": None,
    }


def test_report_visit_rejects_unknown_phase(client):
    resp = client.post("/api/visits", json={"visit_id": "v-1", "phase": "other"})

    assert resp.status_code == 422


def test_report_view_logs_drug_tab_and_disease(client, caplog):
    body = {
        "visit_id": "v-1",
        "drug": "metformin",
        "tab": "Mechanism",
        "disease": "colorectal cancer",
    }
    with caplog.at_level(logging.INFO):
        resp = client.post("/api/views", json=body)

    assert resp.status_code == 204
    records = _records(caplog, "http.view_report")
    assert len(records) == 1
    assert records[0].view_report == body


def test_report_view_without_disease_logs_none(client, caplog):
    body = {"visit_id": "v-1", "drug": "metformin", "tab": "Overview"}
    with caplog.at_level(logging.INFO):
        client.post("/api/views", json=body)

    records = _records(caplog, "http.view_report")
    assert records[0].view_report == {**body, "disease": None}


def test_report_view_rejects_missing_tab(client):
    resp = client.post("/api/views", json={"visit_id": "v-1", "drug": "metformin"})

    assert resp.status_code == 422


def test_page_load_logs_page_view_headers(client, caplog):
    headers = {
        "user-agent": "Mozilla/5.0 Test",
        "accept-language": "en-US,en;q=0.9",
        "sec-fetch-user": "?1",
        "sec-fetch-mode": "navigate",
        "sec-fetch-dest": "document",
        "sec-fetch-site": "none",
    }
    with caplog.at_level(logging.INFO):
        client.get("/", headers=headers)

    records = _records(caplog, "http.page_view")
    assert len(records) == 1
    assert records[0].page_view == {
        "user-agent": "Mozilla/5.0 Test",
        "referer": None,
        "accept-language": "en-US,en;q=0.9",
        "sec-fetch-user": "?1",
        "sec-fetch-mode": "navigate",
        "sec-fetch-dest": "document",
        "sec-fetch-site": "none",
        "sec-ch-ua": None,
        "sec-ch-ua-platform": None,
        "sec-ch-ua-mobile": None,
        "sec-purpose": None,
        "purpose": None,
    }


def test_api_call_does_not_log_page_view(client, caplog):
    with caplog.at_level(logging.INFO):
        client.get("/health")

    assert _records(caplog, "http.page_view") == []

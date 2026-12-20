"""Unit tests for api/routes/app_config."""

from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from indication_scout.api.main import app
from indication_scout.config import get_settings


@pytest.mark.parametrize("demo_mode", [True, False])
def test_get_config_reports_demo_mode_and_drugs(demo_mode):
    settings = get_settings().model_copy(update={"demo_mode": demo_mode})
    with patch(
        "indication_scout.api.routes.app_config.get_settings", return_value=settings
    ):
        resp = TestClient(app).get("/api/config")

    assert resp.status_code == 200
    assert resp.json() == {
        "demo_mode": demo_mode,
        "demo_drugs": ["metformin", "semaglutide", "bupropion", "sildenafil"],
    }

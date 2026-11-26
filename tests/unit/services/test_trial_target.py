"""Characterization tests for the trial_target cache and model boundary."""

from pathlib import Path

import pytest

from indication_scout.config import get_settings
from indication_scout.models.model_clinical_trials import Trial
from indication_scout.services import trial_target
from tests.unit.services.cached_llm_contract import (
    CACHED_CHECK_SCENARIOS,
    assert_cached_check,
)


@pytest.mark.parametrize("scenario", CACHED_CHECK_SCENARIOS)
async def test_trial_target_cache_contract(
    scenario: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    trial = Trial(nct_id="NCT00000001", title="Synthetic trial")
    await assert_cached_check(
        module=trial_target,
        invoke=lambda: trial_target.judge_trials_treat_disease(
            "metformin", "Alzheimer disease", [trial], tmp_path
        ),
        namespace="trial_treats_disease",
        params={
            "nct": trial.nct_id,
            "disease": "Alzheimer disease",
            "small_llm_model": get_settings().small_llm_model,
            "logic_version": "trial_treats_disease_v4",
        },
        reply={"verdict": " TREATS "},
        cached_value="treats",
        result={trial.nct_id: True},
        invalid_reply={"verdict": "unlisted"},
        failure_result={trial.nct_id: None},
        wrong_cache={"verdict": "not_treats"},
        scenario=scenario,
        tmp_path=tmp_path,
        monkeypatch=monkeypatch,
    )
    if scenario in {"invalid_reply", "data_source_error"}:
        assert (
            "trial_target: metformin x Alzheimer disease / NCT00000001: "
            "excluding trial after an unusable answer"
        ) in caplog.text

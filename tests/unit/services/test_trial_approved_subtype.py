"""Characterization tests for the trial_approved_subtype cache and model boundary."""

from pathlib import Path

import pytest

from indication_scout.config import get_settings
from indication_scout.models.model_clinical_trials import Trial
from indication_scout.services import trial_approved_subtype
from tests.unit.services.cached_llm_contract import (
    CACHED_CHECK_SCENARIOS,
    assert_cached_check,
)


@pytest.mark.parametrize("scenario", CACHED_CHECK_SCENARIOS)
async def test_trial_approved_subtype_cache_contract(
    scenario: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    trial = Trial(nct_id="NCT00000001", title="Synthetic trial")
    await assert_cached_check(
        module=trial_approved_subtype,
        invoke=lambda: trial_approved_subtype.judge_trials_approved_subtype(
            " Semaglutide ", [trial], [" obesity ", "MASH", "MASH"], tmp_path
        ),
        namespace="trial_approved_subtype",
        params={
            "nct": trial.nct_id,
            "drug": "semaglutide",
            "approved": ["MASH", "obesity"],
            "small_llm_model": get_settings().small_llm_model,
            "logic_version": "trial_approved_subtype_v3",
        },
        reply={"verdict": " APPROVED_SUBTYPE "},
        cached_value="approved_subtype",
        result={trial.nct_id: True},
        invalid_reply={"verdict": "unlisted"},
        failure_result={trial.nct_id: None},
        wrong_cache={"verdict": "not_approved_subtype"},
        scenario=scenario,
        tmp_path=tmp_path,
        monkeypatch=monkeypatch,
    )

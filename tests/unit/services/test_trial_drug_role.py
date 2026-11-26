"""Characterization tests for the trial_drug_role cache and model boundary."""

from pathlib import Path

import pytest

from indication_scout.config import get_settings
from indication_scout.models.model_clinical_trials import Trial
from indication_scout.services import trial_drug_role
from tests.unit.services.cached_llm_contract import (
    CACHED_CHECK_SCENARIOS,
    assert_cached_check,
)


@pytest.mark.parametrize("scenario", CACHED_CHECK_SCENARIOS)
async def test_trial_drug_role_cache_contract(
    scenario: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    trial = Trial(nct_id="NCT00000001", title="Synthetic trial")
    await assert_cached_check(
        module=trial_drug_role,
        invoke=lambda: trial_drug_role.judge_trial_drug_roles(
            " Metformin ", [trial], tmp_path
        ),
        namespace="trial_drug_role",
        params={
            "nct": trial.nct_id,
            "drug": "metformin",
            "small_llm_model": get_settings().small_llm_model,
            "logic_version": "trial_drug_role_v2",
        },
        reply={"drug_role": " STUDIED "},
        cached_value="studied",
        result={trial.nct_id: "studied"},
        invalid_reply={"drug_role": "unlisted"},
        failure_result={trial.nct_id: None},
        wrong_cache={"drug_role": "comparator"},
        scenario=scenario,
        tmp_path=tmp_path,
        monkeypatch=monkeypatch,
    )

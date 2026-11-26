"""Characterization tests for the trial_approved_subtype cache and model boundary."""

from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from indication_scout.config import get_settings
from indication_scout.models.model_clinical_trials import PrimaryOutcome, Trial
from indication_scout.services import llm, trial_approved_subtype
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
            " Semaglutide ",
            "heart failure",
            [trial],
            [" obesity ", "MASH", "MASH"],
            tmp_path,
        ),
        namespace="trial_approved_subtype",
        params={
            "nct": trial.nct_id,
            "drug": "semaglutide",
            "disease": "heart failure",
            "approved": ["MASH", "obesity"],
            "small_llm_model": get_settings().small_llm_model,
            "logic_version": "trial_approved_subtype_v5",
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


async def test_approved_subtype_cache_distinguishes_candidates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    trial = Trial(
        nct_id="NCT00936299",
        title="Bupropion for ADHD in Adolescents With Substance Use Disorder",
        primary_outcomes=[
            PrimaryOutcome(measure="Change in ADHD Rating Scale (ADHD-RS) Total Score"),
            PrimaryOutcome(
                measure="Change in Number of Days of Cigarette Smoking in Past 28 Days"
            ),
        ],
    )
    model = AsyncMock(
        side_effect=[
            '{"verdict": "not_approved_subtype"}',
            '{"verdict": "approved_subtype"}',
        ]
    )
    monkeypatch.setattr(llm, "query_small_llm", model)
    judge = trial_approved_subtype.judge_trials_approved_subtype
    approved = ["nicotine dependence"]

    for candidate, excluded in [("ADHD", False), ("nicotine dependence", True)]:
        result = await judge("bupropion", candidate, [trial], approved, tmp_path)
        assert result == {trial.nct_id: excluded}
        prompt = model.await_args.args[0]
        assert f"Candidate indication: {candidate}\n" in prompt
        assert all(outcome.measure in prompt for outcome in trial.primary_outcomes)

    assert await judge("bupropion", "ADHD", [trial], approved, tmp_path) == {
        trial.nct_id: False
    }
    assert model.await_count == 2

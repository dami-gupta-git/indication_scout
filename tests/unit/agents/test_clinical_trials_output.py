"""Unit tests for ClinicalTrialsOutput.status — the rule-built trial-status label."""

import pytest

from indication_scout.agents.clinical_trials.clinical_trials_output import (
    ClinicalTrialsOutput,
    TrialSignals,
)
from indication_scout.models.model_clinical_trials import SearchTrialsResult


@pytest.mark.parametrize(
    "dev_stage, expected",
    [
        ("active_phase3", "Phase 3 active"),
        ("completed_phase2", "Phase 2 completed"),
        ("exploratory_phase4_only", "Post-approval studies only"),
        ("withdrawn_only", "Withdrawn before enrolling"),
        ("untested", "No relevant trials"),
    ],
)
def test_status_maps_stage_tier(dev_stage, expected):
    ct = ClinicalTrialsOutput(signals=TrialSignals(dev_stage=dev_stage), closure="live")
    assert ct.status == expected
    assert ct.model_dump()["status"] == expected


@pytest.mark.parametrize(
    "has_completed_pure_phase3, expected",
    [
        (True, "Phase 3 completed"),
        (False, "Phase 2/3 completed"),
    ],
)
def test_status_completed_phase3_distinguishes_combined_phase2_3(
    has_completed_pure_phase3, expected
):
    ct = ClinicalTrialsOutput(
        signals=TrialSignals(
            dev_stage="completed_phase3",
            has_completed_phase3=True,
            has_completed_pure_phase3=has_completed_pure_phase3,
        ),
    )
    assert ct.status == expected


@pytest.mark.parametrize(
    "dev_stage, expected",
    [
        ("early_phase", "Early-phase only · closed"),
        ("phase3_unknown_status", "Phase 3, status unknown · closed"),
        ("phase3_terminated_for_cause", "Stopped for safety/efficacy"),
    ],
)
def test_status_closed_suffix(dev_stage, expected):
    ct = ClinicalTrialsOutput(
        signals=TrialSignals(dev_stage=dev_stage), closure="closed"
    )
    assert ct.status == expected


def test_status_unresolved_search_overrides_signals():
    ct = ClinicalTrialsOutput(
        search=SearchTrialsResult(resolution_status="unresolved"),
        signals=TrialSignals(dev_stage="active_phase3"),
    )
    assert ct.status == "Search failed"


def test_status_empty_without_signals():
    assert ClinicalTrialsOutput().status == ""


@pytest.mark.parametrize(
    "statuses, expected",
    [
        (
            {"NCT1": "NOT_YET_RECRUITING", "NCT2": "NOT_YET_RECRUITING"},
            "Phase 3 not yet recruiting",
        ),
        ({"NCT1": "NOT_YET_RECRUITING", "NCT2": "RECRUITING"}, "Phase 3 active"),
    ],
)
def test_status_active_phase3_reports_planned_only_trials(statuses, expected):
    ct = ClinicalTrialsOutput(
        signals=TrialSignals(
            dev_stage="active_phase3",
            has_active_phase3=True,
            active_phase3_nct_ids=list(statuses),
            active_phase3_statuses=statuses,
        ),
    )
    assert ct.status == expected

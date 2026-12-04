"""Integration test for services/trial_approved_subtype on a real registry record and the configured model."""

from pathlib import Path

from indication_scout.data_sources.clinical_trials import ClinicalTrialsClient
from indication_scout.services.trial_approved_subtype import (
    judge_trials_approved_subtype,
)

# Semaglutide's approved list in the 2026-12-03 run on Open Targets 26.12, which Sonnet 4.6 answered wrongly.
SEMAGLUTIDE_APPROVED_2612 = [
    "cardiovascular death",
    "cardiovascular risk reduction",
    "chronic kidney disease",
    "diabetic kidney disease",
    "end-stage kidney disease",
    "major adverse cardiovascular events",
    "MASH",
    "obesity",
    "overweight",
    "sustained eGFR decline",
    "type 2 diabetes mellitus",
]


async def test_step_hfpef_is_not_an_approved_use_for_heart_failure(
    clinical_trials_client: ClinicalTrialsClient, tmp_path: Path
) -> None:
    """STEP-HFpEF's KCCQ primary outcome measures heart failure, so its separate body-weight outcome (approved obesity)
    does not make it approved-use evidence for candidate heart failure.
    """
    trial = await clinical_trials_client.get_trial("NCT04788511")

    result = await judge_trials_approved_subtype(
        "semaglutide", "heart failure", [trial], SEMAGLUTIDE_APPROVED_2612, tmp_path
    )

    assert result == {"NCT04788511": False}

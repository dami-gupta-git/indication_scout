"""Unit tests for services/trial_literature_links."""

from indication_scout.agents.clinical_trials.clinical_trials_output import (
    ClinicalTrialsOutput,
)
from indication_scout.models.model_clinical_trials import (
    SearchTrialsResult,
    Trial,
    TrialLiteratureLinks,
)
from indication_scout.models.model_evidence_summary import EvidenceSummary
from indication_scout.services.trial_literature_links import link_trials_to_literature


def _trials(resolution_status: str = "resolved") -> ClinicalTrialsOutput:
    return ClinicalTrialsOutput(
        search=SearchTrialsResult(
            total_count=5,
            trials=[
                Trial(nct_id=nct_id)
                for nct_id in (
                    "NCT00000001",
                    "NCT00000002",
                    "NCT00000003",
                    "NCT00000004",
                    "NCT00000005",
                )
            ],
            resolution_status=resolution_status,
        ),
        relevant_nct_ids=["NCT00000001"],
        contaminated_nct_ids=["NCT00000002"],
        combination_nct_ids=["NCT00000003"],
        disease_check_failed_nct_ids=["NCT00000004"],
    )


def _evidence() -> EvidenceSummary:
    return EvidenceSummary(
        pmid_registry_ids={
            "11111111": ["NCT00000001"],
            "22222222": ["NCT00000002"],
            "33333333": ["NCT00000003", "NCT00000004"],
            "44444444": ["NCT00000005"],
            "55555555": ["NCT00000009"],
        },
        negative_trial_reports={
            "NCT00000001": ["11111111"],
            "NCT00000002": ["22222222"],
            "NCT00000009": ["55555555"],
        },
    )


def test_links_split_negative_results_excluded_and_not_returned():
    """A negative report labels only a relevant trial; excluded and never-returned trials are listed apart, and a trial
    that was fetched but not classified appears in no map."""
    trials = _trials()

    links = link_trials_to_literature(_evidence(), trials)

    assert links.negative_results == {"NCT00000001": ["11111111"]}
    assert links.excluded_with_paper == {
        "NCT00000002": ["22222222"],
        "NCT00000003": ["33333333"],
        "NCT00000004": ["33333333"],
    }
    assert links.not_returned == {"NCT00000009": ["55555555"]}
    assert trials.relevant_nct_ids == ["NCT00000001"]


def test_links_empty_without_literature_or_resolved_search():
    assert (
        link_trials_to_literature(EvidenceSummary(), _trials())
        == TrialLiteratureLinks()
    )
    assert (
        link_trials_to_literature(_evidence(), _trials("unresolved"))
        == TrialLiteratureLinks()
    )
    assert (
        link_trials_to_literature(_evidence(), ClinicalTrialsOutput())
        == TrialLiteratureLinks()
    )

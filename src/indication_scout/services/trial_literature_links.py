"""Match a pair's graded papers to its registry trials by the NCT numbers each paper's grade names."""

from indication_scout.agents.clinical_trials.clinical_trials_output import (
    ClinicalTrialsOutput,
)
from indication_scout.models.model_clinical_trials import TrialLiteratureLinks
from indication_scout.models.model_evidence_summary import EvidenceSummary


def link_trials_to_literature(
    evidence: EvidenceSummary, trials: ClinicalTrialsOutput
) -> TrialLiteratureLinks:
    """Return which relevant trials have a negative primary report, and where the two sides disagree on a trial."""
    # With no resolved registry query nothing was fetched, so every cited trial would read as never returned.
    if trials.search is None or trials.search.resolution_status == "unresolved":
        return TrialLiteratureLinks()

    relevant = set(trials.relevant_nct_ids)
    excluded = (
        set(trials.contaminated_nct_ids)
        | set(trials.combination_nct_ids)
        | set(trials.disease_check_failed_nct_ids)
    )
    fetched = relevant | excluded
    for result in (trials.search, trials.completed, trials.terminated):
        if result is not None:
            fetched |= {t.nct_id for t in result.trials if t.nct_id}

    # A paper never makes an excluded trial relevant: a negative report on one is listed as a disagreement only.
    negative_results = {
        nct_id: list(pmids)
        for nct_id, pmids in evidence.negative_trial_reports.items()
        if nct_id in relevant
    }
    excluded_with_paper: dict[str, list[str]] = {}
    not_returned: dict[str, list[str]] = {}
    for pmid, nct_ids in evidence.pmid_registry_ids.items():
        for nct_id in nct_ids:
            if nct_id in excluded:
                excluded_with_paper.setdefault(nct_id, []).append(pmid)
            elif nct_id not in fetched:
                not_returned.setdefault(nct_id, []).append(pmid)
    return TrialLiteratureLinks(
        negative_results=negative_results,
        excluded_with_paper=excluded_with_paper,
        not_returned=not_returned,
    )

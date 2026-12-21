from typing import Literal

from pydantic import BaseModel, Field, computed_field

from indication_scout.constants import (
    TRIAL_STATUS_CLOSED_SUFFIX,
    TRIAL_STATUS_LABELS,
    TRIAL_STATUS_PHASE3_NOT_YET_RECRUITING,
    TRIAL_STATUS_PHASE23_COMPLETED,
    TRIAL_STATUS_SEARCH_FAILED,
)
from indication_scout.models.model_clinical_trials import (
    ApprovalCheck,
    CompletedTrialsResult,
    IndicationLandscape,
    SearchTrialsResult,
    TerminatedTrialsResult,
    TrialCheck,
    TrialExclusionReason,
    TrialLiteratureLinks,
)


class TrialSignals(BaseModel):
    """Machine-computed trial facts for one drug × indication pair (no verdict), from relevant trials only.

    Computed by derive_trial_signals; lives here to avoid an import cycle.
    """

    # Highest phase label among any completed (or P3-terminated-for-cause) trial, including pure Phase 4.
    # Display fact only; use has_completed_phase3 / dev_stage for tier or closure decisions.
    highest_completed_phase: str | None = None
    has_completed_phase3: bool = False
    completed_phase3_nct_ids: list[str] = []
    # Completed pure Phase 3 trials ("Phase 3" / "Phase 3/Phase 4"), excluding "Phase 2/Phase 3". If
    # has_completed_phase3 is True but this is empty, the dev-stage judge must not call it a completed pivotal Phase 3.
    has_completed_pure_phase3: bool = False
    completed_pure_phase3_nct_ids: list[str] = []
    # An active/recruiting Phase 3 (>= Phase 2/Phase 3) on the all-status search set; blocks a false
    # "Phase 4 only" claim. Contamination drop is best-effort.
    has_active_phase3: bool = False
    active_phase3_nct_ids: list[str] = []
    # Each of those trials' normalized registry status (e.g. "RECRUITING", "NOT_YET_RECRUITING"), so the trial-status
    # label can tell a running Phase 3 from one that has not started.
    active_phase3_statuses: dict[str, str] = {}
    # A Phase 3 terminated for a non-operational reason: the positive closure signal; the sub-agent decides closure.
    phase3_terminated_for_cause: bool = False
    terminated_phase3_nct_ids: list[str] = []
    # Each of those trials' registry why_stopped text, verbatim, so a summary can state the actual reason (a futility stop
    # read as a "safety or benefit:risk" stop when only the flag was passed on: empagliflozin x hypoglycemia).
    terminated_phase3_reasons: dict[str, str] = {}
    # Superseded registration -> the registration that continues it, for sibling registrations of one protocol
    # (see _trial_signals.superseded_registrations). The superseded ones are dropped from the relevant set before
    # it is counted or described; this map is kept so the report can say which records were collapsed and why.
    superseded_registrations: dict[str, str] = {}
    # Development-stage tier and the "what is still moving" line, both from judge_dev_stage over the relevant
    # trials; the supervisor renders them verbatim. dev_stage is one of: phase3_terminated_for_cause,
    # completed_phase3, active_phase3, phase3_unknown_status, completed_phase2, exploratory_phase4_only,
    # early_phase, withdrawn_only, untested. active_programs is free text or "None active".
    dev_stage: str = "untested"
    active_programs: str = "None active"


class TrialRelevanceCoverage(BaseModel):
    """Coverage and relevance counts for one ClinicalTrials.gov query scope."""

    registry_query_matches: int
    retrieved_records: int
    classified_records: int
    relevant_records: int
    contaminated_records: int
    unreviewed_records: int
    coverage_complete: bool
    relevant_by_status: dict[str, int]


class ClinicalTrialsOutput(BaseModel):
    """Final assembled output from a single clinical trials agent run."""

    search: SearchTrialsResult | None = Field(
        default=None,
        description=(
            "All-status trial query for the pair: total + per-status counts "
            "(recruiting / active / withdrawn) + the top 50 trials by enrollment "
            "and every ongoing trial."
        ),
    )

    completed: CompletedTrialsResult | None = Field(
        default=None,
        description=(
            "COMPLETED trial query for the pair: total + Phase 3 count + "
            "top 50 trials by enrollment."
        ),
    )

    terminated: TerminatedTrialsResult | None = Field(
        default=None,
        description=(
            "TERMINATED trial query for the pair: total + top 50 trials by "
            "enrollment. Stop-category counts are computed at the tool layer."
        ),
    )

    search_coverage: TrialRelevanceCoverage | None = Field(
        default=None,
        description="Relevance coverage for the all-status registry query.",
    )

    completed_coverage: TrialRelevanceCoverage | None = Field(
        default=None,
        description="Relevance coverage for the completed-trial registry query.",
    )

    terminated_coverage: TrialRelevanceCoverage | None = Field(
        default=None,
        description="Relevance coverage for the terminated-trial registry query.",
    )

    landscape: IndicationLandscape | None = Field(
        default=None,
        description="Competitive landscape for the indication.",
    )

    approval: ApprovalCheck | None = Field(
        default=None,
        description=(
            "FDA-label approval status for the drug × indication pair. Populated "
            "when the agent calls check_fda_approval."
        ),
    )

    summary: str = Field(
        default="",
        description=(
            "Trial-section prose, authored post-loop by services.clinical_trials_summary fed "
            "the resolved dev_stage (so it cannot contradict the tier). Empty when the "
            "synthesis call returned None."
        ),
    )

    closure: Literal["live", "closed", "unknown"] = Field(
        default="unknown",
        description=(
            "Typed live-vs-closed verdict from the same synthesis call. The supervisor "
            "consumes this directly and does NOT re-judge closure."
        ),
    )

    closure_reason: str = Field(
        default="",
        description="One-sentence justification for the closure verdict.",
    )

    relevant_nct_ids: list[str] = Field(
        default_factory=list,
        description=(
            "NCT ids the agent judged RELEVANT to this drug × indication pair "
            "(MeSH conditions cover this indication or a clinically overlapping form)."
        ),
    )

    contaminated_nct_ids: list[str] = Field(
        default_factory=list,
        description=(
            "NCT ids the agent judged CONTAMINATION — a distinct disease pulled in by "
            "the recall-first search, or a different drug's trial. Excluded from signals."
        ),
    )

    exclusion_reasons: dict[str, TrialExclusionReason] = Field(
        default_factory=dict,
        description="For each trial in contaminated_nct_ids, why the relevance checks excluded it.",
    )

    disease_check_failed_nct_ids: list[str] = Field(
        default_factory=list,
        description="Trials excluded because the disease-treatment check gave no usable answer.",
    )

    trial_check_failures: dict[str, TrialCheck] = Field(
        default_factory=dict,
        description="Trial ID and the relevance check that gave no usable answer.",
    )

    combination_nct_ids: list[str] = Field(
        default_factory=list,
        description=(
            "NCT ids the agent judged relevant that give the drug only together with another active agent, "
            "with no arm or comparison isolating it (services.trial_drug_isolation). Removed from "
            "relevant_nct_ids and excluded from signals; listed separately in the report."
        ),
    )

    relevance_reasoning: str = Field(
        default="",
        description="1-2 sentence justification for the relevance split.",
    )

    signals: TrialSignals | None = Field(
        default=None,
        description=(
            "Deterministic trial facts (highest phase, completed Phase 3, relevant "
            "Phase 3 terminated for cause) computed from RELEVANT trials only."
        ),
    )

    literature_links: TrialLiteratureLinks | None = Field(
        default=None,
        description=(
            "Matches between the pair's graded papers and its trials. None when the trial summary was written "
            "without the literature result."
        ),
    )

    @computed_field  # type: ignore[prop-decorator]
    @property
    def status(self) -> str:
        """Trial-status label from the stage tier and closure; "" when there is no trial signal."""
        if self.search is not None and self.search.resolution_status == "unresolved":
            return TRIAL_STATUS_SEARCH_FAILED
        if self.signals is None:
            return ""
        tier = self.signals.dev_stage
        if (
            tier == "completed_phase3"
            and self.signals.has_completed_phase3
            and not self.signals.has_completed_pure_phase3
        ):
            label = TRIAL_STATUS_PHASE23_COMPLETED
        elif (
            tier == "active_phase3"
            and self.signals.active_phase3_statuses
            and all(
                status == "NOT_YET_RECRUITING"
                for status in self.signals.active_phase3_statuses.values()
            )
        ):
            # Every active Phase 3 is only planned (semaglutide x ischemic stroke read "Phase 3 active" on two
            # not-yet-recruiting trials).
            label = TRIAL_STATUS_PHASE3_NOT_YET_RECRUITING
        else:
            label = TRIAL_STATUS_LABELS[tier]
        if self.closure == "closed" and tier != "phase3_terminated_for_cause":
            label += TRIAL_STATUS_CLOSED_SUFFIX
        return label


class FinalizeClinicalTrialsArtifact(BaseModel):
    """Artifact returned by finalize_analysis. Its presence marks that the agent finished fetching.

    Trials are classified after the loop by services.trial_relevance, and the trial-section prose is written by
    services.clinical_trials_summary.
    """

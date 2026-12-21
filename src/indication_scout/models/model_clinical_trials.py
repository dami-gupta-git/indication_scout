"""
Pydantic models for ClinicalTrials.gov data.

These are the data contracts between the ClinicalTrials.gov client and the agents.
Agents never see raw API responses.
"""

from typing import Literal

from pydantic import BaseModel, model_validator

TrialCheck = Literal["drug role", "disease treatment", "approved subtype"]
# Why a trial was excluded from the evidence for a drug x disease pair, as shown in the report.
TrialExclusionReason = Literal[
    "not an interventional trial",
    "a different product registered under the drug's research code",
    "drug not given",
    "drug only the comparator",
    "drug only background treatment",
    "drug only one of several options or optional",
    "does not test the drug as a treatment for this disease",
    "studies an approved use",
]

# ------------------------------------------------------------------
# Trial-level models
# ------------------------------------------------------------------


class Intervention(BaseModel):
    """A drug, biological, device, or other intervention in a trial."""

    intervention_type: str = ""  # "Drug", "Biological", "Device", etc.
    intervention_name: str = ""  # e.g. "Semaglutide"
    description: str | None = None
    arm_group_labels: list[str] = []
    # The registry's other names for the intervention. A generic intervention ("Antidepressant") can list the specific
    # drugs it may be here, and the registry's intervention search matches on them.
    other_names: list[str] = []

    @model_validator(mode="before")
    @classmethod
    def coerce_nones(cls, values: dict) -> dict:
        for field_name, field_info in cls.model_fields.items():
            if values.get(field_name) is None and field_info.default is not None:
                values[field_name] = field_info.default
        return values


class ArmGroup(BaseModel):
    """A ClinicalTrials.gov treatment arm and its assigned interventions."""

    label: str = ""
    arm_type: str = ""
    intervention_names: list[str] = []

    @model_validator(mode="before")
    @classmethod
    def coerce_nones(cls, values: dict) -> dict:
        for field_name, field_info in cls.model_fields.items():
            if values.get(field_name) is None and field_info.default is not None:
                values[field_name] = field_info.default
        return values


class MeshTerm(BaseModel):
    """A MeSH term from ClinicalTrials.gov's derived conditionBrowseModule."""

    id: str = ""  # e.g. "D003924"
    term: str = ""  # e.g. "Diabetes Mellitus, Type 2"

    @model_validator(mode="before")
    @classmethod
    def coerce_nones(cls, values: dict) -> dict:
        for field_name, field_info in cls.model_fields.items():
            if values.get(field_name) is None and field_info.default is not None:
                values[field_name] = field_info.default
        return values


class PrimaryOutcome(BaseModel):
    """A primary outcome measure for a trial."""

    measure: str = ""  # what they're measuring
    description: str | None = None  # registry explanation of the measure
    time_frame: str | None = None  # e.g. "72 weeks"

    @model_validator(mode="before")
    @classmethod
    def coerce_nones(cls, values: dict) -> dict:
        for field_name, field_info in cls.model_fields.items():
            if values.get(field_name) is None and field_info.default is not None:
                values[field_name] = field_info.default
        return values


class Trial(BaseModel):
    """A single clinical trial record from ClinicalTrials.gov."""

    nct_id: str = ""
    # The sponsor's own protocol id and any other registry ids for the same protocol. For EU trials
    # these carry the EU CT / EudraCT number, which is what links sibling registrations of one
    # protocol (ClinicalTrials.gov models no relation between them). See
    # _trial_signals.superseded_registrations.
    org_study_id: str = ""
    secondary_ids: list[str] = []
    title: str = ""
    brief_summary: str | None = None
    # "INTERVENTIONAL", "OBSERVATIONAL" or "EXPANDED_ACCESS"; empty when the registry record does not state it.
    study_type: str = ""
    phase: str = ""  # "Phase 1", "Phase 2", "Phase 1/Phase 2", etc.
    overall_status: str = ""  # "Recruiting", "Completed", "Terminated", etc.
    why_stopped: str | None = None  # free text, only for Terminated/Withdrawn/Suspended
    indications: list[str] = []
    mesh_conditions: list[MeshTerm] = []
    mesh_ancestors: list[MeshTerm] = []
    interventions: list[Intervention] = []
    arm_groups: list[ArmGroup] = []
    sponsor: str = ""
    # Registry class of the lead sponsor: "INDUSTRY", "NIH", "FED", "OTHER_GOV", "OTHER", "NETWORK", "UNKNOWN"; empty if absent.
    sponsor_class: str = ""
    enrollment: int | None = None
    start_date: str | None = None
    completion_date: str | None = None
    primary_outcomes: list[PrimaryOutcome] = []
    references: list[str] = []  # PMIDs

    @model_validator(mode="before")
    @classmethod
    def coerce_nones(cls, values: dict) -> dict:
        for field_name, field_info in cls.model_fields.items():
            if values.get(field_name) is None and field_info.default is not None:
                values[field_name] = field_info.default
        return values


# ------------------------------------------------------------------
# Per-pair trial query results (count + reviewed records)
# ------------------------------------------------------------------


class SearchTrialsResult(BaseModel):
    """All-status trial query for a drug × indication pair.

    `total_count` is the exact number of registry query matches (via countTotal), before the
    downstream relevance review. `by_status` carries query-match counts for RECRUITING,
    ACTIVE_NOT_RECRUITING, WITHDRAWN, and UNKNOWN. TERMINATED and COMPLETED
    counts live on TerminatedTrialsResult and CompletedTrialsResult to avoid
    double-counting. `trials` is the deduplicated union of the top 50 by enrollment and
    every ongoing trial for the agent to inspect. `resolution_status` distinguishes a
    resolved query with zero matches from a query that could not be run because disease
    normalization failed. None means the provenance is unavailable, as with an older cache.
    """

    total_count: int = 0
    by_status: dict[str, int] = {}
    trials: list[Trial] = []
    resolution_status: Literal["resolved", "unresolved"] | None = None
    # Which resolve_mesh_id route produced the MeSH term the registry was searched with. "ot_synonym" means the term
    # came from an exact Open Targets synonym and can be broader than the indication. None when unresolved.
    resolution_route: Literal["label", "canonical", "ot_synonym"] | None = None
    # The MeSH preferred term the registry was searched with. None when unresolved.
    resolution_term: str | None = None

    @model_validator(mode="before")
    @classmethod
    def coerce_nones(cls, values: dict) -> dict:
        for field_name, field_info in cls.model_fields.items():
            if values.get(field_name) is None and field_info.default is not None:
                values[field_name] = field_info.default
        return values


class CompletedTrialsResult(BaseModel):
    """Status=COMPLETED trial query for a drug × indication pair.

    `total_count` is the completed-scope registry query-match count before relevance review.
    `trials` is the top 50 by enrollment; the agent reads phase information off each trial.
    """

    total_count: int = 0
    trials: list[Trial] = []

    @model_validator(mode="before")
    @classmethod
    def coerce_nones(cls, values: dict) -> dict:
        for field_name, field_info in cls.model_fields.items():
            if values.get(field_name) is None and field_info.default is not None:
                values[field_name] = field_info.default
        return values


class TerminatedTrialsResult(BaseModel):
    """Status=TERMINATED trial query for a drug × indication pair.

    `total_count` is the terminated-scope registry query-match count before relevance review.
    `trials` is the top 50 by enrollment, each carrying `why_stopped` text. Stop-category
    classification is derived on read at the tool layer (no separate
    field stored).
    """

    total_count: int = 0
    trials: list[Trial] = []

    @model_validator(mode="before")
    @classmethod
    def coerce_nones(cls, values: dict) -> dict:
        for field_name, field_info in cls.model_fields.items():
            if values.get(field_name) is None and field_info.default is not None:
                values[field_name] = field_info.default
        return values


# ------------------------------------------------------------------
# Relevance verdicts
# ------------------------------------------------------------------


# ------------------------------------------------------------------
# Competitive landscape
# ------------------------------------------------------------------


class CompetitorEntry(BaseModel):
    """A sponsor + drug combination competing in a disease area."""

    sponsor: str = ""
    drug_name: str = ""
    drug_type: str | None = None
    max_phase: str = ""
    trial_count: int = 0
    statuses: set[str] = set()
    total_enrollment: int = 0
    most_recent_start: str | None = None  # ISO date of latest trial start

    @model_validator(mode="before")
    @classmethod
    def coerce_nones(cls, values: dict) -> dict:
        for field_name, field_info in cls.model_fields.items():
            if values.get(field_name) is None and field_info.default is not None:
                values[field_name] = field_info.default
        return values


class RecentStart(BaseModel):
    """A trial that started recently in an indication's landscape."""

    nct_id: str = ""
    sponsor: str = ""
    drug: str = ""
    phase: str = ""

    @model_validator(mode="before")
    @classmethod
    def coerce_nones(cls, values: dict) -> dict:
        for field_name, field_info in cls.model_fields.items():
            if values.get(field_name) is None and field_info.default is not None:
                values[field_name] = field_info.default
        return values


class IndicationLandscape(BaseModel):
    """Full competitive landscape for an indication."""

    total_trial_count: int | None = None
    competitors: list[CompetitorEntry] = []
    phase_distribution: dict[str, int] = {}
    recent_starts: list[RecentStart] = []

    @model_validator(mode="before")
    @classmethod
    def coerce_nones(cls, values: dict) -> dict:
        for field_name, field_info in cls.model_fields.items():
            if values.get(field_name) is None and field_info.default is not None:
                values[field_name] = field_info.default
        return values


# ------------------------------------------------------------------
# FDA approval check
# ------------------------------------------------------------------


class ApprovalCheck(BaseModel):
    """Result of an FDA-label lookup for a drug × indication pair.

    `is_approved` is True when the indication appears on a current
    FDA label for any known name of the drug. When False it means
    "not found on FDA labels" — it does not distinguish trial failure
    from approval pending from approval outside the US.

    `label_found` is True when a label verdict was obtained for the pair.
    When False, approval status cannot be determined from available data.

    `inconclusive` is True when the verdict could not be reached (no label
    text, FDA fetch failure, or an unreadable model answer). It is never set
    together with `is_approved` or `label_found`.
    """

    is_approved: bool = False
    label_found: bool = False
    inconclusive: bool = False
    matched_indication: str | None = None
    drug_names_checked: list[str] = []

    @model_validator(mode="before")
    @classmethod
    def coerce_nones(cls, values: dict) -> dict:
        for field_name, field_info in cls.model_fields.items():
            if values.get(field_name) is None and field_info.default is not None:
                values[field_name] = field_info.default
        return values

    @model_validator(mode="after")
    def reject_contradictions(self) -> "ApprovalCheck":
        if self.inconclusive and (self.is_approved or self.label_found):
            raise ValueError(
                "ApprovalCheck: inconclusive requires is_approved and label_found to be False"
            )
        if self.is_approved and (
            not self.label_found or self.inconclusive or not self.matched_indication
        ):
            raise ValueError(
                "ApprovalCheck: is_approved requires label_found, not inconclusive, and a matched_indication"
            )
        return self


class TrialLiteratureLinks(BaseModel):
    """Matches between a pair's graded papers and its registry trials, each map keyed by NCT number with the PMIDs behind
    it. Built in code by services.trial_literature_links."""

    # Relevant trials whose own primary paper reports a negative result for this drug in this indication.
    negative_results: dict[str, list[str]] = {}
    # Trials the relevance checks excluded although a relevant graded paper reports them.
    excluded_with_paper: dict[str, list[str]] = {}
    # Trials a relevant graded paper names that the registry search never returned.
    not_returned: dict[str, list[str]] = {}

    @model_validator(mode="before")
    @classmethod
    def coerce_nones(cls, values: dict) -> dict:
        for field_name, field_info in cls.model_fields.items():
            if values.get(field_name) is None and field_info.default is not None:
                values[field_name] = field_info.default
        return values

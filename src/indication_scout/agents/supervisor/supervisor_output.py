"""Structured output from the supervisor agent."""

from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from indication_scout.agents.clinical_trials.clinical_trials_output import (
    ClinicalTrialsOutput,
)
from indication_scout.agents.literature.literature_output import LiteratureOutput
from indication_scout.agents.mechanism.mechanism_output import MechanismOutput
from indication_scout.graph.model_graph import MechanismGraph


class CandidateBlurb(BaseModel):
    """Structured per-candidate synthesis written by the supervisor.

    Single-line fields plus a 2-sentence prose synthesis. Each field is independently optional; empty fields are
    omitted by the formatter. Populated for every ranked candidate; None for un-ranked ones.
    """

    stage: str = Field(
        default="",
        description=(
            "Where the (drug, indication) pair sits in development, e.g. "
            "'Post-Phase 3, regulatory-stalled' or 'Rationale-only, no trials'."
        ),
    )
    literature: str = Field(
        default="",
        description=(
            "Single-line summary of the literature evidence base: strength tag "
            "plus the shape of the evidence, e.g. 'Strong, 5 RCTs / meta-"
            "analyses' or 'Weak, case reports only' or 'None'. Mirrors the "
            "per-indication Literature section's strength + study_count."
        ),
    )
    blocker: str = Field(
        default="",
        description=(
            "What is currently holding the program back, if anything, e.g. "
            "'Regulatory negotiation, not efficacy'."
        ),
    )
    active_programs: str = Field(
        default="",
        description=(
            "Short summary of what is still moving, e.g. "
            "'5 recruiting/active, incl. pediatric'."
        ),
    )
    key_risk: str = Field(
        default="",
        description=(
            "The single biggest risk to the repurposing hypothesis, e.g. "
            "'Regulatory gap may not be closable without new data'."
        ),
    )
    verdict: str = Field(
        default="",
        description=(
            "Interpretive one-tag verdict, e.g. 'Live but bottlenecked', "
            "'Untested', 'Closed signal'."
        ),
    )
    watch: str = Field(
        default="",
        description=(
            "Next concrete data readout or trial worth watching (NCT id and/or "
            "expected timing if known). Empty when no scheduled readout exists."
        ),
    )
    prose: str = Field(
        default="",
        description=(
            "Exactly 2-sentence interpretive synthesis of the literature and "
            "clinical-trials sub-agent summaries for this disease."
        ),
    )
    # The approval relationship is not a blurb field; it is set upstream from the FDA label on CandidateFindings.

    @model_validator(mode="before")
    @classmethod
    def coerce_nones(cls, values: dict[str, Any]) -> dict[str, Any]:
        for field_name, field_info in cls.model_fields.items():
            if values.get(field_name) is None and field_info.default is not None:
                values[field_name] = field_info.default
        return values


class CandidateFindings(BaseModel):
    """Per-candidate findings aggregated by the supervisor."""

    disease: str
    internal_id: str | None = Field(
        default=None, description="Candidate ID within this run."
    )
    ot_ids: list[str] = Field(
        default_factory=list,
        description="Open Targets IDs carried by the candidate, including IDs added by merges.",
    )
    disease_id: str | None = Field(
        default=None,
        description=(
            "Open Targets disease ID preserved from candidate discovery. None when the candidate has no verified "
            "single ontology identity."
        ),
    )
    # "" is the CLI pair-runner's value (a user-specified pair has no source); the supervisor path always assigns one.
    source: Literal["", "competitor", "mechanism", "both"] = "competitor"
    approval_relationship: Literal["contaminated", "combination_only", "none"] = Field(
        default="none",
        description=(
            "Label-grounded relationship to the drug's FDA approvals, set UPSTREAM by "
            "get_fda_approved_disease_mapping — NOT by the LLM. 'contaminated' (kept, trial "
            "counts suspect), 'combination_only' (kept, approved only within a combination product), or 'none' (kept, no relationship). "
            "'approved' candidates are dropped upstream and never reach findings."
        ),
    )
    literature: LiteratureOutput | None = None
    clinical_trials: ClinicalTrialsOutput | None = None
    blurb: CandidateBlurb | None = Field(
        default=None,
        description=(
            "Structured supervisor-written synthesis of the literature and "
            "clinical-trials sub-agent summaries for this disease. Populated "
            "for every candidate in the supervisor's ranking; None for "
            "un-ranked candidates."
        ),
    )


class SupervisorOutput(BaseModel):
    """Final assembled output from a supervisor run."""

    drug_name: str = ""
    candidate_diseases: list[str] = Field(
        default_factory=list,
        description="Candidate diseases surfaced for the drug.",
    )
    mechanism: MechanismOutput | None = Field(
        default=None,
        description="Molecular target analysis from the mechanism agent.",
    )
    disease_findings: list[CandidateFindings] = Field(
        default_factory=list,
        description=(
            "Per-disease analyses from the sub-agents. Ordered: top_diseases "
            "first in rank order, then any other investigated diseases in "
            "insertion order."
        ),
    )
    top_diseases: list[str] = Field(
        default_factory=list,
        description=(
            "Every disease in the supervisor's ranking, in rank order, for the "
            "Summary section. Strict subset of disease_findings."
        ),
    )
    summary: str = Field(
        default="",
        description="Supervisor's narrative summary of the most promising candidates.",
    )
    date_before: date | None = Field(
        default=None,
        description=(
            "Holdout cutoff date if this was a holdout run; None for a normal "
            "(production) run."
        ),
    )
    is_investigate: bool = Field(
        default=False,
        description=(
            "True when the disease was user-specified via `scout investigate` "
            "(pair mode); False for open-ended `scout find` candidate discovery."
        ),
    )
    # Drug-level safety blurb collapsed across candidates and rendered once at the top of the report, built by
    # format_report from the per-candidate safety_summary fields. Disease-specific harm stays on each finding.
    drug_safety_summary: str = ""
    drug_regulatory_safety_summary: str = ""
    drug_regulatory_safety_full_labels: str = ""
    drug_pharmacovigilance_summary: str = ""
    drug_literature_safety_summary: str = ""
    drug_safety_pmids: list[str] = Field(default_factory=list)
    mechanism_graph: MechanismGraph | None = Field(
        default=None,
        description=(
            "Drug → target → candidate graph built from Open Targets after ranking; rendered by `scout graph`. None for "
            "temporal holdouts, runs saved before it existed, runs without a mechanism block, or when the build failed."
        ),
    )

"""Pydantic model for the synthesized evidence summary produced by the RAG pipeline."""

from typing import Any, Literal

from pydantic import BaseModel, Field, computed_field, field_validator, model_validator

from indication_scout.constants import (
    LITERATURE_STATUS_ANIMAL_SUFFIX,
    LITERATURE_STATUS_APPROVED,
    LITERATURE_STATUS_CLASS_LEVEL,
    LITERATURE_STATUS_DIRECTION,
    LITERATURE_STATUS_NONE,
)

PaperCheck = Literal["drug identity", "disease treatment", "evidence grade"]


class GradedTrial(BaseModel):
    """One trial whose participants a paper reports, as the abstract identifies it: its registry numbers and its name or
    acronym. Every registry number and the name are aliases of the same trial."""

    registry_ids: list[str] = []
    name: str = ""

    @model_validator(mode="before")
    @classmethod
    def coerce_nones(cls, values: dict[str, Any]) -> dict[str, Any]:
        for field_name, field_info in cls.model_fields.items():
            if values.get(field_name) is None and field_info.default is not None:
                values[field_name] = field_info.default
        return values


class IndicationHarmFinding(BaseModel):
    """One confirmed indication-specific harm: the paper, the named adverse outcome, and the verbatim quote behind it."""

    pmid: str = ""
    adverse_outcome: str = ""
    evidence_quote: str = ""

    @model_validator(mode="before")
    @classmethod
    def coerce_nones(cls, values: dict[str, Any]) -> dict[str, Any]:
        for field_name, field_info in cls.model_fields.items():
            if values.get(field_name) is None and field_info.default is not None:
                values[field_name] = field_info.default
        return values


class PmidJudgment(BaseModel):
    """One abstract's grade from the isolated per-paper call: its efficacy verdict for the pair, the design of the study
    THAT abstract reports, and how directly its own result answers whether the drug works for the disease.
    """

    # "neutral" = a relevant abstract with NO efficacy result (PK / safety-only / mechanism). It stays RELEVANT (listed, but not
    # counted in study_count) and is kept OUT of supporting AND contradicting, so a PK paper can't flip a clean "supports" to "mixed"
    # (thalidomide × prostate: a PK study force-bucketed as contradicting; baricitinib safety analysis force-bucketed as
    # supporting).
    verdict: Literal["supporting", "contradicting", "mixed", "neutral"]
    # Design of the study the abstract itself reports — never of a trial it merely cites. Both default False so an omitted
    # or unparseable field can never certify the pair as controlled human evidence.
    is_human: bool = False
    is_controlled: bool = False
    # Whether the investigators gave the drug to participants under the study's own protocol (controlled or single-arm),
    # as opposed to analysing records of people already taking it, and whether the abstract calls the study a pilot.
    # Only a non-pilot interventional human paper may close a signal on literature. Default False: an omitted field can
    # never close one.
    is_interventional: bool = False
    is_pilot: bool = False
    # Directness of the abstract's own result for the pair (1-10), judged independently of design or quality. Required:
    # a grade without it is unusable and the paper is dropped.
    relevance: int = Field(ge=1, le=10, strict=True)
    # What kind of report the paper is: "primary" (its own study, reported for the first time), "secondary" (follow-up,
    # post hoc, subgroup or extension analysis of a study reported elsewhere) or "pooled" (meta-analysis or pooled analysis
    # of several studies). Required, like `trials`: a grade without them is unusable and the paper is dropped, so a paper
    # can never count as an independent trial by default.
    report_type: Literal["primary", "secondary", "pooled"]
    # The trials whose participants the paper reports, empty when the abstract names none. Used to count independent
    # trials for the strength cap.
    trials: list[GradedTrial]

    @field_validator("trials")
    @classmethod
    def drop_unidentified_trials(cls, trials: list[GradedTrial]) -> list[GradedTrial]:
        # An entry with neither a registry number nor a name identifies no trial (the grader lists "a randomized trial"
        # the abstract does not name), so it carries nothing to match on and the paper is treated as naming none.
        return [
            trial
            for trial in trials
            if trial.name.strip() or any(r.strip() for r in trial.registry_ids)
        ]

    @model_validator(mode="before")
    @classmethod
    def coerce_nones(cls, values: dict[str, Any]) -> dict[str, Any]:
        for field_name, field_info in cls.model_fields.items():
            if values.get(field_name) is None and field_info.default is not None:
                values[field_name] = field_info.default
        return values


class EvidenceDirectionJudgment(BaseModel):
    """Focused LLM judgment over already-relevant, directionally conflicting papers."""

    direction: Literal["supports", "contradicts", "mixed"]
    summary: str
    key_findings: list[str]

    @model_validator(mode="before")
    @classmethod
    def coerce_nones(cls, values: dict[str, Any]) -> dict[str, Any]:
        for field_name, field_info in cls.model_fields.items():
            if values.get(field_name) is None and field_info.default is not None:
                values[field_name] = field_info.default
        return values


class EvidenceText(BaseModel):
    """The literature summary and key findings, written for an overall verdict that was decided before the text."""

    summary: str = ""
    key_findings: list[str] = []

    @model_validator(mode="before")
    @classmethod
    def coerce_nones(cls, values: dict[str, Any]) -> dict[str, Any]:
        for field_name, field_info in cls.model_fields.items():
            if values.get(field_name) is None and field_info.default is not None:
                values[field_name] = field_info.default
        return values


class EvidenceSummary(BaseModel):
    summary: str = ""
    study_count: int = 0
    # strength = evidence QUANTITY/QUALITY only (how much, how good), independent of
    # whether it supports or contradicts. direction = which way it points.
    strength: Literal["strong", "moderate", "weak", "none"] = "none"
    direction: Literal["supports", "contradicts", "mixed", "none"] = "none"
    # Whether the strength/direction above grade evidence FOR THIS DRUG or only for other drugs
    # in the same class. Exact-drug identity is gated before the combined synthesis call.
    # "class_level" means the disease-relevant RCTs are for sibling drugs, not this one — the
    # strength is then forced to NOT "strong" by the deterministic cap in services/retrieval.py.
    # "approved" means the only
    # relevant this-drug evidence studies an APPROVED sub-indication of a broad candidate (already
    # approved, not repurposing) — strength is also forced to none. Renderers surface the basis so
    # a card never claims "strong, RCT-backed" for class-level-only or already-approved evidence.
    evidence_basis: Literal["drug_specific", "approved", "class_level", "none"] = "none"
    # True when the relevant evidence is purely observational, False when it includes at least
    # one RCT/controlled trial, and None when undetermined (no-data). Lets the supervisor avoid
    # calling RCT-backed evidence "observational". None stays None (no default coercion).
    is_observational: bool | None = None
    # Design of the human efficacy evidence, built in code from the per-paper grades: "controlled" when any human efficacy
    # paper assigned the drug against a control, else "uncontrolled_trial" when any gave the drug under its own protocol,
    # else "observational". The synthesis model's is_observational called single-arm trials observational (imatinib x
    # melanoma). None when there is no human efficacy paper to grade, and then is_observational is used instead.
    human_design: (
        Literal["controlled", "uncontrolled_trial", "observational"] | None
    ) = None
    # True when EVERY relevant drug-specific study is a non-human model (animal/in-vitro), False when
    # at least one relevant study is in humans, None when there is no relevant drug-specific evidence
    # to grade (no-data). Lets the ranking critic demote a candidate whose only support is animal
    # data. None stays None (no default coercion).
    is_animal_only: bool | None = None
    key_findings: list[str] = []
    # supporting/contradicting/relevant/contaminated_pmids are BUILT IN CODE (services/retrieval.py)
    # from the exact-drug identity gate and the per-PMID `verdicts` map the synthesize call emits
    # (each surviving PMID labeled contaminated / supporting / contradicting / mixed). They are NOT
    # emitted directly by the LLM — this removed the loose second-pass bucketing that mis-placed a
    # positive trial as contradicting (BRAVE-I).
    # supporting = supporting+mixed; contradicting = contradicting+mixed; relevant = non-contaminated.
    supporting_pmids: list[str] = []
    contradicting_pmids: list[str] = []
    # relevant_pmids = the abstracts graded as this-drug-this-disease evidence (strength/direction
    # grade over these); contaminated_pmids = the excluded ones. Renderers show an "N excluded" note.
    relevant_pmids: list[str] = []
    contaminated_pmids: list[str] = []
    paper_check_failures: dict[str, PaperCheck] = {}
    # neutral_pmids = relevant abstracts with NO efficacy result (PK / safety-only / mechanism),
    # labeled "neutral" by the direction sub-call. They do not count toward study_count and may be cited in
    # the narrative as context, but are in NEITHER supporting nor contradicting. Surfaced so a reader
    # can see why a cited PMID is in neither list (rather than appearing dropped).
    neutral_pmids: list[str] = []
    # Relevant papers graded "contradicting" whose study gave the drug to people and is not a pilot (per-paper grade:
    # is_human, is_interventional, not is_pilot). Built in code. Only these may close a signal on literature: the
    # metformin x Parkinson pair closed on retrospective cohorts, a genetic-proxy study and a 60-patient pilot.
    contradicting_trial_pmids: list[str] = []
    # Relevant PMID -> the ClinicalTrials.gov numbers its grade names. PMIDs naming none are omitted. Built in code.
    pmid_registry_ids: dict[str, list[str]] = {}
    # NCT number -> the contradicting_trial_pmids that are the primary report of that trial. Built in code.
    negative_trial_reports: dict[str, list[str]] = {}
    # Same-trial merge: lead PMID -> other papers citing the same NCT numbers with the same graded direction. The
    # secondary reports were not sent to synthesis and appear in no other list; the group counts once in study_count.
    secondary_report_pmids: dict[str, list[str]] = {}
    # Papers that passed both gates and were graded but were left out of the synthesis sample by the cap. They appear in
    # no other list.
    screened_not_selected_pmids: list[str] = []
    # Relevant PMID -> the study design its grade records (e.g. "pooled analysis or meta-analysis of controlled trials").
    # Built in code from the per-paper grades, so the card writer can tell a pooled or post-hoc result from a trial's
    # primary result.
    pmid_designs: dict[str, str] = {}
    # Populated by a SEPARATE safety-focused search+summarize pass (services/retrieval.py
    # RetrievalService.safety_search / summarize_safety) — reranks the SAME PMID pool by
    # relevance to adverse events/safety rather than efficacy. "" / [] means no abstract in the
    # safety-reranked pool contained safety-relevant content (not "drug is safe").
    # DRUG-LEVEL safety blurb — the drug's drug-wide safety signal (~identical across candidates;
    # the supervisor collapses these into one shown once at the top of the report). "" = no signal.
    safety_summary: str = ""
    regulatory_safety_summary: str = ""
    regulatory_safety_full_labels: str = ""
    pharmacovigilance_summary: str = ""
    literature_safety_summary: str = ""
    label_safety_available: bool | None = None
    safety_pmids: list[str] = []
    # Severity of the DRUG-LEVEL safety signal. Production: deterministic from OT warning_type
    # (withdrawn / black_box, else serious when an OT AE signal exists). Holdout (OT suppressed):
    # LLM-picked from pre-cutoff literature (serious / moderate). "none" = no signal.
    safety_severity: (
        Literal["withdrawn", "black_box", "serious", "moderate", "none"] | None
    ) = None
    # DISEASE-SPECIFIC safety — whether the disease-scoped literature reports a harm for THIS drug
    # IN THIS INDICATION's context (validated concrete question, not the fuzzy "unique to disease").
    # Drives the per-candidate report/table flag. None means there was no usable disease-scoped
    # evidence or the classification was unavailable. False means the supplied papers were
    # successfully reviewed and none reported a concrete attributable harm.
    indication_harm: bool | None = None
    indication_harm_summary: str = ""
    indication_harm_pmids: list[str] = []
    # The same harms as indication_harm_summary, one entry per paper, so a reader can see which quote came from which PMID.
    indication_harm_findings: list[IndicationHarmFinding] = []

    @field_validator(
        "supporting_pmids",
        "contradicting_pmids",
        "relevant_pmids",
        "contaminated_pmids",
        "neutral_pmids",
        "screened_not_selected_pmids",
        "safety_pmids",
        "indication_harm_pmids",
        mode="before",
    )
    @classmethod
    def coerce_pmids_to_str(cls, v: Any) -> list[str]:
        if isinstance(v, list):
            return [str(item) for item in v]
        return v

    @model_validator(mode="before")
    @classmethod
    def coerce_nones(cls, values: dict[str, Any]) -> dict[str, Any]:
        for field_name, field_info in cls.model_fields.items():
            if values.get(field_name) is None and field_info.default is not None:
                values[field_name] = field_info.default
        return values

    @computed_field  # type: ignore[prop-decorator]
    @property
    def status(self) -> str:
        """Literature-status label from strength, direction and evidence basis, e.g. "Strong · supports"."""
        # Outside drug_specific, synthesis forces strength and direction to "none", so the basis is the whole label.
        if self.evidence_basis == "approved":
            return LITERATURE_STATUS_APPROVED
        if self.evidence_basis == "class_level":
            return LITERATURE_STATUS_CLASS_LEVEL
        if self.strength == "none":
            return LITERATURE_STATUS_NONE
        label = self.strength.capitalize()
        if self.direction != "none":
            label += f" · {LITERATURE_STATUS_DIRECTION[self.direction]}"
        if self.is_animal_only is True:
            label += LITERATURE_STATUS_ANIMAL_SUFFIX
        return label

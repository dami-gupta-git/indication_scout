"""Unit tests for the markdown report formatter.

Covers the clinical-trials section rewrite (search / completed / terminated /
landscape / approval) and the top-level format_report assembly.
"""

import pytest

from indication_scout.agents.clinical_trials.clinical_trials_output import (
    ClinicalTrialsOutput,
    TrialRelevanceCoverage,
)
from indication_scout.agents.literature.literature_output import LiteratureOutput
from indication_scout.agents.supervisor.supervisor_output import (
    CandidateBlurb,
    CandidateFindings,
    SupervisorOutput,
)
from indication_scout.models.model_clinical_trials import (
    ApprovalCheck,
    CompetitorEntry,
    CompletedTrialsResult,
    IndicationLandscape,
    SearchTrialsResult,
    TerminatedTrialsResult,
    Trial,
    TrialLiteratureLinks,
)
from indication_scout.models.model_evidence_summary import (
    EvidenceSummary,
    IndicationHarmFinding,
)
from indication_scout.report.format_report import (
    _fmt_clinical_trials,
    _fmt_literature,
    _render_blurb,
    format_report,
)


def _coverage(
    *, total: int, relevant: int, contaminated: int, retrieved: int
) -> TrialRelevanceCoverage:
    classified = relevant + contaminated
    return TrialRelevanceCoverage(
        registry_query_matches=total,
        retrieved_records=retrieved,
        classified_records=classified,
        relevant_records=relevant,
        contaminated_records=contaminated,
        unreviewed_records=max(total - classified, 0),
        coverage_complete=total == retrieved == classified,
        relevant_by_status={},
    )


def test_fmt_literature_renders_direction_and_both_pmid_lists():
    lit = LiteratureOutput(
        evidence_summary=EvidenceSummary(
            summary="Gefitinib showed no benefit (PMID: 16062074).",
            study_count=4,
            strength="strong",
            direction="contradicts",
            key_findings=["No PFS benefit (PMID: 16062074)"],
            supporting_pmids=["21220480"],
            contradicting_pmids=["16062074", "18667394"],
        )
    )
    out = _fmt_literature(lit)
    assert "**Literature status:** Strong · against" in out
    assert "**Relevant studies:** 4" in out
    assert "**Supporting PMIDs:** [21220480]" in out
    assert "**Contradicting PMIDs:** [16062074]" in out
    assert "18667394" in out


def test_fmt_literature_names_failed_checks_by_pmid():
    lit = LiteratureOutput(
        evidence_summary=EvidenceSummary(
            paper_check_failures={
                "123": "drug identity",
                "456": "disease treatment",
                "789": "evidence grade",
            },
        )
    )
    assert _fmt_literature(lit).splitlines()[-5:] == [
        "",
        "**Papers excluded because a check failed:**",
        "- [123](https://pubmed.ncbi.nlm.nih.gov/123/) — drug identity",
        "- [456](https://pubmed.ncbi.nlm.nih.gov/456/) — disease treatment",
        "- [789](https://pubmed.ncbi.nlm.nih.gov/789/) — evidence grade",
    ]


def test_fmt_literature_renders_one_bullet_per_indication_harm():
    lit = LiteratureOutput(
        evidence_summary=EvidenceSummary(
            indication_harm=True,
            indication_harm_summary="Disease-scoped literature reported: ... (PMIDs: 111, 222).",
            indication_harm_pmids=["111", "222"],
            indication_harm_findings=[
                IndicationHarmFinding(
                    pmid="111",
                    adverse_outcome="Nausea",
                    evidence_quote="Nausea was common.",
                ),
                IndicationHarmFinding(
                    pmid="222",
                    adverse_outcome="Hypoglycaemia",
                    evidence_quote="Hypoglycaemia rose.",
                ),
            ],
        )
    )
    out = _fmt_literature(lit)
    assert out.splitlines()[-4:] == [
        "⚠️ **Indication-specific safety:**",
        "",
        '- **Nausea** — "Nausea was common." ([111](https://pubmed.ncbi.nlm.nih.gov/111/))',
        '- **Hypoglycaemia** — "Hypoglycaemia rose." ([222](https://pubmed.ncbi.nlm.nih.gov/222/))',
    ]
    assert "Indication-specific safety PMIDs" not in out


def test_fmt_clinical_trials_reports_failed_checks():
    ct = ClinicalTrialsOutput(
        disease_check_failed_nct_ids=["NCT00000001", "NCT00000002"],
        trial_check_failures={
            "NCT00000002": "disease treatment",
            "NCT00000003": "drug role",
            "NCT00000004": "approved subtype",
        },
    )
    assert _fmt_clinical_trials(ct).strip().splitlines() == [
        "**Trials excluded because a check failed:**",
        "- [NCT00000001](https://clinicaltrials.gov/study/NCT00000001) — disease treatment",
        "- [NCT00000002](https://clinicaltrials.gov/study/NCT00000002) — disease treatment",
        "- [NCT00000003](https://clinicaltrials.gov/study/NCT00000003) — drug role",
        "- [NCT00000004](https://clinicaltrials.gov/study/NCT00000004) — approved subtype",
    ]


def test_fmt_literature_omits_direction_none_and_empty_contradicting():
    lit = LiteratureOutput(
        evidence_summary=EvidenceSummary(
            summary="Supports repurposing (PMID: 12345678).",
            study_count=3,
            strength="moderate",
            direction="none",
            supporting_pmids=["12345678"],
        )
    )
    out = _fmt_literature(lit)
    assert "**Literature status:** Moderate\n" in out
    assert "contradicts" not in out
    assert "Contradicting PMIDs" not in out


def test_fmt_literature_class_level_basis_renders_class_status():
    """class_level evidence_basis must NOT render a bare strength/direction (the Parkinson bug);
    the status line says 'Drug class only' instead."""
    lit = LiteratureOutput(
        evidence_summary=EvidenceSummary(
            summary="GLP-1 class RCTs in Parkinson's; no direct semaglutide evidence.",
            study_count=4,
            strength="none",
            direction="none",
            evidence_basis="class_level",
            supporting_pmids=["38598572"],
        )
    )
    out = _fmt_literature(lit)
    assert "**Literature status:** Drug class only" in out
    # the prose still renders, but the line must not read as direct drug strength
    assert "**Literature status:** None" not in out


def test_fmt_clinical_trials_labels_negative_results_and_lists_disagreements():
    """Every labelled trial is listed once under the summary with a PubMed link, trial rows carry no label, and each
    disagreement is listed with linked NCT numbers and PMIDs."""
    ct = ClinicalTrialsOutput(
        completed=CompletedTrialsResult(
            total_count=2,
            trials=[
                Trial(
                    nct_id="NCT01101438",
                    title="Metformin vs placebo",
                    phase="Phase 3",
                    overall_status="COMPLETED",
                ),
                Trial(
                    nct_id="NCT00000002",
                    title="Other trial",
                    phase="Phase 2",
                    overall_status="COMPLETED",
                ),
            ],
        ),
        relevant_nct_ids=["NCT01101438", "NCT00000002"],
        literature_links=TrialLiteratureLinks(
            negative_results={"NCT01101438": ["35608580"]},
            excluded_with_paper={"NCT00000003": ["11111111", "22222222"]},
            not_returned={"NCT00000004": ["33333333"]},
        ),
    )

    assert _fmt_clinical_trials(ct).strip().splitlines() == [
        "**Negative result reported for this drug:**",
        "- [NCT01101438](https://clinicaltrials.gov/study/NCT01101438) — PMID "
        "[35608580](https://pubmed.ncbi.nlm.nih.gov/35608580/)",
        "",
        "**Completed-trial query:** Relevance coverage unavailable",
        "- [NCT01101438](https://clinicaltrials.gov/study/NCT01101438) — Metformin vs placebo (Phase 3, COMPLETED)",
        "- [NCT00000002](https://clinicaltrials.gov/study/NCT00000002) — Other trial (Phase 2, COMPLETED)",
        "",
        "**Where the literature and the trial records disagree:**",
        "_A paper was counted as evidence but its trial was excluded:_",
        "- [NCT00000003](https://clinicaltrials.gov/study/NCT00000003) — PMID "
        "[11111111](https://pubmed.ncbi.nlm.nih.gov/11111111/), [22222222](https://pubmed.ncbi.nlm.nih.gov/22222222/)",
        "_A paper names a trial the registry search did not return:_",
        "- [NCT00000004](https://clinicaltrials.gov/study/NCT00000004) — PMID "
        "[33333333](https://pubmed.ncbi.nlm.nih.gov/33333333/)",
    ]


def test_fmt_clinical_trials_empty_links_render_as_without_links():
    kwargs = {
        "completed": CompletedTrialsResult(
            total_count=1,
            trials=[Trial(nct_id="NCT00000002", title="Other trial", phase="Phase 2")],
        ),
        "relevant_nct_ids": ["NCT00000002"],
    }
    assert _fmt_clinical_trials(
        ClinicalTrialsOutput(**kwargs, literature_links=TrialLiteratureLinks())
    ) == _fmt_clinical_trials(ClinicalTrialsOutput(**kwargs))


def test_fmt_clinical_trials_empty_returns_placeholder():
    out = ClinicalTrialsOutput()
    rendered = _fmt_clinical_trials(out)
    assert rendered == "_No clinical trials data available._"


def test_fmt_clinical_trials_summary_only():
    out = ClinicalTrialsOutput(summary="Drug already approved for this indication.")
    rendered = _fmt_clinical_trials(out)
    assert rendered == "Drug already approved for this indication."


def test_fmt_clinical_trials_approval_is_approved():
    out = ClinicalTrialsOutput(
        approval=ApprovalCheck(
            is_approved=True,
            label_found=True,
            matched_indication="Type 2 Diabetes Mellitus",
            drug_names_checked=["semaglutide", "ozempic"],
        )
    )
    rendered = _fmt_clinical_trials(out)
    assert "**FDA approval:** Approved (Type 2 Diabetes Mellitus)" in rendered


def test_fmt_clinical_trials_approval_label_found_not_approved():
    out = ClinicalTrialsOutput(
        approval=ApprovalCheck(
            is_approved=False,
            label_found=True,
            matched_indication=None,
            drug_names_checked=["semaglutide"],
        )
    )
    rendered = _fmt_clinical_trials(out)
    assert "**FDA approval:** Not found on FDA label for this indication" in rendered


def test_fmt_clinical_trials_approval_combination_only():
    """A combination-only candidate states the combination approval instead of "Not found on FDA label"."""
    out = ClinicalTrialsOutput(
        approval=ApprovalCheck(
            is_approved=False,
            label_found=True,
            matched_indication=None,
            drug_names_checked=["bupropion"],
        )
    )
    rendered = _fmt_clinical_trials(out, "obesity disorder", "combination_only")
    assert (
        "**FDA approval:** Approved for this indication only as part of a combination product, "
        "not as this drug alone"
    ) in rendered
    assert "Not found on FDA label" not in rendered


def test_fmt_clinical_trials_approval_no_label():
    out = ClinicalTrialsOutput(
        approval=ApprovalCheck(
            is_approved=False,
            label_found=False,
            matched_indication=None,
            drug_names_checked=["aducanumab", "aduhelm"],
        )
    )
    rendered = _fmt_clinical_trials(out)
    assert "No FDA label found for aducanumab, aduhelm" in rendered
    assert "status undetermined" in rendered


def test_fmt_clinical_trials_approval_inconclusive():
    """An inconclusive check renders its own line and never reads as "Not found on FDA label"."""
    out = ClinicalTrialsOutput(
        approval=ApprovalCheck(
            is_approved=False,
            label_found=False,
            inconclusive=True,
            matched_indication=None,
            drug_names_checked=["semaglutide"],
        )
    )
    rendered = _fmt_clinical_trials(out)
    assert (
        "**FDA approval:** Could not be checked (label text unavailable or unreadable)"
        in rendered
    )
    assert "Not found on FDA label" not in rendered
    assert "No FDA label found" not in rendered


def test_fmt_clinical_trials_lists_combination_only_trials_apart_from_exclusions():
    out = ClinicalTrialsOutput(
        contaminated_nct_ids=["NCT00000009"],
        exclusion_reasons={"NCT00000009": "drug not given"},
        combination_nct_ids=["NCT03539900", "NCT03047005"],
    )
    rendered = _fmt_clinical_trials(out)
    assert "_Excluded — drug not given: NCT00000009._" in rendered
    assert (
        "_2 trial(s) give the drug only together with another drug, with no arm isolating it; not counted as "
        "evidence for the drug alone: NCT03539900, NCT03047005._"
    ) in rendered


def test_fmt_clinical_trials_search_renders_total():
    out = ClinicalTrialsOutput(
        search=SearchTrialsResult(
            total_count=12,
            by_status={"RECRUITING": 5, "ACTIVE_NOT_RECRUITING": 4, "WITHDRAWN": 3},
            trials=[],
        ),
        search_coverage=_coverage(total=12, relevant=0, contaminated=0, retrieved=0),
    )
    rendered = _fmt_clinical_trials(out)
    assert "**All-status query:** at least 0 relevant among 0 reviewed" in rendered
    assert "12 registry query matches, 12 not reviewed" in rendered
    assert "recruiting" not in rendered.lower()
    assert "withdrawn" not in rendered.lower()


def test_fmt_clinical_trials_search_whitespace():
    out = ClinicalTrialsOutput(
        search=SearchTrialsResult(total_count=0, by_status={}, trials=[]),
        search_coverage=_coverage(total=0, relevant=0, contaminated=0, retrieved=0),
    )
    rendered = _fmt_clinical_trials(out)
    assert "**All-status query:** 0 relevant trial(s); 0 excluded" in rendered
    assert "Whitespace: no trials found for this drug × indication pair." in rendered


@pytest.mark.parametrize(
    "route, expected_line, absent_line",
    [
        (
            "ot_synonym",
            "- _No trials found under the broader term Amphetamine-Related Disorders; the exact indication was not "
            "searchable._",
            "Whitespace",
        ),
        (
            "label",
            "- _Whitespace: no trials found for this drug × indication pair._",
            "broader term",
        ),
    ],
)
def test_fmt_clinical_trials_zero_relevant_wording_by_route(
    route, expected_line, absent_line
):
    """With no relevant trials, a search made under an Open Targets synonym's broader MeSH term says so instead of
    reporting the pair as whitespace."""
    out = ClinicalTrialsOutput(
        search=SearchTrialsResult(
            total_count=0,
            by_status={},
            trials=[],
            resolution_status="resolved",
            resolution_route=route,
            resolution_term="Amphetamine-Related Disorders",
        ),
        search_coverage=_coverage(total=0, relevant=0, contaminated=0, retrieved=0),
    )

    rendered = _fmt_clinical_trials(out)

    assert "**All-status query:** 0 relevant trial(s); 0 excluded" in rendered
    assert expected_line in rendered
    assert absent_line not in rendered


def test_fmt_clinical_trials_unresolved_search_is_not_reported_as_zero():
    out = ClinicalTrialsOutput(
        search=SearchTrialsResult(resolution_status="unresolved"),
        completed=CompletedTrialsResult(),
        terminated=TerminatedTrialsResult(),
    )

    rendered = _fmt_clinical_trials(out)

    assert "**Trial activity:** Not searched" in rendered
    assert "disease name could not be resolved to a MeSH descriptor" in rendered
    assert "Trial status is unknown" in rendered
    assert "0 relevant" not in rendered
    assert "Registry query matches" not in rendered
    assert "Whitespace" not in rendered
    assert "Completed trials" not in rendered
    assert "Terminated trials" not in rendered


def test_fmt_clinical_trials_completed_renders_count_and_top_trials():
    trial = Trial(
        nct_id="NCT04567890",
        title="Semaglutide in NASH",
        phase="Phase 3",
        overall_status="Completed",
    )
    out = ClinicalTrialsOutput(
        completed=CompletedTrialsResult(
            total_count=7,
            trials=[trial],
        ),
        completed_coverage=_coverage(total=7, relevant=1, contaminated=0, retrieved=1),
        relevant_nct_ids=["NCT04567890"],
    )
    rendered = _fmt_clinical_trials(out)
    assert "**Completed-trial query:** at least 1 relevant among 1 reviewed" in rendered
    assert "7 registry query matches, 6 not reviewed" in rendered
    assert (
        "[NCT04567890](https://clinicaltrials.gov/study/NCT04567890) — Semaglutide in NASH (Phase 3, Completed)"
        in rendered
    )


def test_fmt_clinical_trials_completed_caps_at_ten():
    trials = [
        Trial(
            nct_id=f"NCT{i:08d}",
            title=f"Trial {i}",
            phase="Phase 2",
            overall_status="Completed",
        )
        for i in range(15)
    ]
    out = ClinicalTrialsOutput(
        completed=CompletedTrialsResult(total_count=15, trials=trials),
        completed_coverage=_coverage(
            total=15, relevant=15, contaminated=0, retrieved=15
        ),
        relevant_nct_ids=[trial.nct_id for trial in trials],
    )
    rendered = _fmt_clinical_trials(out)
    assert "NCT00000009" in rendered
    assert "NCT00000010" not in rendered


def test_fmt_clinical_trials_completed_skips_contaminated_examples():
    # The CT agent flagged the two PAH trials as contamination (different indication).
    # The rendered examples must skip them, and the header must distinguish evidence from query coverage.
    pah_a = Trial(
        nct_id="NCT00303459",
        title="Bosentan + Sildenafil in PAH",
        phase="Phase 4",
        overall_status="Completed",
    )
    pah_b = Trial(
        nct_id="NCT00644605",
        title="Sildenafil in PAH",
        phase="Phase 3",
        overall_status="Completed",
    )
    systemic = Trial(
        nct_id="NCT00150358",
        title="Sildenafil in Hypertensive Men",
        phase="Phase 4",
        overall_status="Completed",
    )
    out = ClinicalTrialsOutput(
        completed=CompletedTrialsResult(
            total_count=64,
            trials=[pah_a, pah_b, systemic],
        ),
        contaminated_nct_ids=["NCT00303459", "NCT00644605"],
        relevant_nct_ids=["NCT00150358"],
        completed_coverage=_coverage(total=64, relevant=1, contaminated=2, retrieved=3),
    )
    rendered = _fmt_clinical_trials(out)
    assert "**Completed-trial query:** at least 1 relevant among 3 reviewed" in rendered
    assert "64 registry query matches, 61 not reviewed" in rendered
    # Contaminated PAH trials are still named in the "excluded" line at the top, but NOT
    # rendered as completed-trial examples. Scope the check to the trial-table region.
    table = rendered.split("**Completed-trial query")[1]
    assert "NCT00303459" not in table
    assert "NCT00644605" not in table
    # The genuinely relevant systemic-hypertension trial surfaces.
    assert (
        "[NCT00150358](https://clinicaltrials.gov/study/NCT00150358) — "
        "Sildenafil in Hypertensive Men (Phase 4, Completed)" in table
    )


def test_fmt_clinical_trials_groups_excluded_trials_by_reason():
    """Each excluded trial is listed under the check that excluded it (bupropion x bipolar disorder, 2026-11-26: three
    trials that never give bupropion were shown as "excluded as a different indication"), in reason order. A payload
    saved before reasons were recorded lists its trials as "reason not recorded"."""
    out = ClinicalTrialsOutput(
        contaminated_nct_ids=[
            "NCT00531518",
            "NCT00593099",
            "NCT00621777",
            "NCT01811147",
            "NCT02893371",
            "NCT09999999",
        ],
        exclusion_reasons={
            "NCT00531518": "does not test the drug as a treatment for this disease",
            "NCT00593099": "does not test the drug as a treatment for this disease",
            "NCT00621777": "drug not given",
            "NCT01811147": "drug not given",
            "NCT02893371": "not an interventional trial",
        },
        relevance_reasoning="Relevant trials: none. Excluded trials: NCT00531518.",
    )
    assert _fmt_clinical_trials(out).strip().splitlines() == [
        "_Excluded — not an interventional trial: NCT02893371._",
        "",
        "_Excluded — drug not given: NCT00621777, NCT01811147._",
        "",
        "_Excluded — does not test the drug as a treatment for this disease: NCT00531518, NCT00593099._",
        "",
        "_Excluded — reason not recorded: NCT09999999._",
    ]


def test_fmt_clinical_trials_no_why_note_when_nothing_excluded():
    # No exclusions → no "Why:" note, even if the agent wrote a relevance_reasoning string.
    out = ClinicalTrialsOutput(
        completed=CompletedTrialsResult(
            total_count=1,
            trials=[Trial(nct_id="NCT04567890", title="Drug in X", phase="Phase 3")],
        ),
        contaminated_nct_ids=[],
        relevance_reasoning="All trials are relevant.",
    )
    rendered = _fmt_clinical_trials(out)
    assert "_Why:" not in rendered


def test_fmt_clinical_trials_terminated_skips_contaminated_examples():
    pah = Trial(
        nct_id="NCT02060487",
        title="Oral Sildenafil on Mortality in PAH",
        phase="Phase 4",
        why_stopped="Primary objective met at interim analysis",
    )
    systemic = Trial(
        nct_id="NCT01392638",
        title="Sildenafil in Resistant Hypertension",
        phase="Phase 2",
        why_stopped="Slow enrollment",
    )
    out = ClinicalTrialsOutput(
        terminated=TerminatedTrialsResult(total_count=18, trials=[pah, systemic]),
        contaminated_nct_ids=["NCT02060487"],
        relevant_nct_ids=["NCT01392638"],
        terminated_coverage=_coverage(
            total=18, relevant=1, contaminated=1, retrieved=2
        ),
    )
    rendered = _fmt_clinical_trials(out)
    assert (
        "**Terminated-trial query:** at least 1 relevant among 2 reviewed" in rendered
    )
    assert "18 registry query matches, 16 not reviewed" in rendered
    table = rendered.split("**Terminated-trial query")[1]
    assert "NCT02060487" not in table
    assert "NCT01392638" in table


def test_fmt_clinical_trials_filters_contaminated_examples_but_lists_relevant():
    # No more whole-table suppression for contaminated candidates: the per-trial relevance gate
    # already tagged the contaminated NCTs (contaminated_nct_ids), so the renderer filters those
    # examples but STILL lists the relevant trial and reports the verbatim total. (Hypertension:
    # the PAH trial is contaminated; a real systemic-HTN trial is kept.)
    pah = Trial(
        nct_id="NCT00323297",
        title="Sildenafil + Bosentan in PAH",
        phase="Phase 4",
        overall_status="Completed",
    )
    systemic = Trial(
        nct_id="NCT00223717",
        title="Sildenafil in Supine Hypertension of Autonomic Failure",
        phase="Phase 2",
        overall_status="Completed",
    )
    out = ClinicalTrialsOutput(
        completed=CompletedTrialsResult(total_count=64, trials=[pah, systemic]),
        contaminated_nct_ids=["NCT00323297"],
        exclusion_reasons={"NCT00323297": "studies an approved use"},
        relevant_nct_ids=["NCT00223717"],
        completed_coverage=_coverage(total=64, relevant=1, contaminated=1, retrieved=2),
    )
    rendered = _fmt_clinical_trials(out, "hypertension")
    assert "**Completed-trial query:** at least 1 relevant among 2 reviewed" in rendered
    assert "overlaps an approved related indication" not in rendered
    # The relevant systemic-HTN trial IS listed as an example.
    assert "NCT00223717" in rendered
    # The contaminated PAH trial is filtered from the example LIST (its clickable study link),
    # though it is still named in the exclusion note under its reason.
    assert "study/NCT00323297" not in rendered
    assert "_Excluded — studies an approved use: NCT00323297._" in rendered


def test_fmt_clinical_trials_lists_trials_normally():
    # A candidate with no contamination renders the example tables normally.
    trial = Trial(
        nct_id="NCT04567890",
        title="Drug in Crohn's",
        phase="Phase 3",
        overall_status="Completed",
    )
    out = ClinicalTrialsOutput(
        completed=CompletedTrialsResult(total_count=3, trials=[trial]),
        completed_coverage=_coverage(total=3, relevant=1, contaminated=0, retrieved=1),
        relevant_nct_ids=["NCT04567890"],
    )
    rendered = _fmt_clinical_trials(out, "crohn's disease")
    assert "NCT04567890" in rendered


def test_fmt_clinical_trials_terminated_with_why_stopped():
    trial = Trial(
        nct_id="NCT01112233",
        title="Cardio Trial",
        phase="Phase 2",
        why_stopped="Sponsor decision due to slow enrollment",
    )
    out = ClinicalTrialsOutput(
        terminated=TerminatedTrialsResult(total_count=1, trials=[trial]),
        terminated_coverage=_coverage(total=1, relevant=1, contaminated=0, retrieved=1),
        relevant_nct_ids=["NCT01112233"],
    )
    rendered = _fmt_clinical_trials(out)
    assert "**Terminated-trial query:** 1 relevant trial(s); 0 excluded" in rendered
    assert (
        "[NCT01112233](https://clinicaltrials.gov/study/NCT01112233) Cardio Trial (Phase 2)"
        " [enrollment] — *Sponsor decision due to slow enrollment*" in rendered
    )


def test_fmt_clinical_trials_terminated_unknown_when_no_why_stopped():
    trial = Trial(nct_id="NCT09998888", title="Mystery Stop", phase="Phase 1")
    out = ClinicalTrialsOutput(
        terminated=TerminatedTrialsResult(total_count=1, trials=[trial]),
        terminated_coverage=_coverage(total=1, relevant=1, contaminated=0, retrieved=1),
        relevant_nct_ids=["NCT09998888"],
    )
    rendered = _fmt_clinical_trials(out)
    assert (
        "[NCT09998888](https://clinicaltrials.gov/study/NCT09998888) Mystery Stop (Phase 1) [unknown]"
        in rendered
    )


def test_fmt_clinical_trials_terminated_zero_count_renders_nothing_for_section():
    out = ClinicalTrialsOutput(
        terminated=TerminatedTrialsResult(total_count=0, trials=[])
    )
    rendered = _fmt_clinical_trials(out)
    assert "Terminated trials" not in rendered


@pytest.mark.skip(
    reason="Competitive landscape rendering in the report is deferred; the data is still "
    "surfaced in the UI (Clinical Trials tab). See PLAN_react.md."
)
def test_fmt_clinical_trials_landscape_renders_competitors():
    out = ClinicalTrialsOutput(
        landscape=IndicationLandscape(
            total_trial_count=42,
            competitors=[
                CompetitorEntry(
                    sponsor="Novo Nordisk",
                    drug_name="Semaglutide",
                    max_phase="Phase 3",
                    trial_count=8,
                ),
                CompetitorEntry(
                    sponsor="Eli Lilly",
                    drug_name="Tirzepatide",
                    max_phase="Phase 3",
                    trial_count=5,
                ),
            ],
        )
    )
    rendered = _fmt_clinical_trials(out)
    assert "**Competitive landscape (2 competitors):**" in rendered
    assert "Semaglutide (Novo Nordisk) — Phase 3, 8 trial(s)" in rendered
    assert "Tirzepatide (Eli Lilly) — Phase 3, 5 trial(s)" in rendered


def test_format_report_full_assembly():
    """End-to-end: confirms all sections render, ordering is correct, and the
    Summary's ranked entries pull blurbs from disease_findings."""
    output = SupervisorOutput(
        drug_name="semaglutide",
        candidate_diseases=["NASH", "Alzheimer's disease"],
        summary=(
            "1. NASH — literature: moderate, 4 PMIDs; trials: 5 total, 2 completed, "
            "0 terminated\n"
        ),
        top_diseases=["NASH"],
        disease_findings=[
            CandidateFindings(
                disease="NASH",
                source="both",
                literature=LiteratureOutput(
                    evidence_summary=EvidenceSummary(
                        summary="Multiple Phase 2 trials show histological improvement.",
                        study_count=4,
                        strength="moderate",
                        key_findings=["MASH resolution in ~60% of patients"],
                        supporting_pmids=["12345678"],
                    )
                ),
                clinical_trials=ClinicalTrialsOutput(
                    summary="Active development pipeline.",
                    search=SearchTrialsResult(
                        total_count=5,
                        by_status={"RECRUITING": 2, "ACTIVE_NOT_RECRUITING": 3},
                        trials=[],
                    ),
                    search_coverage=_coverage(
                        total=5, relevant=0, contaminated=0, retrieved=0
                    ),
                ),
                blurb=CandidateBlurb(
                    stage="Phase 3",
                    literature="Moderate, 4 trials",
                    prose="NASH is the lead repurposing target. Phase 3 readout near.",
                ),
            ),
        ],
    )

    rendered = format_report(output)

    assert "# IndicationScout Report: Semaglutide" in rendered
    assert "## Summary" in rendered
    assert "1. NASH" in rendered
    assert "**Stage**" in rendered
    assert "| **Literature status** | Moderate |" in rendered
    assert "Phase 3" in rendered
    assert "NASH is the lead repurposing target." in rendered
    assert "## Diseases Considered" in rendered
    assert "- **NASH** ✓ investigated" in rendered
    assert "- **Alzheimer's Disease** not investigated" in rendered
    assert "## Findings by Disease" in rendered
    # Per-disease nests under the H2 "Findings by Disease" → H3, subsections → H4.
    assert "### NASH" in rendered
    assert "_(source:" not in rendered
    assert "#### Literature" in rendered
    assert "**Literature status:** Moderate" in rendered
    assert "[12345678](https://pubmed.ncbi.nlm.nih.gov/12345678/)" in rendered
    assert "#### Clinical Trials" in rendered
    assert "**All-status query:** at least 0 relevant among 0 reviewed" in rendered
    assert "5 registry query matches, 5 not reviewed" in rendered


def test_format_report_summary_ranks_top_diseases_in_order():
    """Summary numbers entries 1.., 2.., ... in top_diseases order."""
    output = SupervisorOutput(
        drug_name="testdrug",
        candidate_diseases=["Disease A", "Disease B", "Disease C"],
        top_diseases=["Disease B", "Disease A"],
        disease_findings=[
            CandidateFindings(
                disease="Disease B",
                source="competitor",
                blurb=CandidateBlurb(prose="B prose."),
            ),
            CandidateFindings(
                disease="Disease A",
                source="mechanism",
                blurb=CandidateBlurb(prose="A prose."),
            ),
        ],
    )

    rendered = format_report(output)

    assert "1. Disease B" in rendered
    assert "2. Disease A" in rendered
    assert rendered.index("1. Disease B") < rendered.index("2. Disease A")
    assert "B prose." in rendered
    assert "A prose." in rendered


def test_format_report_findings_extras_render_after_top():
    """A finding that isn't in top_diseases still appears in Candidate Findings."""
    output = SupervisorOutput(
        drug_name="testdrug",
        candidate_diseases=["Top Disease", "Extra Disease"],
        top_diseases=["Top Disease"],
        disease_findings=[
            CandidateFindings(
                disease="Top Disease",
                source="competitor",
                blurb=CandidateBlurb(prose="Top prose."),
            ),
            CandidateFindings(disease="Extra Disease", source="mechanism"),
        ],
    )

    rendered = format_report(output)

    # Top disease is the only one ranked in the Summary.
    assert "1. Top Disease" in rendered
    assert "1. Extra Disease" not in rendered
    assert "2. Extra Disease" not in rendered
    # Both findings appear under Candidate Findings (H3 under the H2 section).
    assert "### Top Disease" in rendered
    assert "### Extra Disease" in rendered


def test_format_report_no_candidates_or_findings():
    output = SupervisorOutput(drug_name="metformin")
    rendered = format_report(output)
    assert "# IndicationScout Report: Metformin" in rendered
    assert "_No summary produced._" in rendered
    assert "_No candidates surfaced._" in rendered
    assert "_No candidate findings produced._" in rendered


def test_format_report_unknown_drug_name_default():
    output = SupervisorOutput()
    rendered = format_report(output)
    assert "# IndicationScout Report: Unknown Drug" in rendered


def test_fmt_clinical_trials_truncates_with_disclosure():
    """When the relevant completed list exceeds the render cap (10), the body lists the first
    10 and discloses the remainder so the count can't read as the full list (gefitinib ×
    breast cancer shape: 18 relevant completed, only 10 shown)."""
    trials = [
        Trial(
            nct_id=f"NCT{i:08d}",
            title=f"Study {i}",
            phase="Phase 2",
            overall_status="COMPLETED",
        )
        for i in range(18)
    ]
    out = ClinicalTrialsOutput(
        completed=CompletedTrialsResult(total_count=18, trials=trials),
        completed_coverage=_coverage(
            total=18, relevant=18, contaminated=0, retrieved=18
        ),
        relevant_nct_ids=[trial.nct_id for trial in trials],
    )
    rendered = _fmt_clinical_trials(out)
    # First 10 listed, 11th not.
    assert "NCT00000009" in rendered
    assert "NCT00000010" not in rendered
    # Disclosure line present with correct remainder and totals.
    assert "and 8 more relevant completed trial(s) not listed" in rendered
    assert "showing first 10 of 18" in rendered


def test_fmt_clinical_trials_no_truncation_note_at_or_below_cap():
    """Exactly 10 relevant trials → all shown, no truncation disclosure."""
    trials = [
        Trial(
            nct_id=f"NCT{i:08d}",
            title=f"Study {i}",
            phase="Phase 2",
            overall_status="COMPLETED",
        )
        for i in range(10)
    ]
    out = ClinicalTrialsOutput(
        completed=CompletedTrialsResult(total_count=10, trials=trials),
        completed_coverage=_coverage(
            total=10, relevant=10, contaminated=0, retrieved=10
        ),
        relevant_nct_ids=[trial.nct_id for trial in trials],
    )
    rendered = _fmt_clinical_trials(out)
    assert "more relevant completed trial(s) not listed" not in rendered


def test_fmt_clinical_trials_renders_authoritative_dev_stage_line():
    """The per-disease CT section renders the authoritative development-stage phrase from
    ct.signals.dev_stage — the single source of the phase-tier judgment (the CT prose must not
    judge the tier, so this is the only place it is stated)."""
    from indication_scout.agents.clinical_trials.clinical_trials_output import (
        TrialSignals,
    )

    out = ClinicalTrialsOutput(
        summary="NCT05205928 (Phase 2/Phase 3, COMPLETED) studied semaglutide in T1DM.",
        signals=TrialSignals(dev_stage="completed_phase3"),
    )
    rendered = _fmt_clinical_trials(out)
    assert "**Development stage:** Phase 3 completed for this indication" in rendered
    # the prose still renders below it
    assert "NCT05205928" in rendered


def test_fmt_clinical_trials_no_dev_stage_line_when_no_signals():
    """No signals → no development-stage line (e.g. sub-agent didn't classify relevance)."""
    out = ClinicalTrialsOutput(summary="some prose")
    rendered = _fmt_clinical_trials(out)
    assert "**Development stage:**" not in rendered


def test_format_report_separates_not_ranked_footer_from_blurbs():
    """The 'Not ranked:' footer is a footer line: the separator is emitted before it."""
    output = SupervisorOutput(
        drug_name="testdrug",
        candidate_diseases=["Disease A", "Disease B"],
        top_diseases=["Disease A"],
        disease_findings=[
            CandidateFindings(
                disease="Disease A",
                source="competitor",
                blurb=CandidateBlurb(prose="A prose."),
            ),
        ],
        summary=(
            "Candidates assessed for testdrug:\n1. Disease A\n"
            "Not ranked: Disease B — investigated but absent from the supervisor's ranking"
        ),
    )

    rendered = format_report(output)

    assert (
        "A prose._\n\n---\n\nNot ranked: Disease B — investigated but absent from the "
        "supervisor's ranking"
    ) in rendered


def test_fmt_clinical_trials_states_combined_counts_across_queries():
    out = ClinicalTrialsOutput(
        search=SearchTrialsResult(total_count=5, by_status={}, trials=[]),
        search_coverage=_coverage(total=5, relevant=2, contaminated=1, retrieved=3),
        relevant_nct_ids=["NCT00000001", "NCT00000002", "NCT00000003"],
        contaminated_nct_ids=["NCT00000004", "NCT00000005"],
        combination_nct_ids=["NCT00000006"],
    )
    rendered = _fmt_clinical_trials(out)
    assert (
        "**All registry queries combined:** 3 relevant, 3 excluded (1 combination-only). The lines below count each "
        "registry query separately, and a trial can match more than one." in rendered
    )


def test_fmt_literature_lists_mixed_papers_once_under_their_own_heading():
    lit = LiteratureOutput(
        evidence_summary=EvidenceSummary(
            summary="Mostly supportive (PMID 11111111).",
            study_count=3,
            strength="moderate",
            direction="supports",
            supporting_pmids=["11111111", "33333333"],
            contradicting_pmids=["22222222", "33333333"],
        )
    )
    out = _fmt_literature(lit)
    assert (
        "**Supporting PMIDs:** [11111111](https://pubmed.ncbi.nlm.nih.gov/11111111/)\n"
        in out
    )
    assert (
        "**Contradicting PMIDs:** [22222222](https://pubmed.ncbi.nlm.nih.gov/22222222/)\n"
        in out
    )
    assert (
        "**Mixed (supporting on some outcomes, contradicting on others) PMIDs:** "
        "[33333333](https://pubmed.ncbi.nlm.nih.gov/33333333/)" in out
    )


def test_fmt_clinical_trials_trial_lines_carry_sponsor_badge():
    completed = Trial(
        nct_id="NCT04567890",
        title="Semaglutide in NASH",
        phase="Phase 3",
        overall_status="Completed",
        sponsor_class="INDUSTRY",
    )
    terminated = Trial(
        nct_id="NCT01112233",
        title="Cardio Trial",
        phase="Phase 2",
        sponsor_class="OTHER",
    )
    out = ClinicalTrialsOutput(
        completed=CompletedTrialsResult(total_count=1, trials=[completed]),
        terminated=TerminatedTrialsResult(total_count=1, trials=[terminated]),
        relevant_nct_ids=["NCT04567890", "NCT01112233"],
    )
    rendered = _fmt_clinical_trials(out)
    assert (
        "[NCT04567890](https://clinicaltrials.gov/study/NCT04567890) — Semaglutide in NASH (Phase 3, Completed, Industry)"
        in rendered
    )
    assert (
        "[NCT01112233](https://clinicaltrials.gov/study/NCT01112233) Cardio Trial (Phase 2, Academic)"
        in rendered
    )


@pytest.mark.parametrize(
    "classes, expected_row",
    [
        (
            ["INDUSTRY", "OTHER", "INDUSTRY"],
            "| **Development context** | Industry-sponsored (2 trials) |",
        ),
        (
            ["OTHER", "NIH"],
            "| **Development context** | No industry-sponsored trials identified |",
        ),
    ],
)
def test_render_blurb_development_context_counts_relevant_trials(classes, expected_row):
    trials = [
        Trial(nct_id=f"NCT0000000{i}", sponsor_class=c) for i, c in enumerate(classes)
    ]
    # An irrelevant industry trial must not be counted.
    trials.append(Trial(nct_id="NCT09999999", sponsor_class="INDUSTRY"))
    finding = CandidateFindings(
        disease="NASH",
        source="competitor",
        clinical_trials=ClinicalTrialsOutput(
            completed=CompletedTrialsResult(total_count=len(trials), trials=trials),
            relevant_nct_ids=[t.nct_id for t in trials[:-1]],
        ),
        blurb=CandidateBlurb(stage="Phase 3"),
    )
    assert expected_row in _render_blurb(finding)


def test_render_blurb_omits_development_context_without_sponsor_class():
    finding = CandidateFindings(
        disease="NASH",
        source="competitor",
        clinical_trials=ClinicalTrialsOutput(
            completed=CompletedTrialsResult(
                total_count=1, trials=[Trial(nct_id="NCT00000001")]
            ),
            relevant_nct_ids=["NCT00000001"],
        ),
        blurb=CandidateBlurb(stage="Phase 3"),
    )
    assert not any("Development context" in line for line in _render_blurb(finding))

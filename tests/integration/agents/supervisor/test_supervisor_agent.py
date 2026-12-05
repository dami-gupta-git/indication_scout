"""Integration tests for the supervisor agent.

Hits real Anthropic, Open Targets, PubMed, ClinicalTrials.gov, and ChEMBL APIs.
Uses the test database (scout_test) via db_session_truncating.

Expected values verified by a live run on 2026-04-08 with drug=metformin.
"""

import logging
from datetime import date

import pytest

from indication_scout.agents.mechanism.mechanism_output import MechanismOutput
from indication_scout.agents.supervisor.supervisor_agent import (
    run_supervisor_agent,
)
from indication_scout.agents.supervisor.supervisor_output import (
    CandidateFindings,
    SupervisorOutput,
)
from indication_scout.config import get_settings
from indication_scout.services.analysis_runner import build_agent

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------
# Metformin, no date cutoff
#
# Expected values verified by a live run on 2026-04-08.
# ------------------------------------------------------------------

# Stable subset of candidate diseases surfaced by find_candidates via Open Targets.
# Re-baselined 2026-06-06 after integration tests began loading .env.constants.integration
# (larger SUPERVISOR_CANDIDATE_CAP / OPEN_TARGETS prefetch). At integration-scale caps the
# wider competitor pool feeds the hierarchical dedup pass, which collapses specific subtypes
# (insulin resistance, metabolic syndrome, prostate cancer) into broader parents
# (metabolic disease, diabetes mellitus, cardiovascular disease). PCOS and gestational
# diabetes are the top-ranked RCT-level signals and survive dedup run-to-run.
# (full list from 2026-06-06 run: cardiovascular disease, hepatic steatosis,
#  polycystic ovary syndrome, metabolic disease, gestational diabetes, diabetes mellitus)
_EXPECTED_CANDIDATES = {
    "polycystic ovary syndrome",
    "gestational diabetes",
}

# Mechanism target symbols that must appear (mirrors test_mechanism_agent.py)
_EXPECTED_TARGET_SYMBOLS = {"NDUFS2", "NDUFS1", "NDUFV1", "MT-ND1", "GPD2"}


@pytest.fixture
def supervisor_agent(db_session_truncating, test_cache_dir):
    return build_agent(db_session_truncating, cache_dir=test_cache_dir)


async def test_metformin_supervisor_agent(supervisor_agent):
    """End-to-end: supervisor agent produces correct SupervisorOutput for metformin.

    Verifies:
    - output is a SupervisorOutput with correct drug_name
    - candidates list is non-empty (find_candidates was called and parsed)
    - mechanism is present with known targets (analyze_mechanism was called)
    - findings list is non-empty with valid disease names
    - each finding has at least one sub-agent result (literature or clinical_trials)
    - summary is non-empty and matches the structured fact-list shape (finalize_supervisor was
      called)
    """
    agent, get_merged_allowlist, get_auto_findings, get_approval_labels = (
        supervisor_agent
    )
    output = await run_supervisor_agent(
        agent,
        get_merged_allowlist,
        "metformin",
        get_auto_findings=get_auto_findings,
        get_approval_labels=get_approval_labels,
    )

    assert isinstance(output, SupervisorOutput)

    # --- drug_name ---
    assert output.drug_name == "metformin"

    # --- candidate_diseases: find_candidates was called and results parsed ---
    assert len(output.candidate_diseases) >= 3
    assert all(isinstance(c, str) and len(c) > 0 for c in output.candidate_diseases)
    assert _EXPECTED_CANDIDATES.issubset(set(output.candidate_diseases))

    # --- mechanism: analyze_mechanism was called ---
    assert isinstance(output.mechanism, MechanismOutput)
    assert len(output.mechanism.drug_targets) >= 10
    assert _EXPECTED_TARGET_SYMBOLS.issubset(set(output.mechanism.drug_targets.keys()))

    # --- disease_findings: at least one candidate was investigated ---
    assert len(output.disease_findings) >= 1
    assert all(isinstance(f, CandidateFindings) for f in output.disease_findings)

    # Every finding must name a disease and have at least one sub-agent result
    candidates_by_id = {
        card.internal_id: card for card in get_merged_allowlist().values()
    }
    for finding in output.disease_findings:
        assert finding.internal_id is not None
        card = candidates_by_id[finding.internal_id]
        assert (finding.disease, finding.source, finding.ot_ids) == (
            card.name,
            card.source,
            card.ot_ids,
        )
        assert (
            finding.literature is not None or finding.clinical_trials is not None
        ), f"Finding for {finding.disease!r} has no sub-agent results"

    # All finding disease names must come from the candidate_diseases list
    # finding_diseases = {f.disease for f in output.disease_findings}
    # assert finding_diseases.issubset(
    #     set(output.candidate_diseases)
    # ), f"Findings reference diseases not in candidate_diseases: {finding_diseases - set(output.candidate_diseases)}"

    # --- top_diseases: invariants ---
    # Strict subset of disease_findings (enforced in run_supervisor_agent).
    finding_names = {f.disease for f in output.disease_findings}
    assert set(output.top_diseases).issubset(
        finding_names
    ), f"top_diseases not a subset of disease_findings: {set(output.top_diseases) - finding_names}"
    # Hard cap at 5.
    assert len(output.top_diseases) <= 5
    # disease_findings ordering: top_diseases entries appear first in rank order.
    findings_order = [f.disease for f in output.disease_findings]
    assert (
        findings_order[: len(output.top_diseases)] == output.top_diseases
    ), "disease_findings must lead with top_diseases in rank order"

    # --- summary: finalize_supervisor was called ---
    # Per supervisor.txt "WRITING THE SUMMARY", the summary is a structured ranked
    # fact list headed "Ranked repurposing signals for <drug>:", one line per
    # investigated pair with literature-maturity and development-status phrases
    # (not field labels), not a narrative.
    assert len(output.summary) > 100
    summary_lower = output.summary.lower()
    assert "ranked repurposing signals for metformin:" in summary_lower
    # Must not look like raw JSON or a tool schema
    assert not output.summary.strip().startswith("{")


# ------------------------------------------------------------------
# Imatinib, holdout cutoff 2006-01-01
#
# Holdout run: candidate surfacing must include imatinib's known/emerging
# 2006-era indications. Exact disease strings (lowercased canonical forms as
# emitted by the pipeline).
# ------------------------------------------------------------------

_EXPECTED_IMATINIB_DISEASES = {
    "chronic myelogenous leukemia",
    "acute lymphoblastic leukemia",
    "gastrointestinal stromal tumor",
    "hypereosinophilic syndrome",
    "dermatofibrosarcoma protuberans",
    "systemic mastocytosis",
}


async def test_imatinib_holdout_2006(db_session_truncating, test_cache_dir):
    """End-to-end holdout: supervisor agent run for imatinib with date_before
    2006-01-01 must surface imatinib's known/emerging 2006-era indications in
    candidate_diseases (exact names)."""
    agent, get_merged_allowlist, get_auto_findings, get_approval_labels = build_agent(
        db_session_truncating,
        date_before=date(2006, 1, 1),
        cache_dir=test_cache_dir,
    )
    output = await run_supervisor_agent(
        agent,
        get_merged_allowlist,
        "imatinib",
        get_auto_findings=get_auto_findings,
        get_approval_labels=get_approval_labels,
    )

    assert isinstance(output, SupervisorOutput)
    assert output.drug_name == "imatinib"
    assert _EXPECTED_IMATINIB_DISEASES.issubset(set(output.candidate_diseases))


# ------------------------------------------------------------------
# Approval-relationship labeling + search-pool relevance gate
#
# Two behavior-defining regressions (verified by live runs on 2026-06-20):
#   - semaglutide: a SIBLING of an approved indication (T1DM vs approved T2DM) must NOT be
#     dropped/demoted (label "none", kept); a broader parent of an approved subtype (NAFLD over
#     approved MASH) is kept but label "contaminated".
#   - sildenafil: systemic "hypertension" (approved indication is PAH) is kept with label
#     "contaminated", and the PAH trials that a hypertension query pulls in are tagged
#     contaminated — including SEARCH-pool active trials, which previously bypassed the gate and
#     leaked into the "Phase 3 active" dev-stage signal.
# Rankings are LLM-driven and may shift run-to-run, so we assert the typed labels and the
# contamination tagging (the deterministic behavior), not exact rank positions.
# ------------------------------------------------------------------


def _find_finding(output: SupervisorOutput, substr: str) -> CandidateFindings | None:
    """Return the first finding whose disease name contains `substr` (lowercased), or None."""
    for f in output.disease_findings:
        if substr in f.disease.lower():
            return f
    return None


@pytest.mark.approval_aware
async def test_semaglutide_t1dm_sibling_kept(supervisor_agent):
    """Semaglutide: T1DM sibling kept (label 'none'); approved T2DM and obesity dropped.

    Regression for the approval-relationship upstream labeling and for the competitor merge's
    REMOVE rule. Before the fixes, T1DM (a sibling of approved T2DM) was demoted into a footer or
    removed by the merge when Open Targets listed the broad "diabetes mellitus" as an approval.
    Verified 2026-06-20; merge regression 2026-09-10.
    """
    agent, get_merged_allowlist, get_auto_findings, get_approval_labels = (
        supervisor_agent
    )
    output = await run_supervisor_agent(
        agent,
        get_merged_allowlist,
        "semaglutide",
        get_auto_findings=get_auto_findings,
        get_approval_labels=get_approval_labels,
    )

    assert output.drug_name == "semaglutide"

    # T1DM — sibling of approved T2DM — kept and labeled "none" (NOT dropped, NOT demoted).
    t1dm = _find_finding(output, "type 1 diabetes")
    assert t1dm is not None, "Type 1 Diabetes must be kept as a candidate, not dropped"
    assert t1dm.approval_relationship == "none"

    # Approved indications (T2DM, obesity) must NOT appear as kept findings — dropped upstream.
    assert _find_finding(output, "type 2 diabetes") is None
    assert _find_finding(output, "obesity") is None


@pytest.mark.approval_aware
@pytest.mark.xfail(
    reason="openFDA name search returns a 2024 repackager Wegovy label without the MASH approval, "
    "so the steatotic-liver parent is labeled 'none' and the pivotal MASH trial counts as relevant. "
    "See for_me/errors/errors.md: openFDA name search misses the current manufacturer label.",
    strict=True,
)
async def test_semaglutide_steatotic_liver_parent_contaminated(supervisor_agent):
    """Semaglutide: the steatotic-liver parent of approved MASH is kept and labeled 'contaminated'.

    Open Targets now names the parent "metabolic dysfunction-associated steatotic liver disease"
    (formerly NAFLD); the competitor merge may fold it into the competitor entry "hepatic
    steatosis", so either name is accepted. Verified 2026-06-20 under a label that carried MASH.
    """
    agent, get_merged_allowlist, get_auto_findings, get_approval_labels = (
        supervisor_agent
    )
    output = await run_supervisor_agent(
        agent,
        get_merged_allowlist,
        "semaglutide",
        get_auto_findings=get_auto_findings,
        get_approval_labels=get_approval_labels,
    )

    parent = _find_finding(output, "steatotic liver disease") or _find_finding(
        output, "hepatic steatosis"
    )
    assert (
        parent is not None
    ), "Steatotic liver parent must be kept as a candidate, not dropped"
    assert parent.approval_relationship == "contaminated"

    # Approval-aware relevance (severity-qualifier rule): semaglutide's approval is "MASH with
    # fibrosis". A NASH trial/paper is the approved sub-indication (the fibrosis qualifier is
    # stripped), so it must be EXCLUDED from the broad parent's evidence — keeping the
    # trial gate and the literature judge consistent (they previously disagreed run-to-run).
    # Literature: NASH/MASH papers are the only relevant ones here, so the broad candidate grades
    # evidence_basis "approved" (no genuinely-broader repurposing evidence).
    assert parent.literature is not None
    assert parent.literature.evidence_summary is not None
    assert parent.literature.evidence_summary.evidence_basis == "approved"
    # Trials: the pivotal NASH Phase 3 (NCT04822181) is the approved sub-indication → contaminated,
    # so it does NOT credit the broad parent candidate with Phase 3 maturity.
    assert parent.clinical_trials is not None
    assert "NCT04822181" in set(parent.clinical_trials.contaminated_nct_ids)


@pytest.mark.approval_aware
async def test_sildenafil_hypertension_kept_and_pah_trials_tagged(
    supervisor_agent,
):
    """Sildenafil: systemic hypertension kept and investigated; PAH search trials tagged contaminated.

    Two regressions in one pair:
      1. Approval labeling: hypertension (approved = PAH) is KEPT and investigated with no approval relationship. A
         'contaminated' label would skip its investigation.
      2. Search-pool relevance gate: PAH trials a hypertension query pulls into the SEARCH scope
         (where active/recruiting trials live) are now classified and tagged contaminated, so they
         cannot inflate the "Phase 3 active" dev-stage signal. NCT07462260 / NCT06317805 are PAH
         active trials that previously leaked through as relevant. Verified 2026-06-20.

    Also covers the reserved mechanism slots: fetal growth restriction is mechanism-only and sits past the
    investigation cap in the merged list, and is still investigated. Candidate list verified 2026-12-05.
    """
    agent, get_merged_allowlist, get_auto_findings, get_approval_labels = (
        supervisor_agent
    )
    output = await run_supervisor_agent(
        agent,
        get_merged_allowlist,
        "sildenafil",
        get_auto_findings=get_auto_findings,
        get_approval_labels=get_approval_labels,
    )

    assert output.drug_name == "sildenafil"

    hyp = _find_finding(output, "hypertension")
    assert (
        hyp is not None
    ), "systemic hypertension must be kept as a candidate, not dropped"
    # Distinguish systemic hypertension from the approved 'pulmonary (arterial) hypertension'.
    assert "pulmonary" not in hyp.disease.lower()
    assert hyp.approval_relationship == "none"

    # The approved indication (pulmonary/PAH) must NOT be a kept ranked finding.
    assert "pulmonary" not in " ".join(output.top_diseases).lower()

    # PAH trials pulled into the hypertension SEARCH scope must be tagged contaminated.
    assert hyp.clinical_trials is not None
    contaminated = set(hyp.clinical_trials.contaminated_nct_ids)
    assert {"NCT07462260", "NCT06317805"}.issubset(contaminated), (
        "PAH search-pool trials must be tagged contaminated (search relevance gate). "
        f"Got contaminated_nct_ids={sorted(contaminated)}"
    )

    # A mechanism-only candidate beyond the investigation cap takes a reserved slot.
    merged_names = [d.name.lower() for d in get_merged_allowlist().values()]
    assert (
        merged_names.index("fetal growth restriction")
        >= get_settings().supervisor_investigation_cap
    )
    fgr = _find_finding(output, "fetal growth restriction")
    assert (
        fgr is not None
    ), "the reserved slot must investigate fetal growth restriction"
    assert fgr.source == "mechanism"
    assert fgr.literature is not None
    assert fgr.clinical_trials is not None

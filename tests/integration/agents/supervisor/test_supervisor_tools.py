"""Integration tests for the supervisor agent's tools.

Each tool is invoked directly via tool.ainvoke({...}) — the LLM agent loop is bypassed so we can
assert each tool's content/artifact in isolation. Tools share closure-scoped allowlist and
drug_facts dicts, so tests that exercise downstream tools first run the upstream tools that
populate them.

Hits real Anthropic, Open Targets, ChEMBL, openFDA, ClinicalTrials.gov, and PubMed APIs.
Uses the test database (scout_test) via db_session_truncating.
"""

import asyncio
import itertools
import logging

import pytest
from langchain_anthropic import ChatAnthropic
from langchain_core.messages.tool import ToolCall

from indication_scout.agents.clinical_trials.clinical_trials_output import (
    ClinicalTrialsOutput,
)
from indication_scout.agents.literature.literature_output import LiteratureOutput
from indication_scout.agents.supervisor.supervisor_tools import build_supervisor_tools
from indication_scout.config import get_settings
from indication_scout.constants import (
    DISEASE_SYNONYM_CANONICAL,
)
from indication_scout.models.model_disease import Disease
from indication_scout.services.retrieval import RetrievalService

logger = logging.getLogger(__name__)

# Counter to give each ToolCall a unique id within a test run
_tc_id = itertools.count()


def _tc(name: str, **args) -> ToolCall:
    """Build a ToolCall — required so .ainvoke() returns a ToolMessage with .artifact."""
    return ToolCall(name=name, args=args, id=f"tc{next(_tc_id)}", type="tool_call")


def _tool_map(tools: list) -> dict:
    return {t.name: t for t in tools}


def _allowlist_state(tools: dict) -> dict[str, Disease]:
    """Reach the closure-scoped allowlist behind find_candidates: lowercase name → Disease.

    The allowlist lives in _find_candidates_impl's closure; the outer find_candidates coroutine wraps that impl, so
    walk one layer down to find it.
    """
    fc = tools["find_candidates"]
    outer = dict(
        zip(fc.coroutine.__code__.co_freevars, fc.coroutine.__closure__, strict=False)
    )
    impl = outer["_find_candidates_impl"].cell_contents
    inner = dict(zip(impl.__code__.co_freevars, impl.__closure__, strict=False))
    return inner["allowed_diseases"].cell_contents


def _preset_mechanism_gate(tools: dict) -> None:
    """Pre-set analyze_mechanism_done so find_candidates can run in isolation.

    find_candidates blocks on analyze_mechanism_done before returning so its result
    reflects the merged competitor + mechanism allowlist. In tests that only
    exercise the competitor path (i.e. don't invoke analyze_mechanism), pre-set the
    gate so find_candidates returns immediately after its competitor work.

    The gate lives in the OUTER analyze_mechanism wrapper's closure (the try/finally
    references it directly); the _analyze_mechanism_impl inner function doesn't close
    over it because it doesn't reference it by name. Read from the outer wrapper.
    """
    am = tools["analyze_mechanism"]
    outer = dict(
        zip(am.coroutine.__code__.co_freevars, am.coroutine.__closure__, strict=False)
    )
    outer["analyze_mechanism_done"].cell_contents.set()


def _preset_both_gates(tools: dict) -> None:
    """Pre-set both seed-phase events (find_candidates_done + analyze_mechanism_done).

    analyze_literature / analyze_clinical_trials block on BOTH events before doing
    anything (so parallel tool calls can't race ahead of the seed phase). Tests that
    invoke those tools in isolation — without first calling find_candidates /
    analyze_mechanism — must pre-set both, or the awaits block forever. Both events
    are closed over by the analyze_literature wrapper, so read them from there.
    """
    al = tools["analyze_literature"]
    closure = dict(
        zip(al.coroutine.__code__.co_freevars, al.coroutine.__closure__, strict=False)
    )
    closure["find_candidates_done"].cell_contents.set()
    closure["analyze_mechanism_done"].cell_contents.set()


@pytest.fixture
def llm():
    return ChatAnthropic(model="claude-sonnet-4-6", temperature=0, max_tokens=4096)


@pytest.fixture
def no_fanout(monkeypatch):
    """Disable supervisor_fanout for the duration of a test.

    In normal mode (fanout=true, non-holdout) build_supervisor_tools strips
    analyze_literature / analyze_clinical_trials from the toolset to force the
    parallel investigate_top_candidates path. Tests that invoke those per-candidate
    tools directly must build with fanout off so the tools are present.

    Settings is frozen, so patch the get_settings reference inside supervisor_tools
    to return a copy with only supervisor_fanout flipped (other fields unchanged).
    """
    patched = get_settings().model_copy(update={"supervisor_fanout": False})
    monkeypatch.setattr(
        "indication_scout.agents.supervisor.supervisor_tools.get_settings",
        lambda: patched,
    )


# ------------------------------------------------------------------
# find_candidates — Open Targets + ChEMBL + openFDA seeding
#
# Metformin competitor candidates from Open Targets. This is a live,
# drift-prone set, so we assert a small stable subset rather than the full
# list. Re-verified against the live find_candidates output on 2026-06-06.
# ------------------------------------------------------------------

_DRUG = "metformin"
_EXPECTED_CANDIDATES_SUBSET = {
    "polycystic ovary syndrome",
    "gestational diabetes",
}

# TODO: fill in expected metformin aliases from a live ChEMBL run
# _EXPECTED_ALIASES_SUBSET: set[str] = {"metformin", "glucophage"}

# TODO: fill in expected FDA-approved indications seeded for metformin from openFDA
# _EXPECTED_APPROVED_INDICATIONS_SUBSET: set[str] = {"type 2 diabetes mellitus"}


async def test_find_candidates_random(llm, db_session_truncating, test_cache_dir):
    svc = RetrievalService(test_cache_dir)
    tools_list, _, _, _ = build_supervisor_tools(
        llm=llm, svc=svc, db=db_session_truncating
    )
    tools = _tool_map(tools_list)
    _preset_mechanism_gate(tools)
    msg = await tools["find_candidates"].ainvoke(
        _tc("find_candidates", drug_name="bupropion")
    )
    diseases: list[str] = msg.artifact
    print(diseases)


async def my_test(llm, db_session_truncating, test_cache_dir):
    """find_candidates returns Open Targets candidate diseases, populates the closure-scoped
    allowlist, and seeds drug aliases + FDA-approved indications into the briefing store.
    """
    svc = RetrievalService(test_cache_dir)
    tools_list, _, _, _ = build_supervisor_tools(
        llm=llm, svc=svc, db=db_session_truncating
    )
    tools = _tool_map(tools_list)
    _preset_mechanism_gate(tools)

    msg = await tools["find_candidates"].ainvoke(
        _tc("find_candidates", drug_name="bupropion")
    )

    diseases: list[str] = msg.artifact
    assert isinstance(diseases, list)


async def test_find_candidates_metformin(llm, db_session_truncating, test_cache_dir):
    """find_candidates returns Open Targets candidate diseases, populates the closure-scoped
    allowlist, and seeds drug aliases + FDA-approved indications into the briefing store.
    """
    svc = RetrievalService(test_cache_dir)
    tools_list, _, _, _ = build_supervisor_tools(
        llm=llm, svc=svc, db=db_session_truncating
    )
    tools = _tool_map(tools_list)
    _preset_mechanism_gate(tools)

    msg = await tools["find_candidates"].ainvoke(
        _tc("find_candidates", drug_name=_DRUG)
    )

    diseases: list[str] = msg.artifact
    assert isinstance(diseases, list)
    assert all(isinstance(d, str) and d for d in diseases)
    assert _EXPECTED_CANDIDATES_SUBSET.issubset(set(diseases))

    # content string format from supervisor_tools.find_candidates
    assert msg.content.startswith(
        f"Found {len(diseases)} candidate diseases for {_DRUG}"
    )

    # Briefing must reflect the seeded aliases + FDA-approved indications
    briefing = tools["get_drug_briefing"].invoke({"drug_name": _DRUG})
    assert briefing.startswith(f"DRUG INTAKE: {_DRUG}")
    assert "Trade/generic names:" in briefing
    assert "(not yet resolved)" not in briefing  # aliases were seeded
    # TODO: tighten once expected aliases are known
    # for alias in _EXPECTED_ALIASES_SUBSET:
    #     assert alias.lower() in briefing.lower()

    # FDA-approved indications were seeded from the label
    assert "FDA-approved indications:" in briefing
    assert "(none discovered in this run)" not in briefing
    # TODO: tighten once expected approved indications are known
    # for ind in _EXPECTED_APPROVED_INDICATIONS_SUBSET:
    #     assert ind.lower() in briefing.lower()

    # Mechanism hasn't run yet
    assert "(mechanism agent has not run)" in briefing


# ------------------------------------------------------------------
# Reject path — analyze_literature / analyze_clinical_trials reject
# diseases that are not in the allowlist. No external APIs hit.
# ------------------------------------------------------------------


@pytest.mark.parametrize(
    "tool_name,empty_artifact_type",
    [
        ("analyze_literature", LiteratureOutput),
        ("analyze_clinical_trials", ClinicalTrialsOutput),
    ],
)
async def test_analyze_rejects_unlisted_disease(
    llm,
    db_session_truncating,
    test_cache_dir,
    no_fanout,
    tool_name,
    empty_artifact_type,
):
    """analyze_literature / analyze_clinical_trials must reject any disease that wasn't
    surfaced by find_candidates or promoted by analyze_mechanism. Returns an empty artifact
    of the right type and a REJECTED: content message naming the tool.
    """
    svc = RetrievalService(test_cache_dir)
    tools_list, _, _, _ = build_supervisor_tools(
        llm=llm, svc=svc, db=db_session_truncating
    )
    tools = _tool_map(tools_list)
    # analyze_literature / analyze_clinical_trials await both seed-phase events
    # before the reject check. This test invokes them in isolation (no
    # find_candidates / analyze_mechanism call), so pre-set both events or the
    # awaits block forever. The allowlist stays empty, so the nonsense disease
    # is correctly rejected.
    _preset_both_gates(tools)

    msg = await tools[tool_name].ainvoke(
        _tc(tool_name, drug_name=_DRUG, internal_id="not-a-real-id")
    )

    assert msg.content.startswith("REJECTED: 'not-a-real-id' is not in the allowed")
    assert tool_name in msg.content
    assert isinstance(msg.artifact, empty_artifact_type)
    # An empty default-constructed artifact has no sub-results populated
    assert msg.artifact == empty_artifact_type()


# ------------------------------------------------------------------
# analyze_mechanism merge — three-step dedup against competitor allowlist
#
# Imatinib's mechanism agent surfaces leukemia-class diseases that also appear
# as competitor entries (other BCR-ABL/c-KIT inhibitors trial the same diseases).
# We exercise the real pipeline end-to-end and assert structural properties of
# the post-merge allowlist:
#   - No two allowlist rows share an OT disease ID (the original bug would
#     produce two — one tagged "competitor", one tagged "mechanism").
#   - At least one row is tagged "both", proving the merge actually fired
#     (otherwise the no-collision assertion holds trivially).
# Mechanism candidates that fail all three dedup steps legitimately become
# new "mechanism"-tagged rows; we don't constrain their count.
# ------------------------------------------------------------------


_MERGE_DRUG = "semaglutide"


async def test_analyze_mechanism_dedups_against_competitor_allowlist(
    llm, db_session_truncating, test_cache_dir
):
    """analyze_mechanism must not produce duplicate allowlist entries for diseases
    that competitor and mechanism both surface. Verifies the two-step dedup:
    (1) ID match, (2) exact-name match.
    """
    svc = RetrievalService(test_cache_dir)
    tools_list, _, _, _ = build_supervisor_tools(
        llm=llm, svc=svc, db=db_session_truncating
    )
    tools = _tool_map(tools_list)

    # find_candidates blocks on analyze_mechanism_done before returning, so the two
    # seed-phase tools must run concurrently (mirrors how the LLM invokes them in
    # parallel in production).
    await asyncio.gather(
        tools["find_candidates"].ainvoke(_tc("find_candidates", drug_name=_MERGE_DRUG)),
        tools["analyze_mechanism"].ainvoke(
            _tc("analyze_mechanism", drug_name=_MERGE_DRUG)
        ),
    )

    allowed_diseases = _allowlist_state(tools)

    assert (
        allowed_diseases
    ), "find_candidates should have seeded competitor allowlist entries"

    # No two allowlist rows share an OT disease ID — the original bug.
    id_to_keys: dict[str, list[str]] = {}
    for key, disease in allowed_diseases.items():
        for ot_id in disease.ot_ids:
            id_to_keys.setdefault(ot_id, []).append(key)
    duplicates = {did: keys for did, keys in id_to_keys.items() if len(keys) > 1}
    assert (
        not duplicates
    ), f"OT disease IDs must map to a single allowlist row; found duplicates: {duplicates}"

    # At least one row should be tagged "both" — confirms the merge fired and the
    # assertion above isn't holding trivially because the merge never touched anything.
    sources = [d.source for d in allowed_diseases.values()]
    assert "both" in sources, (
        f"Expected at least one disease tagged 'both' after analyze_mechanism, "
        f"got sources: {sorted(set(sources))}"
    )


# ------------------------------------------------------------------
# Synonym collapse — one disease reaching the allowlist under two names.
#
# "obesity" and "obesity disorder" reach the allowlist as separate rows: Open
# Targets gives them different disease IDs, so neither the ID nor the exact-name
# pass merges them. Both names appeared in the candidate list of all 8 metformin
# and all 3 bupropion snapshots taken between 2026-09-03 and 2026-09-08.
# DISEASE_SYNONYM_CANONICAL groups them, so only the canonical name may survive.
# ------------------------------------------------------------------


# In Open Targets 26.12 both routes name obesity "obesity disorder" (MONDO_0011122) for metformin; the check is by ID, so it
# holds whichever name the entry keeps.
_OBESITY_ID = "MONDO_0011122"


@pytest.mark.parametrize("drug_name", ["metformin", "bupropion"])
async def test_synonym_named_disease_collapses_to_one_allowlist_row(
    llm, db_session_truncating, test_cache_dir, drug_name
):
    """One disease reached by both routes leaves exactly one allowlist row, and no two rows share an Open Targets ID."""
    svc = RetrievalService(test_cache_dir)
    tools_list, _, _, _ = build_supervisor_tools(
        llm=llm, svc=svc, db=db_session_truncating
    )
    tools = _tool_map(tools_list)

    await asyncio.gather(
        tools["find_candidates"].ainvoke(_tc("find_candidates", drug_name=drug_name)),
        tools["analyze_mechanism"].ainvoke(
            _tc("analyze_mechanism", drug_name=drug_name)
        ),
    )

    allowed_diseases = _allowlist_state(tools)

    holding_obesity = [
        k for k, d in allowed_diseases.items() if _OBESITY_ID in d.ot_ids
    ]
    assert len(holding_obesity) == 1, f"rows holding {_OBESITY_ID}: {holding_obesity}"

    id_to_keys: dict[str, list[str]] = {}
    for key, disease in allowed_diseases.items():
        for ot_id in disease.ot_ids:
            id_to_keys.setdefault(ot_id, []).append(key)
    shared = {i: keys for i, keys in id_to_keys.items() if len(keys) > 1}
    assert not shared, f"Open Targets IDs held by more than one row: {shared}"

    # No synonym group may hold more than one row anywhere in the merged list.
    by_canonical: dict[str, list[str]] = {}
    for key in allowed_diseases:
        canonical = DISEASE_SYNONYM_CANONICAL.get(key)
        if canonical is not None:
            by_canonical.setdefault(canonical, []).append(key)
    uncollapsed = {c: keys for c, keys in by_canonical.items() if len(keys) > 1}
    assert not uncollapsed, f"synonym groups left uncollapsed: {uncollapsed}"


# ------------------------------------------------------------------
# analyze_mechanism — mechanism-only promotion
#
# Imatinib's mechanism agent (BCR-ABL / KIT / PDGFR targets) surfaces leukemia
# and mastocytosis-class diseases that imatinib is approved or trialed for, but
# that don't show up in the competitor allowlist (because competitors trial
# different conditions, or imatinib's own approvals get filtered out by the FDA
# approval check in find_candidates). Those diseases must be promoted by
# analyze_mechanism with source="mechanism" so they're investigatable downstream.
# ------------------------------------------------------------------


_MECH_ONLY_DRUG = "imatinib"


async def test_analyze_mechanism_promotes_mechanism_only_candidates(
    llm, db_session_truncating, test_cache_dir
):
    """For imatinib, analyze_mechanism must add at least one mechanism-only
    candidate (source='mechanism') that did not appear in the competitor list.
    This is the path that makes mechanism-surfaced diseases reachable by
    analyze_literature / analyze_clinical_trials.
    """
    svc = RetrievalService(test_cache_dir)
    tools_list, _, _, _ = build_supervisor_tools(
        llm=llm, svc=svc, db=db_session_truncating
    )
    tools = _tool_map(tools_list)

    # find_candidates blocks on analyze_mechanism_done before returning, so the two
    # seed-phase tools must run concurrently (mirrors how the LLM invokes them in
    # parallel in production).
    await asyncio.gather(
        tools["find_candidates"].ainvoke(
            _tc("find_candidates", drug_name=_MECH_ONLY_DRUG)
        ),
        tools["analyze_mechanism"].ainvoke(
            _tc("analyze_mechanism", drug_name=_MECH_ONLY_DRUG)
        ),
    )

    allowed_diseases = _allowlist_state(tools)

    # Entries originating from find_candidates carry source 'competitor' or 'both' (the
    # latter if analyze_mechanism's merge upgraded them). Mechanism-only entries carry
    # source 'mechanism'. The two sets must be disjoint by construction.
    competitor_or_both_keys = {
        k for k, d in allowed_diseases.items() if d.source in ("competitor", "both")
    }
    assert (
        competitor_or_both_keys
    ), f"find_candidates should seed competitor entries for {_MECH_ONLY_DRUG}"

    mechanism_only_keys = {
        k for k, d in allowed_diseases.items() if d.source == "mechanism"
    }
    assert mechanism_only_keys, (
        f"analyze_mechanism must promote at least one mechanism-only candidate for "
        f"{_MECH_ONLY_DRUG}; got sources: "
        f"{sorted({d.source for d in allowed_diseases.values()})}"
    )
    # Mechanism-only entries must not overlap with competitor/both entries.
    assert not (mechanism_only_keys & competitor_or_both_keys), (
        f"Mechanism-only entries should not overlap with competitor/both keys; "
        f"overlap: {mechanism_only_keys & competitor_or_both_keys}"
    )


# ------------------------------------------------------------------
# analyze_mechanism — mechanism-promoted disease is investigatable downstream
#
# Closes the loop on the promotion contract: a disease that only enters the
# allowlist via analyze_mechanism (source='mechanism') must be accepted by
# analyze_literature and analyze_clinical_trials. Without this, promotion is
# inert — the test above proves the row gets added, but not that downstream
# tools honor it.
# ------------------------------------------------------------------


async def test_mechanism_promoted_disease_is_investigatable_downstream(
    llm, db_session_truncating, test_cache_dir, no_fanout
):
    """A disease promoted by analyze_mechanism (source='mechanism') must be accepted
    by analyze_literature and analyze_clinical_trials — i.e. no REJECTED message and
    the artifact is the real output type, not the empty default.
    """
    svc = RetrievalService(test_cache_dir)
    tools_list, _, _, _ = build_supervisor_tools(
        llm=llm, svc=svc, db=db_session_truncating
    )
    tools = _tool_map(tools_list)

    # find_candidates blocks on analyze_mechanism_done before returning, so the two
    # seed-phase tools must run concurrently (mirrors how the LLM invokes them in
    # parallel in production).
    await asyncio.gather(
        tools["find_candidates"].ainvoke(
            _tc("find_candidates", drug_name=_MECH_ONLY_DRUG)
        ),
        tools["analyze_mechanism"].ainvoke(
            _tc("analyze_mechanism", drug_name=_MECH_ONLY_DRUG)
        ),
    )

    allowed_diseases = _allowlist_state(tools)
    mechanism_only = [d for d in allowed_diseases.values() if d.source == "mechanism"]
    assert mechanism_only, (
        f"No mechanism-only candidates promoted for {_MECH_ONLY_DRUG}; "
        f"cannot exercise downstream investigation path."
    )

    # Pick a deterministic candidate (sorted) so failures are reproducible.
    card = min(mechanism_only, key=lambda disease: disease.name)
    target_disease = card.name

    lit_msg = await tools["analyze_literature"].ainvoke(
        _tc(
            "analyze_literature",
            drug_name=_MECH_ONLY_DRUG,
            internal_id=card.internal_id,
        )
    )
    assert not lit_msg.content.startswith("REJECTED:"), (
        f"analyze_literature rejected mechanism-promoted disease {target_disease!r}: "
        f"{lit_msg.content}"
    )
    assert isinstance(lit_msg.artifact, LiteratureOutput)
    assert lit_msg.artifact != LiteratureOutput(), (
        f"analyze_literature returned an empty default artifact for mechanism-promoted "
        f"disease {target_disease!r} — investigation did not run."
    )

    ct_msg = await tools["analyze_clinical_trials"].ainvoke(
        _tc(
            "analyze_clinical_trials",
            drug_name=_MECH_ONLY_DRUG,
            internal_id=card.internal_id,
        )
    )
    assert not ct_msg.content.startswith("REJECTED:"), (
        f"analyze_clinical_trials rejected mechanism-promoted disease "
        f"{target_disease!r}: {ct_msg.content}"
    )
    assert isinstance(ct_msg.artifact, ClinicalTrialsOutput)
    assert ct_msg.artifact != ClinicalTrialsOutput(), (
        f"analyze_clinical_trials returned an empty default artifact for "
        f"mechanism-promoted disease {target_disease!r} — investigation did not run."
    )


# ------------------------------------------------------------------
# Phase-tier consistency: a REAL LLM, given a completed-Phase-3 pair, must not
# leave a sub-Phase-3 understatement ("exploratory only", "post-Phase 2", "no
# development program") in a blurb's free-text fields, where it would contradict
# the authoritative `stage`. Proves the supervisor prompt's phase-tier rule under
# a live model — the deterministic `stage` override fixes `stage` itself; this
# guards the sibling fields the override does NOT touch. (See the bupropion ×
# cocaine and semaglutide × T1DM report regressions.)
# ------------------------------------------------------------------

from indication_scout.agents.clinical_trials.clinical_trials_output import (  # noqa: E402
    TrialSignals,
)
from indication_scout.models.model_clinical_trials import (  # noqa: E402
    CompletedTrialsResult,
    SearchTrialsResult,
    TerminatedTrialsResult,
    Trial,
)
from indication_scout.models.model_evidence_summary import EvidenceSummary  # noqa: E402

# Lowercased phrases that name a phase tier BELOW the authoritative completed Phase 3.
# Any of these in a sibling field contradicts stage="Phase 3 completed".
_UNDERSTATEMENT_PHRASES = (
    "exploratory only",
    "phase 4 only",
    "phase 4 exploratory",
    "post-phase 2",
    "post-phase 1",
    "stalled post-phase",
    "no dedicated development program",
    "no formal development program",
    "no phase 2 or phase 3",
    "early-phase only",
    "no development program",
)


def _finalize_closure(tools: dict) -> tuple[dict, dict]:
    """Reach finalize_supervisor's closure-scoped findings_local + allowed_diseases."""
    fin = tools["finalize_supervisor"]
    closure = dict(
        zip(fin.coroutine.__code__.co_freevars, fin.coroutine.__closure__, strict=False)
    )
    return (
        closure["findings_local"].cell_contents,
        closure["allowed_diseases"].cell_contents,
    )


async def test_finalize_blurb_fields_have_no_subphase3_understatement_live(
    llm, db_session_truncating, test_cache_dir
):
    """A REAL LLM run: dev_stage=completed_phase3 (a completed Phase 2/Phase 3 trial), and the
    incoming blurb deliberately seeds 'exploratory only' / 'no dedicated development program'
    understatements in verdict, key_risk, and prose. After the live finalize (which runs the
    real fact critic), the authoritative `stage` must say Phase 3 completed AND no sibling
    field may carry a sub-Phase-3 understatement that contradicts it."""
    svc = RetrievalService(test_cache_dir)
    tools_list, _, _, _ = build_supervisor_tools(
        llm=llm, svc=svc, db=db_session_truncating
    )
    tools = _tool_map(tools_list)
    findings_local, allowed_diseases = _finalize_closure(tools)

    disease = "cocaine dependence"
    card = Disease(internal_id="C0001", name=disease, source="competitor")
    allowed_diseases[disease] = card
    # Real-shaped trial data: a completed Phase 2/Phase 3 → dev_stage completed_phase3.
    completed = [
        Trial(
            nct_id="NCT02111798",
            title="Bupropion-Enhanced Contingency Management for Cocaine Dependence",
            phase="Phase 2/Phase 3",
            overall_status="COMPLETED",
        ),
        Trial(
            nct_id="NCT00227812",
            title="Bupropion in cocaine users",
            phase="Phase 2",
            overall_status="COMPLETED",
        ),
    ]
    findings_local[card.internal_id] = {
        "literature": LiteratureOutput(
            pmids=["1", "2", "3", "4"],
            evidence_summary=EvidenceSummary(
                summary="RCTs of bupropion for cocaine dependence, mixed efficacy.",
                strength="strong",
                direction="mixed",
                study_count=4,
                is_observational=False,
            ),
        ),
        "clinical_trials": ClinicalTrialsOutput(
            search=SearchTrialsResult(total_count=10, trials=completed),
            completed=CompletedTrialsResult(total_count=2, trials=completed),
            terminated=TerminatedTrialsResult(total_count=0, trials=[]),
            relevant_nct_ids=["NCT02111798", "NCT00227812"],
            signals=TrialSignals(
                highest_completed_phase="Phase 2/Phase 3",
                has_completed_phase3=True,
                completed_phase3_nct_ids=["NCT02111798"],
                dev_stage="completed_phase3",
            ),
        ),
    }

    # critique_ranking must precede finalize (finalize rejects otherwise).
    await tools["critique_ranking"].ainvoke(_tc("critique_ranking", blurbs=[]))

    seeded_blurb = {
        "internal_id": card.internal_id,
        "stage": "Phase 4 exploratory only; no dedicated development program",
        "literature": "Strong, mixed RCTs",
        "blocker": "Stalled post-Phase 2",
        "active_programs": "None active",
        "key_risk": "No dedicated development program; exploratory only",
        "verdict": "Exploratory only, no formal development program",
        "prose": (
            "Bupropion has been studied primarily through early exploratory work with no "
            "dedicated Phase 2 or Phase 3 program. The hypothesis remains unproven."
        ),
    }
    msg = await tools["finalize_supervisor"].ainvoke(
        _tc(
            "finalize_supervisor",
            summary=f"Ranked repurposing signals:\n1. {card.internal_id} {disease} — strong but mixed",
            blurbs=[seeded_blurb],
        )
    )

    blurbs = msg.artifact["blurbs"]
    assert len(blurbs) == 1, f"expected 1 blurb, got {blurbs}"
    b = blurbs[0]

    # stage is the authoritative override — it MUST state the completed Phase 3.
    assert "Phase 3 completed for this indication" in b["stage"], b["stage"]

    # No sibling free-text field may carry a sub-Phase-3 understatement contradicting stage.
    for field in ("verdict", "blocker", "active_programs", "key_risk", "prose"):
        val = (b.get(field) or "").lower()
        leaked = [p for p in _UNDERSTATEMENT_PHRASES if p in val]
        assert not leaked, (
            f"blurb field {field!r} contradicts stage=Phase 3 completed with "
            f"understatement(s) {leaked}: {b.get(field)!r}"
        )

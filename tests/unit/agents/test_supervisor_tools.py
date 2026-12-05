"""Unit tests for supervisor_tools — briefing rendering."""

import asyncio
import json
import re
from datetime import date
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from indication_scout.agents.clinical_trials.clinical_trials_output import (
    ClinicalTrialsOutput,
    TrialRelevanceCoverage,
    TrialSignals,
)
from indication_scout.agents.literature.literature_output import LiteratureOutput
from indication_scout.agents.mechanism.mechanism_output import (
    MechanismCandidate,
)
from indication_scout.agents.supervisor.supervisor_tools import (
    _allowlist_with_verified_ids,
    _closure_text,
    _get_shared_drug_intake,
    build_supervisor_tools,
)
from indication_scout.config import get_settings
from indication_scout.helpers.drug_helpers import DrugIntake
from indication_scout.models.model_clinical_trials import (
    CompletedTrialsResult,
    SearchTrialsResult,
    TerminatedTrialsResult,
)
from indication_scout.models.model_disease import Disease
from indication_scout.models.model_drug_profile import DrugProfile
from indication_scout.models.model_evidence_summary import EvidenceSummary


def test_allowlist_with_verified_ids_fails_closed_on_conflicts():
    allowed_diseases = {
        "disease one": ("disease one", "both"),
        "disease two": ("disease two", "mechanism"),
        "disease three": ("disease three", "competitor"),
    }
    allowed_efo_ids = {
        "EFO_1": "disease one",
        "MONDO_1": "disease one",
        "EFO_2": "disease two",
    }

    assert _allowlist_with_verified_ids(allowed_diseases, allowed_efo_ids) == {
        "disease one": ("disease one", "both", None),
        "disease two": ("disease two", "mechanism", "EFO_2"),
        "disease three": ("disease three", "competitor", None),
    }


@pytest.fixture(autouse=True)
def _mock_judge_interpretive():
    """Stub the isolated interpretive call to a no-op (returns None) so finalize_supervisor
    tests stay hermetic and exercise only the deterministic override/assembly logic. When the
    call returns None the enrich pass leaves the LLM-written interpretive fields untouched.
    Tests that assert interpretive output patch it themselves."""
    with patch(
        "indication_scout.agents.supervisor.supervisor_tools.judge_interpretive",
        new=AsyncMock(return_value=None),
    ):
        yield


# --- semaglutide × NAFLD regression: briefing surfaces MASH so the prompt's ---
# --- APPROVED-CANDIDATE SHORT-CIRCUIT case C can fire on NAFLD. -----------------


def _build_tools_with_drug_facts(
    drug_name: str,
    approved_indications: list[str],
    drug_aliases: list[str] | None = None,
):
    """Build supervisor tools and prepopulate drug_facts for `drug_name`.

    Returns (tools_by_name, drug_facts) so tests can call get_drug_briefing
    and verify the rendered output that the supervisor's APPROVED-CANDIDATE
    SHORT-CIRCUIT depends on.
    """
    llm = MagicMock()
    svc = MagicMock()
    db = MagicMock()
    with (
        patch(
            "indication_scout.agents.supervisor.supervisor_tools.build_clinical_trials_agent",
            new=MagicMock(return_value=MagicMock()),
        ),
        patch(
            "indication_scout.agents.supervisor.supervisor_tools.build_mechanism_agent",
            new=MagicMock(return_value=MagicMock()),
        ),
    ):
        tools, _, _, _ = build_supervisor_tools(llm=llm, svc=svc, db=db)

    by_name = {t.name: t for t in tools}

    # Reach drug_facts via _ensure_drug_entry's closure. None of the tools
    # close over drug_facts directly; they go through _ensure_drug_entry
    # (the writers) and _render_briefing (the reader), both of which do.
    # find_candidates's outer coroutine wraps _find_candidates_impl in a
    # try/finally; _ensure_drug_entry lives in the impl's closure.
    fc = by_name["find_candidates"]
    fc_outer = dict(
        zip(fc.coroutine.__code__.co_freevars, fc.coroutine.__closure__, strict=False)
    )
    fc_impl = fc_outer["_find_candidates_impl"].cell_contents
    fc_closure = dict(
        zip(fc_impl.__code__.co_freevars, fc_impl.__closure__, strict=False)
    )
    ensure_fn = fc_closure["_ensure_drug_entry"].cell_contents
    ensure_closure = dict(
        zip(ensure_fn.__code__.co_freevars, ensure_fn.__closure__, strict=False)
    )
    drug_facts = ensure_closure["drug_facts"].cell_contents

    drug_facts[drug_name.lower().strip()] = {
        "drug_name": drug_name,
        "drug_aliases": drug_aliases or [],
        "approved_indications": list(approved_indications),
        "mechanism_targets": [],
        "mechanism_disease_associations": [],
    }
    return by_name, drug_facts


async def test_shared_drug_intake_runs_seed_once_for_concurrent_callers(
    tmp_path: Path,
) -> None:
    """Concurrent aliases of one drug await the same run-scoped intake task."""
    started = asyncio.Event()
    release = asyncio.Event()
    intake = DrugIntake(
        chembl_id="CHEMBL1431",
        aliases=["metformin", "Glucophage"],
        first_approval=1957,
        approved_indications=["type 2 diabetes mellitus"],
    )

    async def seed_once(
        drug_name: str,
        cache_dir: Path,
        date_before: date | None = None,
    ) -> DrugIntake:
        assert drug_name == "metformin"
        assert cache_dir == tmp_path
        assert date_before is None
        started.set()
        await release.wait()
        return intake

    tasks: dict[str, asyncio.Task[DrugIntake]] = {}
    with patch(
        "indication_scout.agents.supervisor.supervisor_tools.seed_drug_intake",
        new=AsyncMock(side_effect=seed_once),
    ) as seed_mock:
        first_task = asyncio.create_task(
            _get_shared_drug_intake(
                tasks,
                "Metformin hydrochloride",
                tmp_path,
                None,
            )
        )
        await asyncio.wait_for(started.wait(), timeout=1)
        second_task = asyncio.create_task(
            _get_shared_drug_intake(tasks, "metformin", tmp_path, None)
        )
        await asyncio.sleep(0)
        release.set()
        first, second = await asyncio.gather(first_task, second_task)

    seed_mock.assert_awaited_once_with("metformin", tmp_path, date_before=None)
    assert len(tasks) == 1
    assert list(tasks) == ["metformin"]
    assert first is intake
    assert second is intake
    assert first.model_dump() == {
        "chembl_id": "CHEMBL1431",
        "aliases": ["metformin", "Glucophage"],
        "first_approval": 1957,
        "approved_indications": ["type 2 diabetes mellitus"],
    }


def test_semaglutide_briefing_lists_mash_when_seeded():
    """The briefing the supervisor reads MUST include MASH for semaglutide.

    This is the regression that prevents the original failure: without MASH
    in the briefing, the supervisor cannot apply the APPROVED-CANDIDATE
    SHORT-CIRCUIT case C ("NAFLD is a SUPERSET of approved MASH") and would
    demote NAFLD as settled-unfavorable on the strength of completed Phase 3
    trials with no approval.
    """
    by_name, _ = _build_tools_with_drug_facts(
        drug_name="semaglutide",
        approved_indications=[
            "type 2 diabetes mellitus",
            "chronic weight management",
            "MASH",
        ],
        drug_aliases=["Ozempic", "Wegovy", "Rybelsus"],
    )

    briefing = by_name["get_drug_briefing"].invoke({"drug_name": "semaglutide"})

    assert "DRUG INTAKE: semaglutide" in briefing
    assert "Trade/generic names: Ozempic, Wegovy, Rybelsus" in briefing
    assert "FDA-approved indications:" in briefing
    assert "- MASH" in briefing
    assert "- type 2 diabetes mellitus" in briefing
    assert "- chronic weight management" in briefing


def test_briefing_handles_unknown_drug_gracefully():
    """get_drug_briefing on a drug with no facts should NOT crash, just return a
    well-formed empty-state briefing — the supervisor relies on this when it
    calls the tool before any sub-agent has populated drug_facts."""
    by_name, _ = _build_tools_with_drug_facts(
        drug_name="semaglutide",
        approved_indications=["MASH"],
    )

    briefing = by_name["get_drug_briefing"].invoke({"drug_name": "metformin"})

    assert "DRUG INTAKE: metformin" in briefing
    assert "no facts collected yet" in briefing


async def test_investigate_top_candidates_bounds_concurrency_and_preserves_order():
    """The candidate cap controls coverage while the concurrency setting bounds active work.

    The per-candidate startup jitter is patched to zero: it deliberately randomizes which
    candidates begin first, so a deterministic start order is only meaningful with it disabled.
    The concurrency bound and the final result order (which `asyncio.gather` guarantees regardless
    of start order) are unaffected by the jitter and are what this test actually covers.
    """
    settings = get_settings().model_copy(
        update={
            "supervisor_fanout": True,
            "supervisor_investigation_cap": 4,
            "supervisor_investigation_concurrency": 2,
        }
    )
    drug_profile = DrugProfile(chembl_id="CHEMBL1431")
    svc = MagicMock()
    svc.build_drug_profile = AsyncMock(return_value=drug_profile)
    with (
        patch(
            "indication_scout.agents.supervisor.supervisor_tools.get_settings",
            return_value=settings,
        ),
        patch(
            "indication_scout.agents.supervisor.supervisor_tools.build_mechanism_agent",
            return_value=MagicMock(),
        ),
    ):
        tools, _, _, _ = build_supervisor_tools(
            llm=MagicMock(), svc=svc, db=MagicMock()
        )

    investigate = {tool.name: tool for tool in tools}["investigate_top_candidates"]
    closure = dict(
        zip(
            investigate.coroutine.__code__.co_freevars,
            investigate.coroutine.__closure__,
            strict=False,
        )
    )
    diseases = ["Disease A", "Disease B", "Disease C", "Disease D"]
    allowed_diseases = closure["allowed_diseases"].cell_contents
    allowed_diseases.update(
        {disease.lower(): (disease, "competitor") for disease in diseases}
    )
    closure["find_candidates_done"].cell_contents.set()
    closure["analyze_mechanism_done"].cell_contents.set()
    drug_entry = closure["_ensure_drug_entry"].cell_contents("metformin")
    drug_entry["chembl_id"] = "CHEMBL1431"

    active = 0
    maximum_active = 0
    started: list[str] = []
    first_batch_started = asyncio.Event()
    release_first_batch = asyncio.Event()

    async def run_literature(tool_call: dict[str, Any]) -> MagicMock:
        nonlocal active, maximum_active
        disease = tool_call["args"]["disease_name"]
        active += 1
        maximum_active = max(maximum_active, active)
        started.append(disease)
        if len(started) == 2:
            first_batch_started.set()
        await release_first_batch.wait()
        active -= 1
        return MagicMock(artifact=LiteratureOutput())

    async def run_trials(tool_call: dict[str, Any]) -> MagicMock:
        return MagicMock(artifact=ClinicalTrialsOutput())

    literature_tool = closure["analyze_literature"].cell_contents

    async def run_tool(
        tool_instance: Any, tool_call: dict[str, Any], *args: Any, **kwargs: Any
    ) -> MagicMock:
        if tool_instance.name == "analyze_literature":
            return await run_literature(tool_call)
        return await run_trials(tool_call)

    with (
        patch.object(type(literature_tool), "ainvoke", new=run_tool),
        patch(
            "indication_scout.agents.supervisor.supervisor_tools.random.uniform",
            return_value=0.0,
        ),
        # No candidate is contaminated, so all four are investigated without a live openFDA/LLM approval check.
        patch(
            "indication_scout.agents.supervisor.supervisor_tools.get_fda_approved_disease_mapping",
            new=AsyncMock(return_value={}),
        ),
    ):
        task = asyncio.create_task(investigate.coroutine("metformin"))
        await asyncio.wait_for(first_batch_started.wait(), timeout=1)
        assert active == 2
        assert started == diseases[:2]
        release_first_batch.set()
        _, artifacts = await task

    assert maximum_active == 2
    assert started == diseases
    assert [artifact["disease"] for artifact in artifacts] == diseases
    svc.build_drug_profile.assert_awaited_once_with("CHEMBL1431")


async def test_concurrent_literature_calls_use_distinct_sessions():
    """Concurrent candidate literature work checks out and closes separate sessions."""
    call_dbs = [MagicMock(name="call_db_1"), MagicMock(name="call_db_2")]
    contexts = [
        MagicMock(name="session_context_1"),
        MagicMock(name="session_context_2"),
    ]
    for context, call_db in zip(contexts, call_dbs, strict=False):
        context.__enter__.return_value = call_db
        context.__exit__.return_value = False
    session_factory = MagicMock(side_effect=contexts)

    both_started = asyncio.Event()
    release = asyncio.Event()
    active = 0
    maximum_active = 0
    used_dbs: list[Any] = []

    def build_literature(**kwargs):
        return kwargs["db"]

    async def run_literature(agent, drug_name, disease_name):
        nonlocal active, maximum_active
        used_dbs.append(agent)
        active += 1
        maximum_active = max(maximum_active, active)
        if active == 2:
            both_started.set()
        await release.wait()
        active -= 1
        return LiteratureOutput()

    # analyze_literature is only exposed as a supervisor tool when fan-out is off; with fan-out on it is invoked directly by
    # investigate_top_candidates instead. Pin the setting so the tool is in the returned list.
    settings = get_settings().model_copy(update={"supervisor_fanout": False})

    with (
        patch(
            "indication_scout.agents.supervisor.supervisor_tools.get_settings",
            return_value=settings,
        ),
        patch(
            "indication_scout.agents.supervisor.supervisor_tools.build_mechanism_agent",
            return_value=MagicMock(),
        ),
        patch(
            "indication_scout.agents.supervisor.supervisor_tools.build_literature_agent",
            side_effect=build_literature,
        ),
        patch(
            "indication_scout.agents.supervisor.supervisor_tools.run_literature_agent",
            new=AsyncMock(side_effect=run_literature),
        ),
    ):
        tools, _, _, _ = build_supervisor_tools(
            llm=MagicMock(),
            svc=MagicMock(),
            db=MagicMock(),
            session_factory=session_factory,
        )
        analyze = {tool.name: tool for tool in tools}["analyze_literature"]
        closure = dict(
            zip(
                analyze.coroutine.__code__.co_freevars,
                analyze.coroutine.__closure__,
                strict=False,
            )
        )
        closure["allowed_diseases"].cell_contents.update(
            {
                "disease a": ("Disease A", "competitor"),
                "disease b": ("Disease B", "competitor"),
            }
        )
        closure["find_candidates_done"].cell_contents.set()
        closure["analyze_mechanism_done"].cell_contents.set()
        drug_entry = closure["_ensure_drug_entry"].cell_contents("metformin")
        drug_entry["drug_profile"] = DrugProfile(chembl_id="CHEMBL1431")

        tasks = [
            asyncio.create_task(analyze.coroutine("metformin", disease))
            for disease in ("Disease A", "Disease B")
        ]
        await asyncio.wait_for(both_started.wait(), timeout=1)
        release.set()
        results = await asyncio.gather(*tasks)

    assert maximum_active == 2
    assert used_dbs == call_dbs
    assert [artifact for _, artifact in results] == [
        LiteratureOutput(),
        LiteratureOutput(),
    ]
    assert session_factory.call_count == 2
    for context in contexts:
        context.__exit__.assert_called_once()


# --- analyze_mechanism merge: EFO ID dedup against competitor allowlist --------


def _build_tools_and_allowlists(
    competitors: dict[str, str],
):
    """Build supervisor tools and seed the closure-scoped competitor allowlist.

    competitors maps lowercase disease name → EFO ID. Each entry is registered as a
    "competitor"-source allowlist row, with its EFO ID indexed in allowed_efo_ids.

    Returns (merge_and_dedup, mechanism_candidates_buffer, allowed_diseases,
    allowed_efo_ids). The merge logic now lives on _merge_and_dedup_impl
    (reached via find_candidates → _find_candidates_impl → merge_and_dedup),
    so tests seed the buffer directly and invoke merge_and_dedup, bypassing
    the seed-phase gates and the analyze_mechanism path entirely.
    """
    llm = MagicMock()
    svc = MagicMock()
    db = MagicMock()
    with (
        patch(
            "indication_scout.agents.supervisor.supervisor_tools.build_clinical_trials_agent",
            new=MagicMock(return_value=MagicMock()),
        ),
        patch(
            "indication_scout.agents.supervisor.supervisor_tools.build_mechanism_agent",
            new=MagicMock(return_value=MagicMock()),
        ),
    ):
        tools, _, _, _ = build_supervisor_tools(llm=llm, svc=svc, db=db)

    by_name = {t.name: t for t in tools}
    fc = by_name["find_candidates"]
    # find_candidates wraps _find_candidates_impl; _find_candidates_impl closes
    # over allowed_diseases, allowed_efo_ids, and merge_and_dedup. The merge
    # function in turn closes over _merge_and_dedup_impl which holds the same
    # allowlist dicts plus mechanism_candidates_buffer.
    fc_outer = dict(
        zip(fc.coroutine.__code__.co_freevars, fc.coroutine.__closure__, strict=False)
    )
    fc_impl = fc_outer["_find_candidates_impl"].cell_contents
    fc_closure = dict(
        zip(fc_impl.__code__.co_freevars, fc_impl.__closure__, strict=False)
    )
    allowed_diseases = fc_closure["allowed_diseases"].cell_contents
    allowed_efo_ids = fc_closure["allowed_efo_ids"].cell_contents
    merge_and_dedup = fc_closure["merge_and_dedup"].cell_contents
    # Reach mechanism_candidates_buffer through _merge_and_dedup_impl.
    md_closure = dict(
        zip(
            merge_and_dedup.__code__.co_freevars,
            merge_and_dedup.__closure__,
            strict=False,
        )
    )
    md_impl = md_closure["_merge_and_dedup_impl"].cell_contents
    md_impl_closure = dict(
        zip(md_impl.__code__.co_freevars, md_impl.__closure__, strict=False)
    )
    mechanism_candidates_buffer = md_impl_closure[
        "mechanism_candidates_buffer"
    ].cell_contents

    allowed_diseases.clear()
    allowed_efo_ids.clear()
    mechanism_candidates_buffer.clear()
    for name, efo_id in competitors.items():
        allowed_diseases[name] = (name, "competitor")
        allowed_efo_ids[efo_id] = name

    return (
        merge_and_dedup,
        mechanism_candidates_buffer,
        allowed_diseases,
        allowed_efo_ids,
    )


def _ot_client_mock(name_to_resolved_id: dict[str, str | None] | None = None):
    """Return a MagicMock shaped like OpenTargetsClient as an async context manager.

    The yielded client exposes `resolve_disease_id(name)` as an AsyncMock whose
    return value is looked up in `name_to_resolved_id` (default: returns None for
    every name, simulating "no OT search hit").
    """
    mapping = name_to_resolved_id or {}

    async def _resolve(name: str) -> str | None:
        return mapping.get(name)

    client = MagicMock()
    client.resolve_disease_id = AsyncMock(side_effect=_resolve)

    ctx = MagicMock()
    ctx.__aenter__ = AsyncMock(return_value=client)
    ctx.__aexit__ = AsyncMock(return_value=None)

    return MagicMock(return_value=ctx)


@pytest.mark.parametrize(
    "competitors, mech_candidates, resolved_ids, expected_diseases, expected_efo_ids",
    [
        # Path 1: Same EFO, different name → upgrade to "both", no duplicate row.
        (
            {"non-small cell lung cancer": "EFO_0003060"},
            [("NSCLC", "EFO_0003060")],
            {},
            {"non-small cell lung cancer": ("non-small cell lung cancer", "both")},
            {"EFO_0003060": "non-small cell lung cancer"},
        ),
        # No path matches → two separate rows; mechanism candidate is added.
        (
            {"narcolepsy": "EFO_0003757"},
            [("type 2 diabetes mellitus", "EFO_0001360")],
            {},
            {
                "narcolepsy": ("narcolepsy", "competitor"),
                "type 2 diabetes mellitus": ("type 2 diabetes mellitus", "mechanism"),
            },
            {"EFO_0003757": "narcolepsy", "EFO_0001360": "type 2 diabetes mellitus"},
        ),
        # Path 2: Mechanism candidate has no EFO but the name matches a competitor →
        # name-fallback upgrades the existing row to "both".
        (
            {"narcolepsy": "EFO_0003757"},
            [("narcolepsy", None)],
            {},
            {"narcolepsy": ("narcolepsy", "both")},
            {"EFO_0003757": "narcolepsy"},
        ),
        # Mechanism candidate has no EFO and no name match → added as a new mechanism row;
        # allowed_efo_ids is unchanged.
        (
            {"narcolepsy": "EFO_0003757"},
            [("alzheimer disease", None)],
            {},
            {
                "narcolepsy": ("narcolepsy", "competitor"),
                "alzheimer disease": ("alzheimer disease", "mechanism"),
            },
            {"EFO_0003757": "narcolepsy"},
        ),
        # Path 2 (with no-EFO competitor): Competitor has no EFO (dropped during LLM merge);
        # mechanism EFO doesn't match an existing entry. Name match still works.
        (
            {"narcolepsy": "EFO_0003757", "depression": ""},
            [("depression", "EFO_0003761")],
            {},
            {
                "narcolepsy": ("narcolepsy", "competitor"),
                "depression": ("depression", "both"),
            },
            {"EFO_0003757": "narcolepsy", "EFO_0003761": "depression"},
        ),
        # Path 3: candidate ID missing AND name doesn't match — OT search resolves
        # the candidate name to an existing competitor ID, upgrading the existing row.
        (
            {"non-small cell lung cancer": "EFO_0003060"},
            [("nsclc adenocarcinoma", None)],
            {"nsclc adenocarcinoma": "EFO_0003060"},
            {"non-small cell lung cancer": ("non-small cell lung cancer", "both")},
            {"EFO_0003060": "non-small cell lung cancer"},
        ),
    ],
)
async def test_analyze_mechanism_merges_by_efo_id(
    competitors,
    mech_candidates,
    resolved_ids,
    expected_diseases,
    expected_efo_ids,
):
    """merge_and_dedup dedups against the competitor allowlist via three steps:
    (1) ID match, (2) exact-name match, (3) OT name-resolve fallback. The merge
    runs in find_candidates after analyze_mechanism buffers raw candidates; this
    test drives merge_and_dedup directly with a pre-seeded buffer."""
    # Drop empty-string EFOs from the seeded allowed_efo_ids — they're sentinels
    # for "competitor present but no EFO known" and the helper would index them.
    competitors_with_efo = {n: e for n, e in competitors.items() if e}
    (
        merge_and_dedup,
        mechanism_candidates_buffer,
        allowed_diseases,
        allowed_efo_ids,
    ) = _build_tools_and_allowlists(competitors_with_efo)

    # Re-add the no-EFO competitor entries (those don't enter allowed_efo_ids).
    for name, efo_id in competitors.items():
        if not efo_id:
            allowed_diseases[name] = (name, "competitor")

    for name, efo in mech_candidates:
        mechanism_candidates_buffer.append(
            MechanismCandidate(disease_name=name, disease_id=efo)
        )

    # Step 5 (LLM merge) is out of scope here and must not reach the network.
    with (
        patch(
            "indication_scout.agents.supervisor.supervisor_tools.OpenTargetsClient",
            new=_ot_client_mock(resolved_ids),
        ),
        patch(
            "indication_scout.agents.supervisor.supervisor_tools.merge_mechanism_entries",
            new=AsyncMock(return_value=[]),
        ),
    ):
        await merge_and_dedup(drug_name="testdrug")

    assert allowed_diseases == expected_diseases
    assert allowed_efo_ids == expected_efo_ids


# --- finalize_supervisor closure helpers (shared by the blurb-repair tests below) --


@pytest.mark.parametrize(
    "strength, direction, contradicting_trial_pmids, closes",
    [
        (
            "moderate",
            "contradicts",
            ["31514200"],
            True,
        ),  # a non-pilot human trial that gave the drug failed
        # No contradicting trial: observational records, genetic proxies and pilots only (metformin x Parkinson, which
        # the pair-level is_observational=False flag used to close).
        ("strong", "contradicts", [], False),
        ("weak", "contradicts", ["31514200"], False),  # too little evidence
        (
            "strong",
            "mixed",
            ["31514200"],
            False,
        ),  # the body does not point against the drug
    ],
)
def test_contradicting_literature_closes_card_signal_on_a_contradicting_trial(
    strength, direction, contradicting_trial_pmids, closes
):
    clinical_trials = ClinicalTrialsOutput(
        closure="live",
        closure_reason="No registry termination",
    )
    negative = EvidenceSummary(
        strength=strength,
        direction=direction,
        evidence_basis="drug_specific",
        is_observational=False,
        is_animal_only=False,
        contradicting_trial_pmids=contradicting_trial_pmids,
    )
    expected = (
        "CLOSED — human clinical literature contradicts efficacy for this indication"
        if closes
        else "LIVE — not closed (No registry termination)"
    )
    assert _closure_text(clinical_trials, negative) == expected


def _make_lit(
    strength: str,
    n_pmids: int,
    study_count: int,
    direction: str = "supports",
    is_observational: bool | None = None,
    is_animal_only: bool | None = None,
    safety_summary: str = "",
    indication_harm: bool | None = None,
) -> LiteratureOutput:
    return LiteratureOutput(
        pmids=[str(1000000 + i) for i in range(n_pmids)],
        evidence_summary=EvidenceSummary(
            strength=strength,
            direction=direction,
            study_count=study_count,
            is_observational=is_observational,
            is_animal_only=is_animal_only,
            summary="",
            key_findings=[],
            safety_summary=safety_summary,
            indication_harm=indication_harm,
        ),
    )


def _make_ct(
    total: int,
    completed: int,
    terminated: int,
    signals: "TrialSignals | None" = None,
    by_status: dict[str, int] | None = None,
) -> ClinicalTrialsOutput:
    relevant_by_status = by_status or {}
    return ClinicalTrialsOutput(
        search=SearchTrialsResult(total_count=total, by_status=by_status or {}),
        completed=CompletedTrialsResult(total_count=completed),
        terminated=TerminatedTrialsResult(total_count=terminated),
        search_coverage=TrialRelevanceCoverage(
            registry_query_matches=total,
            retrieved_records=total,
            classified_records=total,
            relevant_records=total,
            contaminated_records=0,
            unreviewed_records=0,
            coverage_complete=True,
            relevant_by_status=relevant_by_status,
        ),
        completed_coverage=TrialRelevanceCoverage(
            registry_query_matches=completed,
            retrieved_records=completed,
            classified_records=completed,
            relevant_records=completed,
            contaminated_records=0,
            unreviewed_records=0,
            coverage_complete=True,
            relevant_by_status={},
        ),
        terminated_coverage=TrialRelevanceCoverage(
            registry_query_matches=terminated,
            retrieved_records=terminated,
            classified_records=terminated,
            relevant_records=terminated,
            contaminated_records=0,
            unreviewed_records=0,
            coverage_complete=True,
            relevant_by_status={},
        ),
        signals=signals,
    )


def _finalize_tools_and_closure(cutoff: date | None = None):
    """Build supervisor tools (date_before=cutoff), return (tools_by_name,
    findings_local, allowed_diseases) seeded for direct closure manipulation of the
    finalize_supervisor blurb path."""
    llm = MagicMock()
    svc = MagicMock()
    db = MagicMock()
    with (
        patch(
            "indication_scout.agents.supervisor.supervisor_tools.build_clinical_trials_agent",
            new=MagicMock(return_value=MagicMock()),
        ),
        patch(
            "indication_scout.agents.supervisor.supervisor_tools.build_mechanism_agent",
            new=MagicMock(return_value=MagicMock()),
        ),
    ):
        tools, _, _, _ = build_supervisor_tools(
            llm=llm, svc=svc, db=db, date_before=cutoff
        )

    by_name = {t.name: t for t in tools}
    fin = by_name["finalize_supervisor"]
    # finalize_supervisor is a direct @tool decoration — closure lives on
    # .coroutine.__closure__ alongside the closure-scoped state we need to seed.
    fin_closure = dict(
        zip(fin.coroutine.__code__.co_freevars, fin.coroutine.__closure__, strict=False)
    )
    findings_local = fin_closure["findings_local"].cell_contents
    allowed_diseases = fin_closure["allowed_diseases"].cell_contents
    return by_name, findings_local, allowed_diseases


async def test_finalize_does_not_treat_unresolved_trial_query_as_zero_evidence():
    """Missing trial coverage is unknown, not zero: an unresolved candidate with literature evidence is ranked with the
    unresolved stage. One with no usable literature has no evidence at all and is gate-excluded.
    """
    by_name, findings_local, allowed_diseases = _finalize_tools_and_closure()
    allowed_diseases["unresolved disease"] = (
        "unresolved disease",
        "competitor",
    )
    findings_local["unresolved disease"] = {
        "literature": _make_lit("moderate", 2, 2, direction="supports"),
        "clinical_trials": ClinicalTrialsOutput(
            search=SearchTrialsResult(resolution_status="unresolved")
        ),
    }
    allowed_diseases["unresolved footer"] = (
        "unresolved footer",
        "competitor",
    )
    findings_local["unresolved footer"] = {
        "literature": _make_lit("none", 0, 0, direction="none"),
        "clinical_trials": ClinicalTrialsOutput(
            search=SearchTrialsResult(resolution_status="unresolved")
        ),
    }
    blurb = {
        "disease": "unresolved disease",
        "stage": "No relevant trials found in reviewed registry records",
        "literature": "None",
        "blocker": "No registered trials exist",
        "active_programs": "None active",
        "key_risk": "No programme exists",
        "verdict": "Untested",
        "watch": "",
        "prose": "No trials or active programmes exist.",
    }
    critic_out = json.dumps({"ordering": "consistent", "blurbs": [blurb]})

    with patch(
        "indication_scout.agents.supervisor.supervisor_tools.query_llm",
        new=AsyncMock(return_value=critic_out),
    ) as mock_query:
        await by_name["critique_ranking"].ainvoke(
            {
                "name": "critique_ranking",
                "args": {"blurbs": [blurb]},
                "id": "test_critique",
                "type": "tool_call",
            }
        )
        msg = await by_name["finalize_supervisor"].ainvoke(
            {
                "name": "finalize_supervisor",
                "args": {
                    "summary": (
                        "Ranked repurposing signals:\n"
                        "1. unresolved disease\n"
                        "- unresolved footer — no relevant trials; none active"
                    ),
                    "blurbs": [blurb],
                },
                "id": "test_finalize",
                "type": "tool_call",
            }
        )

    assert len(msg.artifact["blurbs"]) == 1
    ranked = msg.artifact["blurbs"][0]
    assert ranked["disease"] == "unresolved disease"
    assert ranked["stage"] == (
        "Trial search unavailable — disease name could not be resolved to a MeSH descriptor"
    )
    assert ranked["active_programs"] == "Unknown — registry search was not run"
    assert ranked["blocker"] == ""
    assert ranked["key_risk"] == ""
    assert ranked["verdict"] == ""
    assert ranked["watch"] == ""
    assert ranked["prose"] == ""
    # The candidate the model left out has no literature either, so it is gate-excluded instead of ranked, and its
    # demotion footer line is not repeated.
    assert msg.artifact["summary"] == (
        "Ranked repurposing signals:\n"
        "1. unresolved disease\n"
        "Evidence gate exclusions: unresolved footer — trial search unavailable (disease could not be resolved to a "
        "MeSH descriptor) and no usable literature signal (direction=none, study_count=0)"
    )
    assert (
        "authoritative trial query state = unresolved"
        in mock_query.await_args_list[0].args[0]
    )


async def test_fact_critic_flags_withdrawn_only_pair():
    """A pair whose ONLY on-record trial is withdrawn must surface a WITHDRAWN-before-enrolling
    clause in the critic FACT beside the withdrawn_only dev_stage. Guards the
    humira×asthma misorder: a withdrawn-only pair must not read as a live registered trial.
    """
    by_name, findings_local, allowed_diseases = _finalize_tools_and_closure()

    allowed_diseases["asthma"] = ("asthma", "competitor")
    findings_local["asthma"] = {
        "literature": _make_lit("weak", 1, 1, direction="supports"),
        # 1 trial total, all withdrawn; no completed/terminated; dev_stage withdrawn_only.
        "clinical_trials": _make_ct(
            1,
            0,
            0,
            signals=TrialSignals(dev_stage="withdrawn_only"),
            by_status={"WITHDRAWN": 1},
        ),
    }

    captured: dict[str, str] = {}

    async def _capture(prompt: str, system: str | None = None) -> str:
        captured["prompt"] = prompt
        return json.dumps(
            {"ordering": "consistent", "blurbs": [{"disease": "asthma", "prose": ""}]}
        )

    with patch(
        "indication_scout.agents.supervisor.supervisor_tools.query_llm",
        new=_capture,
    ):
        await by_name["critique_ranking"].ainvoke(
            {
                "name": "critique_ranking",
                "args": {"blurbs": [{"disease": "asthma", "prose": ""}]},
                "id": "test_critique",
                "type": "tool_call",
            }
        )

    assert "WITHDRAWN before enrolling" in captured["prompt"]
    # The withdrawn clause is additive to the stage, not a stage override.
    assert (
        "dev_stage = withdrawn_only (Only withdrawn trials on record (withdrawn before enrolling any patient))"
        in captured["prompt"]
    )


async def test_fact_critic_accepts_repairs_after_prose_reasoning():
    """The critic reasons in prose, then emits the object last — the repaired blurbs must be used."""
    by_name, findings_local, allowed_diseases = _finalize_tools_and_closure()

    allowed_diseases["asthma"] = ("asthma", "competitor")
    findings_local["asthma"] = {
        "literature": _make_lit("weak", 1, 1, direction="supports"),
        "clinical_trials": _make_ct(
            1, 0, 0, signals=TrialSignals(dev_stage="untested")
        ),
    }

    async def _prose_then_json(prompt: str, system: str | None = None) -> str:
        return (
            "The stage line contradicts the authoritative FACT, so I will repair it.\n\n"
            + json.dumps(
                {
                    "ordering": "consistent",
                    "blurbs": [{"disease": "asthma", "prose": "repaired"}],
                }
            )
        )

    with patch(
        "indication_scout.agents.supervisor.supervisor_tools.query_llm",
        new=_prose_then_json,
    ):
        out = await by_name["critique_ranking"].ainvoke(
            {
                "name": "critique_ranking",
                "args": {"blurbs": [{"disease": "asthma", "prose": "original"}]},
                "id": "test_critique",
                "type": "tool_call",
            }
        )

    assert "repaired" in out.content
    assert "original" not in out.content


async def test_fact_critic_places_controlled_efficacy_failure_after_live_signal():
    """Combined closure from controlled negative literature overrides the critic's ordering."""
    by_name, findings_local, allowed_diseases = _finalize_tools_and_closure()

    for name in ("closed disease", "live disease"):
        allowed_diseases[name] = (name, "competitor")
    findings_local["closed disease"] = {
        "literature": LiteratureOutput(
            evidence_summary=EvidenceSummary(
                strength="moderate",
                direction="contradicts",
                evidence_basis="drug_specific",
                is_observational=False,
                is_animal_only=False,
                contradicting_trial_pmids=["31514200"],
            )
        ),
        "clinical_trials": ClinicalTrialsOutput(closure="live"),
    }
    findings_local["live disease"] = {
        "literature": _make_lit("weak", 1, 1, direction="supports"),
        "clinical_trials": ClinicalTrialsOutput(closure="live"),
    }
    blurbs = [
        {"disease": "closed disease", "prose": "failed"},
        {"disease": "live disease", "prose": "live"},
    ]

    with patch(
        "indication_scout.agents.supervisor.supervisor_tools.query_llm",
        new=AsyncMock(return_value=json.dumps({"blurbs": blurbs})),
    ):
        out = await by_name["critique_ranking"].ainvoke(
            {
                "name": "critique_ranking",
                "args": {"blurbs": blurbs},
                "id": "test_critique",
                "type": "tool_call",
            }
        )

    returned = json.loads(out.content.split("THESE:\n", 1)[1])
    assert [item["disease"] for item in returned] == [
        "live disease",
        "closed disease",
    ]


async def test_finalize_uses_critic_order_not_llm_repassed_order():
    """The finalize trust-gap: when the critic REORDERS the blurbs, finalize must use the critic's
    order even if the LLM re-passes finalize with its ORIGINAL (bad) order. Guards the humira run
    where asthma reverted to #1 because finalize trusted the LLM's re-passed list."""
    by_name, findings_local, allowed_diseases = _finalize_tools_and_closure()

    for name in ("asthma", "crmo"):
        allowed_diseases[name] = (name, "competitor")
        findings_local[name] = {
            "literature": _make_lit("weak", 1, 1, direction="supports"),
            "clinical_trials": _make_ct(
                0, 0, 0, signals=TrialSignals(dev_stage="untested")
            ),
        }

    # Critic REORDERS [asthma, crmo] -> [crmo, asthma] (the correct demotion).
    critic_out = json.dumps(
        {
            "ordering": "reordered",
            "blurbs": [
                {"disease": "crmo", "prose": "human observational."},
                {"disease": "asthma", "prose": "animal-only."},
            ],
        }
    )
    with patch(
        "indication_scout.agents.supervisor.supervisor_tools.query_llm",
        new=AsyncMock(return_value=critic_out),
    ):
        await by_name["critique_ranking"].ainvoke(
            {
                "name": "critique_ranking",
                "args": {
                    "blurbs": [
                        {"disease": "asthma", "prose": "animal-only."},
                        {"disease": "crmo", "prose": "human observational."},
                    ]
                },
                "id": "test_critique",
                "type": "tool_call",
            }
        )
        # LLM re-passes finalize with the ORIGINAL bad order (asthma first) — finalize must ignore it.
        msg = await by_name["finalize_supervisor"].ainvoke(
            {
                "name": "finalize_supervisor",
                "args": {
                    "summary": "Ranked repurposing signals:\n1. asthma\n2. crmo",
                    "blurbs": [
                        {"disease": "asthma", "prose": "animal-only."},
                        {"disease": "crmo", "prose": "human observational."},
                    ],
                },
                "id": "test_call",
                "type": "tool_call",
            }
        )

    order = [b["disease"].lower() for b in msg.artifact["blurbs"]]
    assert order == ["crmo", "asthma"], f"finalize did not use critic order: {order}"

    # The rendered summary's numbered order must ALSO follow the critic, not the LLM's re-passed
    # summary string (which had asthma #1). Otherwise the MD (rendered from summary) and the JSON
    # (top_diseases, built from blurbs) disagree on rank — the bug this guards.
    summary_ranks = [
        re.match(r"^\d+\.\s+(.+)$", ln).group(1).strip().lower()
        for ln in msg.artifact["summary"].splitlines()
        if re.match(r"^\d+\.\s+", ln)
    ]
    assert summary_ranks == [
        "crmo",
        "asthma",
    ], f"summary rank order did not follow critic: {summary_ranks}"


async def test_fact_critic_no_withdrawn_note_when_live_trials_present():
    """Withdrawn clause fires only when EVERY on-record trial is withdrawn. A pair with a live
    trial alongside a withdrawn one must NOT get the 'all withdrawn' clause."""
    by_name, findings_local, allowed_diseases = _finalize_tools_and_closure()

    allowed_diseases["crmo"] = ("crmo", "competitor")
    findings_local["crmo"] = {
        "literature": _make_lit("weak", 2, 1, direction="supports"),
        # 3 total, 1 withdrawn but 2 others on record → not withdrawn-only.
        "clinical_trials": _make_ct(
            3,
            1,
            0,
            signals=TrialSignals(dev_stage="untested"),
            by_status={"WITHDRAWN": 1},
        ),
    }

    captured: dict[str, str] = {}

    async def _capture(prompt: str, system: str | None = None) -> str:
        captured["prompt"] = prompt
        return json.dumps(
            {"ordering": "consistent", "blurbs": [{"disease": "crmo", "prose": ""}]}
        )

    with patch(
        "indication_scout.agents.supervisor.supervisor_tools.query_llm",
        new=_capture,
    ):
        await by_name["critique_ranking"].ainvoke(
            {
                "name": "critique_ranking",
                "args": {"blurbs": [{"disease": "crmo", "prose": ""}]},
                "id": "test_critique",
                "type": "tool_call",
            }
        )

    assert "WITHDRAWN before enrolling" not in captured["prompt"]


async def test_fact_critic_flags_animal_only_literature():
    """A pair whose supporting literature is animal/in-vitro only (is_animal_only=True) must surface
    an ANIMAL/in-vitro clause in the critic FACT — the humira×asthma murine-model case.
    """
    by_name, findings_local, allowed_diseases = _finalize_tools_and_closure()

    allowed_diseases["asthma"] = ("asthma", "competitor")
    findings_local["asthma"] = {
        "literature": _make_lit(
            "weak", 1, 1, direction="supports", is_animal_only=True
        ),
        "clinical_trials": _make_ct(
            0, 0, 0, signals=TrialSignals(dev_stage="untested")
        ),
    }

    captured: dict[str, str] = {}

    async def _capture(prompt: str, system: str | None = None) -> str:
        captured["prompt"] = prompt
        return json.dumps(
            {"ordering": "consistent", "blurbs": [{"disease": "asthma", "prose": ""}]}
        )

    with patch(
        "indication_scout.agents.supervisor.supervisor_tools.query_llm",
        new=_capture,
    ):
        await by_name["critique_ranking"].ainvoke(
            {
                "name": "critique_ranking",
                "args": {"blurbs": [{"disease": "asthma", "prose": ""}]},
                "id": "test_critique",
                "type": "tool_call",
            }
        )

    assert "ANIMAL/in-vitro only" in captured["prompt"]


async def test_fact_critic_no_animal_note_when_human_or_undetermined():
    """The animal-only clause fires only for is_animal_only=True. False (human data) and None
    (nothing to grade) must NOT add the clause."""
    by_name, findings_local, allowed_diseases = _finalize_tools_and_closure()

    allowed_diseases["crmo"] = ("crmo", "competitor")  # human evidence → False
    findings_local["crmo"] = {
        "literature": _make_lit(
            "weak", 2, 2, direction="supports", is_animal_only=False
        ),
        "clinical_trials": _make_ct(
            0, 0, 0, signals=TrialSignals(dev_stage="untested")
        ),
    }
    allowed_diseases["psoriasis"] = ("psoriasis", "competitor")  # undetermined → None
    findings_local["psoriasis"] = {
        "literature": _make_lit("none", 0, 0, direction="none", is_animal_only=None),
        "clinical_trials": _make_ct(
            0, 0, 0, signals=TrialSignals(dev_stage="untested")
        ),
    }

    captured: dict[str, str] = {}

    async def _capture(prompt: str, system: str | None = None) -> str:
        captured["prompt"] = prompt
        return json.dumps(
            {
                "ordering": "consistent",
                "blurbs": [
                    {"disease": "crmo", "prose": ""},
                    {"disease": "psoriasis", "prose": ""},
                ],
            }
        )

    with patch(
        "indication_scout.agents.supervisor.supervisor_tools.query_llm",
        new=_capture,
    ):
        await by_name["critique_ranking"].ainvoke(
            {
                "name": "critique_ranking",
                "args": {
                    "blurbs": [
                        {"disease": "crmo", "prose": ""},
                        {"disease": "psoriasis", "prose": ""},
                    ]
                },
                "id": "test_critique",
                "type": "tool_call",
            }
        )

    assert "ANIMAL/in-vitro only" not in captured["prompt"]


async def test_fact_critic_flags_indication_harm_literature():
    """A pair whose literature has indication_harm=True (a harm reported for THIS indication) must
    surface the terse safety clause in the critic FACT."""
    by_name, findings_local, allowed_diseases = _finalize_tools_and_closure()

    allowed_diseases["arthritis"] = ("arthritis", "competitor")
    findings_local["arthritis"] = {
        "literature": _make_lit(
            "strong",
            2,
            2,
            direction="supports",
            indication_harm=True,
        ),
        "clinical_trials": _make_ct(
            0, 0, 0, signals=TrialSignals(dev_stage="untested")
        ),
    }

    captured: dict[str, str] = {}

    async def _capture(prompt: str, system: str | None = None) -> str:
        captured["prompt"] = prompt
        return json.dumps(
            {
                "ordering": "consistent",
                "blurbs": [{"disease": "arthritis", "prose": ""}],
            }
        )

    with patch(
        "indication_scout.agents.supervisor.supervisor_tools.query_llm",
        new=_capture,
    ):
        await by_name["critique_ranking"].ainvoke(
            {
                "name": "critique_ranking",
                "args": {"blurbs": [{"disease": "arthritis", "prose": ""}]},
                "id": "test_critique",
                "type": "tool_call",
            }
        )

    assert "safety signal reported for this indication" in captured["prompt"]


async def test_fact_critic_no_safety_note_when_no_indication_harm():
    """indication_harm=False must NOT add a safety clause; absence of a signal is not evidence the
    drug is safe (and a drug-level safety_summary alone does not trigger it)."""
    by_name, findings_local, allowed_diseases = _finalize_tools_and_closure()

    allowed_diseases["crmo"] = ("crmo", "competitor")
    findings_local["crmo"] = {
        "literature": _make_lit(
            "weak",
            2,
            2,
            direction="supports",
            safety_summary="drug-level withdrawal (PMID: 111)",
            indication_harm=False,
        ),
        "clinical_trials": _make_ct(
            0, 0, 0, signals=TrialSignals(dev_stage="untested")
        ),
    }

    captured: dict[str, str] = {}

    async def _capture(prompt: str, system: str | None = None) -> str:
        captured["prompt"] = prompt
        return json.dumps(
            {"ordering": "consistent", "blurbs": [{"disease": "crmo", "prose": ""}]}
        )

    with patch(
        "indication_scout.agents.supervisor.supervisor_tools.query_llm",
        new=_capture,
    ):
        await by_name["critique_ranking"].ainvoke(
            {
                "name": "critique_ranking",
                "args": {"blurbs": [{"disease": "crmo", "prose": ""}]},
                "id": "test_critique",
                "type": "tool_call",
            }
        )

    assert "safety signal reported for this indication" not in captured["prompt"]


async def test_finalize_keeps_observational_when_fact_is_true():
    """The repair is one-directional: when is_observational is True, a legitimate
    'observational' claim must be left untouched (never add/alter design wording)."""
    by_name, findings_local, allowed_diseases = _finalize_tools_and_closure()

    allowed_diseases["disease x"] = ("disease x", "competitor")
    findings_local["disease x"] = {
        "literature": _make_lit(
            "moderate", 5, 2, direction="supports", is_observational=True
        ),
        "clinical_trials": _make_ct(0, 0, 0),
    }

    await by_name["critique_ranking"].ainvoke(
        {
            "name": "critique_ranking",
            "args": {"blurbs": []},
            "id": "test_critique",
            "type": "tool_call",
        }
    )
    msg = await by_name["finalize_supervisor"].ainvoke(
        {
            "name": "finalize_supervisor",
            "args": {
                "summary": "Ranked repurposing signals:\n1. disease x — x",
                "blurbs": [
                    {
                        "disease": "disease x",
                        "key_risk": "Evidence is observational only",
                        "prose": "",
                        "literature": "Moderate, supports",
                    }
                ],
            },
            "id": "test_call",
            "type": "tool_call",
        }
    )

    blurbs = msg.artifact["blurbs"]
    assert len(blurbs) == 1
    assert blurbs[0]["key_risk"] == "Evidence is observational only"


async def test_finalize_repairs_false_no_phase3_stage():
    """Deterministic dev_stage override: when dev_stage=completed_phase3, finalize must rewrite a
    `stage` that falsely claims 'Phase 4 exploratory only / Phase 3 never initiated'."""
    by_name, findings_local, allowed_diseases = _finalize_tools_and_closure()

    allowed_diseases["pcos"] = ("pcos", "competitor")
    findings_local["pcos"] = {
        "literature": _make_lit("strong", 10, 5, direction="supports"),
        "clinical_trials": _make_ct(
            50,
            22,
            0,
            signals=TrialSignals(
                highest_completed_phase="Phase 3",
                has_completed_phase3=True,
                has_completed_pure_phase3=True,
                completed_phase3_nct_ids=["NCT00068861"],
                dev_stage="completed_phase3",
            ),
        ),
    }

    await by_name["critique_ranking"].ainvoke(
        {
            "name": "critique_ranking",
            "args": {"blurbs": []},
            "id": "test_critique",
            "type": "tool_call",
        }
    )
    # critique got [] (didn't cover this blurb) → finalize runs the fact critic. Mock it to
    # return the blurb UNCHANGED, proving the deterministic `stage` floor corrects stage even
    # when the critic doesn't touch it. (Hermetic: no live LLM call.)
    critic_out = json.dumps(
        {
            "ordering": "consistent",
            "blurbs": [
                {
                    "disease": "pcos",
                    "stage": "Phase 4 exploratory only (no dedicated development program)",
                    "prose": "",
                }
            ],
        }
    )
    with patch(
        "indication_scout.agents.supervisor.supervisor_tools.query_llm",
        new=AsyncMock(return_value=critic_out),
    ):
        msg = await by_name["finalize_supervisor"].ainvoke(
            {
                "name": "finalize_supervisor",
                "args": {
                    "summary": "Ranked repurposing signals:\n1. pcos — x",
                    "blurbs": [
                        {
                            "disease": "pcos",
                            "stage": "Phase 4 exploratory only (no dedicated development program)",
                            "prose": "",
                        }
                    ],
                },
                "id": "test_call",
                "type": "tool_call",
            }
        )

    b = msg.artifact["blurbs"][0]
    assert "exploratory only" not in b["stage"].lower()
    assert b["stage"] == "Phase 3 completed for this indication"


async def test_finalize_keeps_stage_when_no_completed_phase3():
    """dev_stage=exploratory_phase4_only renders the authoritative Phase 4 phrase — a
    legitimate 'exploratory only' stage is preserved (the override never invents a phase).
    """
    by_name, findings_local, allowed_diseases = _finalize_tools_and_closure()

    allowed_diseases["disease y"] = ("disease y", "competitor")
    findings_local["disease y"] = {
        "literature": _make_lit("moderate", 4, 2, direction="supports"),
        "clinical_trials": _make_ct(
            5,
            2,
            0,
            signals=TrialSignals(
                highest_completed_phase="Phase 4",
                has_completed_phase3=False,
                dev_stage="exploratory_phase4_only",
            ),
        ),
    }

    await by_name["critique_ranking"].ainvoke(
        {
            "name": "critique_ranking",
            "args": {"blurbs": []},
            "id": "test_critique",
            "type": "tool_call",
        }
    )
    msg = await by_name["finalize_supervisor"].ainvoke(
        {
            "name": "finalize_supervisor",
            "args": {
                "summary": "Ranked repurposing signals:\n1. disease y — x",
                "blurbs": [
                    {
                        "disease": "disease y",
                        "stage": "Phase 4 exploratory only (no dedicated development program)",
                        "prose": "",
                    }
                ],
            },
            "id": "test_call",
            "type": "tool_call",
        }
    )

    b = msg.artifact["blurbs"][0]
    assert b["stage"] == (
        "Phase 4 exploratory only (post-approval off-label study; no dedicated "
        "development program for this indication)"
    )


async def test_finalize_repairs_false_stage_in_demotion_footer():
    """The T1DM bug: a demoted candidate's footer line falsely says 'Phase 4 exploratory only,
    no dedicated development program' while dev_stage=active_phase3. finalize must overwrite the
    false stage clause with the authoritative dev_stage phrase (incl. the active NCTs).
    """
    by_name, findings_local, allowed_diseases = _finalize_tools_and_closure()

    allowed_diseases["type 1 diabetes mellitus"] = (
        "type 1 diabetes mellitus",
        "competitor",
    )
    findings_local["type 1 diabetes mellitus"] = {
        "literature": _make_lit("moderate", 6, 3, direction="supports"),
        "clinical_trials": _make_ct(
            16,
            4,
            0,
            signals=TrialSignals(
                has_active_phase3=True,
                active_phase3_nct_ids=["NCT06909006", "NCT06894784"],
                dev_stage="active_phase3",
            ),
        ),
    }

    await by_name["critique_ranking"].ainvoke(
        {
            "name": "critique_ranking",
            "args": {"blurbs": []},
            "id": "c",
            "type": "tool_call",
        }
    )
    summary = (
        "Ranked repurposing signals:\n"
        "Demoted — approval relationship:\n"
        "- Type 1 Diabetes Mellitus — related_family (T2DM approved; T1DM is a distinct "
        "disease; Phase 4 exploratory only, no dedicated development program; "
        "moderate literature)"
    )
    msg = await by_name["finalize_supervisor"].ainvoke(
        {
            "name": "finalize_supervisor",
            "args": {"summary": summary, "blurbs": []},
            "id": "test_footer",
            "type": "tool_call",
        }
    )

    out = msg.artifact["summary"]
    assert "Phase 4 exploratory only" not in out
    assert "no dedicated development program" not in out
    assert "Active Phase 3 development on record" in out
    assert "NCT06909006" in out
    # The rest of the footer line (relationship, literature) is preserved.
    assert "related_family" in out
    assert "moderate literature" in out


async def test_finalize_leaves_footer_when_dev_stage_agrees():
    """A demoted candidate whose dev_stage is genuinely exploratory_phase4_only keeps its
    'Phase 4 exploratory only' footer text — the repair only fires on a program-stage.
    """
    by_name, findings_local, allowed_diseases = _finalize_tools_and_closure()

    allowed_diseases["disease z"] = ("disease z", "competitor")
    findings_local["disease z"] = {
        "literature": _make_lit("weak", 2, 1, direction="supports"),
        "clinical_trials": _make_ct(
            3, 0, 0, signals=TrialSignals(dev_stage="exploratory_phase4_only")
        ),
    }

    await by_name["critique_ranking"].ainvoke(
        {
            "name": "critique_ranking",
            "args": {"blurbs": []},
            "id": "c",
            "type": "tool_call",
        }
    )
    summary = (
        "Ranked repurposing signals:\n"
        "Demoted — approval relationship:\n"
        "- Disease Z — related_family (Phase 4 exploratory only, no dedicated development "
        "program; weak literature)"
    )
    msg = await by_name["finalize_supervisor"].ainvoke(
        {
            "name": "finalize_supervisor",
            "args": {"summary": summary, "blurbs": []},
            "id": "test_footer_agree",
            "type": "tool_call",
        }
    )

    assert "Phase 4 exploratory only" in msg.artifact["summary"]


async def test_finalize_repairs_false_stage_in_ranked_summary_line():
    """The ranked-line analog of the footer leak: a ranked summary line falsely says 'no formal
    development program' while dev_stage=active_phase3. finalize must overwrite the false clause
    with the authoritative dev_stage phrase, keeping the rest of the line intact."""
    by_name, findings_local, allowed_diseases = _finalize_tools_and_closure()

    allowed_diseases["type 1 diabetes mellitus"] = (
        "type 1 diabetes mellitus",
        "competitor",
    )
    findings_local["type 1 diabetes mellitus"] = {
        "literature": _make_lit("moderate", 6, 3, direction="supports"),
        "clinical_trials": _make_ct(
            16,
            4,
            0,
            signals=TrialSignals(
                has_active_phase3=True,
                active_phase3_nct_ids=["NCT06909006"],
                dev_stage="active_phase3",
            ),
        ),
    }

    await by_name["critique_ranking"].ainvoke(
        {
            "name": "critique_ranking",
            "args": {"blurbs": []},
            "id": "c",
            "type": "tool_call",
        }
    )
    summary = (
        "Ranked repurposing signals:\n"
        "1. Type 1 Diabetes Mellitus — moderate literature; no formal development program; "
        "watch nothing"
    )
    msg = await by_name["finalize_supervisor"].ainvoke(
        {
            "name": "finalize_supervisor",
            "args": {
                "summary": summary,
                "blurbs": [
                    {"disease": "type 1 diabetes mellitus", "stage": "x", "prose": "p"}
                ],
            },
            "id": "test_ranked",
            "type": "tool_call",
        }
    )

    out = msg.artifact["summary"]
    assert "no formal development program" not in out
    assert "Active Phase 3 development on record" in out
    assert "NCT06909006" in out
    assert "moderate literature" in out


async def test_finalize_enrich_overwrites_interpretive_fields():
    """The enrich pass: when judge_interpretive returns a judgment, finalize overwrites the
    blurb's blocker/key_risk/verdict/prose from it (one source of truth — the LLM no longer
    authors them). Patches judge_interpretive to a known value (the autouse fixture is
    overridden here)."""
    from indication_scout.services.judge_interpretive import InterpretiveJudgment

    by_name, findings_local, allowed_diseases = _finalize_tools_and_closure()
    allowed_diseases["pcos"] = ("pcos", "competitor")
    findings_local["pcos"] = {
        "literature": _make_lit("strong", 10, 5, direction="supports"),
        "clinical_trials": _make_ct(
            50,
            22,
            0,
            signals=TrialSignals(
                highest_completed_phase="Phase 3",
                has_completed_phase3=True,
                completed_phase3_nct_ids=["NCT1"],
                dev_stage="completed_phase3",
                active_programs="Phase 3 recruiting (NCT1)",
            ),
        ),
    }

    await by_name["critique_ranking"].ainvoke(
        {
            "name": "critique_ranking",
            "args": {"blurbs": []},
            "id": "c",
            "type": "tool_call",
        }
    )

    interp = InterpretiveJudgment(
        blocker="Regulatory differentiation burden",
        key_risk="May not beat approved family member",
        verdict="Live but bottlenecked",
        prose="A completed pivotal program exists with active follow-on trials. The "
        "remaining question is commercial differentiation.",
    )
    with (
        patch(
            "indication_scout.agents.supervisor.supervisor_tools.query_llm",
            new=AsyncMock(return_value=json.dumps({"ordering": "ok", "blurbs": []})),
        ),
        patch(
            "indication_scout.agents.supervisor.supervisor_tools.judge_interpretive",
            new=AsyncMock(return_value=interp),
        ),
    ):
        msg = await by_name["finalize_supervisor"].ainvoke(
            {
                "name": "finalize_supervisor",
                "args": {
                    "summary": "Ranked repurposing signals:\n1. pcos — x",
                    "blurbs": [
                        {
                            "disease": "pcos",
                            "stage": "draft",
                            "verdict": "LLM-WROTE-THIS-SHOULD-BE-REPLACED",
                            "blocker": "LLM-WROTE-THIS",
                            "key_risk": "LLM-WROTE-THIS",
                            "prose": "LLM wrote this and it should be replaced.",
                        }
                    ],
                },
                "id": "f",
                "type": "tool_call",
            }
        )

    b = msg.artifact["blurbs"][0]
    assert b["verdict"] == "Live but bottlenecked"
    assert b["blocker"] == "Regulatory differentiation burden"
    assert b["key_risk"] == "May not beat approved family member"
    assert b["prose"].startswith("A completed pivotal program")
    # stage still came from the dev_stage override (not the LLM draft).
    assert "Phase 3 completed" in b["stage"]


# ------------------------------------------------------------------
# _literature_oneliner — class_level basis must not read as direct drug strength
# ------------------------------------------------------------------

from indication_scout.agents.supervisor.supervisor_tools import (  # noqa: E402
    _literature_oneliner,
)


def test_literature_oneliner_drug_specific_renders_strength_direction_design():
    es = EvidenceSummary(
        strength="strong",
        direction="supports",
        is_observational=False,
        evidence_basis="drug_specific",
    )
    assert _literature_oneliner(es) == "strong, supports, RCT-backed / controlled"


def test_literature_oneliner_class_level_states_basis_not_strength():
    """The Parkinson bug: class-level evidence must NOT render 'strong, ..., RCT-backed'."""
    es = EvidenceSummary(
        strength="none",
        direction="none",
        is_observational=None,
        evidence_basis="class_level",
    )
    assert (
        _literature_oneliner(es)
        == "class-level signal (no direct evidence for this drug)"
    )


def test_literature_oneliner_animal_only_renders_caveat():
    """The humira×asthma case: animal-only evidence renders the 'animal/in-vitro only' design token
    instead of 'undetermined design', surfacing the clinical caveat."""
    es = EvidenceSummary(
        strength="weak",
        direction="supports",
        is_observational=None,
        is_animal_only=True,
        evidence_basis="drug_specific",
    )
    assert _literature_oneliner(es) == "weak, supports, animal/in-vitro only"


def test_literature_oneliner_animal_only_takes_precedence_over_observational():
    """is_animal_only=True overrides the observational token (they shouldn't co-occur, but animal
    wins if they do — a mouse study is never 'observational' human evidence)."""
    es = EvidenceSummary(
        strength="weak",
        direction="supports",
        is_observational=True,
        is_animal_only=True,
        evidence_basis="drug_specific",
    )
    assert _literature_oneliner(es) == "weak, supports, animal/in-vitro only"


def test_literature_oneliner_none_summary_returns_none():
    assert _literature_oneliner(None) == "None"


def test_literature_oneliner_indication_harm_appends_terse_flag():
    """indication_harm=True (a harm reported for THIS indication) appends the terse flag. The flag
    is driven by the disease-specific signal, NOT the drug-level safety_summary/severity.
    """
    es = EvidenceSummary(
        strength="strong",
        direction="supports",
        is_observational=False,
        evidence_basis="drug_specific",
        indication_harm=True,
        indication_harm_summary="CV events in colorectal adenoma prevention (PMID: 15713943).",
    )
    assert (
        _literature_oneliner(es)
        == "strong, supports, RCT-backed / controlled, ⚠️ safety signal reported for this indication"
    )


def test_literature_oneliner_no_indication_harm_omits_flag():
    """No indication-specific harm → NO flag, even when a DRUG-LEVEL safety_summary exists (the
    drug-level 'WITHDRAWN' signal is deliberately not surfaced in the ranking one-liner).
    """
    es = EvidenceSummary(
        strength="strong",
        direction="supports",
        is_observational=False,
        evidence_basis="drug_specific",
        safety_summary="Rofecoxib withdrawn 2004 for cardiovascular risk (PMID: 15713943).",
        safety_severity="withdrawn",
        indication_harm=False,
    )
    assert _literature_oneliner(es) == "strong, supports, RCT-backed / controlled"


# --- Summary footer accounting: dedup, closed-signals rebuild, not-ranked disclosure ---------------


async def _critique_then_finalize(by_name, critic_blurbs: list[dict], summary: str):
    """Run critique_ranking (LLM stubbed to return `critic_blurbs`) then finalize_supervisor."""
    critic_out = json.dumps({"ordering": "consistent", "blurbs": critic_blurbs})
    with patch(
        "indication_scout.agents.supervisor.supervisor_tools.query_llm",
        new=AsyncMock(return_value=critic_out),
    ):
        await by_name["critique_ranking"].ainvoke(
            {
                "name": "critique_ranking",
                "args": {"blurbs": critic_blurbs},
                "id": "test_critique",
                "type": "tool_call",
            }
        )
        return await by_name["finalize_supervisor"].ainvoke(
            {
                "name": "finalize_supervisor",
                "args": {"summary": summary, "blurbs": critic_blurbs},
                "id": "test_finalize",
                "type": "tool_call",
            }
        )


async def test_finalize_dedups_duplicate_blurbs_and_emits_no_empty_footers():
    """The critic returned the same disease twice (metformin x cardiovascular disorder) and the
    ranked block rendered it twice. Keep the first entry only; with nothing closed, unranked or
    gate-dropped, no footer line is emitted at all."""
    by_name, findings_local, allowed_diseases = _finalize_tools_and_closure()
    allowed_diseases["cardiovascular disorder"] = (
        "cardiovascular disorder",
        "competitor",
    )
    findings_local["cardiovascular disorder"] = {
        "literature": _make_lit("strong", 3, 3, direction="supports"),
        "clinical_trials": _make_ct(
            2, 1, 0, signals=TrialSignals(dev_stage="untested")
        ),
    }
    blurbs = [
        {"disease": "cardiovascular disorder", "prose": "first copy."},
        {"disease": "cardiovascular disorder", "prose": "second copy."},
    ]
    msg = await _critique_then_finalize(
        by_name,
        blurbs,
        "Candidates assessed for testdrug:\n"
        "1. cardiovascular disorder — strong\n"
        "2. cardiovascular disorder — strong",
    )

    assert [b["disease"] for b in msg.artifact["blurbs"]] == ["cardiovascular disorder"]
    assert msg.artifact["blurbs"][0]["prose"] == "first copy."
    assert msg.artifact["summary"] == (
        "Candidates assessed for testdrug:\n1. cardiovascular disorder — strong"
    )


async def test_finalize_rebuilds_closed_signals_footer_from_closure_verdicts():
    """The 'Closed signals:' footer is derived from the same closure fact the card's assessment
    uses; the LLM's own line (naming a live candidate) is discarded."""
    by_name, findings_local, allowed_diseases = _finalize_tools_and_closure()
    closed_ct = _make_ct(
        1, 1, 0, signals=TrialSignals(dev_stage="phase3_completed")
    ).model_copy(update={"closure": "closed", "closure_reason": "Phase 3 failed."})
    live_ct = _make_ct(
        1, 1, 0, signals=TrialSignals(dev_stage="phase3_completed")
    ).model_copy(update={"closure": "live", "closure_reason": "No failure on record."})
    for name, ct in (("copd", closed_ct), ("aki", closed_ct), ("raynaud", live_ct)):
        allowed_diseases[name] = (name, "competitor")
        findings_local[name] = {
            "literature": _make_lit("moderate", 2, 2, direction="mixed"),
            "clinical_trials": ct,
        }
    blurbs = [
        {"disease": "raynaud", "prose": "live."},
        {"disease": "copd", "prose": "closed."},
        {"disease": "aki", "prose": "closed."},
    ]
    msg = await _critique_then_finalize(
        by_name,
        blurbs,
        "Candidates assessed for testdrug:\n1. raynaud\n2. copd\n3. aki\n\nClosed signals: raynaud",
    )

    lines = msg.artifact["summary"].splitlines()
    assert lines[:4] == [
        "Candidates assessed for testdrug:",
        "1. raynaud",
        "2. copd",
        "3. aki",
    ]
    assert [ln for ln in lines if ln.startswith("Closed signals:")] == [
        "Closed signals: copd, aki"
    ]


async def test_finalize_discloses_every_investigated_disease_not_ranked():
    """Every disease that reached the findings stage is either ranked, gate-excluded, or named in a
    'Not ranked:' line with its reason (absent from ranking / combination-only demotion). A candidate
    whose trial query was unresolved is ranked last even when the model left it out. A gate-excluded
    disease appears in the gate line only, whether the model submitted it as a blurb or silently left
    it out.
    """
    by_name, findings_local, allowed_diseases = _finalize_tools_and_closure()
    fin = by_name["finalize_supervisor"]
    fin_closure = dict(
        zip(fin.coroutine.__code__.co_freevars, fin.coroutine.__closure__, strict=False)
    )
    approval_labels = fin_closure["approval_labels"].cell_contents

    supported = _make_lit("moderate", 2, 2, direction="supports")
    for name in ("ranked one", "endothelial dysfunction", "obesity"):
        allowed_diseases[name] = (name, "competitor")
        findings_local[name] = {
            "literature": supported,
            "clinical_trials": _make_ct(
                1, 1, 0, signals=TrialSignals(dev_stage="untested")
            ),
        }
    allowed_diseases["unresolved one"] = ("unresolved one", "competitor")
    findings_local["unresolved one"] = {
        "literature": supported,
        "clinical_trials": ClinicalTrialsOutput(
            search=SearchTrialsResult(resolution_status="unresolved")
        ),
    }
    for name in ("gate drop", "silent gate drop"):
        allowed_diseases[name] = (name, "competitor")
        findings_local[name] = {
            "literature": _make_lit("none", 0, 0, direction="none"),
            "clinical_trials": _make_ct(
                0, 0, 0, signals=TrialSignals(dev_stage="untested")
            ),
        }
    approval_labels["obesity"] = "combination_only"

    blurbs = [
        {"disease": "ranked one", "prose": "ranked."},
        {"disease": "gate drop", "prose": "dropped by gate."},
    ]
    msg = await _critique_then_finalize(
        by_name,
        blurbs,
        "Candidates assessed for testdrug:\n1. ranked one\n2. gate drop",
    )

    assert msg.artifact["summary"] == (
        "Candidates assessed for testdrug:\n"
        "1. ranked one\n"
        "2. unresolved one\n"
        "Not ranked: endothelial dysfunction — investigated but absent from the supervisor's "
        "ranking; obesity — demoted: approved only as a fixed-dose combination\n"
        "Evidence gate exclusions: gate drop — 0 relevant trials and no usable literature signal "
        "(direction=none, study_count=0); silent gate drop — 0 relevant trials and no usable "
        "literature signal (direction=none, study_count=0)"
    )


async def test_finalize_replaces_summary_when_every_candidate_fails_evidence_gate():
    """When no candidate survives the evidence gate, the LLM's explanation and the gate reasons are replaced by a fixed
    plain-language summary listing the diseases checked; an unresolved trial search is noted per disease.
    """
    by_name, findings_local, allowed_diseases = _finalize_tools_and_closure()
    allowed_diseases["tourette syndrome"] = ("tourette syndrome", "mechanism")
    findings_local["tourette syndrome"] = {
        "literature": _make_lit("none", 0, 0, direction="none"),
        "clinical_trials": _make_ct(
            0, 0, 0, signals=TrialSignals(dev_stage="untested")
        ),
    }
    allowed_diseases["stuttering"] = ("stuttering", "mechanism")
    findings_local["stuttering"] = {
        "literature": _make_lit("none", 0, 0, direction="none"),
        "clinical_trials": ClinicalTrialsOutput(
            search=SearchTrialsResult(resolution_status="unresolved")
        ),
    }

    msg = await _critique_then_finalize(
        by_name,
        [{"disease": "tourette syndrome", "prose": "no evidence."}],
        "Candidates assessed for testdrug:\n\nNo candidates met the evidence gate (direction=none, study_count=0).",
    )

    assert msg.artifact == {
        "summary": (
            "Candidates assessed for testdrug:\n\n"
            "No candidate had literature evidence or a relevant clinical trial for this drug, so none was ranked.\n\n"
            "Diseases checked: tourette syndrome, stuttering (trial search unavailable)"
        ),
        "blurbs": [],
    }


async def test_finalize_ranks_unresolved_candidates_after_searched_ones():
    """A candidate whose registry query was unresolved is listed after every searched candidate, even when the model
    ranked it first, and its blurb carries the unresolved stage."""
    by_name, findings_local, allowed_diseases = _finalize_tools_and_closure()
    supported = _make_lit("moderate", 2, 2, direction="supports")
    for name in ("searched a", "searched b"):
        allowed_diseases[name] = (name, "competitor")
        findings_local[name] = {
            "literature": supported,
            "clinical_trials": _make_ct(
                1, 1, 0, signals=TrialSignals(dev_stage="untested")
            ),
        }
    allowed_diseases["unresolved one"] = ("unresolved one", "competitor")
    findings_local["unresolved one"] = {
        "literature": supported,
        "clinical_trials": ClinicalTrialsOutput(
            search=SearchTrialsResult(resolution_status="unresolved")
        ),
    }

    blurbs = [
        {"disease": "unresolved one", "prose": "first by the model."},
        {"disease": "searched a", "prose": "a."},
        {"disease": "searched b", "prose": "b."},
    ]
    msg = await _critique_then_finalize(
        by_name,
        blurbs,
        "Candidates assessed for testdrug:\n1. unresolved one\n2. searched a\n3. searched b",
    )

    assert msg.artifact["summary"] == (
        "Candidates assessed for testdrug:\n"
        "1. searched a\n"
        "2. searched b\n"
        "3. unresolved one"
    )
    assert [b["disease"] for b in msg.artifact["blurbs"]] == [
        "searched a",
        "searched b",
        "unresolved one",
    ]
    unresolved = msg.artifact["blurbs"][2]
    assert unresolved["stage"] == (
        "Trial search unavailable — disease name could not be resolved to a MeSH descriptor"
    )
    assert unresolved["active_programs"] == "Unknown — registry search was not run"


async def test_investigate_top_candidates_names_every_candidate_to_rank():
    """The result ends by naming the candidates the ranking must cover: gate-excluded and unresolved ones are left out.

    Without this line the supervisor decided membership itself, cut the list short and misapplied the gate.
    """
    settings = get_settings().model_copy(
        update={
            "supervisor_fanout": True,
            "supervisor_investigation_cap": 4,
            "supervisor_investigation_concurrency": 4,
        }
    )
    svc = MagicMock()
    svc.build_drug_profile = AsyncMock(return_value=DrugProfile(chembl_id="CHEMBL1431"))
    with (
        patch(
            "indication_scout.agents.supervisor.supervisor_tools.get_settings",
            return_value=settings,
        ),
        patch(
            "indication_scout.agents.supervisor.supervisor_tools.build_mechanism_agent",
            return_value=MagicMock(),
        ),
    ):
        tools, _, _, _ = build_supervisor_tools(
            llm=MagicMock(), svc=svc, db=MagicMock()
        )

    investigate = {tool.name: tool for tool in tools}["investigate_top_candidates"]
    closure = dict(
        zip(
            investigate.coroutine.__code__.co_freevars,
            investigate.coroutine.__closure__,
            strict=False,
        )
    )
    literature = {
        "Registered Disease": _make_lit("strong", n_pmids=40, study_count=8),
        "Thin Disease": _make_lit("weak", n_pmids=30, study_count=1),
        "Empty Disease": _make_lit("none", n_pmids=20, study_count=0, direction="none"),
        "Unresolved Disease": _make_lit("weak", n_pmids=10, study_count=2),
    }
    trials = {
        "Registered Disease": _make_ct(total=5, completed=2, terminated=0),
        "Thin Disease": _make_ct(total=0, completed=0, terminated=0),
        "Empty Disease": _make_ct(total=0, completed=0, terminated=0),
        "Unresolved Disease": ClinicalTrialsOutput(
            search=SearchTrialsResult(resolution_status="unresolved")
        ),
    }
    closure["allowed_diseases"].cell_contents.update(
        {d.lower(): (d, "competitor") for d in literature}
    )
    closure["find_candidates_done"].cell_contents.set()
    closure["analyze_mechanism_done"].cell_contents.set()
    closure["_ensure_drug_entry"].cell_contents("metformin")["chembl_id"] = "CHEMBL1431"

    async def run_tool(
        tool_instance: Any, tool_call: dict[str, Any], *args: Any, **kwargs: Any
    ) -> MagicMock:
        disease = tool_call["args"]["disease_name"]
        if tool_instance.name == "analyze_literature":
            return MagicMock(artifact=literature[disease])
        return MagicMock(artifact=trials[disease])

    literature_tool = closure["analyze_literature"].cell_contents
    with (
        patch.object(type(literature_tool), "ainvoke", new=run_tool),
        patch(
            "indication_scout.agents.supervisor.supervisor_tools.random.uniform",
            return_value=0.0,
        ),
    ):
        content, artifacts = await investigate.coroutine("metformin")

    assert [a["disease"] for a in artifacts] == list(literature)
    assert (
        content.splitlines()[0] == "Auto-investigated 4 top candidates for metformin:"
    )
    assert content.splitlines()[-1] == (
        "Your ranking (summary and blurbs) must include every one of these 2 candidates: "
        "Registered Disease, Thin Disease."
    )


# --- approval labels: every non-approved label is stored, unresolved included ---


def _tools_and_closure(
    tool_name: str, svc: MagicMock | None = None, date_before: date | None = None
):
    """Build the supervisor tools and return (tool, closure-cell dict) for one tool's coroutine."""
    with patch(
        "indication_scout.agents.supervisor.supervisor_tools.build_mechanism_agent",
        return_value=MagicMock(),
    ):
        tools, _, _, _ = build_supervisor_tools(
            llm=MagicMock(),
            svc=svc or MagicMock(),
            db=MagicMock(),
            date_before=date_before,
        )
    tool = {t.name: t for t in tools}[tool_name]
    closure = dict(
        zip(
            tool.coroutine.__code__.co_freevars,
            tool.coroutine.__closure__,
            strict=False,
        )
    )
    return tool, closure


async def test_find_candidates_stores_every_label():
    """Every label is stored, approved included; an approved candidate is dropped from the allowlist."""
    svc = MagicMock()
    svc.cache_dir = Path("unused")
    competitors = {
        "disease a": "EFO_1",
        "disease b": "EFO_2",
        "disease c": "EFO_3",
        "disease d": "EFO_4",
        "disease e": "EFO_5",
    }
    svc.get_drug_competitors = AsyncMock(
        return_value=[
            Disease(
                internal_id=f"C{n:04d}", name=name, ot_ids=[ot_id], source="competitor"
            )
            for n, (name, ot_id) in enumerate(competitors.items(), start=1)
        ]
    )
    tool, outer = _tools_and_closure("find_candidates", svc)
    impl = outer["_find_candidates_impl"].cell_contents
    closure = dict(zip(impl.__code__.co_freevars, impl.__closure__, strict=False))
    closure["analyze_mechanism_done"].cell_contents.set()
    closure["merge_and_dedup"].cell_contents = AsyncMock(return_value=None)
    closure["_get_drug_intake"].cell_contents = AsyncMock(
        return_value=DrugIntake(
            chembl_id="CHEMBL1431",
            aliases=["metformin"],
            approved_indications=["type 2 diabetes mellitus"],
        )
    )
    mapping = {
        "disease a": "none",
        "disease b": "unresolved",
        "disease c": "contaminated",
        "disease d": "approved",
        "disease e": "combination_only",
    }
    ot_client = MagicMock()
    ot_client.get_drug_competitors = AsyncMock(return_value={"disease_efo_ids": {}})
    ot_client.__aenter__ = AsyncMock(return_value=ot_client)
    ot_client.__aexit__ = AsyncMock(return_value=None)
    with (
        patch(
            "indication_scout.agents.supervisor.supervisor_tools.get_fda_approved_disease_mapping",
            new=AsyncMock(return_value=mapping),
        ),
        patch(
            "indication_scout.agents.supervisor.supervisor_tools.OpenTargetsClient",
            return_value=ot_client,
        ),
    ):
        await impl("metformin")

    approval_labels = closure["approval_labels"].cell_contents
    assert approval_labels == {
        "disease a": "none",
        "disease b": "unresolved",
        "disease c": "contaminated",
        "disease d": "approved",
        "disease e": "combination_only",
    }
    assert "disease d" not in closure["allowed_diseases"].cell_contents


async def _investigate_closure():
    tool, closure = _tools_and_closure("investigate_top_candidates")
    allowed = closure["allowed_diseases"].cell_contents
    allowed.update(
        {
            name: (name.title(), "mechanism")
            for name in ("disease a", "disease b", "disease c")
        }
    )
    return closure


async def test_record_missing_approval_labels_stores_every_label():
    """none, unresolved and approved are all stored, so the trials agent of any allowlisted candidate gets a verdict."""
    closure = await _investigate_closure()
    record = closure["_record_missing_approval_labels"].cell_contents
    mapping = {
        "Disease A": "none",
        "Disease B": "unresolved",
        "Disease C": "approved",
    }
    with patch(
        "indication_scout.agents.supervisor.supervisor_tools.get_fda_approved_disease_mapping",
        new=AsyncMock(return_value=mapping),
    ):
        await record("metformin")
    assert closure["approval_labels"].cell_contents == {
        "disease a": "none",
        "disease b": "unresolved",
        "disease c": "approved",
    }


async def test_record_missing_approval_labels_marks_all_unresolved_when_mapping_raises():
    closure = await _investigate_closure()
    record = closure["_record_missing_approval_labels"].cell_contents
    with patch(
        "indication_scout.agents.supervisor.supervisor_tools.get_fda_approved_disease_mapping",
        new=AsyncMock(side_effect=RuntimeError("approval check down")),
    ):
        await record("metformin")
    assert closure["approval_labels"].cell_contents == {
        "disease a": "unresolved",
        "disease b": "unresolved",
        "disease c": "unresolved",
    }


async def _finalize_relationship(label: str | None) -> str:
    """Run finalize for one investigated candidate carrying `label` and return the relationship handed to the judge."""
    by_name, findings_local, allowed_diseases = _finalize_tools_and_closure()
    fin = by_name["finalize_supervisor"]
    fin_closure = dict(
        zip(fin.coroutine.__code__.co_freevars, fin.coroutine.__closure__, strict=False)
    )
    if label is not None:
        fin_closure["approval_labels"].cell_contents["disease x"] = label
    allowed_diseases["disease x"] = ("disease x", "competitor")
    findings_local["disease x"] = {
        "literature": _make_lit("moderate", 2, 2, direction="supports"),
        "clinical_trials": _make_ct(
            1, 1, 0, signals=TrialSignals(dev_stage="untested")
        ),
    }
    judge = AsyncMock(return_value=None)
    with patch(
        "indication_scout.agents.supervisor.supervisor_tools.judge_interpretive",
        new=judge,
    ):
        await _critique_then_finalize(
            by_name,
            [{"disease": "disease x", "prose": "x."}],
            "Candidates assessed for testdrug:\n1. disease x",
        )
    judge.assert_awaited_once()
    return judge.await_args.kwargs["relationship"]


@pytest.mark.parametrize(
    ("label", "expected"),
    [
        ("contaminated", "contaminated"),
        ("combination_only", "combination_only"),
        ("none", "none"),
        ("unresolved", "none"),
        (None, "none"),
    ],
)
async def test_finalize_card_relationship_from_stored_label(label, expected):
    """An unresolved label reaches the card as "none", which the relationship field can hold; the other labels pass through."""
    assert await _finalize_relationship(label) == expected


async def test_analyze_clinical_trials_hands_the_pair_label_to_the_trials_agent():
    """A live call labels any unlabelled allowlist entry first, then builds the trials agent with that pair's label."""
    # analyze_clinical_trials is not exposed to the supervisor; investigate_top_candidates closes over it.
    _, investigate = _tools_and_closure("investigate_top_candidates")
    tool = investigate["analyze_clinical_trials"].cell_contents
    closure = dict(
        zip(
            tool.coroutine.__code__.co_freevars,
            tool.coroutine.__closure__,
            strict=False,
        )
    )
    closure["find_candidates_done"].cell_contents.set()
    closure["analyze_mechanism_done"].cell_contents.set()
    closure["allowed_diseases"].cell_contents["disease a"] = ("Disease A", "mechanism")
    mapping = AsyncMock(return_value={"Disease A": "unresolved"})
    build_ct = MagicMock(return_value=MagicMock())
    with (
        patch(
            "indication_scout.agents.supervisor.supervisor_tools.get_fda_approved_disease_mapping",
            new=mapping,
        ),
        patch(
            "indication_scout.agents.supervisor.supervisor_tools.build_clinical_trials_agent",
            new=build_ct,
        ),
        patch(
            "indication_scout.agents.supervisor.supervisor_tools.run_clinical_trials_agent",
            new=AsyncMock(return_value=ClinicalTrialsOutput()),
        ),
    ):
        await tool.ainvoke(
            {
                "name": "analyze_clinical_trials",
                "args": {"drug_name": "metformin", "disease_name": "Disease A"},
                "id": "tc_ct",
                "type": "tool_call",
            }
        )

    mapping.assert_awaited_once()
    assert mapping.await_args.kwargs["candidate_diseases"] == ["Disease A"]
    assert build_ct.call_count == 1
    assert build_ct.call_args.kwargs["approval_label"] == "unresolved"
    assert build_ct.call_args.kwargs["date_before"] is None
    assert build_ct.call_args.kwargs["assigned_indication"] == "Disease A"


async def test_merge_drops_an_approved_mechanism_candidate_before_publishing_the_allowlist():
    """A mechanism-route candidate the FDA label check calls approved leaves the allowlist (and its EFO index) and joins
    the drug's approved indications; a kept candidate keeps its label."""
    (
        merge_and_dedup,
        mechanism_candidates_buffer,
        allowed_diseases,
        allowed_efo_ids,
    ) = _build_tools_and_allowlists({"disease a": "EFO_A"})
    md_closure = dict(
        zip(
            merge_and_dedup.__code__.co_freevars,
            merge_and_dedup.__closure__,
            strict=False,
        )
    )
    drop = md_closure["_drop_approved_merged_candidates"].cell_contents
    drop_closure = dict(zip(drop.__code__.co_freevars, drop.__closure__, strict=False))
    approval_labels = drop_closure["approval_labels"].cell_contents
    approval_labels["disease a"] = "none"
    mechanism_candidates_buffer.append(
        MechanismCandidate(disease_name="disease m", disease_id="EFO_M")
    )
    mapping = AsyncMock(return_value={"disease m": "approved"})

    with (
        patch(
            "indication_scout.agents.supervisor.supervisor_tools.OpenTargetsClient",
            new=_ot_client_mock({"disease m": "EFO_M"}),
        ),
        patch(
            "indication_scout.agents.supervisor.supervisor_tools.merge_mechanism_entries",
            new=AsyncMock(return_value=[]),
        ),
        patch(
            "indication_scout.agents.supervisor.supervisor_tools.get_fda_approved_disease_mapping",
            new=mapping,
        ),
    ):
        await merge_and_dedup(drug_name="testdrug")

    assert mapping.await_args.kwargs["candidate_diseases"] == ["disease m"]
    assert allowed_diseases == {"disease a": ("disease a", "competitor")}
    assert allowed_efo_ids == {"EFO_A": "disease a"}
    assert approval_labels == {"disease a": "none", "disease m": "approved"}
    entry = drop_closure["_ensure_drug_entry"].cell_contents("testdrug")
    assert entry["approved_indications"] == ["disease m"]


async def test_find_candidates_holdout_records_table_combination_only():
    """In a holdout the table's combination-product match is recorded as combination_only; its approved match is dropped."""
    svc = MagicMock()
    svc.cache_dir = Path("unused")
    svc.get_drug_competitors = AsyncMock(
        return_value=[
            Disease(
                internal_id="C0001",
                name="major depressive disorder",
                ot_ids=["EFO_1"],
                source="competitor",
            ),
            Disease(
                internal_id="C0002",
                name="obesity",
                ot_ids=["EFO_2"],
                source="competitor",
            ),
            Disease(
                internal_id="C0003",
                name="anxiety",
                ot_ids=["EFO_3"],
                source="competitor",
            ),
        ]
    )
    tool, outer = _tools_and_closure(
        "find_candidates", svc, date_before=date(2020, 1, 1)
    )
    impl = outer["_find_candidates_impl"].cell_contents
    closure = dict(zip(impl.__code__.co_freevars, impl.__closure__, strict=False))
    closure["analyze_mechanism_done"].cell_contents.set()
    closure["merge_and_dedup"].cell_contents = AsyncMock(return_value=None)
    closure["_get_drug_intake"].cell_contents = AsyncMock(
        return_value=DrugIntake(chembl_id="CHEMBL894", aliases=["bupropion"])
    )
    ot_client = MagicMock()
    ot_client.get_drug_competitors = AsyncMock(return_value={"disease_efo_ids": {}})
    ot_client.__aenter__ = AsyncMock(return_value=ot_client)
    ot_client.__aexit__ = AsyncMock(return_value=None)
    combination = AsyncMock(return_value={"obesity"})
    with (
        patch(
            "indication_scout.agents.supervisor.supervisor_tools.get_approved_indications",
            new=AsyncMock(return_value={"major depressive disorder"}),
        ),
        patch(
            "indication_scout.agents.supervisor.supervisor_tools.get_combination_only_indications",
            new=combination,
        ),
        patch(
            "indication_scout.agents.supervisor.supervisor_tools.OpenTargetsClient",
            return_value=ot_client,
        ),
    ):
        await impl("bupropion")

    assert combination.await_args.kwargs == {
        "drug_name": "bupropion",
        "candidate_diseases": ["obesity", "anxiety"],
        "as_of": date(2020, 1, 1),
    }
    assert closure["approval_labels"].cell_contents == {"obesity": "combination_only"}
    assert set(closure["allowed_diseases"].cell_contents) == {"obesity", "anxiety"}

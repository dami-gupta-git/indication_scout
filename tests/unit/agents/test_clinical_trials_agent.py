"""Unit tests for run_clinical_trials_agent output assembly.

The agent itself (create_react_agent) is not invoked — we mock agent.ainvoke
to return a fixed message history and verify that run_clinical_trials_agent
correctly extracts artifacts and the narrative summary into a ClinicalTrialsOutput.
"""

import logging
from unittest.mock import AsyncMock, MagicMock

import pytest
from langchain_core.messages import HumanMessage, ToolMessage

from indication_scout.agents.clinical_trials.clinical_trials_agent import (
    _derive_relevance_coverage,
    run_clinical_trials_agent,
)
from indication_scout.agents.clinical_trials.clinical_trials_output import (
    ClinicalTrialsOutput,
    FinalizeClinicalTrialsArtifact,
)
from indication_scout.models.model_clinical_trials import (
    ApprovalCheck,
    CompetitorEntry,
    CompletedTrialsResult,
    IndicationLandscape,
    Intervention,
    PrimaryOutcome,
    RecentStart,
    SearchTrialsResult,
    TerminatedTrialsResult,
    Trial,
)

logger = logging.getLogger(__name__)


def test_derive_relevance_coverage_keeps_query_matches_separate():
    result = SearchTrialsResult(
        total_count=5,
        trials=[
            Trial(nct_id="NCT_REL", overall_status="RECRUITING"),
            Trial(nct_id="NCT_CONTAM", overall_status="COMPLETED"),
        ],
    )

    coverage = _derive_relevance_coverage(
        result,
        relevant_nct_ids={"NCT_REL"},
        contaminated_nct_ids={"NCT_CONTAM"},
    )

    assert coverage is not None
    assert coverage.registry_query_matches == 5
    assert coverage.retrieved_records == 2
    assert coverage.classified_records == 2
    assert coverage.relevant_records == 1
    assert coverage.contaminated_records == 1
    assert coverage.unreviewed_records == 3
    assert coverage.coverage_complete is False
    assert coverage.relevant_by_status == {"RECRUITING": 1}


def test_derive_relevance_coverage_is_exact_when_all_matches_classified():
    result = SearchTrialsResult(
        total_count=2,
        trials=[
            Trial(nct_id="NCT_REL", overall_status="RECRUITING"),
            Trial(nct_id="NCT_CONTAM", overall_status="COMPLETED"),
        ],
    )

    coverage = _derive_relevance_coverage(
        result,
        relevant_nct_ids={"NCT_REL"},
        contaminated_nct_ids={"NCT_CONTAM"},
    )

    assert coverage is not None
    assert coverage.registry_query_matches == 2
    assert coverage.retrieved_records == 2
    assert coverage.classified_records == 2
    assert coverage.relevant_records == 1
    assert coverage.contaminated_records == 1
    assert coverage.unreviewed_records == 0
    assert coverage.coverage_complete is True
    assert coverage.relevant_by_status == {"RECRUITING": 1}


def test_derive_relevance_coverage_is_unavailable_when_query_unresolved():
    result = SearchTrialsResult(resolution_status="unresolved")

    coverage = _derive_relevance_coverage(
        result,
        relevant_nct_ids=set(),
        contaminated_nct_ids=set(),
    )

    assert coverage is None


# ------------------------------------------------------------------
# Shared test data
# ------------------------------------------------------------------

SEARCH = SearchTrialsResult(
    total_count=0,
    by_status={"RECRUITING": 0, "ACTIVE_NOT_RECRUITING": 0, "WITHDRAWN": 0},
    trials=[],
)

UNRESOLVED_SEARCH = SearchTrialsResult(resolution_status="unresolved")

ACTIVE_SEARCH = SearchTrialsResult(
    total_count=5,
    by_status={"RECRUITING": 3, "ACTIVE_NOT_RECRUITING": 1, "WITHDRAWN": 0},
    trials=[
        Trial(
            nct_id="NCT02970942",
            title="Riluzole ALS Trial",
            brief_summary="Testing riluzole in ALS.",
            phase="Phase 2",
            overall_status="COMPLETED",
            why_stopped=None,
            indications=["ALS"],
            interventions=[
                Intervention(
                    intervention_type="Drug",
                    intervention_name="Riluzole",
                    description="Daily oral dose",
                )
            ],
            sponsor="Sponsor Inc",
            enrollment=100,
            start_date="2015-01-01",
            completion_date="2018-01-01",
            primary_outcomes=[
                PrimaryOutcome(measure="Survival", time_frame="18 months")
            ],
            references=["12345678"],
        )
    ],
)

COMPLETED = CompletedTrialsResult(
    total_count=8,
    trials=[
        Trial(
            nct_id="NCT04111111",
            title="Phase 3 Completed Trial",
            phase="Phase 3",
            overall_status="COMPLETED",
            sponsor="Sponsor Inc",
            enrollment=500,
        )
    ],
)

TERMINATED = TerminatedTrialsResult(
    total_count=1,
    trials=[
        Trial(
            nct_id="NCT01234567",
            title="Failed Trial",
            phase="Phase 2",
            overall_status="TERMINATED",
            why_stopped="Lack of efficacy",
            sponsor="Sponsor Inc",
            enrollment=50,
            start_date="2010-01-01",
            completion_date="2012-06-01",
        )
    ],
)

LANDSCAPE = IndicationLandscape(
    total_trial_count=30,
    competitors=[
        CompetitorEntry(
            sponsor="Acme Pharma",
            drug_name="SomeDrug",
            drug_type="Drug",
            max_phase="Phase 3",
            trial_count=2,
            statuses={"COMPLETED"},
            total_enrollment=400,
        )
    ],
    phase_distribution={"Phase 2": 10, "Phase 3": 5},
    recent_starts=[
        RecentStart(
            nct_id="NCT09999999",
            sponsor="NewCo",
            drug="NewDrug",
            phase="Phase 2",
        )
    ],
)

NARRATIVE = (
    "No trials exist for this drug-disease pair. One prior efficacy failure found."
)

APPROVAL = ApprovalCheck(
    is_approved=True,
    label_found=True,
    matched_indication="type 2 diabetes mellitus",
    drug_names_checked=["semaglutide", "ozempic", "wegovy", "rybelsus"],
)


@pytest.fixture(autouse=True)
def _stub_post_loop_judgments(monkeypatch):
    """Keep these output-assembly unit tests OFFLINE. The post-loop judge_dev_stage /
    judge_ct_summary calls hit the live LLM whenever a relevant trial exists (a search-set
    trial counts); stub both to fixed values so no test reaches the network. The dedicated
    synthesis test overrides these to assert the wiring."""
    from indication_scout.agents.clinical_trials import clinical_trials_agent as cta
    from indication_scout.services.dev_stage import StageJudgment

    async def _stage(trials, cache_dir, **kw):
        return StageJudgment(tier="untested", active_programs="None active")

    async def _summary(trials, **kw):
        return None

    monkeypatch.setattr(cta, "judge_dev_stage", _stage)
    monkeypatch.setattr(cta, "judge_ct_summary", _summary)
    _set_relevance(monkeypatch, {})


def _set_relevance(
    monkeypatch, verdicts: dict[str, str], *, excluded_by: dict[str, str] | None = None
) -> list[dict]:
    """Stub the per-trial classification with fixed verdicts; returns the list of recorded calls."""
    from indication_scout.agents.clinical_trials import clinical_trials_agent as cta
    from indication_scout.services.trial_relevance import TrialRelevance

    calls: list[dict] = []

    async def _classify(drug, disease, trials, approved, cache_dir, **identity):
        calls.append(
            {
                "drug": drug,
                "disease": disease,
                "trials": [t.nct_id for t in trials],
                "approved": approved,
                **identity,
            }
        )
        return TrialRelevance(verdicts=verdicts, excluded_by=excluded_by or {})

    monkeypatch.setattr(cta, "classify_trials", _classify)
    return calls


def _make_agent(messages: list) -> MagicMock:
    agent = MagicMock()
    agent.ainvoke = AsyncMock(return_value={"messages": messages})
    return agent


def _tool_msg(name: str, artifact) -> ToolMessage:
    # finalize_analysis returns a FinalizeClinicalTrialsArtifact (relevance split only — no
    # prose). Accept a string call-site arg as the relevance_reasoning so existing call sites
    # keep working; they no longer carry a summary (the prose is authored post-loop by
    # judge_ct_summary). With no verdicts the relevant set is empty, so judge_ct_summary is
    # never reached and output.summary stays "".
    if name == "finalize_analysis" and isinstance(artifact, str):
        artifact = FinalizeClinicalTrialsArtifact()
    return ToolMessage(
        content=f"result of {name}",
        artifact=artifact,
        name=name,
        tool_call_id=f"id_{name}",
    )


# ------------------------------------------------------------------
# Whitespace path: search (total=0) + terminated + landscape, no completed
# ------------------------------------------------------------------


async def test_run_clinical_trials_agent_whitespace_path():
    """Assembles search (zero), terminated, landscape correctly; completed stays None."""
    messages = [
        HumanMessage(content="Analyze somedrug in huntingtons"),
        _tool_msg("search_trials", SEARCH),
        _tool_msg("get_terminated", TERMINATED),
        _tool_msg("get_landscape", LANDSCAPE),
        _tool_msg("finalize_analysis", NARRATIVE),
    ]
    agent = _make_agent(messages)

    output = await run_clinical_trials_agent(agent, "somedrug", "huntingtons")

    assert isinstance(output, ClinicalTrialsOutput)

    # search: empty / whitespace
    assert isinstance(output.search, SearchTrialsResult)
    assert output.search.total_count == 0
    assert output.search.by_status == {
        "RECRUITING": 0,
        "ACTIVE_NOT_RECRUITING": 0,
        "WITHDRAWN": 0,
    }
    assert output.search.trials == []

    # terminated
    assert isinstance(output.terminated, TerminatedTrialsResult)
    assert output.terminated.total_count == 1
    assert len(output.terminated.trials) == 1
    t = output.terminated.trials[0]
    assert t.nct_id == "NCT01234567"
    assert t.title == "Failed Trial"
    assert t.phase == "Phase 2"
    assert t.why_stopped == "Lack of efficacy"
    assert t.enrollment == 50
    assert t.sponsor == "Sponsor Inc"

    # landscape
    assert isinstance(output.landscape, IndicationLandscape)
    assert output.landscape.total_trial_count == 30
    assert output.landscape.phase_distribution == {"Phase 2": 10, "Phase 3": 5}
    assert len(output.landscape.competitors) == 1
    assert output.landscape.competitors[0].drug_name == "SomeDrug"
    assert output.landscape.competitors[0].max_phase == "Phase 3"
    assert output.landscape.competitors[0].total_enrollment == 400
    assert len(output.landscape.recent_starts) == 1
    assert output.landscape.recent_starts[0].nct_id == "NCT09999999"

    # completed and approval not called → stay None
    assert output.completed is None
    assert output.approval is None

    # summary: no relevant verdicts → judge_ct_summary not reached → prose stays empty
    assert output.summary == ""


async def test_run_clinical_trials_agent_keeps_unresolved_query_unknown():
    """A failed disease resolution does not produce zero coverage or untested signals."""
    messages = [
        HumanMessage(content="Analyze bupropion in an unresolved disease"),
        _tool_msg("search_trials", UNRESOLVED_SEARCH),
        _tool_msg("get_completed", CompletedTrialsResult()),
        _tool_msg("get_terminated", TerminatedTrialsResult()),
        _tool_msg("finalize_analysis", "The disease name could not be resolved."),
    ]

    output = await run_clinical_trials_agent(
        _make_agent(messages),
        "bupropion",
        "an unresolved disease",
    )

    assert output.search is not None
    assert output.search.model_dump() == {
        "total_count": 0,
        "by_status": {},
        "trials": [],
        "resolution_status": "unresolved",
        "resolution_route": None,
        "resolution_term": None,
    }
    assert output.completed == CompletedTrialsResult()
    assert output.terminated == TerminatedTrialsResult()
    assert output.search_coverage is None
    assert output.completed_coverage is None
    assert output.terminated_coverage is None
    assert output.landscape is None
    assert output.approval is None
    assert output.signals is None
    assert output.summary == ""
    assert output.closure == "unknown"
    assert output.closure_reason == ""
    assert output.relevant_nct_ids == []
    assert output.contaminated_nct_ids == []
    assert output.relevance_reasoning == ""


# ------------------------------------------------------------------
# Active path: search + completed + landscape, no terminated
# ------------------------------------------------------------------


async def test_run_clinical_trials_agent_active_trials_path():
    """Assembles search + completed + landscape correctly; terminated stays None."""
    messages = [
        HumanMessage(content="Analyze riluzole in als"),
        _tool_msg("search_trials", ACTIVE_SEARCH),
        _tool_msg("get_completed", COMPLETED),
        _tool_msg("get_landscape", LANDSCAPE),
        _tool_msg(
            "finalize_analysis", "5 trials found. ALS space is moderately active."
        ),
    ]
    agent = _make_agent(messages)

    output = await run_clinical_trials_agent(agent, "riluzole", "als")

    assert isinstance(output.search, SearchTrialsResult)
    assert output.search.total_count == 5
    assert output.search.by_status == {
        "RECRUITING": 3,
        "ACTIVE_NOT_RECRUITING": 1,
        "WITHDRAWN": 0,
    }
    assert len(output.search.trials) == 1
    trial = output.search.trials[0]
    assert trial.nct_id == "NCT02970942"
    assert trial.title == "Riluzole ALS Trial"
    assert trial.brief_summary == "Testing riluzole in ALS."
    assert trial.phase == "Phase 2"
    assert trial.overall_status == "COMPLETED"
    assert trial.why_stopped is None
    assert trial.indications == ["ALS"]
    assert len(trial.interventions) == 1
    assert trial.interventions[0].intervention_type == "Drug"
    assert trial.interventions[0].intervention_name == "Riluzole"
    assert trial.interventions[0].description == "Daily oral dose"
    assert trial.sponsor == "Sponsor Inc"
    assert trial.enrollment == 100
    assert trial.start_date == "2015-01-01"
    assert trial.completion_date == "2018-01-01"
    assert len(trial.primary_outcomes) == 1
    assert trial.primary_outcomes[0].measure == "Survival"
    assert trial.primary_outcomes[0].time_frame == "18 months"
    assert trial.references == ["12345678"]

    assert isinstance(output.completed, CompletedTrialsResult)
    assert output.completed.total_count == 8
    assert len(output.completed.trials) == 1
    assert output.completed.trials[0].nct_id == "NCT04111111"

    assert isinstance(output.landscape, IndicationLandscape)
    assert output.landscape.total_trial_count == 30

    assert output.terminated is None
    # no relevant verdicts → judge_ct_summary not reached → prose stays empty
    assert output.summary == ""


# ------------------------------------------------------------------
# Summary + closure: authored post-loop by judge_ct_summary, fed the resolved dev_stage
# ------------------------------------------------------------------


async def test_run_clinical_trials_agent_summary_from_ct_summary_synthesis(monkeypatch):
    """With a RELEVANT completed trial, the post-loop judge_ct_summary call authors the prose
    and the typed closure, which flow into output.summary / output.closure. judge_dev_stage and
    judge_ct_summary are mocked (this is output-assembly wiring, not the LLM judgment).
    """
    from indication_scout.agents.clinical_trials import clinical_trials_agent as cta
    from indication_scout.services.clinical_trials_summary import CTSummary
    from indication_scout.services.dev_stage import StageJudgment

    _set_relevance(monkeypatch, {"NCT04111111": "relevant"})
    messages = [
        HumanMessage(content="Analyze somedrug in huntingtons"),
        _tool_msg("search_trials", SEARCH),
        _tool_msg("get_completed", COMPLETED),
        _tool_msg("get_landscape", LANDSCAPE),
        _tool_msg("finalize_analysis", FinalizeClinicalTrialsArtifact()),
    ]
    agent = _make_agent(messages)

    captured: dict = {}

    async def _fake_dev_stage(trials, cache_dir, **kw):
        return StageJudgment(tier="completed_phase3", active_programs="None active")

    async def _fake_ct_summary(trials, *, stage, active_programs, first_approval, **kw):
        captured["stage"] = stage
        captured["trials"] = [t.nct_id for t in trials]
        return CTSummary(
            prose="A completed Phase 3 (NCT04111111) is on record.",
            closure="live",
            closure_reason="no negative readout",
        )

    monkeypatch.setattr(cta, "judge_dev_stage", _fake_dev_stage)
    monkeypatch.setattr(cta, "judge_ct_summary", _fake_ct_summary)

    output = await run_clinical_trials_agent(agent, "somedrug", "huntingtons")

    # The synthesis call was fed the RESOLVED stage phrase and the relevant trial.
    assert captured["stage"] == "Phase 3 completed for this indication"
    assert captured["trials"] == ["NCT04111111"]
    assert output.summary == "A completed Phase 3 (NCT04111111) is on record."
    assert output.closure == "live"
    assert output.closure_reason == "no negative readout"


async def test_run_clinical_trials_agent_keeps_combination_only_trials_apart(
    monkeypatch,
):
    """A trial classified combination-only stays out of the relevant set, is listed apart from the excluded trials,
    counts as classified for coverage, and never reaches the stage judgment."""
    from indication_scout.agents.clinical_trials import clinical_trials_agent as cta

    _set_relevance(monkeypatch, {"NCT04111111": "combination"})
    messages = [
        HumanMessage(content="Analyze somedrug in huntingtons"),
        _tool_msg("search_trials", SEARCH),
        _tool_msg("get_completed", COMPLETED),
        _tool_msg("get_landscape", LANDSCAPE),
        _tool_msg("finalize_analysis", FinalizeClinicalTrialsArtifact()),
    ]

    async def _stage(trials, cache_dir, **kw):
        raise AssertionError("judge_dev_stage must not run with no relevant trial left")

    monkeypatch.setattr(cta, "judge_dev_stage", _stage)

    output = await run_clinical_trials_agent(
        _make_agent(messages), "somedrug", "huntingtons"
    )

    assert output.relevant_nct_ids == []
    assert output.contaminated_nct_ids == []
    assert output.combination_nct_ids == ["NCT04111111"]
    assert output.relevance_reasoning == (
        "Relevant trials: none. Excluded trials: none. Combination-only trials: NCT04111111."
    )
    assert output.completed_coverage.relevant_records == 0
    assert output.completed_coverage.contaminated_records == 1
    assert output.completed_coverage.classified_records == 1
    assert (
        output.completed_coverage.unreviewed_records == 7
    )  # 8 registry matches, 1 retrieved
    assert output.signals.has_completed_phase3 is False


# ------------------------------------------------------------------
# Approval path: check_fda_approval artifact is threaded into output.approval
# ------------------------------------------------------------------


async def test_run_clinical_trials_agent_approval_path():
    """The check_fda_approval ToolMessage artifact is assigned to output.approval."""
    messages = [
        HumanMessage(content="Analyze semaglutide in type 2 diabetes mellitus"),
        _tool_msg("search_trials", SEARCH),
        _tool_msg("get_landscape", LANDSCAPE),
        _tool_msg("check_fda_approval", APPROVAL),
        _tool_msg(
            "finalize_analysis",
            "Semaglutide is FDA-approved for type 2 diabetes mellitus.",
        ),
    ]
    agent = _make_agent(messages)

    output = await run_clinical_trials_agent(
        agent, "semaglutide", "type 2 diabetes mellitus"
    )

    assert isinstance(output.approval, ApprovalCheck)
    assert output.approval.is_approved is True
    assert output.approval.label_found is True
    assert output.approval.matched_indication == "type 2 diabetes mellitus"
    assert output.approval.drug_names_checked == [
        "semaglutide",
        "ozempic",
        "wegovy",
        "rybelsus",
    ]
    # no relevant verdicts → judge_ct_summary not reached → prose stays empty
    assert output.summary == ""


async def test_run_clinical_trials_agent_rejected_second_call_does_not_overwrite_earlier_good_one():
    """A rejected re-call (wrong indication — see _indication_mismatch) returns artifact=None,
    not an empty placeholder. Output assembly must skip a None artifact rather than let it
    overwrite an earlier genuine result for the same tool. Fixes the polycythemia-vera-style
    "No FDA label found for drug" symptom, where a real label found earlier in the run was
    silently discarded by a later rejected call. See PLAN_approval_check_overwrite_fix.md.
    """
    messages = [
        HumanMessage(content="Analyze semaglutide in type 2 diabetes mellitus"),
        _tool_msg("search_trials", SEARCH),
        _tool_msg("get_landscape", LANDSCAPE),
        _tool_msg("check_fda_approval", APPROVAL),  # first call: good result
        _tool_msg("check_fda_approval", None),  # second call: rejected, no artifact
        _tool_msg(
            "finalize_analysis",
            "Semaglutide is FDA-approved for type 2 diabetes mellitus.",
        ),
    ]
    agent = _make_agent(messages)

    output = await run_clinical_trials_agent(
        agent, "semaglutide", "type 2 diabetes mellitus"
    )

    assert output.approval == APPROVAL


@pytest.mark.parametrize(
    "second_call_approval",
    [
        # All resolved drug-name aliases 404'd against openFDA — names WERE checked, label wasn't.
        ApprovalCheck(
            is_approved=False,
            label_found=False,
            drug_names_checked=["semaglutide", "ozempic"],
        ),
        # Label found on the second call, but read as not-approved — flips a true "approved"
        # verdict to false rather than dropping it to unknown.
        ApprovalCheck(
            is_approved=False,
            label_found=True,
            drug_names_checked=["semaglutide"],
        ),
        # Label found and approved, but for a DIFFERENT indication than the first call matched.
        ApprovalCheck(
            is_approved=True,
            label_found=True,
            matched_indication="obesity",
            drug_names_checked=["semaglutide"],
        ),
    ],
    ids=["no_label_found", "flips_to_not_approved", "different_indication"],
)
async def test_run_clinical_trials_agent_second_genuine_approval_call_wins(
    second_call_approval,
):
    """When BOTH calls are genuine (non-None) results, the later one still wins — that reflects
    the agent's most recent real finding, not a rejection. Only a rejected call (artifact=None,
    see the test above) is excluded from overwriting.
    """
    messages = [
        HumanMessage(content="Analyze semaglutide in type 2 diabetes mellitus"),
        _tool_msg("search_trials", SEARCH),
        _tool_msg("get_landscape", LANDSCAPE),
        _tool_msg("check_fda_approval", APPROVAL),  # first call: good result
        _tool_msg(
            "check_fda_approval", second_call_approval
        ),  # second call: genuine disagreement
        _tool_msg(
            "finalize_analysis",
            "Semaglutide is FDA-approved for type 2 diabetes mellitus.",
        ),
    ]
    agent = _make_agent(messages)

    output = await run_clinical_trials_agent(
        agent, "semaglutide", "type 2 diabetes mellitus"
    )

    assert output.approval == second_call_approval


async def test_run_clinical_trials_agent_approval_defaults_to_none_when_absent():
    """When check_fda_approval is never called, output.approval stays None."""
    messages = [
        HumanMessage(content="Analyze somedrug in huntingtons"),
        _tool_msg("search_trials", SEARCH),
        _tool_msg("get_landscape", LANDSCAPE),
        _tool_msg("get_terminated", TERMINATED),
        _tool_msg("finalize_analysis", NARRATIVE),
    ]
    agent = _make_agent(messages)

    output = await run_clinical_trials_agent(agent, "somedrug", "huntingtons")

    assert output.approval is None


# ------------------------------------------------------------------
# Partial runs — missing tools leave defaults (None for absent artifacts)
# ------------------------------------------------------------------


@pytest.mark.parametrize(
    "present_tools,missing_field",
    [
        (
            ["get_completed", "get_landscape", "get_terminated", "check_fda_approval"],
            "search",
        ),
        (
            ["search_trials", "get_landscape", "get_terminated", "check_fda_approval"],
            "completed",
        ),
        (
            ["search_trials", "get_completed", "get_terminated", "check_fda_approval"],
            "landscape",
        ),
        (
            ["search_trials", "get_completed", "get_landscape", "check_fda_approval"],
            "terminated",
        ),
        (
            ["search_trials", "get_completed", "get_landscape", "get_terminated"],
            "approval",
        ),
    ],
)
async def test_run_clinical_trials_agent_missing_tool_leaves_default(
    present_tools, missing_field
):
    """When a tool's ToolMessage is absent, the corresponding output field stays None."""
    artifact_map = {
        "search_trials": SEARCH,
        "get_completed": COMPLETED,
        "get_landscape": LANDSCAPE,
        "get_terminated": TERMINATED,
        "check_fda_approval": APPROVAL,
    }
    messages = [HumanMessage(content="Analyze somedrug in huntingtons")]
    for name in present_tools:
        messages.append(_tool_msg(name, artifact_map[name]))
    messages.append(_tool_msg("finalize_analysis", NARRATIVE))

    agent = _make_agent(messages)
    output = await run_clinical_trials_agent(agent, "somedrug", "huntingtons")

    assert getattr(output, missing_field) is None


# ------------------------------------------------------------------
# Relevance assembly: finalize artifact populates relevance fields + filtered signals
# ------------------------------------------------------------------


async def test_relevance_fields_and_filtered_signals_assembled(monkeypatch):
    """The per-trial classification flows onto the output, and signals are computed
    from RELEVANT trials only — an excluded completed Phase 3 is dropped."""
    completed = CompletedTrialsResult(
        total_count=2,
        trials=[
            Trial(nct_id="NCT_REL", phase="Phase 2", overall_status="COMPLETED"),
            Trial(nct_id="NCT_CONTAM", phase="Phase 3", overall_status="COMPLETED"),
        ],
    )
    failed_trials = {
        "NCT_FAILED": "treats the disease (no usable answer)",
        "NCT_ROLE": "drug role (no usable answer)",
        "NCT_SUBTYPE": "approved subtype (no usable answer)",
    }
    search = SearchTrialsResult(
        total_count=3,
        trials=[
            Trial(nct_id=nct, phase="Phase 3", overall_status="RECRUITING")
            for nct in failed_trials
        ],
    )
    calls = _set_relevance(
        monkeypatch,
        {
            "NCT_REL": "relevant",
            "NCT_CONTAM": "excluded",
            **dict.fromkeys(failed_trials, "excluded"),
        },
        excluded_by={
            **failed_trials,
            "NCT_CONTAM": "does not test the drug as a treatment for this disease",
        },
    )
    finalize = FinalizeClinicalTrialsArtifact()
    messages = [
        HumanMessage(content="Analyze somedrug in somedisease"),
        _tool_msg("search_trials", search),
        _tool_msg("get_completed", completed),
        _tool_msg("get_landscape", LANDSCAPE),
        _tool_msg("finalize_analysis", finalize),
    ]
    agent = _make_agent(messages)

    output = await run_clinical_trials_agent(
        agent,
        "somedrug",
        "somedisease",
        approved_indications=["approved disease"],
        molecule_type="Small molecule",
        drug_names=["somedrug"],
        research_codes=["sd-1234"],
    )

    assert calls == [
        {
            "drug": "somedrug",
            "disease": "somedisease",
            "trials": ["NCT_REL", "NCT_CONTAM", *failed_trials],
            "approved": ["approved disease"],
            "molecule_type": "Small molecule",
            "drug_names": ["somedrug"],
            "research_codes": ["sd-1234"],
        }
    ]
    assert output.relevant_nct_ids == ["NCT_REL"]
    assert output.contaminated_nct_ids == ["NCT_CONTAM"]
    assert output.exclusion_reasons == {
        "NCT_CONTAM": "does not test the drug as a treatment for this disease"
    }
    assert output.disease_check_failed_nct_ids == ["NCT_FAILED"]
    assert output.trial_check_failures == {
        "NCT_FAILED": "disease treatment",
        "NCT_ROLE": "drug role",
        "NCT_SUBTYPE": "approved subtype",
    }
    assert output.combination_nct_ids == []
    assert (
        output.relevance_reasoning
        == "Relevant trials: NCT_REL. Excluded trials: NCT_CONTAM."
    )
    # Signals computed from the RELEVANT set only: the contaminating Phase 3 is dropped.
    assert output.signals is not None
    assert output.signals.highest_completed_phase == "Phase 2"
    assert output.signals.has_completed_phase3 is False
    assert output.signals.completed_phase3_nct_ids == []
    assert output.signals.active_phase3_nct_ids == []
    assert output.search_coverage is not None
    assert output.search_coverage.classified_records == 0
    assert output.search_coverage.unreviewed_records == 3
    assert output.search_coverage.coverage_complete is False


async def test_first_approval_reaches_agent_task_message():
    """first_approval is surfaced in the agent's task message so the closure judge can read it."""
    messages = [
        HumanMessage(content="Analyze bupropion in adhd"),
        _tool_msg("search_trials", SEARCH),
        _tool_msg("get_landscape", LANDSCAPE),
        _tool_msg("finalize_analysis", NARRATIVE),
    ]
    agent = _make_agent(messages)

    await run_clinical_trials_agent(agent, "bupropion", "adhd", first_approval=1985)

    sent = agent.ainvoke.call_args.args[0]["messages"][0].content
    assert "first_approval" in sent
    assert "1985" in sent


async def test_unknown_first_approval_passed_as_literal():
    """When first_approval is None, the literal 'unknown' is passed — never a default year."""
    messages = [
        HumanMessage(content="Analyze somedrug in somedisease"),
        _tool_msg("search_trials", SEARCH),
        _tool_msg("get_landscape", LANDSCAPE),
        _tool_msg("finalize_analysis", NARRATIVE),
    ]
    agent = _make_agent(messages)

    await run_clinical_trials_agent(agent, "somedrug", "somedisease")

    sent = agent.ainvoke.call_args.args[0]["messages"][0].content
    assert "first_approval" in sent
    assert "unknown" in sent

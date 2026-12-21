"""Unit tests for services/clinical_trials_summary — trial-section prose parsing, typed-closure
validation, caching, and empty-set / parse-failure handling. The live LLM call is mocked; the
live judgment (fed-the-stage prose never contradicts the stage) is exercised in the integration
test.
"""

from unittest.mock import AsyncMock, patch

from indication_scout.agents.clinical_trials.clinical_trials_output import (
    ClinicalTrialsOutput,
    TrialSignals,
)
from indication_scout.models.model_clinical_trials import (
    CompletedTrialsResult,
    SearchTrialsResult,
    Trial,
    TrialLiteratureLinks,
)
from indication_scout.models.model_evidence_summary import EvidenceSummary
from indication_scout.services.clinical_trials_summary import (
    CTSummary,
    _parse_summary,
    judge_ct_summary,
    write_trial_summary,
)

_T = [Trial(nct_id="NCT1", phase="Phase 2/Phase 3", overall_status="COMPLETED")]

_OK = (
    '{"prose": "A completed Phase 2/Phase 3 pivotal trial (NCT1) is on record.", '
    '"closure": "live", "closure_reason": "no negative readout; trials ongoing"}'
)


def test_parse_summary_plain_json():
    s = _parse_summary(_OK)
    assert s == CTSummary(
        prose="A completed Phase 2/Phase 3 pivotal trial (NCT1) is on record.",
        closure="live",
        closure_reason="no negative readout; trials ongoing",
    )


def test_parse_summary_fenced_json():
    s = _parse_summary(
        '```json\n{"prose": "Phase 3 terminated for safety (NCT_A).", '
        '"closure": "closed", "closure_reason": "safety stop"}\n```'
    )
    assert s.prose == "Phase 3 terminated for safety (NCT_A)."
    assert s.closure == "closed"
    assert s.closure_reason == "safety stop"


def test_parse_summary_missing_reason_defaults_empty():
    s = _parse_summary('{"prose": "Some prose.", "closure": "unknown"}')
    assert s.prose == "Some prose."
    assert s.closure == "unknown"
    assert s.closure_reason == ""


def test_parse_summary_empty_prose_is_none():
    assert _parse_summary('{"prose": "   ", "closure": "live"}') is None


def test_parse_summary_unknown_closure_is_none():
    assert _parse_summary('{"prose": "x", "closure": "halted"}') is None


def test_parse_summary_garbage_is_none():
    assert _parse_summary("not json at all") is None


def test_parse_summary_after_prose_reasoning():
    """The model reasons in prose, then emits the object last — the summary must survive."""
    s = _parse_summary(
        "The Phase 3 was terminated, but a completed Phase 2/3 exists, so the programme "
        "still reads as live.\n\n" + _OK
    )
    assert s.prose == "A completed Phase 2/Phase 3 pivotal trial (NCT1) is on record."
    assert s.closure == "live"
    assert s.closure_reason == "no negative readout; trials ongoing"


async def test_judge_empty_trials_returns_none_without_llm(tmp_path):
    """No trials → None, and the LLM is never called (caller leaves summary empty)."""
    with patch(
        "indication_scout.services.clinical_trials_summary.query_llm", new=AsyncMock()
    ) as mock_llm:
        s = await judge_ct_summary(
            [],
            stage="Phase 3 completed for this indication",
            active_programs="None active",
            first_approval=2000,
            cache_dir=tmp_path,
            drug="d",
            indication="i",
        )
    assert s is None
    mock_llm.assert_not_awaited()


async def test_judge_returns_parsed_summary(tmp_path):
    with patch(
        "indication_scout.services.clinical_trials_summary.query_llm",
        new=AsyncMock(return_value=_OK),
    ):
        s = await judge_ct_summary(
            _T,
            stage="Phase 3 completed for this indication",
            active_programs="None active",
            first_approval=1923,
            cache_dir=tmp_path,
            drug="d",
            indication="i",
        )
    assert s.prose == "A completed Phase 2/Phase 3 pivotal trial (NCT1) is on record."
    assert s.closure == "live"
    assert s.closure_reason == "no negative readout; trials ongoing"


async def test_judge_parse_failure_returns_none(tmp_path):
    """An unparseable response returns None (caller leaves summary empty — never fabricates)."""
    with patch(
        "indication_scout.services.clinical_trials_summary.query_llm",
        new=AsyncMock(return_value="the model rambled without JSON"),
    ):
        s = await judge_ct_summary(
            _T,
            stage="Phase 3 completed for this indication",
            active_programs="None active",
            first_approval=1923,
            cache_dir=tmp_path,
            drug="d",
            indication="i",
        )
    assert s is None


async def test_judge_caches_and_does_not_recall_llm(tmp_path):
    """Second call with the same fact-tuple hits the cache — the LLM is called once and all
    three fields round-trip."""
    mock = AsyncMock(return_value=_OK)
    with patch("indication_scout.services.clinical_trials_summary.query_llm", new=mock):
        first = await judge_ct_summary(
            _T,
            stage="Phase 3 completed for this indication",
            active_programs="None active",
            first_approval=1923,
            cache_dir=tmp_path,
            drug="d",
            indication="i",
        )
        second = await judge_ct_summary(
            _T,
            stage="Phase 3 completed for this indication",
            active_programs="None active",
            first_approval=1923,
            cache_dir=tmp_path,
            drug="d",
            indication="i",
        )
    assert first == second
    assert second.closure == "live"
    assert (
        second.prose == "A completed Phase 2/Phase 3 pivotal trial (NCT1) is on record."
    )
    assert mock.await_count == 1


async def test_judge_different_stage_is_separate_cache_entry(tmp_path):
    """The fed stage is part of the cache key — a different stage re-calls the LLM (the prose
    must be re-authored against the new ground truth)."""
    mock = AsyncMock(return_value=_OK)
    with patch("indication_scout.services.clinical_trials_summary.query_llm", new=mock):
        await judge_ct_summary(
            _T,
            stage="Phase 3 completed for this indication",
            active_programs="None active",
            first_approval=1923,
            cache_dir=tmp_path,
            drug="d",
            indication="i",
        )
        await judge_ct_summary(
            _T,
            stage="Active Phase 3 development on record for this indication",
            active_programs="None active",
            first_approval=1923,
            cache_dir=tmp_path,
            drug="d",
            indication="i",
        )
    assert mock.await_count == 2


async def test_judge_template_edit_is_separate_cache_entry(tmp_path, monkeypatch):
    """The key carries the prompt fingerprint, so an edit to the template re-calls the LLM."""
    from indication_scout.services import clinical_trials_summary

    mock = AsyncMock(return_value=_OK)
    monkeypatch.setattr(clinical_trials_summary, "query_llm", mock)

    async def judge() -> None:
        await judge_ct_summary(
            _T,
            stage="Phase 3 completed for this indication",
            active_programs="None active",
            first_approval=1923,
            cache_dir=tmp_path,
            drug="d",
            indication="i",
        )

    await judge()
    monkeypatch.setattr(
        clinical_trials_summary,
        "_CT_SUMMARY_PROMPT",
        clinical_trials_summary._CT_SUMMARY_PROMPT + " ",
    )
    await judge()
    assert mock.await_count == 2


_LABELLED = [
    Trial(nct_id="NCT00000001", phase="Phase 3", overall_status="COMPLETED"),
    Trial(nct_id="NCT00000002", phase="Phase 2", overall_status="COMPLETED"),
]


async def test_judge_prompt_carries_reported_result_only_on_labelled_trial(tmp_path):
    """A trial with a negative primary report gets a reported_result note with its PMID; other trials get none."""
    mock_llm = AsyncMock(
        return_value=(
            '{"prose": "A negative result was reported for this drug in NCT00000001 (PMID 11111111).", '
            '"closure": "live", "closure_reason": "no Phase 3 stopped for safety"}'
        )
    )
    with patch(
        "indication_scout.services.clinical_trials_summary.query_llm", new=mock_llm
    ):
        s = await judge_ct_summary(
            _LABELLED,
            stage="Phase 3 completed for this indication",
            active_programs="None active",
            first_approval=1994,
            cache_dir=tmp_path,
            drug="d",
            indication="i",
            negative_results={"NCT00000001": ["11111111"]},
        )

    prompt = mock_llm.await_args.args[0]
    assert (
        "- NCT00000001: phase=Phase 3, status=COMPLETED, title=, "
        "reported_result=negative for this drug in this indication (PMID 11111111)\n"
        "- NCT00000002: phase=Phase 2, status=COMPLETED, title=\n"
    ) in prompt
    assert (
        s.prose
        == "A negative result was reported for this drug in NCT00000001 (PMID 11111111)."
    )
    assert s.closure == "live"
    assert s.closure_reason == "no Phase 3 stopped for safety"


async def test_judge_strips_sentence_citing_unsupplied_pmid(tmp_path):
    """A PMID that was not on a trial line is retried once, then its sentence is dropped."""
    mock_llm = AsyncMock(
        return_value=(
            '{"prose": "NCT00000001 is a completed Phase 3. It failed (PMID 99999999).", '
            '"closure": "live", "closure_reason": "no Phase 3 stopped for safety"}'
        )
    )
    with patch(
        "indication_scout.services.clinical_trials_summary.query_llm", new=mock_llm
    ):
        s = await judge_ct_summary(
            _LABELLED,
            stage="Phase 3 completed for this indication",
            active_programs="None active",
            first_approval=1994,
            cache_dir=tmp_path,
            drug="d",
            indication="i",
            negative_results={"NCT00000001": ["11111111"]},
        )

    assert mock_llm.await_count == 2
    assert s.prose == "NCT00000001 is a completed Phase 3."
    assert s.closure == "live"
    assert s.closure_reason == "no Phase 3 stopped for safety"


def _pair_output() -> ClinicalTrialsOutput:
    return ClinicalTrialsOutput(
        search=SearchTrialsResult(
            total_count=2, trials=_LABELLED, resolution_status="resolved"
        ),
        completed=CompletedTrialsResult(total_count=2, trials=_LABELLED),
        relevant_nct_ids=["NCT00000001"],
        contaminated_nct_ids=["NCT00000002"],
        signals=TrialSignals(
            dev_stage="completed_phase3", active_programs="None active"
        ),
    )


async def test_write_trial_summary_links_literature_before_the_summary(tmp_path):
    """With a literature result the links are set first and the summary call receives the negative reports."""
    output = _pair_output()
    evidence = EvidenceSummary(
        pmid_registry_ids={"11111111": ["NCT00000001"], "22222222": ["NCT00000002"]},
        negative_trial_reports={"NCT00000001": ["11111111"]},
    )
    judge = AsyncMock(
        return_value=CTSummary(
            prose="Negative result reported (PMID 11111111).",
            closure="live",
            closure_reason="no Phase 3 stopped for safety",
        )
    )
    with patch(
        "indication_scout.services.clinical_trials_summary.judge_ct_summary", new=judge
    ):
        await write_trial_summary(
            output,
            evidence,
            drug="d",
            indication="i",
            first_approval=1994,
            cache_dir=tmp_path,
        )

    assert output.literature_links == TrialLiteratureLinks(
        negative_results={"NCT00000001": ["11111111"]},
        excluded_with_paper={"NCT00000002": ["22222222"]},
        not_returned={},
    )
    judge.assert_awaited_once()
    assert [t.nct_id for t in judge.await_args.args[0]] == ["NCT00000001"]
    assert judge.await_args.kwargs == {
        "stage": "Phase 3 completed for this indication",
        "active_programs": "None active",
        "coverage": None,
        "first_approval": 1994,
        "cache_dir": tmp_path,
        "drug": "d",
        "indication": "i",
        "negative_results": {"NCT00000001": ["11111111"]},
    }
    assert output.summary == "Negative result reported (PMID 11111111)."
    assert output.closure == "live"
    assert output.closure_reason == "no Phase 3 stopped for safety"
    assert output.relevant_nct_ids == ["NCT00000001"]


async def test_write_trial_summary_without_literature_leaves_links_unset(tmp_path):
    output = _pair_output()
    judge = AsyncMock(
        return_value=CTSummary(prose="One trial.", closure="live", closure_reason="")
    )
    with patch(
        "indication_scout.services.clinical_trials_summary.judge_ct_summary", new=judge
    ):
        await write_trial_summary(
            output,
            None,
            drug="d",
            indication="i",
            first_approval=None,
            cache_dir=tmp_path,
        )

    assert output.literature_links is None
    assert judge.await_args.kwargs["negative_results"] is None
    assert output.summary == "One trial."
    assert output.closure == "live"
    assert output.closure_reason == ""

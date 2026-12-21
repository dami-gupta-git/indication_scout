"""Unit tests for services/judge_interpretive — parsing, key-mapping, caching, and the
parse-failure floor. The live LLM call is mocked; live judgment is in the integration test.
"""

from unittest.mock import AsyncMock, patch

from indication_scout.models.model_evidence_summary import (
    EvidenceSummary,
    IndicationHarmFinding,
)
from indication_scout.services.judge_interpretive import (
    InterpretiveJudgment,
    _parse_interpretive,
    format_key_findings,
    format_safety_findings,
    judge_interpretive,
)
from indication_scout.services.llm import LLMRefusal

_OK = (
    '{"constraint": "Regulatory differentiation burden", "key_risk": "May not beat '
    'approved family member", "prose": "Two '
    'sentences here. And a second one."}'
)

_FACTS = {
    "stage": "Phase 3 completed for this indication",
    "active_programs": "Phase 3 recruiting (NCT_A)",
    "literature": "Moderate, supports, RCT-backed",
    "literature_summary": "Two placebo-controlled trials met their primary endpoints.",
    "key_findings": "  - Pooled analysis cut HF events by 31% (PMID 39222642) [PMID 39222642: pooled analysis or "
    "meta-analysis of controlled trials, supporting]",
    "safety_findings": '  - Higher mid-childhood BMI: "BMI was significantly higher" (PMID 31386659)',
    "relationship": "related_family",
    "approved_indication": "Type 2 Diabetes",
    "trial_evidence": "4 relevant trials, complete review of 4 registry query matches",
    "closure": "LIVE",
    "terminations": "none reported",
}


def test_parse_maps_json_keys_to_blurb_fields():
    j = _parse_interpretive(_OK)
    assert j == InterpretiveJudgment(
        blocker="Regulatory differentiation burden",
        key_risk="May not beat approved family member",
        prose="Two sentences here. And a second one.",
    )


def test_parse_fenced_json():
    j = _parse_interpretive(
        '```json\n{"constraint":"c","key_risk":"k","prose":"p"}\n```'
    )
    assert (j.blocker, j.key_risk, j.prose) == ("c", "k", "p")


def test_parse_after_prose_reasoning():
    """The model reasons in prose, then emits the object last — the judgment must survive."""
    j = _parse_interpretive(
        "The stage says Phase 3 completed, so I must not name an earlier tier.\n\n"
        + _OK
    )
    assert j == InterpretiveJudgment(
        blocker="Regulatory differentiation burden",
        key_risk="May not beat approved family member",
        prose="Two sentences here. And a second one.",
    )


def test_parse_missing_keys_default_empty():
    j = _parse_interpretive('{"constraint": "only this"}')
    assert j.blocker == "only this"
    assert j.key_risk == "" and j.prose == ""


def test_parse_garbage_is_none():
    assert _parse_interpretive("not json at all") is None


def test_parse_non_object_is_none():
    assert _parse_interpretive('["a", "list"]') is None


async def test_judge_returns_parsed_judgment(tmp_path):
    with patch(
        "indication_scout.services.judge_interpretive.query_llm",
        new=AsyncMock(return_value=_OK),
    ):
        j = await judge_interpretive(
            **_FACTS, cache_dir=tmp_path, drug="d", indication="i"
        )
    assert j == InterpretiveJudgment(
        blocker="Regulatory differentiation burden",
        key_risk="May not beat approved family member",
        prose="Two sentences here. And a second one.",
    )


async def test_judge_parse_failure_returns_none(tmp_path):
    """A parse failure leaves the caller to keep fields empty — never fabricated."""
    with patch(
        "indication_scout.services.judge_interpretive.query_llm",
        new=AsyncMock(return_value="rambling, no json"),
    ):
        j = await judge_interpretive(
            **_FACTS, cache_dir=tmp_path, drug="d", indication="i"
        )
    assert j is None


async def test_judge_refusal_returns_none_and_is_not_cached(tmp_path):
    """A model refusal leaves this candidate's fields empty instead of aborting the run, and is retried next run."""
    refusing = AsyncMock(side_effect=LLMRefusal("claude-opus-5-5"))
    with patch("indication_scout.services.judge_interpretive.query_llm", new=refusing):
        j = await judge_interpretive(
            **_FACTS, cache_dir=tmp_path, drug="d", indication="i"
        )
    assert j is None

    answering = AsyncMock(return_value=_OK)
    with patch("indication_scout.services.judge_interpretive.query_llm", new=answering):
        j = await judge_interpretive(
            **_FACTS, cache_dir=tmp_path, drug="d", indication="i"
        )
    assert answering.await_count == 1
    assert j == InterpretiveJudgment(
        blocker="Regulatory differentiation burden",
        key_risk="May not beat approved family member",
        prose="Two sentences here. And a second one.",
    )


async def test_judge_caches_and_does_not_recall_llm(tmp_path):
    mock = AsyncMock(return_value=_OK)
    with patch("indication_scout.services.judge_interpretive.query_llm", new=mock):
        first = await judge_interpretive(
            **_FACTS, cache_dir=tmp_path, drug="d", indication="i"
        )
        second = await judge_interpretive(
            **_FACTS, cache_dir=tmp_path, drug="d", indication="i"
        )
    assert first == second
    assert mock.await_count == 1


async def test_judge_cache_key_varies_by_facts(tmp_path):
    """A different stage is a different cache entry — the LLM is called again."""
    mock = AsyncMock(return_value=_OK)
    with patch("indication_scout.services.judge_interpretive.query_llm", new=mock):
        await judge_interpretive(**_FACTS, cache_dir=tmp_path, drug="d", indication="i")
        other = {
            **_FACTS,
            "stage": "Active Phase 3 development on record for this indication",
        }
        await judge_interpretive(**other, cache_dir=tmp_path, drug="d", indication="i")
    assert mock.await_count == 2


async def test_judge_cache_key_varies_by_trial_evidence(tmp_path):
    """A different registry trial count is a different cache entry — the LLM is called again."""
    mock = AsyncMock(return_value=_OK)
    with patch("indication_scout.services.judge_interpretive.query_llm", new=mock):
        await judge_interpretive(**_FACTS, cache_dir=tmp_path, drug="d", indication="i")
        other = {
            **_FACTS,
            "trial_evidence": "0 relevant trials, complete review of 0 registry query matches",
        }
        await judge_interpretive(**other, cache_dir=tmp_path, drug="d", indication="i")
    assert mock.await_count == 2


async def test_judge_passes_literature_summary_and_keys_cache_on_it(tmp_path):
    """The literature summary text reaches the prompt, and a different summary is a different cache entry."""
    mock = AsyncMock(return_value=_OK)
    with patch("indication_scout.services.judge_interpretive.query_llm", new=mock):
        await judge_interpretive(**_FACTS, cache_dir=tmp_path, drug="d", indication="i")
        other = {
            **_FACTS,
            "literature_summary": "Both placebo-controlled trials missed their primary endpoints.",
        }
        await judge_interpretive(**other, cache_dir=tmp_path, drug="d", indication="i")
    assert mock.await_count == 2
    first_prompt = mock.await_args_list[0].args[0]
    second_prompt = mock.await_args_list[1].args[0]
    assert (
        "Literature summary: Two placebo-controlled trials met their primary endpoints."
        in first_prompt
    )
    assert (
        "Literature summary: Both placebo-controlled trials missed their primary endpoints."
        in second_prompt
    )


async def test_judge_none_approved_indication_ok(tmp_path):
    """approved_indication=None is accepted (rendered as 'none' in the prompt/cache key)."""
    facts = {**_FACTS, "approved_indication": None}
    with patch(
        "indication_scout.services.judge_interpretive.query_llm",
        new=AsyncMock(return_value=_OK),
    ):
        j = await judge_interpretive(
            **facts, cache_dir=tmp_path, drug="d", indication="i"
        )
    assert j is not None


async def test_judge_template_edit_is_separate_cache_entry(tmp_path, monkeypatch):
    """The key carries the prompt fingerprint, so an edit to the template re-calls the LLM."""
    from indication_scout.services import judge_interpretive as module

    mock = AsyncMock(return_value=_OK)
    monkeypatch.setattr(module, "query_llm", mock)
    await judge_interpretive(**_FACTS, cache_dir=tmp_path, drug="d", indication="i")
    await judge_interpretive(**_FACTS, cache_dir=tmp_path, drug="d", indication="i")
    assert mock.await_count == 1
    monkeypatch.setattr(module, "_INTERP_PROMPT", module._INTERP_PROMPT + " ")
    await judge_interpretive(**_FACTS, cache_dir=tmp_path, drug="d", indication="i")
    assert mock.await_count == 2


async def test_judge_passes_key_findings_to_prompt(tmp_path):
    mock = AsyncMock(return_value=_OK)
    with patch("indication_scout.services.judge_interpretive.query_llm", new=mock):
        await judge_interpretive(**_FACTS, cache_dir=tmp_path, drug="d", indication="i")
    prompt = mock.await_args_list[0].args[0]
    assert (
        "- Pooled analysis cut HF events by 31% (PMID 39222642) [PMID 39222642: pooled analysis or meta-analysis of "
        "controlled trials, supporting]" in prompt
    )


def test_format_key_findings_tags_design_and_verdict():
    es = EvidenceSummary(
        key_findings=[
            "STEP-HFpEF improved KCCQ-CSS by 7.8 points (PMID 37622681).",
            "Pooled analysis cut HF events by 31% (PMID 39222642).",
            "SOUL reduced HF events in HFpEF but not HFrEF (PMID 41627802).",
            "Background on obesity (PMID 11111111).",
        ],
        supporting_pmids=["37622681", "39222642", "41627802"],
        contradicting_pmids=["41627802"],
        pmid_designs={
            "37622681": "controlled human trial, primary report",
            "39222642": "pooled analysis or meta-analysis of controlled trials",
            "41627802": "secondary, subgroup or post-hoc analysis of a controlled trial",
        },
    )
    assert format_key_findings(es) == (
        "  - STEP-HFpEF improved KCCQ-CSS by 7.8 points (PMID 37622681). "
        "[PMID 37622681: controlled human trial, primary report, supporting]\n"
        "  - Pooled analysis cut HF events by 31% (PMID 39222642). "
        "[PMID 39222642: pooled analysis or meta-analysis of controlled trials, supporting]\n"
        "  - SOUL reduced HF events in HFpEF but not HFrEF (PMID 41627802). "
        "[PMID 41627802: secondary, subgroup or post-hoc analysis of a controlled trial, mixed]\n"
        "  - Background on obesity (PMID 11111111). [design not recorded]"
    )


def test_format_key_findings_none_without_findings():
    assert format_key_findings(None) == "none"
    assert format_key_findings(EvidenceSummary()) == "none"


async def test_judge_passes_safety_findings_to_prompt(tmp_path):
    mock = AsyncMock(return_value=_OK)
    with patch("indication_scout.services.judge_interpretive.query_llm", new=mock):
        await judge_interpretive(**_FACTS, cache_dir=tmp_path, drug="d", indication="i")
    prompt = mock.await_args_list[0].args[0]
    assert (
        '- Higher mid-childhood BMI: "BMI was significantly higher" (PMID 31386659)'
        in prompt
    )


def test_format_safety_findings_lists_outcome_quote_and_pmid():
    es = EvidenceSummary(
        indication_harm_findings=[
            IndicationHarmFinding(
                pmid="31386659",
                adverse_outcome="Higher BMI in mid-childhood after metformin exposure",
                evidence_quote="BMI was significantly higher",
            )
        ]
    )
    assert format_safety_findings(es) == (
        '  - Higher BMI in mid-childhood after metformin exposure: "BMI was significantly higher" (PMID 31386659)'
    )
    assert format_safety_findings(EvidenceSummary()) == "none"
    assert format_safety_findings(None) == "none"


async def test_judge_drops_sentences_citing_ids_not_in_prompt(tmp_path):
    """A PMID or NCT id the prompt never contained is dropped with its sentence; ids from the facts are kept."""
    response = (
        '{"constraint": "Awaiting NCT99999999.", '
        '"key_risk": "Pooled benefit (PMID 39222642) may not replicate.", '
        '"prose": "The pooled analysis supports benefit (PMID 39222642). A 2019 trial failed (PMID 11111111)."}'
    )
    with patch(
        "indication_scout.services.judge_interpretive.query_llm",
        new=AsyncMock(return_value=response),
    ):
        j = await judge_interpretive(
            **_FACTS, cache_dir=tmp_path, drug="d", indication="i"
        )
    assert j == InterpretiveJudgment(
        blocker="",
        key_risk="Pooled benefit (PMID 39222642) may not replicate.",
        prose="The pooled analysis supports benefit (PMID 39222642).",
    )

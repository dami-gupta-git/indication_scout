"""LLM-authored Clinical Trials section prose for a drug x indication pair, FED the already-
resolved development stage so it cannot contradict it.

The bug this fixes: the in-loop sub-agent wrote the trial-section prose BEFORE the authoritative
dev_stage was resolved, so the prose judged the tier on its own and contradicted the card —
e.g. card "Phase 3 completed" while the prose said "no completed Phase 3 specifically for T1DM"
(a completed Phase 2/Phase 3 counts). The fix is to author the prose AFTER the stage is resolved
and FEED it that stage. Proven in scratch/ct_summary_harness.py (7/7 on Sonnet: the T1DM crux,
cocaine-shape Phase 2/3, terminated-for-safety closure, old-generic-no-approval, operational
stops).

The summary DESCRIBES the relevant trials and judges CLOSURE (live vs closed) only — it does NOT
re-judge the tier (the stage is given) and says NOTHING about approval status (the supervisor
owns all approval framing). `first_approval` is fed only for the "old drug, no-approval is not
closure" rule. Cached per the fact-tuple so a pair is summarized once within the TTL window.
"""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

from indication_scout.agents.clinical_trials.clinical_trials_output import (
    ClinicalTrialsOutput,
    TrialRelevanceCoverage,
)
from indication_scout.config import get_settings
from indication_scout.constants import JUDGMENT_CACHE_TTL
from indication_scout.models.model_clinical_trials import Trial
from indication_scout.models.model_evidence_summary import EvidenceSummary
from indication_scout.services.citation_guard import (
    strip_sentences_with_unknown_nct_ids,
    strip_sentences_with_unknown_pmids,
    unknown_nct_ids,
    unknown_pmids,
)
from indication_scout.services.dev_stage import dev_stage_phrase
from indication_scout.services.llm import (
    parse_last_json_object,
    prompt_fingerprint,
    query_llm,
)
from indication_scout.services.trial_literature_links import link_trials_to_literature
from indication_scout.utils.cache import cache_get, cache_set

logger = logging.getLogger(__name__)
_settings = get_settings()

_CLOSURE_VALUES = ("live", "closed", "unknown")

# Appended on the retry after the prose cited an NCT id or PMID that was not in the supplied trial list.
_CITATION_RETRY_NOTE = """

CORRECTION: your previous answer cited an NCT id or PMID that is not in the trial list above. Every
NCT id and PMID you write must be copied character by character from that list. Do not cite any
other trial or paper.
"""

_CT_SUMMARY_PROMPT = """You are a clinical development analyst writing the Clinical Trials \
section for one drug x indication pair.

The development STAGE has ALREADY been determined authoritatively and is GIVEN to you below as
ground truth. Your job is to DESCRIBE the trials and judge CLOSURE (is the pair still live or
closed). You must NOT re-judge or contradict the stage.

GIVEN (ground truth — do not contradict):
- stage: {stage}
- active_programs: {active_programs}
- reviewed trial coverage: {coverage}
- first_approval (year the drug was first approved anywhere; "unknown" if not known): \
{first_approval}

Hard rules on the prose:
- The stage is authoritative. NEVER write a phrase that re-judges or contradicts it — e.g. "no
  completed Phase 3", "no dedicated Phase 3 program", "no pivotal trial on record", "the program
  is exploratory / Phase 4 only" — when the given stage says otherwise.
- A completed "Phase 2/Phase 3" or "Phase 3/Phase 4" trial HAS a Phase 3 arm. If such a trial is
  on record, describe it as such; never write that "no completed Phase 3 exists".
- Describe the trials by name with phase + status + title; note completed/terminated/active
  facts. Leave the "what stage has this reached" conclusion to the given stage.
- A trial line may carry reported_result. It means the trial's own published primary report found
  no efficacy for THIS drug in THIS indication; another arm of the same trial may still have
  succeeded. For such a trial, write that a negative result was reported for this drug and cite the
  PMID(s) exactly as given, e.g. "(PMID 12345678)". Do not write that the trial failed. Cite no
  other PMID, and state no published result for a trial whose line carries no reported_result.
- Use plain English. Never use internal field names (by_status, total_count, reported_result, etc).

CLOSURE (live vs closed) — judge from the RELEVANT trials only. The reported_result notes are the
only published results you are shown; say nothing else about the literature:
- Call the pair CLOSED only on a real negative: a relevant Phase 3 terminated for SAFETY or
  benefit:risk. Operational stops (low enrollment, funding, sponsor decision) are NOT closure.
- An old/off-patent drug (first_approval many years before now) with NO approval for this
  indication is NOT closure — it reflects no commercial NDA filing, not efficacy failure.
- A reported_result note does NOT close the pair. Closure follows the rules above only.
- If neither holds, the pair is live (or unknown if you genuinely cannot tell).
- Say NOTHING about approval status in the prose.

Trials (relevant set):
{trials}

Respond with the JSON object and NOTHING else — no reasoning, no preamble, no prose outside \
the object:
{{"prose": "<the trial-section prose>", "closure": "live"|"closed"|"unknown", \
"closure_reason": "<one short sentence>"}}"""


def _format_trials(trials: list[Trial], negative_results: dict[str, list[str]]) -> str:
    lines = []
    for t in trials:
        line = (
            f"- {t.nct_id or 'unknown'}: phase={t.phase or 'unknown'}, "
            f"status={t.overall_status or 'unknown'}, title={t.title or ''}"
        )
        if t.why_stopped:
            line += f", why_stopped={t.why_stopped}"
        pmids = negative_results.get(t.nct_id, [])
        if pmids:
            line += (
                ", reported_result=negative for this drug in this indication ("
                + ", ".join(f"PMID {pmid}" for pmid in pmids)
                + ")"
            )
        lines.append(line)
    return "\n".join(lines)


def _format_coverage(coverage: TrialRelevanceCoverage | None) -> str:
    if coverage is None:
        return "unavailable"
    if coverage.coverage_complete:
        return (
            f"{coverage.relevant_records} relevant and "
            f"{coverage.contaminated_records} excluded; complete coverage of "
            f"{coverage.registry_query_matches} registry query matches"
        )
    return (
        f"at least {coverage.relevant_records} relevant among "
        f"{coverage.classified_records} reviewed; "
        f"{coverage.registry_query_matches} registry query matches and "
        f"{coverage.unreviewed_records} not reviewed"
    )


@dataclass(frozen=True)
class CTSummary:
    """The CT agent's isolated trial-section output: human-report prose plus a TYPED closure
    verdict the supervisor consumes directly (no parse-from-prose)."""

    prose: str
    closure: Literal["live", "closed", "unknown"]
    closure_reason: str


def _parse_summary(text: str) -> CTSummary | None:
    """Extract {prose, closure, closure_reason} from the LLM JSON response. None on parse
    failure or an unknown closure value (caller then leaves the summary empty — never
    fabricates)."""
    # The model sometimes reasons in prose before emitting the object; requiring the whole
    # response to BE the object discarded a valid summary and left the section empty.
    data = parse_last_json_object(text)
    if data is None:
        return None
    prose = data.get("prose")
    closure = data.get("closure")
    closure_reason = data.get("closure_reason")
    if not isinstance(prose, str) or not prose.strip():
        return None
    if closure not in _CLOSURE_VALUES:
        return None
    reason = closure_reason.strip() if isinstance(closure_reason, str) else ""
    return CTSummary(prose=prose.strip(), closure=closure, closure_reason=reason)


async def judge_ct_summary(
    relevant_trials: list[Trial],
    *,
    stage: str,
    active_programs: str,
    coverage: TrialRelevanceCoverage | None = None,
    first_approval: int | None,
    cache_dir: Path,
    drug: str = "",
    indication: str = "",
    negative_results: dict[str, list[str]] | None = None,
) -> CTSummary | None:
    """Author the trial-section prose + typed closure for the RELEVANT trial set, fed the
    resolved development `stage` so the prose cannot contradict it.

    `relevant_trials` must already be relevance-filtered and contamination-excluded upstream.
    `stage` is the authoritative dev_stage phrase (services.dev_stage.dev_stage_phrase).
    `negative_results` maps a relevant trial's NCT id to the PMIDs of its negative primary report.
    Returns None when there are no trials, or on a parse failure (the caller leaves the summary
    empty — never fabricates prose). Cached per the fingerprint of the rendered prompt, so a pair is
    summarized once within the TTL window and any change to the prompt or its inputs asks again.
    """
    if not relevant_trials:
        return None

    negative_results = negative_results or {}
    first_approval_str = (
        str(first_approval) if first_approval is not None else "unknown"
    )
    prompt = _CT_SUMMARY_PROMPT.format(
        stage=stage,
        active_programs=active_programs,
        coverage=_format_coverage(coverage),
        first_approval=first_approval_str,
        # Sorted so two orderings of the same trial set render the same prompt and share one cache entry.
        trials=_format_trials(
            sorted(relevant_trials, key=lambda t: t.nct_id or ""), negative_results
        ),
    )
    cache_params = {
        "drug": drug,
        "indication": indication,
        "prompt_fingerprint": prompt_fingerprint(
            _settings.ct_summary_llm_model, "", prompt
        ),
    }
    cached = cache_get("ct_summary", cache_params, cache_dir)
    if isinstance(cached, dict) and cached.get("closure") in _CLOSURE_VALUES:
        return CTSummary(
            prose=cached.get("prose", ""),
            closure=cached["closure"],
            closure_reason=cached.get("closure_reason", ""),
        )

    allowed_ncts = {t.nct_id for t in relevant_trials if t.nct_id}
    allowed_pmids = {
        pmid
        for nct_id, pmids in negative_results.items()
        if nct_id in allowed_ncts
        for pmid in pmids
    }
    context = f"{drug} x {indication} trial prose"
    summary: CTSummary | None = None
    for attempt in (1, 2):
        response = await query_llm(
            prompt if attempt == 1 else prompt + _CITATION_RETRY_NOTE,
            model=_settings.ct_summary_llm_model,
        )
        summary = _parse_summary(response)
        if summary is None:
            logger.warning(
                "judge_ct_summary: could not parse a valid summary for %s x %s; leaving summary "
                "empty. Response was: %s",
                drug,
                indication,
                response,
            )
            return None
        bad = (
            unknown_nct_ids(summary.prose, allowed_ncts)
            + unknown_nct_ids(summary.closure_reason, allowed_ncts)
            + unknown_pmids(summary.prose, allowed_pmids)
            + unknown_pmids(summary.closure_reason, allowed_pmids)
        )
        if not bad:
            break
        logger.error(
            "judge_ct_summary: prose cited NCT id(s) or PMID(s) %s not among those supplied for %s "
            "(attempt %d)",
            ", ".join(bad),
            context,
            attempt,
        )
    else:
        # Both attempts parsed (the None path returns above), so summary is set here.
        summary = cast(CTSummary, summary)
        summary = CTSummary(
            prose=strip_sentences_with_unknown_pmids(
                strip_sentences_with_unknown_nct_ids(
                    summary.prose, allowed_ncts, context=context
                ),
                allowed_pmids,
                context=context,
            ),
            closure=summary.closure,
            closure_reason=strip_sentences_with_unknown_pmids(
                strip_sentences_with_unknown_nct_ids(
                    summary.closure_reason, allowed_ncts, context=context
                ),
                allowed_pmids,
                context=context,
            ),
        )
        if not summary.prose:
            logger.error(
                "judge_ct_summary: every sentence of the prose for %s cited an unknown NCT id or PMID; "
                "leaving the summary empty",
                context,
            )
            return None

    cache_set(
        "ct_summary",
        cache_params,
        {
            "prose": summary.prose,
            "closure": summary.closure,
            "closure_reason": summary.closure_reason,
        },
        cache_dir,
        ttl=JUDGMENT_CACHE_TTL,
    )
    return summary


def relevant_trials(output: ClinicalTrialsOutput) -> list[Trial]:
    """The pair's relevant trials across the completed, terminated and all-status result sets, deduplicated."""
    relevant_set = set(output.relevant_nct_ids)
    seen: set[str] = set()
    trials: list[Trial] = []
    for t in (
        (output.completed.trials if output.completed else [])
        + (output.terminated.trials if output.terminated else [])
        + (output.search.trials if output.search else [])
    ):
        if t.nct_id and t.nct_id in relevant_set and t.nct_id not in seen:
            seen.add(t.nct_id)
            trials.append(t)
    return trials


async def write_trial_summary(
    output: ClinicalTrialsOutput,
    evidence: EvidenceSummary | None,
    *,
    drug: str,
    indication: str,
    first_approval: int | None,
    cache_dir: Path,
) -> None:
    """Link the literature result to the pair's trials, then write the trial prose and closure onto `output`.

    With `evidence` None the summary is written without reported results and `literature_links` stays None.
    """
    if evidence is not None:
        output.literature_links = link_trials_to_literature(evidence, output)
    trials = relevant_trials(output)
    if not trials or output.signals is None:
        return
    stage_phrase = dev_stage_phrase(output.signals)
    if not stage_phrase:
        return
    ct_summary = await judge_ct_summary(
        trials,
        stage=stage_phrase,
        active_programs=output.signals.active_programs,
        coverage=output.search_coverage,
        first_approval=first_approval,
        cache_dir=cache_dir,
        drug=drug,
        indication=indication,
        negative_results=(
            output.literature_links.negative_results
            if output.literature_links is not None
            else None
        ),
    )
    if ct_summary is not None:
        output.summary = ct_summary.prose
        output.closure = ct_summary.closure
        output.closure_reason = ct_summary.closure_reason

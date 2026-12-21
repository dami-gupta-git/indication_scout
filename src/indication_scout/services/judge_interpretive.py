"""LLM-judged INTERPRETIVE blurb fields for a drug x indication candidate.

The interpretive card fields (blocker, key_risk, prose) repeatedly CONTRADICTED the
authoritative stage when written in the supervisor's monolithic 8-field blurb pass — e.g. stage
"Phase 3 completed" beside prose "no dedicated Phase 2/3 program". Prompt rules in the big pass
did not hold. The fix (proven this session): an ISOLATED call that is HANDED the already-resolved
facts and asked ONLY to interpret them — it then cannot contradict them.

Validated in:
- scratch/interpretive_fields_harness.py  (11/11, incl. contradicts / terminated / Phase-4-only)
- scratch/staged_blurb_harness.py         (9/9 full chain on real-shaped data)
- scratch/approval_input_harness.py       (6/6 with PRODUCTION-shaped approval inputs, incl.
                                           adversarial enum-vs-fact mismatch + false-approval guard)

INPUTS are the resolved facts (NOT free LLM text):
- stage            : the authoritative dev_stage PHRASE (from judge_dev_stage / _DEV_STAGE_PHRASE)
- active_programs  : the "what is still moving" line (from judge_dev_stage)
- literature       : a deterministic one-liner built from typed EvidenceSummary fields
- literature_summary : the EvidenceSummary's synthesized summary text
- relationship     : the approval_relationship Literal (best-effort enum; constrained, so it
                     cannot reintroduce a stage contradiction). Pass the RAW enum value.
- approved_indication : ApprovalCheck.matched_indication (typed FDA fact) or None — the grounding
                     anchor so prose references a real label, not a guess.

Cached per the fingerprint of the rendered prompt so a candidate is judged once within the TTL window.

FIELD MAPPING (prompt JSON key -> CandidateBlurb field):
  constraint  -> blocker
  key_risk    -> key_risk
  prose       -> prose
"""

import logging
import re
from dataclasses import dataclass
from pathlib import Path

from indication_scout.config import get_settings
from indication_scout.constants import JUDGMENT_CACHE_TTL
from indication_scout.models.model_evidence_summary import EvidenceSummary
from indication_scout.services.citation_guard import (
    extract_nct_ids,
    extract_pmids,
    strip_sentences_with_unknown_nct_ids,
    strip_sentences_with_unknown_pmids,
)
from indication_scout.services.llm import (
    LLMRefusal,
    parse_last_json_object,
    prompt_fingerprint,
    query_llm,
)
from indication_scout.utils.cache import cache_get, cache_set

logger = logging.getLogger(__name__)
_settings = get_settings()

_INTERP_PROMPT = """You are a drug-repurposing analyst writing three interpretive fields for a \
candidate card. You are GIVEN the authoritative facts below — already decided. Interpret them; \
do NOT restate, re-derive, or contradict them.

AUTHORITATIVE FACTS (ground truth). They come from two separate sources, the trial registry and the
published literature, and each fact names its source. The two can disagree: the literature may report a
trial the registry search did not find. When they disagree, say so; never let one source's silence stand
for the other's findings.
- Registry development stage: {stage}
- Registry active programs (what is still moving): {active_programs}
- Registry relevance-reviewed trial evidence: {trial_evidence}
- Literature label: {literature}
- Literature summary: {literature_summary}
- Literature key findings, each tagged with the design and paper-level verdict of the paper it comes from:
{key_findings}
- Indication-specific safety findings from the literature safety review (each with its paper and quote):
{safety_findings}
- Approval relationship (how this candidate relates to an approved use): {relationship}
- Drug's approved indication that this relates to: {approved_indication}
- Closure verdict (whether the signal is still live): {closure}
- Late-stage terminations: {terminations}

The closure verdict comes from the combined trial and literature review. When it says CLOSED, say so
in the prose; never call a closed signal open, uncertain, or still to be resolved.
When it says NOT DECIDED, no closure judgement was reached — never call the signal closed on that
basis. Absence of trials is not closure; a signal closes on a negative result, not on never having
been tested.

A late-stage termination for safety or benefit:risk is a closure signal even when a completed
Phase 3 also exists — the development stage names the furthest trial reached, not the fate of the
programme. When terminations are reported above, the prose and key_risk must reflect them rather
than reading the stage alone, and must give the stop's own category and reason: never call an efficacy stop a safety
stop.

When the reviewed evidence reports one or more relevant trials, the hypothesis WAS studied. Do not
call it untested or abandoned. Registry query matches are search coverage, not supporting trials.
"None active" means no trial is currently recruiting — state that as the status; do not infer a \
cause (sponsor disengagement, commercial failure, abandonment) you were not given.

ZERO relevant trials means no reviewed trial studies this drug for this disease. If registry \
matches were found, say the review found none studying this pair. Never say no trial exists or \
that the registry is empty. Say no registered trial matched only when zero matches were found. \
Zero relevant trials does NOT mean the drug was never studied in humans. If the literature says \
"RCT-backed / controlled", "uncontrolled trials" or "observational", human studies exist: never write "untested in \
humans", "no clinical development has been initiated", "no clinical testing", or "entirely \
unvalidated". Call a candidate untested only when its literature is "animal/in-vitro only".

A key finding tagged as a secondary or pooled analysis is not a randomized trial's primary result: when the prose \
cites it, say it is a pooled or secondary analysis, and do not attach "RCT-backed" to it. Weigh every key finding, \
not only the summary: the key_risk must not contradict a key finding (e.g. do not call a benefit confined to one \
subgroup when a key finding reports it in both).

When a field mentions a safety signal for this indication, name only what the safety findings above report. The \
literature label's "safety signal reported" flag refers to those findings, not to any other result, and an outcome a \
key finding reports as a benefit is not a safety signal.

The drug is NOT approved for THIS candidate indication unless the approved indication above \
exactly names it. If the approved indication is "none", do not claim any approval for this use.

You are given no information about regulatory filings, submissions, sponsor plans or commercial \
decisions. Do not state or imply anything about them in any field — not that a filing exists, \
not that one is absent, and not that one is the remaining gap.

When the trial search did not run, say only that the trial status is unknown — never assert \
what the registry holds.

Write three fields:
- constraint: what (if anything) in the facts above holds this back (an evidence gap, a negative or \
missing readout, a closure), or the current status if nothing clearly does. One short line. Do not invent a blocker; if the stage is \
"status unknown", say the status is unconfirmed rather than asserting a gap. If a Phase 3 is \
completed or active, do NOT write "no Phase 3" or "no dedicated development program".
- key_risk: the single biggest risk to the hypothesis. One short line. Phase-free.
- prose: EXACTLY 2 sentences interpreting the state of the hypothesis, consistent with the stage \
and active programs above. If the literature direction is "contradicts", surface that the drug \
failed / was disproven. Do NOT name a phase tier that disagrees with the stage.

Respond with the JSON object and NOTHING else — no reasoning, no preamble, no prose outside \
the object: \
{{"constraint":"...","key_risk":"...","prose":"..."}}"""


@dataclass(frozen=True)
class InterpretiveJudgment:
    """The isolated interpretation of a candidate's resolved facts. Field names match the
    CandidateBlurb schema (the prompt's `constraint`->`blocker`).
    """

    blocker: str
    key_risk: str
    prose: str


def _parse_interpretive(text: str) -> InterpretiveJudgment | None:
    """Extract the three interpretive fields from the LLM JSON response, mapping the prompt's
    JSON keys to CandidateBlurb field names. None on parse failure (caller leaves fields empty —
    never fabricates)."""
    # The model sometimes reasons in prose before emitting the object; requiring the whole
    # response to BE the object discarded a valid judgment and left the fields empty.
    data = parse_last_json_object(text)
    if data is None:
        return None

    def _s(key: str) -> str:
        v = data.get(key)
        return v.strip() if isinstance(v, str) else ""

    return InterpretiveJudgment(
        blocker=_s("constraint"),
        key_risk=_s("key_risk"),
        prose=_s("prose"),
    )


_PMID_IN_FINDING = re.compile(r"\b\d{7,8}\b")


def format_key_findings(es: EvidenceSummary | None) -> str:
    """Render the key findings one per line, each tagged with its cited papers' design and paper-level verdict."""
    if es is None or not es.key_findings:
        return "none"
    supporting = set(es.supporting_pmids)
    contradicting = set(es.contradicting_pmids)

    def verdict(pmid: str) -> str:
        # A PMID in both lists is a mixed paper (supporting and contradicting are built as supporting+mixed and
        # contradicting+mixed).
        if pmid in supporting and pmid in contradicting:
            return "mixed"
        if pmid in supporting:
            return "supporting"
        if pmid in contradicting:
            return "contradicting"
        return "neutral"

    lines = []
    for finding in es.key_findings:
        tags = [
            f"PMID {p}: {es.pmid_designs[p]}, {verdict(p)}"
            for p in dict.fromkeys(_PMID_IN_FINDING.findall(finding))
            if p in es.pmid_designs
        ]
        lines.append(
            f"  - {finding} [{'; '.join(tags) if tags else 'design not recorded'}]"
        )
    return "\n".join(lines)


def format_safety_findings(es: EvidenceSummary | None) -> str:
    """Render the confirmed indication-specific harms one per line with paper and quote; "none" when there are none."""
    if es is None or not es.indication_harm_findings:
        return "none"
    return "\n".join(
        f'  - {h.adverse_outcome}: "{h.evidence_quote}" (PMID {h.pmid})'
        for h in es.indication_harm_findings
    )


# Plain-language phrasing for each approval-relationship label fed to the judge LLM. The raw
# label words ("contaminated"/"combination_only") are INTERNAL verbiage and must never reach the
# report — the judge can echo whatever it is given into prose, so translate before passing.
_RELATIONSHIP_PHRASE: dict[str, str] = {
    "contaminated": (
        "this candidate is a broader/related disease that overlaps an approved related "
        "indication, so its trial record cannot be cleanly separated from the approved use"
    ),
    "combination_only": (
        "the drug is approved for this disease only as part of a combination product, not as "
        "monotherapy"
    ),
    "none": "no notable relationship to an approved indication",
}


async def judge_interpretive(
    *,
    stage: str,
    active_programs: str,
    literature: str,
    literature_summary: str,
    key_findings: str,
    safety_findings: str,
    relationship: str,
    approved_indication: str | None,
    trial_evidence: str,
    closure: str,
    terminations: str,
    cache_dir: Path,
    drug: str = "",
    indication: str = "",
) -> InterpretiveJudgment | None:
    """Return the interpretive blurb fields synthesized from the RESOLVED facts, or None on a
    parse failure (the caller then leaves the fields empty — one source of truth, no fabrication).

    Cached per the fingerprint of the rendered prompt, which carries every fact below, so a candidate
    is judged once within the TTL window. `closure` is the clinical-trials agent's typed live/closed verdict, rendered as a
    sentence — without it the writer judged closure itself and contradicted the trial section.
    `terminations` names any late-stage stop for safety or efficacy, which the development stage
    hides whenever a completed Phase 3 also exists.
    `literature_summary` is the synthesized literature summary text: the one-line label alone hid null trials behind
    "mixed, RCT-backed" (bupropion x cocaine dependence read "RCT-supported" above a section saying the RCTs were null).
    `key_findings` is format_key_findings output: the findings with each cited paper's design and verdict, so the prose
    does not present a pooled or post-hoc result as a trial's primary result.
    `safety_findings` is format_safety_findings output: the confirmed indication-specific harms the safety flag refers to.
    `relationship` is the upstream FDA label (e.g. "contaminated" / "combination_only" / "none")
    — not prose. `trial_evidence` states the relevance-reviewed count and coverage limit.
    """
    approved = approved_indication or "none"
    # Translate the internal label to plain language before the LLM sees it (the raw label word
    # must not appear in report prose).
    relationship_phrase = _RELATIONSHIP_PHRASE.get(
        relationship or "none", _RELATIONSHIP_PHRASE["none"]
    )
    prompt = _INTERP_PROMPT.format(
        stage=stage,
        active_programs=active_programs,
        literature=literature,
        literature_summary=literature_summary or "none",
        key_findings=key_findings,
        safety_findings=safety_findings,
        relationship=relationship_phrase,
        approved_indication=approved,
        trial_evidence=trial_evidence,
        closure=closure,
        terminations=terminations,
    )
    cache_params = {
        "drug": drug,
        "indication": indication,
        "prompt_fingerprint": prompt_fingerprint(
            _settings.interpretive_llm_model, "", prompt
        ),
    }
    cached = cache_get("interpretive", cache_params, cache_dir)
    if isinstance(cached, dict):
        return _drop_unknown_ids(
            InterpretiveJudgment(
                blocker=cached.get("blocker", ""),
                key_risk=cached.get("key_risk", ""),
                prose=cached.get("prose", ""),
            ),
            prompt,
            context=f"{drug} x {indication}",
        )

    try:
        response = await query_llm(prompt, model=_settings.interpretive_llm_model)
    except LLMRefusal:
        # Not cached: a refusal is not an answer, so the next run asks again.
        logger.warning(
            "judge_interpretive: model refused %s x %s; leaving interpretive fields empty",
            drug,
            indication,
        )
        return None
    judgment = _parse_interpretive(response)
    if judgment is None:
        logger.warning(
            "judge_interpretive: could not parse a valid response for %s x %s; leaving "
            "interpretive fields empty. Response was: %s",
            drug,
            indication,
            response,
        )
        return None

    cache_set(
        "interpretive",
        cache_params,
        {
            "blocker": judgment.blocker,
            "key_risk": judgment.key_risk,
            "prose": judgment.prose,
        },
        cache_dir,
        ttl=JUDGMENT_CACHE_TTL,
    )
    return _drop_unknown_ids(judgment, prompt, context=f"{drug} x {indication}")


def _drop_unknown_ids(
    judgment: InterpretiveJudgment, prompt: str, *, context: str
) -> InterpretiveJudgment:
    """The judgment with every sentence citing a PMID or NCT id that the prompt did not contain removed."""
    pmids = set(extract_pmids(prompt))
    nct_ids = set(extract_nct_ids(prompt))

    def _clean(text: str) -> str:
        text = strip_sentences_with_unknown_pmids(text, pmids, context=context)
        return strip_sentences_with_unknown_nct_ids(text, nct_ids, context=context)

    return InterpretiveJudgment(
        blocker=_clean(judgment.blocker),
        key_risk=_clean(judgment.key_risk),
        prose=_clean(judgment.prose),
    )

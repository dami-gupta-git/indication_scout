"""LLM-judged development-stage tier for a drug x indication pair.

The development STAGE (which tier the pair sits in) is a clinical judgment the LLM makes
reliably from trial phase + status — validated in scratch/dev_stage_judgment_harness.py (18/18
cases on Sonnet, including the Phase-4-ranks-above-Phase-3 trap, completed Phase 2/Phase 3,
withdrawn/unknown status, and large mixed portfolios). It replaces the deterministic
phase-rank code, which kept mis-encoding edge cases (Phase 4 inflation, etc.).

Sent data is MINIMAL and structured: for each RELEVANT trial (relevance/contamination
filtering stays deterministic upstream), only nct_id + phase + overall_status. The judgment is
cached (per the relevant trial set) so a given pair is judged once within the TTL window.
"""

import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from indication_scout.agents._trial_formatting import _classify_stop_reason
from indication_scout.agents._trial_signals import _is_active, _normalize_status
from indication_scout.config import get_settings
from indication_scout.constants import JUDGMENT_CACHE_TTL
from indication_scout.models.model_clinical_trials import Trial
from indication_scout.services.llm import (
    parse_last_json_object,
    prompt_fingerprint,
    query_llm,
)
from indication_scout.utils.cache import cache_get, cache_set

if TYPE_CHECKING:
    from indication_scout.agents.clinical_trials.clinical_trials_output import (
        TrialSignals,
    )

logger = logging.getLogger(__name__)
_settings = get_settings()

# Authoritative development-stage tier -> english phrase. This module is the SINGLE home of
# both the tier vocabulary and its rendered phrase, so the supervisor blurb, the demotion
# footer, and the per-disease report section all state the tier identically (one source of
# truth). The active Phase 3 NCTs are appended at render time when present.
DEV_STAGE_PHRASE = {
    "phase3_terminated_for_cause": "Phase 3 terminated for cause (safety/efficacy stop)",
    "completed_phase3": "Phase 3 completed for this indication",
    "active_phase3": "Active Phase 3 development on record for this indication",
    "phase3_unknown_status": "Phase 3 on record, status unknown",
    "completed_phase2": "Phase 2 completed for this indication, no Phase 3",
    "exploratory_phase4_only": (
        "Phase 4 exploratory only (post-approval off-label study; no dedicated "
        "development program for this indication)"
    ),
    "early_phase": "Early-phase only, no completed pivotal readout",
    "withdrawn_only": "Only withdrawn trials on record (withdrawn before enrolling any patient)",
    "untested": "No relevant trials found among reviewed ClinicalTrials.gov records",
}

DEV_STAGE_TIERS = tuple(DEV_STAGE_PHRASE)


def dev_stage_phrase(sig: "TrialSignals | None") -> str | None:
    """Render the authoritative stage phrase for a TrialSignals, or None when unavailable.

    Appends the active Phase 3 NCT ids for the active_phase3 tier so the line names the
    programs it is asserting exist.
    """
    if sig is None or not getattr(sig, "dev_stage", None):
        return None
    phrase = DEV_STAGE_PHRASE.get(sig.dev_stage)
    if phrase is None:
        return None
    # A completed_phase3 tier backed ONLY by a combined Phase 2/Phase 3 trial (no completed pure
    # Phase 3) is not a standalone Phase 3 readout — label it "Phase 2/Phase 3 completed" so the
    # headline does not overstate the evidence. The tier itself is unchanged (see the Phase 2/3 rule).
    if (
        sig.dev_stage == "completed_phase3"
        and getattr(sig, "has_completed_phase3", False)
        and not getattr(sig, "has_completed_pure_phase3", False)
    ):
        return "Phase 2/Phase 3 completed for this indication (no standalone Phase 3)"
    if sig.dev_stage == "active_phase3" and sig.active_phase3_nct_ids:
        phrase = f"{phrase} ({', '.join(sig.active_phase3_nct_ids)})"
    return phrase


_STAGE_PROMPT = """You are a clinical development analyst. Given the trials below for one \
drug x indication pair, classify the development STAGE into exactly ONE tier.

Apply the clinical-trial conventions you already know. In particular:
- Phases rank Early Phase 1 < Phase 1 < Phase 1/2 < Phase 2 < Phase 2/3 < Phase 3 < Phase 4.
- BUT Phase 4 is POST-APPROVAL / off-label activity — it is NOT progression beyond Phase 3.
  A trial that is only Phase 4 (with no Phase 2 or Phase 3 on record) is exploratory, NOT a
  completed pivotal program.
- A "Phase 3/Phase 4" trial HAS a true Phase 3 arm — a completed one counts as a completed Phase 3.
- A "Phase 2/Phase 3" trial is a COMBINED designation that often resolves at the Phase 2 stage. A \
completed Phase 2/Phase 3 counts as a completed Phase 3 ONLY when there is NO active/ongoing pure \
Phase 3 (or Phase 3/Phase 4) trial. When an ACTIVE pure Phase 3 trial also exists, the program's \
real pivotal stage is still ONGOING — classify as active_phase3, not completed_phase3 (a completed \
Phase 2/3 must not read as "Phase 3 completed" while the actual Phase 3 is still recruiting).
- A Phase 3 whose status is UNKNOWN is "on record, status unknown" — not completed, not active.
- A WITHDRAWN / no-longer-available Phase 3 never produced a program.
- Recruiting / Active, not recruiting / Not yet recruiting / Enrolling by invitation / \
Suspended = an active/ongoing program.
- A trial that is only RECRUITING (not completed) does NOT count as a completed phase.

Tiers (choose ONE, highest applicable wins, in this priority order):
1. phase3_terminated_for_cause — a Phase 3-band trial was TERMINATED for a safety or \
efficacy/benefit-risk reason (a closure signal), and no completed Phase 3 exists. Operational \
stops (low enrollment, funding, sponsor decision) do NOT count here.
2. completed_phase3 — a COMPLETED pure Phase 3 (or Phase 3/Phase 4) trial exists; OR a completed \
Phase 2/Phase 3 exists AND there is NO active pure Phase 3. (When the only completed Phase-3-band \
trial is a Phase 2/Phase 3 and an active pure Phase 3 is ALSO present, use active_phase3 instead — \
see the Phase 2/Phase 3 rule above.) A completed pure Phase 3 wins even when active Phase 3 trials \
are also present.
3. active_phase3 — an ACTIVE/ongoing Phase 3-band trial exists and no qualifying completed Phase 3 \
(per tier 2).
4. phase3_unknown_status — a Phase 3-band trial on record with UNKNOWN status (not completed, \
not active, not withdrawn).
5. completed_phase2 — a completed Phase 2 (or Phase 1/Phase 2) exists, and no Phase 3 at all.
6. exploratory_phase4_only — ONLY Phase 4 trials, no Phase 2 or Phase 3.
7. early_phase — trials exist but none reach a completed Phase 2 or higher: only Phase 1 / \
Early Phase 1, or trials whose phase is "Not Applicable" / blank / observational / otherwise \
unclassifiable. ANY trial on record that does not fit a higher tier lands here — a "Not \
Applicable" or no-phase trial is still a registered trial, NOT untested.
8. untested — NO trials at all on record (the list above is empty). Never choose this tier when \
any trial is listed, regardless of its phase.

Trials:
{trials}

Respond with the JSON object and NOTHING else — no reasoning, no preamble, no explanation \
outside the object. Put any justification in the "reason" field:
{{"tier": "<one_tier>", "reason": "<one short sentence>"}}"""


def _has_completed_phase3_band(trials: list[Trial]) -> bool:
    """A COMPLETED pure Phase 3 (or Phase 3/Phase 4) trial is on record.

    Excludes the combined "Phase 2/Phase 3" designation — that resolves to completed_phase3 only
    under the active-pure-Phase-3 rule, which stays the LLM's call. This guard only fires on the
    unambiguous case: a completed trial whose phase band IS Phase 3.
    """
    for t in trials:
        phase = (t.phase or "").strip().lower()
        status = (t.overall_status or "").strip().lower()
        if status != "completed":
            continue
        if phase in ("phase 3", "phase 3/phase 4", "phase3", "phase 3/phase4"):
            return True
    return False


def _has_active_phase3_band(trials: list[Trial]) -> bool:
    """An ACTIVE/ongoing pure Phase 3 (or Phase 3/Phase 4) trial is on record.

    Active-status matching reuses _trial_signals._is_active (handles CT.gov's underscored forms
    NOT_YET_RECRUITING / ACTIVE_NOT_RECRUITING etc). Excludes the combined "Phase 2/Phase 3"
    designation (same reasoning as the completed guard). Only fires on an unambiguous active Phase 3.
    """
    for t in trials:
        if not _is_active(t):
            continue
        if (t.phase or "").strip().lower() in (
            "phase 3",
            "phase 3/phase 4",
            "phase3",
            "phase 3/phase4",
        ):
            return True
    return False


def _has_unknown_phase3_band(trials: list[Trial]) -> bool:
    """A Phase-3-band trial with genuinely UNKNOWN status is on record.

    Phase band here is the wider {Phase 2/Phase 3, Phase 3, Phase 3/Phase 4} set: an
    unknown-status Phase 2/3 legitimately supports "Phase 3 on record, status unknown".
    UNKNOWN means CT.gov's "Unknown status" — NOT terminated, withdrawn, completed, or active
    (those are KNOWN statuses and must not route into the "status unknown" tier).
    """
    for t in trials:
        if (t.overall_status or "").strip().lower() not in (
            "unknown",
            "unknown status",
        ):
            continue
        if (t.phase or "").strip().lower() in (
            "phase 2/phase 3",
            "phase2/phase3",
            "phase 2/phase3",
            "phase 3",
            "phase3",
            "phase 3/phase 4",
            "phase 3/phase4",
        ):
            return True
    return False


def _has_completed_phase2_phase3(trials: list[Trial]) -> bool:
    """A COMPLETED combined Phase 2/Phase 3 trial is on record."""
    for t in trials:
        if (t.overall_status or "").strip().lower() != "completed":
            continue
        if (t.phase or "").strip().lower() in _PHASE2_PHASE3:
            return True
    return False


def _has_completed_phase2_band(trials: list[Trial]) -> bool:
    """A COMPLETED Phase 2 (or Phase 1/Phase 2) trial is on record."""
    for t in trials:
        if (t.overall_status or "").strip().lower() != "completed":
            continue
        if (t.phase or "").strip().lower() in (
            "phase 2",
            "phase2",
            "phase 1/phase 2",
            "phase 1/phase2",
        ):
            return True
    return False


def _terminated_for_cause_supported(trials: list[Trial]) -> bool:
    """True when a Phase-3-band trial in the set was terminated for a SAFETY or EFFICACY
    reason — the only evidence that justifies the phase3_terminated_for_cause tier.

    The dev-stage judge is fed only nct_id + phase + status (no why_stopped), so it cannot
    itself know whether a TERMINATED Phase 3 was a cause-stop or an operational one (COVID,
    enrollment, funding, sponsor/withdrawal). This deterministic check — reusing the same
    keyword classifier as the _trial_signals fact — gates the tier so a reason-blind guess
    cannot brand an operational termination as a safety/efficacy closure.
    """
    for t in trials:
        if (t.overall_status or "").strip().lower() != "terminated":
            continue
        if (t.phase or "").strip().lower() not in (
            "phase 2/phase 3",
            "phase2/phase3",
            "phase 2/phase3",
            "phase 3",
            "phase3",
        ):
            continue
        if _classify_stop_reason(t.why_stopped) in ("safety", "efficacy"):
            return True
    return False


def _enforce_tier_floor(tier: str, trials: list[Trial]) -> str:
    """Deterministic floor over the LLM tier — code owns the clinical-accuracy invariants the
    prompt must not be trusted to honor at scale:

    1. relevant trials exist -> the tier can NEVER be 'untested'.
    2. a completed pure Phase-3-band trial exists -> the tier is at least 'completed_phase3'.
    3. an active pure Phase-3-band trial exists -> the tier is at least 'active_phase3'
       (unless a completed Phase 3 already raised it higher — completed outranks active).
    4. phase3_terminated_for_cause is honored ONLY when a Phase-3-band trial actually has a
       safety/efficacy why_stopped. The judge is reason-blind (it sees only phase+status), so an
       unsupported guess is demoted to the highest applicable tier from the remaining evidence
       (completed P3 -> active P3 -> completed P2/3 -> genuinely-unknown-status P3 -> completed P2 -> early).
       A completed Phase 2/3 counts as completed_phase3 only after the active-pure-Phase-3 check, the same order
       the prompt's Phase 2/Phase 3 rule gives.
       Operational/withdrawn Phase 3s do NOT route into phase3_unknown_status — "status unknown"
       must not be asserted about a trial whose status is actually known.

    Each rule only RAISES the tier toward the trial evidence; a higher LLM tier is left alone.
    Mirrors the strength-cap pattern: the prompt emits the nuanced read; code enforces the floor.
    """
    if not trials:
        return tier
    # terminated-for-cause is honored ONLY when a real safety/efficacy stop backs it; otherwise
    # the reason-blind judge guessed it, so demote to the highest tier the evidence supports.
    if tier == "phase3_terminated_for_cause":
        if _terminated_for_cause_supported(trials):
            return tier
        if _has_completed_phase3_band(trials):
            return "completed_phase3"
        if _has_active_phase3_band(trials):
            return "active_phase3"
        if _has_completed_phase2_phase3(trials):
            return "completed_phase3"
        if _has_unknown_phase3_band(trials):
            return "phase3_unknown_status"
        if _has_completed_phase2_band(trials):
            return "completed_phase2"
        return "early_phase"
    if _has_completed_phase3_band(trials):
        # completed_phase3 outranks active_phase3, so it wins when both are present.
        return "completed_phase3"
    if _has_active_phase3_band(trials):
        # Raise to active_phase3 only when the LLM tier is BELOW it (active is below completed/
        # unknown in the ladder, above completed_phase2/exploratory/early/untested).
        if tier not in ("completed_phase3", "active_phase3", "phase3_unknown_status"):
            return "active_phase3"
    if tier == "untested":
        return "early_phase"
    return tier


_PURE_PHASE3 = ("phase 3", "phase 3/phase 4", "phase3", "phase 3/phase4")
_PHASE2_PHASE3 = ("phase 2/phase 3", "phase2/phase3", "phase 2/phase3")


def _active_trials(trials: list[Trial]) -> list[Trial]:
    """Trials with an active/ongoing status (reuses _is_active for CT.gov status forms)."""
    return [t for t in trials if _is_active(t)]


def _render_active_programs(trials: list[Trial]) -> str:
    """Deterministically render the 'active programs' line — what is still MOVING — from the
    relevant trial set. NO LLM: counting and listing NCTs is mechanical, and letting the model do
    it produced miscounts (count != listed ids) and false "None active". Rules mirror the former
    prompt:
      - active PIVOTAL trials (pure Phase 3 band, else Phase 2/3) → name them with NCT ids and a
        count that equals the listed ids.
      - else if earlier-phase / post-approval trials are active or planned → "No pivotal program active;
        <N> non-pivotal active (NCT...); <M> non-pivotal not yet recruiting (NCT...)", each part only when non-empty.
      - else → "None active".
    Completed/terminated trials are never listed (only active statuses qualify).
    """
    active = _active_trials(trials)
    if not active:
        return _none_active_line(trials)

    def _ids(predicate: Callable[[Trial], bool]) -> list[str]:
        return [t.nct_id for t in active if t.nct_id and predicate(t)]

    def _phase(t: Trial) -> str:
        return (t.phase or "").strip().lower()

    # "Not yet recruiting" is counted as an active/planned program (see _is_active) but it has NOT
    # started — labeling it "active" reads as ongoing/recruiting. Split each band so the label states
    # the real status: recruiting/ongoing trials say "active", planned trials say "not yet recruiting".
    def _not_yet(t: Trial) -> bool:
        return _normalize_status(t.overall_status) == "NOT_YET_RECRUITING"

    pure3_active = _ids(lambda t: _phase(t) in _PURE_PHASE3 and not _not_yet(t))
    pure3_planned = _ids(lambda t: _phase(t) in _PURE_PHASE3 and _not_yet(t))
    p2p3_active = _ids(lambda t: _phase(t) in _PHASE2_PHASE3 and not _not_yet(t))
    p2p3_planned = _ids(lambda t: _phase(t) in _PHASE2_PHASE3 and _not_yet(t))
    pivotal = pure3_active + pure3_planned + p2p3_active + p2p3_planned
    if pivotal:
        parts = []
        if pure3_active:
            parts.append(
                f"{len(pure3_active)} Phase 3 active ({', '.join(pure3_active)})"
            )
        if pure3_planned:
            parts.append(
                f"{len(pure3_planned)} Phase 3 not yet recruiting ({', '.join(pure3_planned)})"
            )
        if p2p3_active:
            parts.append(
                f"{len(p2p3_active)} Phase 2/Phase 3 active ({', '.join(p2p3_active)})"
            )
        if p2p3_planned:
            parts.append(
                f"{len(p2p3_planned)} Phase 2/Phase 3 not yet recruiting "
                f"({', '.join(p2p3_planned)})"
            )
        return "; ".join(parts)

    # No pivotal trial active, but something earlier-phase / post-approval is moving or planned. Split like the pivotal
    # bands: a not-yet-recruiting Phase 2 read "1 non-pivotal active" and the card called it "still running" (metformin
    # x infertility, NCT06012682).
    non_pivotal_active = _ids(lambda t: not _not_yet(t))
    non_pivotal_planned = _ids(_not_yet)
    parts = []
    if non_pivotal_active:
        parts.append(
            f"{len(non_pivotal_active)} non-pivotal active "
            f"({', '.join(non_pivotal_active)})"
        )
    if non_pivotal_planned:
        parts.append(
            f"{len(non_pivotal_planned)} non-pivotal not yet recruiting "
            f"({', '.join(non_pivotal_planned)})"
        )
    if parts:
        return "No pivotal program active; " + "; ".join(parts)
    return _none_active_line(trials)


def _none_active_line(trials: list[Trial]) -> str:
    """The 'nothing active' line. An UNKNOWN-status trial is NOT confirmed inactive — asserting a
    bare 'None active' over it overstates. Surface it as status-unknown so the summary does not
    claim an inactivity we cannot confirm. (KNOWN-inactive: completed/terminated/withdrawn stay
    silent — they never appear here.)"""
    unknown = [
        t.nct_id
        for t in trials
        if t.nct_id
        and _normalize_status(t.overall_status) in ("UNKNOWN", "UNKNOWN_STATUS")
    ]
    if unknown:
        return f"None active; {len(unknown)} on record with unknown status ({', '.join(unknown)})"
    return "None active"


def _enrolling_trials(trials: list[Trial]) -> list[Trial]:
    """Trials that are not WITHDRAWN. A withdrawn trial was stopped before enrolling, so it is no evidence of stage."""
    return [t for t in trials if _normalize_status(t.overall_status) != "WITHDRAWN"]


def _format_trials(trials: list[Trial]) -> str:
    return "\n".join(
        f"- {t.nct_id}: phase={t.phase or 'unknown'}, "
        f"status={t.overall_status or 'unknown'}"
        for t in trials
    )


@dataclass(frozen=True)
class StageJudgment:
    """The LLM's isolated read of a relevant trial set: the development-stage tier plus a
    one-line 'what is still moving' summary (active programs)."""

    tier: str
    active_programs: str


def _parse_tier(text: str) -> str | None:
    """Extract the `tier` from the LLM JSON response. None on parse failure or an unknown tier
    (so the caller can fall back to the safe floor). active_programs is NOT read from the LLM —
    it is rendered deterministically in judge_dev_stage (_render_active_programs)."""
    # The model sometimes reasons in prose before emitting the object; requiring the whole
    # response to BE the object discarded a correct tier and silently floored the pair to
    # untested. Scan for the last balanced object instead.
    data = parse_last_json_object(text)
    if data is None:
        return None
    tier = data.get("tier")
    if tier not in DEV_STAGE_TIERS:
        return None
    return tier


async def judge_dev_stage(
    relevant_trials: list[Trial],
    cache_dir: Path,
    *,
    drug: str = "",
    indication: str = "",
) -> StageJudgment:
    """Return the development-stage tier + active-programs line for the RELEVANT trial set.

    `relevant_trials` must already be relevance-filtered and contamination-excluded upstream —
    only nct_id + phase + overall_status are sent to the model. The model's tier is cached per the
    fingerprint of the rendered prompt so a pair is judged once within the TTL window; the tier floor
    is applied on every call. Returns tier="untested" /
    active_programs="None active" when there are no trials. WITHDRAWN trials are left out of the judgment and the
    floor; when every relevant trial is withdrawn the tier is "withdrawn_only" and the model is not called. On a
    parse failure the raw output
    is logged and the same safe floor is returned (never fabricates a higher tier).
    """
    # active_programs is ALWAYS deterministic (counting/listing NCTs is mechanical, not judgment).
    active_programs = _render_active_programs(relevant_trials)
    floor = StageJudgment(tier="untested", active_programs="None active")
    if not relevant_trials:
        return floor
    stage_trials = _enrolling_trials(relevant_trials)
    if not stage_trials:
        return StageJudgment(tier="withdrawn_only", active_programs=active_programs)

    # Sorted so two orderings of the same trial set render the same prompt and share one cache entry.
    prompt = _STAGE_PROMPT.format(
        trials=_format_trials(sorted(stage_trials, key=lambda t: t.nct_id or ""))
    )
    # drug/indication are included for cache readability only.
    cache_params = {
        "drug": drug,
        "indication": indication,
        "prompt_fingerprint": prompt_fingerprint(_settings.llm_model, "", prompt),
    }
    cached = cache_get("dev_stage", cache_params, cache_dir)
    if isinstance(cached, dict):
        # The model's tier is cached; the tier floor and active_programs are re-applied on every call.
        tier = cached["tier"]
    else:
        response = await query_llm(prompt)
        tier = _parse_tier(response)
        if tier is not None:
            cache_set(
                "dev_stage",
                cache_params,
                {"tier": tier},
                cache_dir,
                ttl=JUDGMENT_CACHE_TTL,
            )
    if tier is None:
        # Unparseable output is a transient failure, not a judgment. Return the safe floor for
        # this run but do NOT cache it — a cached floor would persist a non-answer as fact for
        # the whole TTL (it did: metformin x heart failure read early_phase for a completed
        # Phase 2/3). Leaving it uncached means the next run re-asks.
        logger.warning(
            "judge_dev_stage: could not parse a valid tier for %s x %s; returning the safe "
            "floor UNCACHED. Response was: %s",
            drug,
            indication,
            response,
        )
        floor_tier = _enforce_tier_floor("untested", stage_trials)
        return StageJudgment(tier=floor_tier, active_programs=active_programs)

    floored_tier = _enforce_tier_floor(tier, stage_trials)
    if floored_tier != tier:
        logger.warning(
            "judge_dev_stage: floored tier %r -> %r for %s x %s (deterministic invariant)",
            tier,
            floored_tier,
            drug,
            indication,
        )

    return StageJudgment(tier=floored_tier, active_programs=active_programs)

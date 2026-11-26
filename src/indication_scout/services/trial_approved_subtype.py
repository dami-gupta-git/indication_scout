"""Check whether a trial's evidence for the candidate measures an approved indication.

The check runs per trial and candidate, with the sorted approved-indication list in the cache key.
The list is label-derived in a live run and comes from the approvals table as of the cutoff in a holdout run.
An empty list skips the model call.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

from indication_scout.config import get_settings
from indication_scout.constants import DEFAULT_CACHE_DIR
from indication_scout.models.model_clinical_trials import Trial
from indication_scout.services.llm import cached_small_llm_check, fixed_set_readers
from indication_scout.services.trial_formatting import (
    TRIAL_SUMMARY_CAP,
    format_primary_outcomes,
)

_settings = get_settings()
_PROMPTS_DIR = Path(__file__).parent.parent / "prompts"
_APPROVED_SUBTYPE_PROMPT = (_PROMPTS_DIR / "trial_approved_subtype.txt").read_text()
APPROVED_SUBTYPE_NS = "trial_approved_subtype"
_VERDICTS = {"approved_subtype", "not_approved_subtype"}
_parse_reply, _read_cache = fixed_set_readers("verdict", _VERDICTS)


async def judge_trials_approved_subtype(
    drug: str,
    disease: str,
    trials: list[Trial],
    approved_indications: list[str],
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> dict[str, bool | None]:
    """Return whether to exclude each trial as approved-use evidence for the candidate, or None for an unusable answer."""
    if not trials:
        return {}
    approved = sorted(
        {a.strip() for a in approved_indications if a.strip()}, key=str.lower
    )
    if not approved:
        return {t.nct_id: False for t in trials}
    semaphore = asyncio.Semaphore(_settings.rag_llm_concurrency)

    async def judge_one(trial: Trial) -> tuple[str, bool | None]:
        cache_params = {
            "nct": trial.nct_id,
            "drug": drug.strip().lower(),
            "disease": disease,
            "approved": approved,
            "small_llm_model": _settings.small_llm_model,
            "logic_version": "trial_approved_subtype_v5",
        }
        verdict = await cached_small_llm_check(
            namespace=APPROVED_SUBTYPE_NS,
            cache_params=cache_params,
            render_prompt=lambda: _APPROVED_SUBTYPE_PROMPT.format(
                drug=drug,
                candidate=disease,
                approved="; ".join(approved),
                nct=trial.nct_id,
                title=trial.title,
                summary=(trial.brief_summary or "")[:TRIAL_SUMMARY_CAP],
                conditions="; ".join(trial.indications) or "(none listed)",
                outcomes=format_primary_outcomes(trial),
            ),
            parse_reply=_parse_reply,
            read_cache=_read_cache,
            cache_dir=cache_dir,
            log_label=f"trial_approved_subtype: {drug} x {disease} / {trial.nct_id}",
            semaphore=semaphore,
        )
        return trial.nct_id, None if verdict is None else verdict == "approved_subtype"

    return dict(await asyncio.gather(*(judge_one(t) for t in trials)))

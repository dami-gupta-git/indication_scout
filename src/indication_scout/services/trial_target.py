"""Per-trial therapeutic-target gate — did this trial set out to TREAT the candidate disease?

The clinical-trials agent already checks the drug's ROLE per trial (studied vs comparator vs
background) and enforces it deterministically at finalize. Nothing checked the trial's TARGET: a
trial can study the right drug in patients who have the right disease and still be aimed at a
complication (cardiomyopathy in muscular dystrophy), an already-approved comorbidity (pulmonary
hypertension in lung disease), or at pharmacokinetics rather than treatment. Left to the agent's
one whole-batch relevance call, those graded as development for the candidate indication and the
verdict moved between runs.

One isolated call per trial, cached on the trial and the disease, so a trial's verdict does not
depend on which other trials shared its batch. Mirrors the per-paper gate the literature path uses.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path

from indication_scout.config import get_settings
from indication_scout.constants import DEFAULT_CACHE_DIR
from indication_scout.models.model_clinical_trials import Trial
from indication_scout.services.llm import cached_small_llm_check, fixed_set_readers
from indication_scout.services.trial_formatting import (
    TRIAL_SUMMARY_CAP,
    format_arms_inline,
    format_primary_outcomes,
)

logger = logging.getLogger(__name__)

_settings = get_settings()
_PROMPTS_DIR = Path(__file__).parent.parent / "prompts"
_TRIAL_TREATS_PROMPT = (_PROMPTS_DIR / "trial_treats_disease.txt").read_text()
_TRIAL_TREATS_VERDICTS = {"treats", "not_treats"}
_parse_reply, _read_cache = fixed_set_readers("verdict", _TRIAL_TREATS_VERDICTS)
TRIAL_TARGET_NS = "trial_treats_disease"


async def judge_trials_treat_disease(
    drug: str,
    disease: str,
    trials: list[Trial],
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> dict[str, bool | None]:
    """Return {nct_id: whether the trial set out to treat this disease with this drug}.

    Missing or invalid responses yield ``None`` and are not cached.
    """
    if not trials:
        return {}

    semaphore = asyncio.Semaphore(_settings.rag_llm_concurrency)

    async def judge_one(trial: Trial) -> tuple[str, bool | None]:
        cache_params = {
            "nct": trial.nct_id,
            "disease": disease,
            "small_llm_model": _settings.small_llm_model,
            "logic_version": "trial_treats_disease_v4",
        }
        verdict = await cached_small_llm_check(
            namespace=TRIAL_TARGET_NS,
            cache_params=cache_params,
            render_prompt=lambda: _TRIAL_TREATS_PROMPT.format(
                drug=drug,
                disease=disease,
                nct=trial.nct_id,
                title=trial.title,
                summary=(trial.brief_summary or "")[:TRIAL_SUMMARY_CAP],
                conditions="; ".join(trial.indications) or "(none listed)",
                outcomes=format_primary_outcomes(trial),
                arms=format_arms_inline(trial),
            ),
            parse_reply=_parse_reply,
            read_cache=_read_cache,
            cache_dir=cache_dir,
            log_label=f"trial_target: {drug} x {disease} / {trial.nct_id}",
            semaphore=semaphore,
        )
        if verdict is None:
            logger.warning(
                "trial_target: %s x %s / %s: excluding trial after an unusable answer",
                drug,
                disease,
                trial.nct_id,
            )
            return trial.nct_id, None
        return trial.nct_id, verdict == "treats"

    decisions = await asyncio.gather(*(judge_one(trial) for trial in trials))
    return dict(decisions)

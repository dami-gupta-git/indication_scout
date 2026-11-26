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
from pathlib import Path

from indication_scout.config import get_settings
from indication_scout.constants import DEFAULT_CACHE_DIR
from indication_scout.models.model_clinical_trials import Trial
from indication_scout.services.llm import cached_small_llm_check, fixed_set_readers

_settings = get_settings()
_PROMPTS_DIR = Path(__file__).parent.parent / "prompts"
_TRIAL_TREATS_PROMPT = (_PROMPTS_DIR / "trial_treats_disease.txt").read_text()
_TRIAL_TREATS_VERDICTS = {"treats", "not_treats"}
_parse_reply, _read_cache = fixed_set_readers("verdict", _TRIAL_TREATS_VERDICTS)
TRIAL_TARGET_NS = "trial_treats_disease"
# Longest slice of a field given to the gate. Registry summaries run to several thousand
# characters; the objective is stated at the top, and the tail is eligibility boilerplate.
_FIELD_CAP = 1500


def _format_primary_outcomes(trial: Trial) -> str:
    """Render the registry's measure, explanation, and time frame for the target gate."""
    rendered: list[str] = []
    for outcome in trial.primary_outcomes:
        parts = [
            part
            for part in (outcome.measure, outcome.description, outcome.time_frame)
            if part
        ]
        if parts:
            rendered.append(" — ".join(parts))
    return "; ".join(rendered) or "(none listed)"


def _format_arms(trial: Trial) -> str:
    """Render each registered arm with its type and assigned interventions for the target gate."""
    rendered = [
        f"{arm.label} [{arm.arm_type or 'type not reported'}]: "
        f"{', '.join(arm.intervention_names) or 'no intervention'}"
        for arm in trial.arm_groups
        if arm.label
    ]
    return "; ".join(rendered) or "(not reported)"


async def judge_trials_treat_disease(
    drug: str,
    disease: str,
    trials: list[Trial],
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> dict[str, bool]:
    """Return {nct_id: whether the trial set out to treat this disease with this drug}.

    Missing or invalid responses fail closed as ``False`` and are not cached, so a trial is dropped
    rather than counted on an answer that could not be read.
    """
    if not trials:
        return {}

    semaphore = asyncio.Semaphore(_settings.rag_llm_concurrency)

    async def judge_one(trial: Trial) -> tuple[str, bool]:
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
                summary=(trial.brief_summary or "")[:_FIELD_CAP],
                conditions="; ".join(trial.indications) or "(none listed)",
                outcomes=_format_primary_outcomes(trial),
                arms=_format_arms(trial),
            ),
            parse_reply=_parse_reply,
            read_cache=_read_cache,
            cache_dir=cache_dir,
            log_label=f"trial_target: {drug} x {disease} / {trial.nct_id}",
            semaphore=semaphore,
        )
        return trial.nct_id, verdict == "treats"

    decisions = await asyncio.gather(*(judge_one(trial) for trial in trials))
    return dict(decisions)

"""Per-trial relevance: combine four isolated, cached checks into relevant / excluded / combination-only.

Replaces the clinical-trials agent's single batch classification, whose per-trial verdicts depended on the rest of the
batch and moved between runs (PLAN_per_trial_relevance). A trial is relevant when, in this order:

0. the registry records it as an interventional study (a plain field check, no model call);
1. drug role is "studied" (services.trial_drug_role);
2. the trial set out to treat the candidate disease (services.trial_target);
3. its evidence for the candidate is distinct from approved-use evidence (services.trial_approved_subtype);
4. the drug is not given only inside a combination with no arm isolating it (services.trial_drug_isolation).

Each check runs only on trials that passed the previous ones. A trial failing 1-3 is excluded; an unusable answer from
1-3 also excludes it for this run. A trial failing 4 goes to the combination-only list; 4 keeps the trial when its two
models disagree or a call fails.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from indication_scout.constants import DEFAULT_CACHE_DIR
from indication_scout.models.model_clinical_trials import (
    Trial,
    TrialCheck,
    TrialExclusionReason,
)
from indication_scout.services.trial_approved_subtype import (
    judge_trials_approved_subtype,
)
from indication_scout.services.trial_drug_isolation import find_combination_only_trials
from indication_scout.services.trial_drug_role import judge_trial_drug_roles
from indication_scout.services.trial_target import judge_trials_treat_disease

logger = logging.getLogger(__name__)

TrialRelevanceVerdict = Literal["relevant", "excluded", "combination"]
TRIAL_DISEASE_CHECK_FAILED = "treats the disease (no usable answer)"
_ROLE_EXCLUSION: dict[str, TrialExclusionReason] = {
    "absent": "drug not given",
    "comparator": "drug only the comparator",
    "background": "drug only background treatment",
    "one_of_several": "drug only one of several options or optional",
}
_DRUG_ROLE_CHECK_FAILED = "drug role (no usable answer)"
_APPROVED_SUBTYPE_CHECK_FAILED = "approved subtype (no usable answer)"
FAILED_TRIAL_CHECKS: dict[str, TrialCheck] = {
    _DRUG_ROLE_CHECK_FAILED: "drug role",
    TRIAL_DISEASE_CHECK_FAILED: "disease treatment",
    _APPROVED_SUBTYPE_CHECK_FAILED: "approved subtype",
}


class TrialRelevance(BaseModel):
    """Per-trial verdicts and, for each excluded trial, why: a TrialExclusionReason, or a key of FAILED_TRIAL_CHECKS
    when the check gave no usable answer."""

    verdicts: dict[str, TrialRelevanceVerdict] = {}
    excluded_by: dict[str, str] = {}

    def ncts(self, verdict: TrialRelevanceVerdict) -> list[str]:
        return sorted(n for n, v in self.verdicts.items() if v == verdict)


async def classify_trials(
    drug: str,
    disease: str,
    trials: list[Trial],
    approved_indications: list[str],
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> TrialRelevance:
    """Classify each trial for this drug x disease pair. Every input trial gets exactly one verdict."""
    unique = list({t.nct_id: t for t in trials if t.nct_id}.values())
    result = TrialRelevance()

    def exclude(ncts: list[str], reason: str) -> None:
        for n in ncts:
            result.verdicts[n] = "excluded"
            result.excluded_by[n] = reason

    # A registry record that is not an interventional study (observational cohort or registry, expanded access) assigns
    # no treatment under a protocol, so it is not trial evidence for the drug. Decided from the registry's own study type,
    # before any model check. A record with no stated study type is not excluded on that basis.
    exclude(
        [t.nct_id for t in unique if t.study_type and t.study_type != "INTERVENTIONAL"],
        "not an interventional trial",
    )
    unique_interventional = [t for t in unique if t.nct_id not in result.verdicts]

    roles = await judge_trial_drug_roles(drug, unique_interventional, cache_dir)
    for role, reason in _ROLE_EXCLUSION.items():
        exclude(
            [t.nct_id for t in unique_interventional if roles.get(t.nct_id) == role],
            reason,
        )
    for t in unique_interventional:
        if roles.get(t.nct_id) is None:
            logger.warning(
                "trial_drug_role: %s x %s / %s: excluding trial after an unusable answer",
                drug,
                disease,
                t.nct_id,
            )
    exclude(
        [t.nct_id for t in unique_interventional if roles.get(t.nct_id) is None],
        _DRUG_ROLE_CHECK_FAILED,
    )
    remaining = [t for t in unique if t.nct_id not in result.verdicts]

    treats = await judge_trials_treat_disease(drug, disease, remaining, cache_dir)
    exclude(
        [t.nct_id for t in remaining if treats.get(t.nct_id) is False],
        "does not test the drug as a treatment for this disease",
    )
    exclude(
        [t.nct_id for t in remaining if treats.get(t.nct_id) is None],
        TRIAL_DISEASE_CHECK_FAILED,
    )
    remaining = [t for t in remaining if t.nct_id not in result.verdicts]

    subtype = await judge_trials_approved_subtype(
        drug, disease, remaining, approved_indications, cache_dir
    )
    exclude(
        [t.nct_id for t in remaining if subtype.get(t.nct_id) is True],
        "studies an approved use",
    )
    exclude(
        [t.nct_id for t in remaining if subtype.get(t.nct_id) is None],
        _APPROVED_SUBTYPE_CHECK_FAILED,
    )
    for t in remaining:
        if subtype.get(t.nct_id) is None:
            logger.warning(
                "trial_approved_subtype: %s x %s / %s: excluding trial after an unusable answer",
                drug,
                disease,
                t.nct_id,
            )
    remaining = [t for t in remaining if t.nct_id not in result.verdicts]

    combination = await find_combination_only_trials(drug, remaining, cache_dir)
    for t in remaining:
        result.verdicts[t.nct_id] = (
            "combination" if t.nct_id in combination else "relevant"
        )

    logger.info(
        "trial_relevance: %s x %s — %d relevant, %d excluded, %d combination-only",
        drug,
        disease,
        len(result.ncts("relevant")),
        len(result.ncts("excluded")),
        len(result.ncts("combination")),
    )
    return result

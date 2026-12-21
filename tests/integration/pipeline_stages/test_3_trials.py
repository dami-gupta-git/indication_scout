"""Stage 3 — clinical trials: the trials agent for semaglutide × type 1 diabetes, with the candidate step's FDA verdict,
first-approval year and registry alias the supervisor hands it.

Hits real ClinicalTrials.gov, openFDA, ChEMBL and Anthropic.
"""

from indication_scout.agents.clinical_trials.clinical_trials_agent import (
    build_clinical_trials_agent,
    run_clinical_trials_agent,
)
from indication_scout.services.approval_check import get_fda_approved_disease_mapping
from indication_scout.services.clinical_trials_summary import write_trial_summary

from .conftest import DISEASE, DRUG

# Relevant in every gold run (spec required_ncts_surfaced).
_REQUIRED_RELEVANT = {"NCT06057077"}
# The two active Phase 3 programmes in the gold report (its "watch" list).
_ACTIVE_PHASE3 = {"NCT06894784", "NCT06387199"}


async def test_semaglutide_t1dm_trials(llm, intake, test_cache_dir):
    mapping = await get_fda_approved_disease_mapping(
        drug_name=DRUG,
        candidate_diseases=[DISEASE],
        approved_indications=intake.approved_indications,
        cache_dir=test_cache_dir,
    )
    assert (
        mapping[DISEASE] == "none"
    ), "type 1 diabetes is not an approved semaglutide use"

    agent = build_clinical_trials_agent(
        llm,
        assigned_indication=DISEASE,
        cache_dir=test_cache_dir,
        approval_label=mapping[DISEASE],
    )
    registry_drug = intake.aliases[0] if intake.aliases else DRUG
    output = await run_clinical_trials_agent(
        agent,
        registry_drug,
        DISEASE,
        first_approval=intake.first_approval,
        approved_indications=intake.approved_indications,
        cache_dir=test_cache_dir,
    )
    # The agent no longer writes the trial summary; no literature run here, so it carries no reported results.
    await write_trial_summary(
        output,
        None,
        drug=registry_drug,
        indication=DISEASE,
        first_approval=intake.first_approval,
        cache_dir=test_cache_dir,
    )

    relevant = set(output.relevant_nct_ids)
    contaminated = set(output.contaminated_nct_ids)
    combination = set(output.combination_nct_ids)

    # Each trial gets exactly one verdict.
    assert not (relevant & contaminated)
    assert not (relevant & combination)
    assert not (contaminated & combination)

    assert _REQUIRED_RELEVANT <= relevant, f"missing: {_REQUIRED_RELEVANT - relevant}"
    assert _ACTIVE_PHASE3 <= relevant, f"missing: {_ACTIVE_PHASE3 - relevant}"

    signals = output.signals
    assert signals.dev_stage == "active_phase3"
    assert signals.has_active_phase3 is True
    assert _ACTIVE_PHASE3 <= set(signals.active_phase3_nct_ids)
    assert signals.phase3_terminated_for_cause is False
    assert output.closure == "live"

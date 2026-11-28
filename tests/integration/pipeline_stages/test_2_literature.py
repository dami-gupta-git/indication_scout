"""Stage 2 — literature: the literature agent for semaglutide × type 1 diabetes, with the drug-level inputs the
supervisor hands it (approved indications, drug profile).

Hits real PubMed, Open Targets, ChEMBL, openFDA and Anthropic. Uses the test database (scout_test).
"""

from indication_scout.agents.literature.literature_agent import (
    build_literature_agent,
    run_literature_agent,
)
from indication_scout.services.drug_safety import DrugSafetyService
from indication_scout.services.retrieval import RetrievalService

from .conftest import DISEASE, DRUG

# Cited in every gold run (spec required_pmids_cited for type 1 diabetes mellitus).
_REQUIRED_CITED = {"39794615", "40550013"}


async def test_semaglutide_t1dm_literature(
    llm, intake, db_session_truncating, test_cache_dir
):
    svc = RetrievalService(test_cache_dir)
    drug_profile = await svc.build_drug_profile(intake.chembl_id)
    agent = build_literature_agent(
        llm,
        svc,
        db_session_truncating,
        safety_svc=DrugSafetyService(test_cache_dir),
        approved_indications=intake.approved_indications,
        drug_profile=drug_profile,
    )

    output = await run_literature_agent(agent, DRUG, DISEASE)
    summary = output.evidence_summary

    # Gold: strong / supports / drug-specific, from RCTs. Strength may grade one step down between runs.
    assert summary.evidence_basis == "drug_specific"
    assert summary.direction == "supports"
    assert summary.strength in {"strong", "moderate"}
    assert summary.is_observational is False
    assert summary.is_animal_only is False

    cited = (
        set(summary.supporting_pmids)
        | set(summary.contradicting_pmids)
        | set(summary.neutral_pmids)
    )
    assert _REQUIRED_CITED <= cited, f"missing anchors: {_REQUIRED_CITED - cited}"
    # Grounding: every cited paper was retrieved in this run.
    assert cited <= set(
        output.pmids
    ), f"cited but never retrieved: {cited - set(output.pmids)}"

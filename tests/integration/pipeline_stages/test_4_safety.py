"""Stage 4 — safety: the drug-wide safety assessment for semaglutide, as the literature tools build it.

Hits real PubMed, Europe PMC, Open Targets, ChEMBL, openFDA and Anthropic.
"""

from indication_scout.services.drug_safety import DrugSafetyService
from indication_scout.services.retrieval import RetrievalService

from .conftest import DISEASE


async def test_semaglutide_safety(intake, test_cache_dir):
    svc = RetrievalService(test_cache_dir)
    safety_svc = DrugSafetyService(test_cache_dir)
    profile = await svc.build_drug_profile(intake.chembl_id)
    abstracts = await safety_svc.safety_search(intake.chembl_id, disease=DISEASE)

    result = await safety_svc.summarize_safety(
        intake.chembl_id, DISEASE, profile, abstracts.combined
    )

    # Semaglutide carries a boxed warning for thyroid C-cell tumours; production derives the severity from the label.
    assert result.label_data_available is True
    assert result.safety_severity == "black_box"
    assert "thyroid" in result.regulatory_summary.lower()
    assert result.safety_summary.strip() != ""
    # Grounding: every cited safety paper came from the pool handed in.
    pool = {a.pmid for a in abstracts.combined}
    assert (
        set(result.safety_pmids) <= pool
    ), f"not in pool: {set(result.safety_pmids) - pool}"

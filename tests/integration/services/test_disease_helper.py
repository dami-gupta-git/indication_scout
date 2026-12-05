"""Integration tests for services/disease_normalizer."""

import logging
from unittest.mock import AsyncMock, patch

import pytest

from indication_scout.markers import no_review
from indication_scout.services.disease_helper import (
    BROADENING_BLOCKLIST,
    llm_normalize_disease_batch,
    merge_duplicate_diseases,
    normalize_batch,
    normalize_for_pubmed,
    resolve_mesh_id,
)

logger = logging.getLogger(__name__)


async def test_resolve_mesh_id_covid_picks_disease_not_testing():
    """B1 regression: bare "covid-19" free-text-matched sub-concepts and resolved to
    "COVID-19 Testing" (D000086742), causing silent false-zero trial counts. The
    "[MeSH Terms]" qualifier must return the disease descriptor "COVID-19" (D000086382).
    """
    result = await resolve_mesh_id("covid-19")
    assert result == ("D000086382", "COVID-19", "label")


@pytest.mark.parametrize(
    "disease, expected_id",
    [
        ("hypertension", "D006973"),
        ("raynaud disease", "D011928"),
        ("obesity", "D009765"),
    ],
)
async def test_resolve_mesh_id_known_diseases_unchanged(disease, expected_id):
    """The [MeSH Terms] qualifier must not regress diseases that already resolved right."""
    result = await resolve_mesh_id(disease)
    assert result is not None
    assert result[0] == expected_id


@no_review
# Exclude from testing rules, TODO delete
async def test_single_disease_normalizer():
    disease = "hepatocellular carcinoma"
    drug = ""
    result = await normalize_for_pubmed(disease, drug)
    assert result


@no_review
# Exclude from testing rules, TODO delete
async def test_single_drug_disease_normalizer():
    disease = "colorectal neoplasm"
    drug = "metformin"
    result = await normalize_for_pubmed(disease, drug)
    assert result


async def test_normalize_returns_multiple_terms():
    # "atopic eczema" should normalize to two terms joined by OR (e.g. "eczema OR dermatitis")
    result = await normalize_for_pubmed("atopic eczema", None)
    terms = [t.strip().lower() for t in result.split("OR")]
    assert len(terms) == 2
    assert terms[0] == "eczema"
    assert terms[1] == "dermatitis"


@pytest.mark.parametrize(
    "raw_term",
    [
        "neoplasm",
        "cancer",
        "malignancy",
    ],
)
async def test_blocklist_terms_return_raw_term(raw_term):
    """Bare blocklisted terms should be returned unchanged (not further generalized)."""
    result = await normalize_for_pubmed(raw_term, drug_name=None)
    result_terms = {t.strip().lower() for t in result.split("OR")}
    assert raw_term.lower() in result_terms


async def test_organ_specificity_not_lost_for_cancer_terms():
    """Organ-specific cancer terms must retain organ context, not collapse to bare 'cancer'."""
    result = await normalize_for_pubmed("non-small cell lung carcinoma", drug_name=None)
    terms = [t.strip().lower() for t in result.split("OR")]
    assert any("lung" in t for t in terms)


@pytest.mark.parametrize(
    "disease, drug, required_keyword",
    [
        ("atopic dermatitis", "baricitinib", "dermatitis"),
        ("obesity", "bupropion", "obesity"),
        ("narcolepsy-cataplexy syndrome", "modafinil", "narcolepsy"),
        ("diabetic nephropathy", "sildenafil", "nephropathy"),
        ("myelofibrosis", "baricitinib", "myelofibrosis"),
    ],
)
async def test_multiple_drug_disease_normalizer(disease, drug, required_keyword):
    """normalize_for_pubmed with a drug name returns a non-empty, specific result."""
    result = await normalize_for_pubmed(disease, drug_name=drug)
    assert result, f"Expected a non-empty result for {drug} + {disease}"
    result_terms = {t.strip().lower() for t in result.split("OR")}
    assert not (
        result_terms <= BROADENING_BLOCKLIST
    ), f"Result '{result}' collapsed to over-generic terms for {drug} + {disease}"
    assert any(
        required_keyword in t for t in result_terms
    ), f"Expected '{required_keyword}' in result terms {result_terms} for {drug} + {disease}"


# None of these diseases appears in merge_diseases.txt, so the cases test the model's judgment, not recall of the
# prompt's examples. Expected outcomes were observed on the merge model with short lists (2026-12-04).
@pytest.mark.parametrize(
    "d1, d3, d4",
    [
        # Same condition under two names: merged.
        (
            {
                "multiple myeloma",
                "plasma cell myeloma",
                "cervical cancer",
                "cervical carcinoma",
                "vitiligo",
            },
            {
                frozenset({"multiple myeloma", "plasma cell myeloma"}),
                frozenset({"cervical cancer", "cervical carcinoma"}),
            },
            set(),
        ),
        # A parent and its subtype stay apart.
        (
            {"myelofibrosis", "primary myelofibrosis"},
            set(),
            {"myelofibrosis", "primary myelofibrosis"},
        ),
        (
            {"hodgkins lymphoma", "classic hodgkin lymphoma"},
            set(),
            {"hodgkins lymphoma", "classic hodgkin lymphoma"},
        ),
        # Sibling subtypes and their parent all stay apart.
        (
            {"glioma", "malignant glioma", "low grade glioma"},
            set(),
            {"glioma", "malignant glioma", "low grade glioma"},
        ),
        # Broad-and-narrow pairs the merge wrongly joined on bupropion's competitor list (2026-12-04) stay apart.
        # Cognitive impairment and cognitive disorder are one disease; memory impairment is a narrower kind.
        (
            {"cognitive impairment", "memory impairment", "cognitive disorder"},
            {frozenset({"cognitive impairment", "cognitive disorder"})},
            {"cognitive impairment", "memory impairment"},
        ),
        (
            {"back pain", "low back pain"},
            set(),
            {"back pain", "low back pain"},
        ),
        (
            {"osteoarthritis", "osteoarthritis, knee"},
            set(),
            {"osteoarthritis", "osteoarthritis, knee"},
        ),
        (
            {
                "attention deficit-hyperactivity disorder",
                "attention deficit hyperactivity disorder, inattentive type",
            },
            set(),
            {
                "attention deficit-hyperactivity disorder",
                "attention deficit hyperactivity disorder, inattentive type",
            },
        ),
        # A longer mixed list, as in a real run: true duplicates merge, broad-and-narrow pairs and unrelated diseases
        # stay apart. d4 holds one name from each expected merge plus every other name.
        (
            {
                "cognitive impairment",
                "cognitive disorder",
                "memory impairment",
                "hypertension",
                "high blood pressure",
                "chronic obstructive pulmonary disease",
                "copd",
                "back pain",
                "low back pain",
                "osteoarthritis",
                "osteoarthritis, knee",
                "attention deficit-hyperactivity disorder",
                "attention deficit hyperactivity disorder, inattentive type",
                "migraine",
                "migraine with aura",
                "psoriasis",
                "plaque psoriasis",
                "gout",
                "asthma",
                "schizophrenia",
            },
            {
                frozenset({"cognitive impairment", "cognitive disorder"}),
                frozenset({"hypertension", "high blood pressure"}),
                frozenset({"chronic obstructive pulmonary disease", "copd"}),
            },
            {
                "cognitive impairment",
                "memory impairment",
                "hypertension",
                "chronic obstructive pulmonary disease",
                "back pain",
                "low back pain",
                "osteoarthritis",
                "osteoarthritis, knee",
                "attention deficit-hyperactivity disorder",
                "attention deficit hyperactivity disorder, inattentive type",
                "migraine",
                "migraine with aura",
                "psoriasis",
                "plaque psoriasis",
                "gout",
                "asthma",
                "schizophrenia",
            },
        ),
    ],
)
async def test_merge_duplicate_diseases(d1, d3, d4):
    # d1: input diseases, d3: expected merge groups (each a frozenset, so the kept name and order don't matter),
    # d4: diseases that must each stay in their own group (never merged together).
    groups = await merge_duplicate_diseases(list(d1))

    actual_groups = {frozenset(group) for group in groups}

    for group in d3:
        assert any(
            group <= merged for merged in actual_groups
        ), f"Expected {set(group)} to be merged, got: {groups}"

    # No two diseases in d4 may share a merge group (they are clinically distinct).
    for merged in actual_groups:
        shared = d4 & merged
        assert len(shared) <= 1, (
            f"Expected {sorted(d4)} to stay separate, but {sorted(shared)} were "
            f"merged together, got: {groups}"
        )


async def test_llm_normalize_disease_batch_returns_correct_forms(tmp_path):
    """llm_normalize_disease_batch returns correct normalised forms for known disease terms.

    Uses a tmp_path cache so this test is isolated from production cache state.

    Asserts the properties the prompt specifies rather than one observed string: the subtype
    qualifier is dropped (the prompt removes subtypes, and a broader PubMed term is intended —
    relevance is filtered downstream), the organ/disease word is kept, and no broader disease class
    is substituted. Pinning the exact phrasing failed on a rewording that still obeyed every rule.
    """
    with patch("indication_scout.services.disease_helper.DEFAULT_CACHE_DIR", tmp_path):
        result = await llm_normalize_disease_batch(
            ["type 2 diabetes mellitus", "narcolepsy-cataplexy syndrome"]
        )

    assert set(result.keys()) == {
        "type 2 diabetes mellitus",
        "narcolepsy-cataplexy syndrome",
    }
    diabetes = result["type 2 diabetes mellitus"].lower()
    assert "diabetes" in diabetes
    assert "type 2" not in diabetes and "type ii" not in diabetes

    narcolepsy = result["narcolepsy-cataplexy syndrome"].lower()
    assert "narcolepsy" in narcolepsy
    assert "cataplexy" not in narcolepsy


async def test_llm_normalize_disease_batch_second_call_uses_cache(tmp_path):
    """Second call for the same terms returns from cache with no LLM call."""
    with patch("indication_scout.services.disease_helper.DEFAULT_CACHE_DIR", tmp_path):
        # Prime the cache
        await llm_normalize_disease_batch(
            ["type 2 diabetes mellitus", "narcolepsy-cataplexy syndrome"]
        )

        # Second call — LLM must not be invoked
        with patch(
            "indication_scout.services.disease_helper.query_small_llm",
            new=AsyncMock(side_effect=AssertionError("LLM called on second request")),
        ):
            result = await llm_normalize_disease_batch(
                ["type 2 diabetes mellitus", "narcolepsy-cataplexy syndrome"]
            )

    assert set(result.keys()) == {
        "type 2 diabetes mellitus",
        "narcolepsy-cataplexy syndrome",
    }


async def test_normalize_batch_returns_pubmed_friendly_term(test_cache_dir):
    """normalize_batch returns a PubMed-friendly term for a known disease.

    Uses metformin + type 2 diabetes — a well-studied pair with thousands of
    PubMed results — to confirm the normalised term yields at least MIN_RESULTS hits.
    """
    from indication_scout.services.disease_helper import MIN_RESULTS, pubmed_count

    result = await normalize_batch(["type 2 diabetes mellitus"], drug_name="metformin")

    assert "type 2 diabetes mellitus" in result
    normalized = result["type 2 diabetes mellitus"]
    assert normalized  # non-empty

    count = await pubmed_count(f"metformin AND ({normalized})")
    assert count >= MIN_RESULTS


# ── resolve_mesh_id integration tests ───────────────────────────────────────


@pytest.mark.parametrize(
    "indication, expected_mesh_id, expected_preferred_term",
    [
        ("hypertension", "D006973", "Hypertension"),
        ("type 2 diabetes", "D003924", "Diabetes Mellitus, Type 2"),
        ("asthma", "D001249", "Asthma"),
        ("parkinson disease", "D010300", "Parkinson Disease"),
        ("rheumatoid arthritis", "D001172", "Arthritis, Rheumatoid"),
        ("alzheimer disease", "D000544", "Alzheimer Disease"),
        ("breast neoplasms", "D001943", "Breast Neoplasms"),
        ("multiple sclerosis", "D009103", "Multiple Sclerosis"),
        ("psoriasis", "D011565", "Psoriasis"),
        ("epilepsy", "D004827", "Epilepsy"),
    ],
)
async def test_resolve_mesh_id_real_ncbi(
    indication, expected_mesh_id, expected_preferred_term
):
    """Real NCBI esearch+esummary resolves common indications to (D-number, preferred term) on the label route."""
    result = await resolve_mesh_id(indication)
    assert result == (expected_mesh_id, expected_preferred_term, "label")


@pytest.mark.parametrize(
    "indication, expected_mesh_id, expected_preferred_term",
    [
        # "skin melanoma" is not itself a MeSH heading; NCBI ATM translates it
        # to "cutaneous malignant melanoma"[MeSH Terms] (D000096142).
        ("skin melanoma", "D000096142", "Cutaneous Malignant Melanoma"),
        ("high blood pressure", "D006973", "Hypertension"),
        ("heart attack", "D009203", "Myocardial Infarction"),
        ("stroke", "D020521", "Stroke"),
        ("lou gehrig disease", "D000690", "Amyotrophic Lateral Sclerosis"),
    ],
)
async def test_resolve_mesh_id_atm_fallback(
    tmp_path, indication, expected_mesh_id, expected_preferred_term
):
    """Descriptive phrases with no exact MeSH heading resolve via NCBI ATM fallback."""
    with patch("indication_scout.services.disease_helper.DEFAULT_CACHE_DIR", tmp_path):
        result = await resolve_mesh_id(indication)
    assert result == (expected_mesh_id, expected_preferred_term, "label")


@pytest.mark.parametrize(
    "indication, expected",
    [
        # No MeSH entry and no canonical mapping; resolves through the exact Open Targets synonym
        # "Amphetamine-Related Disorders" (design_mesh_fallback.md).
        (
            "methamphetamine dependence",
            ("D019969", "Amphetamine-Related Disorders", "ot_synonym"),
        ),
        # Resolves through the exact synonym "disorder of lipid metabolism".
        (
            "inherited lipid metabolism disorder",
            ("D052439", "Lipid Metabolism Disorders", "ot_synonym"),
        ),
        # Open Targets EFO_1001461 has no exact synonyms and MeSH has no descriptor for the concept.
        ("endothelial dysfunction", None),
        # Measurement trait: not resolved through its synonyms.
        ("multiple sclerosis symptom measurement", None),
        ("bipolar disorder", ("D001714", "Bipolar Disorder", "label")),
    ],
)
async def test_resolve_mesh_id_open_targets_synonym_route(
    tmp_path, indication, expected
):
    """Live NCBI and Open Targets: the exact-synonym route recovers labels with no MeSH entry, and skips
    measurement traits."""
    with patch("indication_scout.services.disease_helper.DEFAULT_CACHE_DIR", tmp_path):
        result = await resolve_mesh_id(indication)
    assert result == expected

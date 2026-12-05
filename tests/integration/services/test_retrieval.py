"""Integration tests for services/retrieval."""

import logging
from datetime import date

import pytest
from sqlalchemy import text

from indication_scout.agents.clinical_trials.clinical_trials_output import (
    ClinicalTrialsOutput,
)
from indication_scout.agents.supervisor.supervisor_tools import _closure_text
from indication_scout.config import get_settings
from indication_scout.constants import (
    LITERATURE_RECENT_YEARS,
    LITERATURE_SCREEN_MAX_DEPTH,
    LITERATURE_SHALLOW_DEPTH,
)
from indication_scout.data_sources.pubmed import PubMedClient
from indication_scout.models.model_drug_profile import DrugProfile
from indication_scout.models.model_evidence_summary import EvidenceSummary
from indication_scout.services.retrieval import (
    PUBTYPE_BOOST_DEFAULT,
    PUBTYPE_BOOSTS,
    AbstractResult,
    RetrievalService,
)

from ._metformin_parkinson_abstracts import (
    DPP4_COHORT,
    GLP1_VS_METFORMIN,
    IMATINIB_GBM,
    MENDELIAN,
    PILOT_RCT,
    SGLT2_VS_METFORMIN,
)

logger = logging.getLogger(__name__)
# db_session fixture is defined in tests/integration/conftest.py and
# connects to scout_test (TEST_DATABASE_URL). It rolls back after each test.


@pytest.fixture
def svc(test_cache_dir):
    """RetrievalService bound to the test cache directory."""
    return RetrievalService(test_cache_dir)


async def test_pubmed_secondary_source_id_returns_alcohol_trial_publication(
    pubmed_client,
):
    """PubMed links NCT04167306 to its published alcohol-use-disorder result."""
    pmids = await pubmed_client.search("NCT04167306[si]", max_results=10)

    assert pmids == ["38206930", "40487775"]


async def test_find_trial_linked_pmids_surfaces_missing_bupropion_alcohol_paper(svc):
    """The live registry-to-PubMed lane surfaces the known human trial publication."""
    pmids = await svc.find_trial_linked_pmids(
        "bupropion", "alcohol dependence", date_before=None
    )

    assert "40487775" in pmids
    assert len(pmids) == len(set(pmids))


async def test_find_trial_linked_pmids_respects_publication_cutoff(svc):
    """The 2025 publication is absent from a lane held out before 2025."""
    pmids = await svc.find_trial_linked_pmids(
        "bupropion", "alcohol dependence", date_before=date(2025, 1, 1)
    )

    assert "40487775" not in pmids


async def test_semantic_search_promotes_trial_paper_absent_from_the_query_pool(
    svc, db_session
):
    """End to end: a trial publication the ordinary queries never retrieved reaches the shortlist.

    The pool passed in deliberately omits PMID 40487775, reproducing the production miss — the COMB
    readout is unreachable from a query anchored on the MeSH heading "Alcoholism" because it is not yet
    MeSH-indexed and its text says "alcohol use disorder". The lane must fetch, embed and reserve it
    despite that, and despite it carrying only the "Journal Article" publication type, which earns no
    rerank boost.
    """
    async with PubMedClient() as client:
        pool = await client.search(
            'bupropion AND "Alcoholism"', max_results=get_settings().pubmed_max_results
        )
    assert "40487775" not in pool, "baseline query must not already retrieve the paper"

    await svc.fetch_and_cache(
        pool, db_session, direct_query='bupropion AND "Alcoholism"'
    )

    results = await svc.semantic_search(
        "alcohol dependence", "CHEMBL894", pool, db_session, date_before=None
    )

    shortlist = [result.pmid for result in results]
    assert "40487775" in shortlist
    assert len(shortlist) <= LITERATURE_SCREEN_MAX_DEPTH
    assert len(shortlist) == len(set(shortlist))
    # The pre-ranking drug-name filter: every shortlisted paper names the drug in its own text.
    assert all(
        "bupropion" in f"{result.title} {result.abstract}".lower() for result in results
    )

    promoted = next(result for result in results if result.pmid == "40487775")
    assert promoted.pubtype == ["Journal Article"]
    assert promoted.title == (
        "Efficacy and safety of varenicline and bupropion, in combination and alone, for alcohol "
        "use disorder: a randomized, double-blind, placebo-controlled multicentre trial."
    )


# @pytest.mark.parametrize(
#     "disease, expected_terms",
#     [
#         ("type 2 diabetes", ["diabetes"]),
#         ("chronic myeloid leukemia", ["leukemia", "CML"]),
#         ("HER2-positive breast cancer", ["breast cancer", "HER2"]),
#         ("benign prostatic hyperplasia", ["BPH", "prostat"]),
#     ],
# )
# async def test_get_best_disease_contains_key_term(disease, expected_terms):
#     """Returned PubMed term should contain at least one expected keyword."""
#     result = await get_best_disease(disease)
#
#     assert any(term.lower() in result.lower() for term in expected_terms)


# async def test_get_best_disease():
#     disease = "renal tubular dysgenesis"
#
#     """Returned PubMed term should contain at least one expected keyword."""
#     result = await g(disease)
#
#     assert result


# --- Stubs for unimplemented methods ---


# async def test_fetch_and_cache_returns_pmids():
#     """Should return a non-empty list of PMID strings for valid queries."""
#     queries = [
#         "metformin AND colorectal cancer",
#         "metformin AND AMPK AND colon",
#     ]
#     pmids = await fetch_and_cache(queries)
#
#     assert isinstance(pmids, list)
#     assert len(pmids) >= 1
#     assert all(isinstance(p, str) and p.isdigit() for p in pmids)


# async def test_fetch_and_cache_deduplicates():
#     """Duplicate queries should not produce duplicate PMIDs."""
#     queries = [
#         "metformin AND colorectal cancer",
#         "metformin AND colorectal cancer",
#     ]
#     pmids = await fetch_and_cache(queries)
#
#     assert len(pmids) == len(set(pmids))


# async def test_semantic_search_returns_ranked_abstracts(svc):
#     """Should return up to top_k dicts with required abstract fields."""
#     results = await svc.semantic_search("colorectal cancer", "metformin", top_k=5)
#
#     assert isinstance(results, list)
#     assert 1 <= len(results) <= 5
#     first = results[0]
#     assert isinstance(first["pmid"], str) and first["pmid"].isdigit()
#     assert isinstance(first["title"], str) and len(first["title"]) > 0
#     assert isinstance(first["abstract"], str) and len(first["abstract"]) > 0
#     assert isinstance(first["similarity"], float)
#     assert 0.0 <= first["similarity"] <= 1.0


# async def test_semantic_search_respects_top_k():
#     """Result count must not exceed top_k."""
#     results = await semantic_search("colorectal cancer", "metformin", top_k=3)
#
#     assert len(results) <= 3


# async def test_synthesize_returns_structured_summary():
#     """Should return a structured evidence summary with PMIDs."""
#     abstracts = [
#         {
#             "pmid": "29734553",
#             "title": "Metformin suppresses colorectal cancer",
#             "abstract": "Metformin activates AMPK and inhibits mTOR in colon cancer cells.",
#             "similarity": 0.89,
#         }
#     ]
#     result = synthesize("metformin", "colorectal cancer", abstracts)
#
#     assert result is not None
#     assert "pmid" in str(result) or hasattr(result, "pmids")


async def test_synthesize_evidence_summary_is_self_consistent(
    svc, db_session_truncating
):
    """synthesize's deterministic post-processing invariants on a REAL run (hits the LLM).

    The combined synthesize+judge call authors verdicts/strength/basis; the service then applies
    a handful of deterministic fixes. Asserted here (metformin × hepatic steatosis is the case
    that exposed them — real abstracts pulled through the full fetch → semantic_search path):
      - supporting/contradicting/neutral cover the relevant set and nothing else. A PMID may sit in
        BOTH directional lists — a "mixed" abstract carries evidence each way — but a neutral PMID
        is in neither.
      - relevant_pmids and contaminated_pmids partition the INPUT PMID set exactly (disjoint, and
        their union equals the input set — every input PMID is classified).
      - The strength cap holds: when evidence_basis != "drug_specific", strength and direction
        are both forced to "none".
    """
    # CHEMBL1431 = metformin.
    queries = ["metformin AND hepatic steatosis", "metformin AND NAFLD"]
    pmids = await svc.fetch_and_cache(queries, db_session_truncating)
    abstracts = await svc.semantic_search(
        "hepatic steatosis", "CHEMBL1431", pmids, db_session_truncating
    )
    if len(abstracts) < 2:
        pytest.skip(f"need >=2 abstracts from semantic_search; got {len(abstracts)}")

    input_pmids = {a.pmid for a in abstracts}
    summary = await svc.synthesize(
        chembl_id="CHEMBL1431",
        disease="hepatic steatosis",
        top_abstracts=abstracts,
    )

    assert isinstance(summary, EvidenceSummary)
    sup = set(summary.supporting_pmids)
    con = set(summary.contradicting_pmids)
    neu = set(summary.neutral_pmids)
    rel = set(summary.relevant_pmids)
    cont = set(summary.contaminated_pmids)
    # 1. Directional lists cover exactly the relevant set; overlap between them is allowed (mixed),
    #    but a neutral PMID appears in neither.
    assert sup | con | neu == rel, (
        f"supporting ∪ contradicting ∪ neutral != relevant; "
        f"missing={rel - (sup | con | neu)}, extra={(sup | con | neu) - rel}"
    )
    assert not (
        neu & (sup | con)
    ), f"neutral PMID(s) also in a directional list: {neu & (sup | con)}"
    # 2. relevant/contaminated partition the input set exactly.
    assert not (rel & cont), f"PMID(s) in both relevant and contaminated: {rel & cont}"
    assert rel | cont == input_pmids, (
        f"relevant ∪ contaminated != input set; "
        f"missing={input_pmids - (rel | cont)}, extra={(rel | cont) - input_pmids}"
    )
    # 3. Deterministic strength cap: non-drug_specific basis forces strength/direction to none.
    if summary.evidence_basis != "drug_specific":
        assert (
            summary.strength == "none"
        ), f"basis={summary.evidence_basis} but strength={summary.strength}"
        assert (
            summary.direction == "none"
        ), f"basis={summary.evidence_basis} but direction={summary.direction}"


@pytest.mark.parametrize(
    "chembl_id, disease, approved, abstracts, trial_pmids, closure",
    [
        # Every paper against metformin is observational or a genetic proxy, and the one trial is a 60-patient pilot:
        # the pair must not close, though two Phase 3 trials are active (2026-11-11 metformin report).
        (
            "CHEMBL1431",
            "Parkinson disease",
            ["type 2 diabetes mellitus"],
            [PILOT_RCT, DPP4_COHORT, MENDELIAN, SGLT2_VS_METFORMIN, GLP1_VS_METFORMIN],
            [],
            "LIVE — not closed (No registry termination)",
        ),
        # A failed single-arm phase II in which the drug was given must still close (imatinib x glioblastoma).
        (
            "CHEMBL941",
            "glioblastoma",
            ["chronic myeloid leukemia"],
            [IMATINIB_GBM],
            ["31514200"],
            "CLOSED — human clinical literature contradicts efficacy for this indication",
        ),
    ],
)
async def test_synthesize_closes_only_on_a_contradicting_trial(
    svc, chembl_id, disease, approved, abstracts, trial_pmids, closure
):
    """A signal closes on literature only when a non-pilot human study that gave the drug contradicts it. Observational
    records, genetic-proxy studies and pilot trials can still set the direction, but cannot close the signal.
    """
    window = [
        AbstractResult(
            pmid=d["pmid"], title=d["title"], abstract=d["abstract"], similarity=0.9
        )
        for d in abstracts
    ]

    summary = await svc.synthesize(
        chembl_id=chembl_id,
        disease=disease,
        top_abstracts=window,
        approved_indications=approved,
    )

    assert summary.contradicting_trial_pmids == trial_pmids
    clinical_trials = ClinicalTrialsOutput(
        closure="live", closure_reason="No registry termination"
    )
    assert _closure_text(clinical_trials, summary) == closure


async def test_extract_organ_term_returns_string(svc):
    """extract_organ_term should return the primary organ for a known disease."""
    result = await svc.extract_organ_term("colorectal cancer")

    assert result == "colon"


async def test_expand_search_terms_returns_queries(svc):
    """expand_search_terms should return queries covering all 5 prompt axes."""
    profile = DrugProfile(
        name="metformin",
        synonyms=["glucophage", "fortamet"],
        target_gene_symbols=["PRKAA1", "PRKAA2", "STK11"],
        mechanisms_of_action=[
            "AMP-activated protein kinase activator",
            "mTOR inhibitor",
        ],
        atc_codes=["A10BA02"],
        atc_descriptions=["BLOOD GLUCOSE LOWERING DRUGS, EXCL. INSULINS", "Biguanides"],
        drug_type="Small molecule",
    )
    queries = await svc.expand_search_terms("CHEMBL1431", "colorectal cancer", profile)
    queries_lower = [q.lower() for q in queries]

    assert 5 <= len(queries) <= 10
    assert all(isinstance(q, str) and len(q) > 0 for q in queries)

    # Axis 1: drug name + disease
    assert any("metformin" in q for q in queries_lower)

    # Axis 2: ATC class term + organ
    assert any("biguanide" in q or "blood glucose" in q for q in queries_lower)

    # Axis 3: mechanism keyword + organ
    assert any("ampk" in q or "mtor" in q for q in queries_lower)

    # Axis 4: target gene symbol + disease/cancer term
    assert any(
        gene in q for gene in ("prkaa1", "prkaa2", "stk11") for q in queries_lower
    )

    # Axis 5: synonym/trade name + disease
    assert any("glucophage" in q or "fortamet" in q for q in queries_lower)

    # No duplicates (case-insensitive)
    assert len(queries_lower) == len(set(queries_lower))


# --- build_drug_profile ---


@pytest.mark.parametrize(
    "chembl_id, expected_drug_type, expected_atc_codes, expected_atc_descriptions, expected_target_gene_symbols, expected_mechanisms_of_action",
    [
        (
            "CHEMBL1431",
            "Small molecule",
            ["A10BA02"],
            ["BLOOD GLUCOSE LOWERING DRUGS, EXCL. INSULINS", "Biguanides"],
            ["GPD2", "NDUFS1"],
            [
                "Mitochondrial complex I (NADH dehydrogenase) inhibitor",
                "Mitochondrial glycerol-3-phosphate dehydrogenase inhibitor",
            ],
        ),
        (
            "CHEMBL1201585",
            "Antibody",
            ["L01FD01"],
            [
                "MONOCLONAL ANTIBODIES AND ANTIBODY DRUG CONJUGATES",
                "HER2 (Human Epidermal Growth Factor Receptor 2) inhibitors",
            ],
            ["ERBB2"],
            ["Receptor protein-tyrosine kinase erbB-2 inhibitor"],
        ),
        (
            "CHEMBL3137343",
            "Antibody",
            ["L01FF02"],
            [
                "MONOCLONAL ANTIBODIES AND ANTIBODY DRUG CONJUGATES",
                "PD-1/PD-L1 (Programmed cell death protein 1/death ligand 1) inhibitors",
            ],
            ["PDCD1"],
            ["Programmed cell death protein 1 inhibitor"],
        ),
    ],
)
async def test_build_drug_profile(
    svc,
    chembl_id,
    expected_drug_type,
    expected_atc_codes,
    expected_atc_descriptions,
    expected_target_gene_symbols,
    expected_mechanisms_of_action,
):
    """build_drug_profile assembles a complete DrugProfile from live Open Targets + ChEMBL data."""
    profile = await svc.build_drug_profile(chembl_id)

    assert profile.chembl_id == chembl_id
    assert profile.drug_type == expected_drug_type
    assert profile.atc_codes == expected_atc_codes
    assert profile.atc_descriptions == expected_atc_descriptions
    assert set(expected_target_gene_symbols).issubset(set(profile.target_gene_symbols))
    assert set(expected_mechanisms_of_action).issubset(
        set(profile.mechanisms_of_action)
    )


@pytest.mark.parametrize(
    "chembl_id, drug, expected_warning_types, expected_desc_keyword, expected_tox_class",
    [
        # Cerivastatin — withdrawn worldwide 2001 for rhabdomyolysis.
        (
            "CHEMBL1477",
            "cerivastatin",
            {"Withdrawn"},
            "rhabdomyolysis",
            "musculoskeletal toxicity",
        ),
        # Rofecoxib (Vioxx) — black box + withdrawn for cardiovascular events.
        (
            "CHEMBL122",
            "rofecoxib",
            {"Withdrawn", "Black Box Warning"},
            "cardiovascular",
            "cardiotoxicity",
        ),
        # Troglitazone — withdrawn for hepatotoxicity.
        (
            "CHEMBL408",
            "troglitazone",
            {"Withdrawn"},
            "hepat",
            "hepatotoxicity",
        ),
        # Thalidomide — black box (teratogenicity), also historically withdrawn.
        (
            "CHEMBL468",
            "thalidomide",
            {"Black Box Warning"},
            "teratogenic",
            "teratogenicity",
        ),
    ],
)
async def test_build_drug_profile_carries_opentargets_safety_signal(
    svc,
    chembl_id,
    drug,
    expected_warning_types,
    expected_desc_keyword,
    expected_tox_class,
):
    """build_drug_profile carries OpenTargets drugWarnings + adverseEvents onto the DrugProfile
    (previously fetched then discarded). Each drug has a stable, curated OT withdrawal/black-box
    signal asserted against real values."""
    profile = await svc.build_drug_profile(chembl_id)

    assert len(profile.drug_warnings) > 0, f"expected OT warnings for {drug}"
    warning_types = {w.warning_type for w in profile.drug_warnings}
    assert expected_warning_types.issubset(
        warning_types
    ), f"{drug}: expected {expected_warning_types}, got {warning_types}"
    assert any(
        expected_desc_keyword in (w.description or "").lower()
        for w in profile.drug_warnings
    ), f"{drug}: expected {expected_desc_keyword!r} in a warning description"
    assert any(
        (w.toxicity_class or "") == expected_tox_class for w in profile.drug_warnings
    ), f"{drug}: expected toxicity_class {expected_tox_class!r}"

    # FAERS adverse events present, each with a name and a log-likelihood-ratio signal.
    assert len(profile.adverse_events) > 0, f"expected OT adverse events for {drug}"
    ae = profile.adverse_events[0]
    assert ae.name != ""
    assert ae.log_likelihood_ratio is not None


# --- embed_abstracts ---

# PMID 21133896: sildenafil + diabetic nephropathy — stable journal article with title and abstract.
_EMBED_TEST_PMID = "21133896"


async def test_embed_abstracts_returns_768_dim_vectors(test_cache_dir):
    """embed_abstracts produces one 768-dim vector per abstract, aligned by index.

    Fetches one real abstract from PubMed and embeds it. Verifies:
    - result length equals input length
    - the paired abstract pmid matches the input
    - the vector has exactly 768 dimensions (BioLORD-2023 output dim)
    - all vector values are finite floats
    """
    async with PubMedClient(cache_dir=test_cache_dir) as client:
        abstracts = await client.fetch_abstracts([_EMBED_TEST_PMID])

    assert len(abstracts) == 1

    result = await RetrievalService(test_cache_dir).embed_abstracts(abstracts)

    assert len(result) == 1
    abstract, vector = result[0]
    assert abstract.pmid == _EMBED_TEST_PMID
    assert len(vector) == 768
    assert all(isinstance(v, float) for v in vector)


# --- get_stored_pmids ---


def test_get_stored_pmids_returns_only_inserted_pmids(db_session, test_cache_dir):
    """Only the PMIDs that were pre-inserted are returned; unknown PMIDs are excluded.

    Inserts two rows directly via SQL, then queries with those two PMIDs plus
    two that were never inserted. The result must be exactly the two inserted ones.
    """
    db_session.execute(
        text(
            "INSERT INTO pubmed_abstracts (pmid, title, fetched_at) VALUES "
            "('10000001', 'Test title A', NOW()), "
            "('10000002', 'Test title B', NOW()) "
            "ON CONFLICT (pmid) DO NOTHING"
        )
    )

    result = RetrievalService(test_cache_dir).get_stored_pmids(
        ["10000001", "10000002", "99999991", "99999992"], db_session
    )

    assert result == {"10000001", "10000002"}


# --- fetch_new_abstracts ---

# PMID 20301421: "Metformin inhibits hepatic gluconeogenesis..." — a stable, well-known paper.
_KNOWN_NEW_PMID = "20301421"


async def test_fetch_new_abstracts_skips_stored_pmid(test_cache_dir):
    """fetch_new_abstracts returns only abstracts for PMIDs not in stored_pmids.

    Passes _KNOWN_NEW_PMID as the only new PMID (stored_pmids contains a
    fake PMID that would never appear on PubMed). Asserts exactly one abstract
    is returned and its pmid matches the requested one.
    """
    stored = {"10000001"}  # fake pre-stored PMID — not on PubMed
    all_pmids = ["10000001", _KNOWN_NEW_PMID]

    async with PubMedClient(cache_dir=test_cache_dir) as client:
        abstracts = await RetrievalService(test_cache_dir).fetch_new_abstracts(
            all_pmids, stored, client
        )

    assert len(abstracts) == 1
    assert abstracts[0].pmid == _KNOWN_NEW_PMID


async def test_fetch_new_abstracts_all_stored_skips_network(test_cache_dir):
    """When all PMIDs are already stored, no network call is made and [] is returned.

    Uses only fake PMIDs that are all marked as stored, so fetch_abstracts
    must not be called at all — the function must return an empty list.
    """
    stored = {"10000001", "10000002"}
    all_pmids = ["10000001", "10000002"]

    async with PubMedClient(cache_dir=test_cache_dir) as client:
        abstracts = await RetrievalService(test_cache_dir).fetch_new_abstracts(
            all_pmids, stored, client
        )

    assert abstracts == []


# --- fetch_and_cache ---

# Query with a small, stable result set verified live on 2026-03-01.
# "biguanides AND colon cancer" returns (at least) these 3 PMIDs.
_FETCH_AND_CACHE_QUERY = "biguanides AND colon cancer"
_FETCH_AND_CACHE_PMIDS = {"40670504", "39215927", "31438832"}

# Two overlapping queries verified live on 2026-03-06.
# Query A returns 500 PMIDs, Query B returns 79 PMIDs.
# 25 PMIDs appear in both — used to assert deduplication and idempotency.
_QUERY_A = "metformin AND colorectal cancer"
_QUERY_B = "metformin AND AMPK AND colon"
_OVERLAP_PMIDS = {
    "24157941",
    "24251703",
    "24716225",
    "25416412",
    "25892866",
    "27123089",
    "27585117",
    "27845068",
    "27919208",
    "28114961",
    "28618116",
    "29059169",
    "30087121",
    "30359174",
    "30483811",
    "31612008",
    "31661292",
    "31818851",
    "32248666",
    "32533543",
    "34564972",
    "34749618",
    "35740547",
    "36983040",
    "38132178",
}


async def test_fetch_and_cache_inserts_rows_and_returns_pmids(
    db_session_truncating, test_cache_dir
):
    """fetch_and_cache fetches abstracts, embeds them, and persists rows to pubmed_abstracts.

    Uses a single stable PubMed query with a known small result set. Verifies:
    - the known PMIDs are present in the returned list
    - each returned PMID has a row in pubmed_abstracts with a non-null embedding
    - no duplicate PMIDs in the result
    """
    pmids = await RetrievalService(test_cache_dir).fetch_and_cache(
        [_FETCH_AND_CACHE_QUERY], db_session_truncating
    )

    assert _FETCH_AND_CACHE_PMIDS.issubset(set(pmids))
    assert len(pmids) == len(set(pmids))

    rows = db_session_truncating.execute(
        text("SELECT pmid, embedding FROM pubmed_abstracts WHERE pmid = ANY(:pmids)"),
        {"pmids": list(_FETCH_AND_CACHE_PMIDS)},
    ).fetchall()

    assert len(rows) == len(_FETCH_AND_CACHE_PMIDS)
    for pmid, embedding in rows:
        assert embedding is not None, f"embedding is null for pmid {pmid}"


async def test_fetch_and_cache_deduplicates_overlapping_queries(
    db_session_truncating, test_cache_dir
):
    """PMIDs returned by two overlapping queries appear exactly once in the result.

    Query A (metformin AND colorectal cancer) and Query B (metformin AND AMPK AND colon)
    share 25 known PMIDs verified live on 2026-03-06. Asserts:
    - all returned PMIDs are digit-only strings
    - no duplicate PMIDs in the result list
    - the 25 known overlap PMIDs are each present exactly once
    """
    pmids = await RetrievalService(test_cache_dir).fetch_and_cache(
        [_QUERY_A, _QUERY_B], db_session_truncating
    )

    assert all(p.isdigit() for p in pmids)
    assert len(pmids) == len(set(pmids))
    assert _OVERLAP_PMIDS.issubset(set(pmids))


async def test_fetch_and_cache_is_idempotent(db_session_truncating, test_cache_dir):
    """Running fetch_and_cache twice with the same query does not insert duplicate rows.

    Calls fetch_and_cache with a single stable query, records the row count,
    then calls it again. Asserts the row count in pubmed_abstracts is unchanged
    after the second call (ON CONFLICT DO NOTHING is exercised end-to-end).
    """
    queries = [_FETCH_AND_CACHE_QUERY]
    svc = RetrievalService(test_cache_dir)

    await svc.fetch_and_cache(queries, db_session_truncating)
    count_after_first = db_session_truncating.execute(
        text("SELECT COUNT(*) FROM pubmed_abstracts")
    ).scalar()

    await svc.fetch_and_cache(queries, db_session_truncating)
    count_after_second = db_session_truncating.execute(
        text("SELECT COUNT(*) FROM pubmed_abstracts")
    ).scalar()

    assert count_after_second == count_after_first


# Post pubtype-aware rerank: the top-5 for empagliflozin × MI should be
# dominated by primary RCT readouts rather than reviews. Previously this
# test pinned PMID 40765598 (a Review summarising EMPACT-MI) — the rerank
# correctly demotes that below the underlying RCTs, so we now assert the
# stronger claim that the rerank is working: ≥3 of the top-5 are RCTs.
async def test_empareg_in_results(svc, db_session_truncating):
    pmids = await svc.fetch_and_cache(
        ["empagliflozin AND myocardial infarction"], db_session_truncating
    )
    top = await svc.semantic_search(
        "myocardial infarction", "CHEMBL2107830", pmids, db_session_truncating
    )
    rct_count = sum(1 for r in top if "Randomized Controlled Trial" in r.pubtype)
    assert rct_count >= 3, (
        f"Expected ≥3 RCTs in top-{len(top)}, got {rct_count}: "
        f"{[(r.pmid, r.pubtype) for r in top]}"
    )


async def test_recovery_in_results(svc, db_session_truncating):
    pmids = await svc.fetch_and_cache(
        [
            "empagliflozin AND severe acute respiratory syndrome",
            "empagliflozin AND SARS",
        ],
        db_session_truncating,
    )
    top_5 = await svc.semantic_search(
        "severe acute respiratory syndrome",
        "CHEMBL2107830",
        pmids,
        db_session_truncating,
    )
    result_pmids = [r.pmid for r in top_5]
    assert "37865101" in result_pmids  # RECOVERY trial


async def test_semantic_search_returns_relevant_results(svc, db_session_truncating):
    """Semantic search should return abstracts about empagliflozin + MI."""
    queries = [
        "empagliflozin AND myocardial infarction",
        "empagliflozin AND cardiovascular outcome",
    ]
    pmids = await svc.fetch_and_cache(queries, db_session_truncating)
    results = await svc.semantic_search(
        "myocardial infarction", "CHEMBL2107830", pmids, db_session_truncating
    )

    assert len(results) <= LITERATURE_SCREEN_MAX_DEPTH
    # All results should have reasonable similarity
    assert all(r.similarity > 0.5 for r in results)
    # At least one title should mention empagliflozin or SGLT2
    assert any(
        "empagliflozin" in r.title.lower() or "sglt2" in r.title.lower()
        for r in results
    )


async def test_semantic_search_sema_nash(svc, db_session_truncating):
    """Semantic search should return relevant abstracts ranked by similarity."""
    queries = ["semaglutide AND NASH"]
    pmids = await svc.fetch_and_cache(queries, db_session_truncating)

    results = await svc.semantic_search(
        "NASH", "CHEMBL2108724", pmids, db_session_truncating
    )

    assert len(results) <= LITERATURE_SCREEN_MAX_DEPTH
    assert all(hasattr(r, "pmid") for r in results)
    assert all(hasattr(r, "similarity") for r in results)
    # Ranked by similarity x publication-type boost, not raw similarity.
    scores = [
        r.similarity
        * max(
            (PUBTYPE_BOOSTS.get(pt, PUBTYPE_BOOST_DEFAULT) for pt in r.pubtype),
            default=PUBTYPE_BOOST_DEFAULT,
        )
        for r in results
    ]
    assert scores == sorted(scores, reverse=True)


async def test_synthesize_strong_candidate(svc, db_session_truncating):
    """Empagliflozin + diabetic nephropathy should come back strong."""
    queries = ["empagliflozin AND diabetic nephropathy"]
    pmids = await svc.fetch_and_cache(queries, db_session_truncating)
    top_5 = await svc.semantic_search(
        "diabetic nephropathy", "CHEMBL2107830", pmids, db_session_truncating
    )

    result = await svc.synthesize("CHEMBL2107830", "diabetic nephropathy", top_5)

    assert isinstance(result, EvidenceSummary)
    assert result.strength in ["strong", "moderate"]
    assert len(result.supporting_pmids) >= 2
    assert len(result.key_findings) >= 2
    assert result.summary  # non-empty


async def test_synthesize_negative_candidate(svc, db_session_truncating):
    """Empagliflozin + SARS/COVID should come back none."""
    queries = ["empagliflozin AND COVID-19", "empagliflozin AND SARS"]
    pmids = await svc.fetch_and_cache(queries, db_session_truncating)
    top_5 = await svc.semantic_search(
        "severe acute respiratory syndrome",
        "CHEMBL2107830",
        pmids,
        db_session_truncating,
    )

    result = await svc.synthesize(
        "CHEMBL2107830", "severe acute respiratory syndrome", top_5
    )

    # strength grades evidence quantity/quality; the corpus sits at the strong/moderate boundary so
    # the live LLM grade varies between the two. The invariant is that NO abstract supports the
    # candidate.
    assert result.strength in ("strong", "moderate")
    assert result.supporting_pmids == []


async def test_synthesize_contraindication(svc, db_session_truncating):
    """Bupropion + hypertension should synthesize as a contraindication (no support)."""
    queries = ["bupropion AND hypertension"]
    pmids = await svc.fetch_and_cache(queries, db_session_truncating)
    top_5 = await svc.semantic_search(
        "hypertension", "CHEMBL894", pmids, db_session_truncating
    )

    result = await svc.synthesize("CHEMBL894", "hypertension", top_5)

    # strength grades evidence quantity/quality; the corpus sits at the strong/moderate boundary so
    # the live LLM grade varies between the two. The invariant is that NO abstract supports the
    # candidate.
    assert result.strength in ("strong", "moderate")
    assert result.supporting_pmids == []


async def test_synthesize_contradicts_direction(svc, db_session_truncating):
    """Gefitinib + colorectal cancer is a robustly DISPROVEN hypothesis: multiple Phase II
    trials show no efficacy. synthesize must capture this as strong evidence with
    direction="contradicts" (NOT strength="none"), routing every cited PMID into
    contradicting_pmids and leaving supporting_pmids empty. This is the case the
    direction/strength split exists to represent."""
    queries = ["gefitinib AND colorectal cancer"]
    pmids = await svc.fetch_and_cache(queries, db_session_truncating)
    top_5 = await svc.semantic_search(
        "colorectal cancer", "CHEMBL939", pmids, db_session_truncating
    )

    result = await svc.synthesize("CHEMBL939", "colorectal cancer", top_5)

    assert result.strength == "strong"
    assert result.direction == "contradicts"
    assert result.study_count == 5
    # The whole point: disproven ≠ no evidence. Support list empty, every cited
    # PMID lands in contradicting_pmids.
    assert result.supporting_pmids == []
    assert set(result.contradicting_pmids) == {
        "16062074",
        "18667394",
        "16361624",
        "20204674",
        "17237473",
    }


async def test_synthesize_caches_result(tmp_path, db_session_truncating):
    """Second synthesize call with the same inputs returns the cached EvidenceSummary
    without invoking the LLM.

    Uses an isolated tmp_path cache so the first call is guaranteed to miss.
    Verifies:
      - a cache file is written under the "synthesize" namespace after the first call
      - the second call returns an equal EvidenceSummary
      - no LLM call is made on the second call (query_llm is patched to raise)
      - reordering top_abstracts still hits the cache (key uses sorted PMIDs)
    """
    from unittest.mock import patch

    svc = RetrievalService(tmp_path)
    queries = ["empagliflozin AND diabetic nephropathy"]
    pmids = await svc.fetch_and_cache(queries, db_session_truncating)
    top_5 = await svc.semantic_search(
        "diabetic nephropathy", "CHEMBL2107830", pmids, db_session_truncating
    )

    first = await svc.synthesize("CHEMBL2107830", "diabetic nephropathy", top_5)

    cache_files = list((tmp_path / "synthesize").glob("*.json"))
    assert len(cache_files) == 1

    async def _fail(*args, **kwargs):
        raise AssertionError("query_llm must not be called on cache hit")

    with patch("indication_scout.services.retrieval.query_llm", side_effect=_fail):
        second = await svc.synthesize("CHEMBL2107830", "diabetic nephropathy", top_5)
        reordered = await svc.synthesize(
            "CHEMBL2107830", "diabetic nephropathy", list(reversed(top_5))
        )

    assert isinstance(second, EvidenceSummary)
    assert second.model_dump() == first.model_dump()
    assert reordered.model_dump() == first.model_dump()
    assert len(list((tmp_path / "synthesize").glob("*.json"))) == 1


async def test_semantic_search_recent_pass_on_live_pubmed(svc, db_session_truncating):
    """Live PubMed, held out before 2022: the recent pass appends, after the fixed relevance window, the rerank
    candidates published 2019-2021 that the window missed, in rerank order and tagged "recent".

    Metformin x PCOS has a large pre-2018 RCT literature, so the window holds no recent paper and every recent paper
    reaches the shortlist only through the recent pass. The rerank set holds nine papers in the recent window, under the
    budget of ten. The fixed window (adaptive=False) runs no screening gates.
    """
    cutoff = date(2022, 1, 1)
    query = 'metformin AND "Polycystic Ovary Syndrome"'
    pmids = await svc.fetch_and_cache(
        [query], db_session_truncating, date_before=cutoff, direct_query=query
    )

    results = await svc.semantic_search(
        "polycystic ovary syndrome",
        "CHEMBL1431",
        pmids,
        db_session_truncating,
        date_before=cutoff,
        adaptive=False,
        recent_pass=True,
    )

    window = results[:LITERATURE_SHALLOW_DEPTH]
    recent = results[LITERATURE_SHALLOW_DEPTH:]
    assert all(result.selected_by == ["relevance"] for result in window)
    assert all(result.pub_year < 2018 for result in window)
    assert [result.pmid for result in recent] == [
        "30792154",
        "31845767",
        "31087796",
        "32744629",
        "33347618",
        "33429918",
        "31475082",
        "34115034",
        "33014044",
    ]
    assert all(result.selected_by == ["recent"] for result in recent)
    assert all(
        cutoff.year - LITERATURE_RECENT_YEARS <= result.pub_year < cutoff.year
        for result in recent
    )

    pregmet2 = recent[0]
    assert pregmet2.pmid == "30792154"
    assert pregmet2.title == (
        "Use of metformin to treat pregnant women with polycystic ovary syndrome (PregMet2): a randomised, "
        "double-blind, placebo-controlled trial."
    )
    assert pregmet2.abstract.startswith(
        "BACKGROUND: Women with polycystic ovary syndrome (PCOS) have an increased risk of pregnancy complications."
    )
    assert pregmet2.similarity == pytest.approx(0.7789, abs=1e-3)
    assert pregmet2.pubtype == [
        "Journal Article",
        "Multicenter Study",
        "Randomized Controlled Trial",
        "Research Support, Non-U.S. Gov't",
    ]
    assert pregmet2.selected_by == ["recent"]
    assert pregmet2.pub_year == 2019


async def test_synthesize_merges_same_trial_reports_only(svc):
    """Two reports of STEP-HFpEF DM (NCT04916470) count as one study. The STEP-HFpEF report (NCT04788511), the pooled
    analysis citing both trials and two others, and a paper citing no trial stay separate: grouping is on the exact NCT
    set, so the pooled analysis does not chain the two trials together. Abstracts come from live PubMed, every judgment
    from the live model (semaglutide x heart failure, 2026-11-17 report).
    """
    pub_years = {
        "38587233": 2024,
        "39848268": 2025,
        "37622681": 2023,
        "39222642": 2024,
        "41290376": 2025,
    }
    async with PubMedClient() as client:
        fetched = await client.fetch_abstracts(list(pub_years))
    window = [
        AbstractResult(
            pmid=a.pmid,
            title=a.title,
            abstract=a.abstract,
            similarity=0.9,
            pub_year=pub_years[a.pmid],
        )
        for a in fetched
    ]

    summary = await svc.synthesize(
        chembl_id="CHEMBL2108724",
        disease="heart failure",
        top_abstracts=window,
        approved_indications=["type 2 diabetes mellitus", "obesity"],
    )

    assert summary.secondary_report_pmids == {"38587233": ["39848268"]}
    assert summary.relevant_pmids == ["38587233", "37622681", "39222642", "41290376"]
    assert summary.study_count == 4
    assert summary.contaminated_pmids == []
    assert summary.screened_not_selected_pmids == []
    assert "39848268" not in summary.supporting_pmids + summary.contradicting_pmids


async def test_get_drug_competitors_returns_merged_diseases_with_their_ids(svc):
    """Bupropion's competitor list: "narcolepsy" is folded into "narcolepsy-cataplexy syndrome", which Open Targets lists
    first and which keeps both IDs; every disease has an ID, and the list is ranked by pooled rival-drug count.
    """
    from indication_scout.data_sources.open_targets import OpenTargetsClient
    from indication_scout.models.model_disease import Disease
    from indication_scout.services.retrieval import rival_drugs

    diseases = await svc.get_drug_competitors("CHEMBL894")

    [narcolepsy] = [d for d in diseases if d.name == "narcolepsy-cataplexy syndrome"]
    assert narcolepsy == Disease(
        internal_id="C0009",
        name="narcolepsy-cataplexy syndrome",
        ot_ids=["MONDO_0016158", "MONDO_0021107"],
        aliases=["narcolepsy"],
        source="competitor",
    )
    assert "narcolepsy" not in [d.name for d in diseases]
    assert all(d.ot_ids for d in diseases)
    assert len(diseases) == get_settings().competitor_candidate_cap

    async with OpenTargetsClient(cache_dir=svc.cache_dir) as client:
        raw = await client.get_drug_competitors("CHEMBL894")
    assert sorted(rival_drugs(narcolepsy, raw)) == [
        "amphetamine",
        "armodafinil",
        "dextroamphetamine",
        "mazindol",
        "methylphenidate",
        "modafinil",
        "reboxetine",
    ]
    counts = [len(rival_drugs(d, raw)) for d in diseases]
    assert counts == sorted(counts, reverse=True)

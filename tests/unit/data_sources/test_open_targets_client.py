"""Unit tests for OpenTargetsClient."""

from collections.abc import Iterator
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from indication_scout.constants import DEFAULT_CACHE_DIR
from indication_scout.data_sources.base_client import DataSourceError
from indication_scout.data_sources.open_targets import OpenTargetsClient
from indication_scout.models.model_open_targets import (
    ClinicalDisease,
    DrugData,
    DrugSummary,
    DrugTarget,
    Indication,
    TissueExpression,
)


@pytest.fixture(autouse=True)
def source_drug_family() -> Iterator[None]:
    async def exact_family(chembl_id: str, cache_dir: Path) -> set[str]:
        return {chembl_id}

    with patch(
        "indication_scout.data_sources.open_targets.get_drug_family_chembl_ids",
        new=exact_family,
    ):
        yield


# --- OpenTargetsClient configuration ---


def test_default_config():
    """Test that client uses default settings."""
    # Patch mkdir so constructing with the default cache dir doesn't touch the
    # real (possibly read-only) DEFAULT_CACHE_DIR — we only assert the path here.
    with patch("pathlib.Path.mkdir"):
        client = OpenTargetsClient()

    assert client.timeout == 30.0
    assert client.max_retries == 3
    assert client.cache_dir is not None
    assert client.cache_dir == DEFAULT_CACHE_DIR


# --- _parse_drug_data: mechanism_of_action ---


def test_parse_drug_data_mechanisms_of_action(tmp_path):
    """_parse_drug_data builds one MechanismOfAction per row, grouping all targets for that row."""
    raw = {
        "id": "CHEMBL1234",
        "name": "TESTDRUG",
        "synonyms": [],
        "tradeNames": [],
        "drugType": "Small molecule",
        "maximumClinicalStage": "PHASE_2",
        "mechanismsOfAction": {
            "rows": [
                {
                    "mechanismOfAction": "Kinase inhibitor",
                    "actionType": "INHIBITOR",
                    "targets": [
                        {"id": "ENSG00000001", "approvedSymbol": "TGT1"},
                        {"id": "ENSG00000002", "approvedSymbol": "TGT2"},
                    ],
                },
                {
                    "mechanismOfAction": "Receptor modulator",
                    "actionType": "MODULATOR",
                    "targets": [
                        {"id": "ENSG00000003", "approvedSymbol": "TGT3"},
                    ],
                },
            ]
        },
        "indications": {"rows": []},
        "drugWarnings": {"count": 0, "rows": []},
        "adverseEvents": {"rows": [], "stats": {"criticalValue": None}},
    }

    client = OpenTargetsClient(cache_dir=tmp_path)
    result = client._parse_drug_data(raw)

    assert len(result.mechanisms_of_action) == 2

    moa0 = result.mechanisms_of_action[0]
    assert moa0.mechanism_of_action == "Kinase inhibitor"
    assert moa0.action_type == "INHIBITOR"
    assert moa0.target_ids == ["ENSG00000001", "ENSG00000002"]
    assert moa0.target_symbols == ["TGT1", "TGT2"]

    moa1 = result.mechanisms_of_action[1]
    assert moa1.mechanism_of_action == "Receptor modulator"
    assert moa1.action_type == "MODULATOR"
    assert moa1.target_ids == ["ENSG00000003"]
    assert moa1.target_symbols == ["TGT3"]

    assert len(result.targets) == 3
    assert result.targets[0].mechanism_of_action == "Kinase inhibitor"
    assert result.targets[1].mechanism_of_action == "Kinase inhibitor"
    assert result.targets[2].mechanism_of_action == "Receptor modulator"


def test_parse_drug_data_mechanisms_of_action_empty_when_no_moa(tmp_path):
    """_parse_drug_data sets mechanisms_of_action to [] when mechanismsOfAction is absent."""
    raw = {
        "id": "CHEMBL1234",
        "name": "TESTDRUG",
        "synonyms": [],
        "tradeNames": [],
        "drugType": "Small molecule",
        "maximumClinicalStage": None,
        "mechanismsOfAction": None,
        "indications": {"rows": []},
        "drugWarnings": {"count": 0, "rows": []},
        "adverseEvents": {"rows": [], "stats": {"criticalValue": None}},
    }

    client = OpenTargetsClient(cache_dir=tmp_path)
    result = client._parse_drug_data(raw)

    assert result.mechanisms_of_action == []
    assert result.targets == []


# --- get_drug_competitors: None stage guard ---


async def test_get_drug_competitors_skips_summary_with_none_stage(tmp_path):
    """Summaries with max_clinical_stage=None must be skipped without raising TypeError."""
    drug = DrugData(
        chembl_id="CHEMBL1",
        name="testdrug",
        targets=[DrugTarget(target_id="ENSG001", target_symbol="TGT1")],
        indications=[],
    )
    summaries = [
        DrugSummary(
            drug_id="CHEMBL2",
            drug_name="competitor_a",
            max_clinical_stage="PHASE_3",
            diseases=[ClinicalDisease(disease_name="depression")],
        ),
        DrugSummary(
            drug_id="CHEMBL3",
            drug_name="competitor_b",
            max_clinical_stage=None,
            diseases=[ClinicalDisease(disease_name="anxiety")],
        ),
    ]

    client = OpenTargetsClient(cache_dir=tmp_path)
    with (
        patch.object(client, "get_drug", new=AsyncMock(return_value=drug)),
        patch.object(
            client,
            "get_target_data_drug_summaries",
            new=AsyncMock(return_value=summaries),
        ),
    ):
        result = await client.get_drug_competitors("CHEMBL1", min_stage="PHASE_3")

    # anxiety (stage=None) must be absent; depression (PHASE_3) must be present
    assert "anxiety" not in result["diseases"]
    assert "depression" in result["diseases"]


# --- get_drug_competitors: raw diseases returned ---


async def test_get_drug_competitors_returns_raw_diseases(tmp_path):
    """get_drug_competitors returns CompetitorRawData with unmerged diseases and indications."""
    drug = DrugData(
        chembl_id="CHEMBL1",
        name="testdrug",
        targets=[DrugTarget(target_id="ENSG001", target_symbol="TGT1")],
        indications=[],
    )
    summaries = [
        DrugSummary(
            drug_id="CHEMBL2",
            drug_name="competitor_a",
            max_clinical_stage="PHASE_3",
            diseases=[ClinicalDisease(disease_name="narcolepsy")],
        ),
        DrugSummary(
            drug_id="CHEMBL3",
            drug_name="competitor_b",
            max_clinical_stage="PHASE_3",
            diseases=[ClinicalDisease(disease_name="narcolepsy-cataplexy syndrome")],
        ),
    ]

    client = OpenTargetsClient(cache_dir=tmp_path)
    with (
        patch.object(client, "get_drug", new=AsyncMock(return_value=drug)),
        patch.object(
            client,
            "get_target_data_drug_summaries",
            new=AsyncMock(return_value=summaries),
        ),
    ):
        result = await client.get_drug_competitors("CHEMBL1", min_stage="PHASE_3")

    assert "narcolepsy" in result["diseases"]
    assert "narcolepsy-cataplexy syndrome" in result["diseases"]
    assert result["drug_indications"] == []


async def test_get_drug_competitors_groups_by_disease_id(tmp_path):
    """Diseases sharing the same disease_id collapse to a single key."""
    drug = DrugData(
        chembl_id="CHEMBL1",
        name="testdrug",
        targets=[DrugTarget(target_id="ENSG001", target_symbol="TGT1")],
        indications=[],
    )
    summaries = [
        DrugSummary(
            drug_id="CHEMBL2",
            drug_name="competitor_a",
            max_clinical_stage="PHASE_3",
            diseases=[
                ClinicalDisease(
                    disease_from_source="type 2 diabetes",
                    disease_id="MONDO_0005148",
                    disease_name="type 2 diabetes mellitus",
                ),
            ],
        ),
        DrugSummary(
            drug_id="CHEMBL3",
            drug_name="competitor_b",
            max_clinical_stage="PHASE_3",
            diseases=[
                ClinicalDisease(
                    disease_from_source="diabetes mellitus, type 2",
                    disease_id="MONDO_0005148",
                    disease_name="diabetes mellitus",
                ),
            ],
        ),
    ]

    client = OpenTargetsClient(cache_dir=tmp_path)
    with (
        patch.object(client, "get_drug", new=AsyncMock(return_value=drug)),
        patch.object(
            client,
            "get_target_data_drug_summaries",
            new=AsyncMock(return_value=summaries),
        ),
    ):
        result = await client.get_drug_competitors("CHEMBL1", min_stage="PHASE_3")

    assert len(result["diseases"]) == 1
    assert "type 2 diabetes mellitus" in result["diseases"]
    assert result["diseases"]["type 2 diabetes mellitus"] == {
        "competitor_a",
        "competitor_b",
    }


async def test_get_drug_competitors_retains_source_only_disease(tmp_path):
    drug = DrugData(
        chembl_id="CHEMBL1",
        name="testdrug",
        targets=[DrugTarget(target_id="ENSG001", target_symbol="TGT1")],
        indications=[
            Indication(
                disease_name="approved disease",
                max_clinical_stage="APPROVAL",
            )
        ],
    )
    summaries = [
        DrugSummary(
            drug_id="CHEMBL1",
            drug_name="unexpected source alias",
            max_clinical_stage="PHASE_3",
            diseases=[
                ClinicalDisease(disease_name="source-only disease"),
                ClinicalDisease(disease_name="approved disease"),
            ],
        )
    ]

    client = OpenTargetsClient(cache_dir=tmp_path)
    with (
        patch.object(client, "get_drug", new=AsyncMock(return_value=drug)),
        patch.object(
            client,
            "get_target_data_drug_summaries",
            new=AsyncMock(return_value=summaries),
        ),
    ):
        result = await client.get_drug_competitors("CHEMBL1")

    assert result["diseases"] == {"source-only disease": set()}


async def test_get_drug_competitors_excludes_source_by_id_and_keeps_rival(tmp_path):
    drug = DrugData(
        chembl_id="CHEMBL1",
        name="testdrug",
        targets=[DrugTarget(target_id="ENSG001", target_symbol="TGT1")],
    )
    summaries = [
        DrugSummary(
            drug_id="CHEMBL1",
            drug_name="source alias",
            max_clinical_stage="PHASE_3",
            diseases=[ClinicalDisease(disease_name="shared disease")],
        ),
        DrugSummary(
            drug_id="CHEMBL1703",
            drug_name="source alias hydrochloride",
            max_clinical_stage="PHASE_3",
            diseases=[ClinicalDisease(disease_name="shared disease")],
        ),
        DrugSummary(
            drug_id="CHEMBL2",
            drug_name="Rival Hydrochloride",
            max_clinical_stage="PHASE_3",
            diseases=[ClinicalDisease(disease_name="shared disease")],
        ),
    ]

    client = OpenTargetsClient(cache_dir=tmp_path)
    with (
        patch.object(client, "get_drug", new=AsyncMock(return_value=drug)),
        patch.object(
            client,
            "get_target_data_drug_summaries",
            new=AsyncMock(return_value=summaries),
        ),
        patch(
            "indication_scout.data_sources.open_targets.get_drug_family_chembl_ids",
            new=AsyncMock(return_value={"CHEMBL1", "CHEMBL1703"}),
        ),
    ):
        result = await client.get_drug_competitors("CHEMBL1")

    assert result["diseases"]["shared disease"] == {"rival"}


async def test_get_drug_competitors_omits_row_without_drug_id(tmp_path):
    drug = DrugData(
        chembl_id="CHEMBL1",
        name="testdrug",
        targets=[DrugTarget(target_id="ENSG001", target_symbol="TGT1")],
    )
    summaries = [
        DrugSummary(
            drug_name="unconfirmed rival",
            max_clinical_stage="PHASE_3",
            diseases=[ClinicalDisease(disease_name="identity-missing disease")],
        )
    ]

    client = OpenTargetsClient(cache_dir=tmp_path)
    with (
        patch.object(client, "get_drug", new=AsyncMock(return_value=drug)),
        patch.object(
            client,
            "get_target_data_drug_summaries",
            new=AsyncMock(return_value=summaries),
        ),
    ):
        result = await client.get_drug_competitors("CHEMBL1")

    assert result["diseases"] == {"identity-missing disease": set()}


# --- _parse_drug_data: indication.id ---


def test_parse_drug_data_indication_id(tmp_path):
    """_parse_drug_data populates Indication.id from the row's id field."""
    raw = {
        "id": "CHEMBL1234",
        "name": "TESTDRUG",
        "synonyms": [],
        "tradeNames": [],
        "drugType": "Small molecule",
        "maximumClinicalStage": "APPROVAL",
        "mechanismsOfAction": None,
        "indications": {
            "rows": [
                {
                    "id": "abc123hash",
                    "maxClinicalStage": "APPROVAL",
                    "disease": {"id": "MONDO_0001", "name": "test disease"},
                },
            ]
        },
        "drugWarnings": {"count": 0, "rows": []},
        "adverseEvents": {"rows": [], "stats": {"criticalValue": None}},
    }

    client = OpenTargetsClient(cache_dir=tmp_path)
    result = client._parse_drug_data(raw)

    [ind] = result.indications
    assert ind.id == "abc123hash"
    assert ind.disease_id == "MONDO_0001"
    assert ind.disease_name == "test disease"
    assert ind.max_clinical_stage == "APPROVAL"


# --- _parse_drug_summary: drug_type and disease_from_source ---


def test_parse_drug_summary_drug_type_and_disease_from_source(tmp_path):
    """_parse_drug_summary populates drug_type and ClinicalDisease.disease_from_source."""
    raw = {
        "id": "hash1",
        "drug": {
            "id": "CHEMBL999",
            "name": "TESTDRUG",
            "drugType": "Protein",
        },
        "maxClinicalStage": "PHASE_3",
        "diseases": [
            {
                "diseaseFromSource": "Type II diabetes",
                "disease": {"id": "MONDO_0005148", "name": "type 2 diabetes mellitus"},
            },
        ],
    }

    client = OpenTargetsClient(cache_dir=tmp_path)
    result = client._parse_drug_summary(raw)

    assert result.id == "hash1"
    assert result.drug_id == "CHEMBL999"
    assert result.drug_type == "Protein"
    [d] = result.diseases
    assert d.disease_from_source == "Type II diabetes"
    assert d.disease_id == "MONDO_0005148"
    assert d.disease_name == "type 2 diabetes mellitus"


# --- _parse_phenotype: BiologicalModel.model_id and literature ---


def test_parse_phenotype_biological_model_fields(tmp_path):
    """_parse_phenotype populates BiologicalModel.model_id and literature lists."""
    raw = {
        "modelPhenotypeId": "MP:0001234",
        "modelPhenotypeLabel": "test phenotype",
        "modelPhenotypeClasses": [{"id": "MP:000", "label": "test category"}],
        "biologicalModels": [
            {
                "allelicComposition": "Tgt<tm1> hom",
                "geneticBackground": "C57BL/6",
                "id": "MGI:1234567",
                "literature": ["12345", "67890"],
            },
        ],
    }

    client = OpenTargetsClient(cache_dir=tmp_path)
    result = client._parse_phenotype(raw)

    assert result.phenotype_id == "MP:0001234"
    [model] = result.biological_models
    assert model.model_id == "MGI:1234567"
    assert model.literature == ["12345", "67890"]
    assert model.allelic_composition == "Tgt<tm1> hom"
    assert model.genetic_background == "C57BL/6"


# --- _parse_constraint: exp, obs, upper_bin6 ---


def test_parse_constraint_all_fields(tmp_path):
    """_parse_constraint populates all GeneticConstraint fields, including exp/obs/upper_bin6."""
    raw = {
        "constraintType": "lof",
        "exp": 143.5,
        "obs": 60.0,
        "oe": 0.418,
        "oeLower": 0.335,
        "oeUpper": 0.515,
        "score": 0.065,
        "upperBin": 1,
        "upperBin6": 1,
    }

    client = OpenTargetsClient(cache_dir=tmp_path)
    result = client._parse_constraint(raw)

    assert result.constraint_type == "lof"
    assert result.exp == 143.5
    assert result.obs == 60.0
    assert result.oe == 0.418
    assert result.oe_lower == 0.335
    assert result.oe_upper == 0.515
    assert result.score == 0.065
    assert result.upper_bin == 1
    assert result.upper_bin6 == 1


# --- _parse_association: disease_description field ---


def test_parse_association_populates_disease_description(tmp_path):
    """_parse_association copies disease.description from the raw row."""
    raw = {
        "score": 0.77,
        "datatypeScores": [
            {"id": "genetic_association", "score": 0.76},
            {"id": "animal_model", "score": 0.56},
        ],
        "disease": {
            "id": "EFO_0000400",
            "name": "type 2 diabetes mellitus",
            "description": (
                "A type of diabetes mellitus that is characterized by insulin "
                "resistance or desensitization and increased blood glucose levels."
            ),
            "therapeuticAreas": [{"id": "EFO_0000540", "name": "metabolic disease"}],
        },
    }

    client = OpenTargetsClient(cache_dir=tmp_path)
    result = client._parse_association(raw)

    assert result.disease_id == "EFO_0000400"
    assert result.disease_name == "type 2 diabetes mellitus"
    assert result.disease_description.startswith("A type of diabetes mellitus")
    assert result.overall_score == 0.77
    assert result.datatype_scores == {"genetic_association": 0.76, "animal_model": 0.56}


def test_parse_association_missing_description_defaults_to_empty(tmp_path):
    """When disease.description is absent or null, disease_description is ''."""
    raw = {
        "score": 0.5,
        "datatypeScores": [],
        "disease": {
            "id": "EFO_0000001",
            "name": "some disease",
            "description": None,
            "therapeuticAreas": [],
        },
    }

    client = OpenTargetsClient(cache_dir=tmp_path)
    result = client._parse_association(raw)

    assert result.disease_description == ""


# --- _parse_target_data: function_descriptions field ---


def test_parse_target_data_populates_function_descriptions(tmp_path):
    """_parse_target_data copies functionDescriptions list from the raw node."""
    raw = {
        "id": "ENSG00000112164",
        "approvedSymbol": "GLP1R",
        "approvedName": "glucagon like peptide 1 receptor",
        "functionDescriptions": [
            "G-protein coupled receptor for glucagon-like peptide 1.",
            "Plays a role in regulating insulin secretion.",
        ],
        "associatedDiseases": {"rows": []},
        "pathways": [],
        "interactions": {"rows": []},
        "drugAndClinicalCandidates": {"rows": []},
        "expressions": [],
        "mousePhenotypes": {"count": 0, "rows": []},
        "safetyLiabilities": [],
        "geneticConstraint": [],
    }

    client = OpenTargetsClient(cache_dir=tmp_path)
    result = client._parse_target_data(raw)

    assert result.symbol == "GLP1R"
    assert len(result.function_descriptions) == 2
    assert result.function_descriptions[0].startswith("G-protein coupled")


def test_parse_target_data_missing_function_descriptions_defaults_to_empty(tmp_path):
    """When functionDescriptions is absent or null, function_descriptions is []."""
    raw = {
        "id": "ENSG00000000001",
        "approvedSymbol": "TEST",
        "approvedName": "test target",
        "functionDescriptions": None,
        "associatedDiseases": {"rows": []},
        "pathways": [],
        "interactions": {"rows": []},
        "drugAndClinicalCandidates": {"rows": []},
        "expressions": [],
        "mousePhenotypes": {"count": 0, "rows": []},
        "safetyLiabilities": [],
        "geneticConstraint": [],
    }

    client = OpenTargetsClient(cache_dir=tmp_path)
    result = client._parse_target_data(raw)

    assert result.function_descriptions == []


# --- _parse_evidence ---


def test_parse_evidence_all_fields(tmp_path):
    """_parse_evidence populates every EvidenceRecord field from the raw row."""
    raw = {
        "datatypeId": "genetic_association",
        "score": 0.85,
        "directionOnTarget": "LoF",
        "directionOnTrait": "risk",
        "disease": {"id": "EFO_0003847", "name": "Infantile dystonia-parkinsonism"},
        "variantFunctionalConsequence": {
            "id": "SO_0002054",
            "label": "loss_of_function_variant",
        },
    }

    client = OpenTargetsClient(cache_dir=tmp_path)
    result = client._parse_evidence(raw)

    assert result.disease_id == "EFO_0003847"
    assert result.datatype_id == "genetic_association"
    assert result.score == 0.85
    assert result.direction_on_target == "LoF"
    assert result.direction_on_trait == "risk"
    assert result.variant_functional_consequence is not None
    assert result.variant_functional_consequence.id == "SO_0002054"
    assert result.variant_functional_consequence.label == "loss_of_function_variant"


def test_parse_evidence_missing_direction_fields_stay_none(tmp_path):
    """directionOnTarget / directionOnTrait / vFC absent → stay None."""
    raw = {
        "datatypeId": "literature",
        "score": 0.4,
        "directionOnTarget": None,
        "directionOnTrait": None,
        "disease": {"id": "EFO_000001", "name": "some disease"},
        "variantFunctionalConsequence": None,
    }

    client = OpenTargetsClient(cache_dir=tmp_path)
    result = client._parse_evidence(raw)

    assert result.direction_on_target is None
    assert result.direction_on_trait is None
    assert result.variant_functional_consequence is None


# --- get_target_evidences ---


async def test_get_target_evidences_empty_efo_ids_short_circuits(tmp_path):
    """Empty efo_ids list returns {} without hitting the network."""
    client = OpenTargetsClient(cache_dir=tmp_path)
    mock_gql = AsyncMock()
    with patch.object(client, "_graphql", mock_gql):
        result = await client.get_target_evidences("ENSG00000000001", [])

    assert result == {}
    mock_gql.assert_not_awaited()


def _evidence_row(
    disease_id: str, dir_t: str, dir_trait: str, vfc_label: str | None = None
) -> dict:
    return {
        "datatypeId": "genetic_association",
        "score": 0.8,
        "directionOnTarget": dir_t,
        "directionOnTrait": dir_trait,
        "disease": {"id": disease_id, "name": disease_id},
        "variantFunctionalConsequence": (
            {"id": "SO_0002054", "label": vfc_label} if vfc_label else None
        ),
    }


def _mock_per_efo_response(efo_to_rows: dict[str, list[dict]]):
    """Build a _graphql mock that routes responses by the efoIds argument."""

    async def fake_graphql(url, query, variables=None):
        efo_ids = (variables or {}).get("efoIds") or []
        # Per-efo fan-out: we always call with exactly one efo.
        assert len(efo_ids) == 1, f"expected single-efo query, got {efo_ids}"
        rows = efo_to_rows.get(efo_ids[0], [])
        return {"data": {"target": {"evidences": {"rows": rows}}}}

    return AsyncMock(side_effect=fake_graphql)


async def test_get_target_evidences_fans_out_per_efo(tmp_path):
    """One call per efo_id, each efo gets its own 200-record budget. Rows
    are returned grouped by disease_id; efo_ids with no evidence map to []."""
    client = OpenTargetsClient(cache_dir=tmp_path)
    efo_to_rows = {
        "EFO_0000400": [
            _evidence_row("EFO_0000400", "GoF", "protect"),
            _evidence_row("EFO_0000400", "GoF", "protect"),
        ],
        "EFO_0003847": [
            _evidence_row("EFO_0003847", "LoF", "risk", "loss_of_function_variant"),
        ],
        "EFO_UNRELATED": [],
    }
    mock_gql = _mock_per_efo_response(efo_to_rows)

    with patch.object(client, "_graphql", mock_gql):
        result = await client.get_target_evidences(
            "ENSG00000112164", ["EFO_0000400", "EFO_0003847", "EFO_UNRELATED"]
        )

    # Three efo_ids → three HTTP calls (fanned out).
    assert mock_gql.await_count == 3
    assert set(result.keys()) == {"EFO_0000400", "EFO_0003847", "EFO_UNRELATED"}
    assert len(result["EFO_0000400"]) == 2
    assert len(result["EFO_0003847"]) == 1
    assert result["EFO_UNRELATED"] == []
    idp = result["EFO_0003847"][0]
    assert idp.direction_on_target == "LoF"
    assert idp.variant_functional_consequence.label == "loss_of_function_variant"


async def test_get_target_evidences_caches_per_efo(tmp_path):
    """Each (target, efo) pair caches independently. Re-requesting the same
    efo hits the cache; a new efo triggers one fresh network call."""
    client = OpenTargetsClient(cache_dir=tmp_path)
    efo_to_rows = {
        "EFO_0000400": [_evidence_row("EFO_0000400", "GoF", "protect")],
        "EFO_0001073": [_evidence_row("EFO_0001073", "GoF", "protect")],
    }
    mock_gql = _mock_per_efo_response(efo_to_rows)

    with patch.object(client, "_graphql", mock_gql):
        # Prime both.
        await client.get_target_evidences(
            "ENSG00000112164", ["EFO_0000400", "EFO_0001073"]
        )
        assert mock_gql.await_count == 2
        # Repeat the same pair: zero extra calls.
        await client.get_target_evidences(
            "ENSG00000112164", ["EFO_0000400", "EFO_0001073"]
        )
        assert mock_gql.await_count == 2
        # Add a new efo: one extra call, the cached two stay cached.
        efo_to_rows["EFO_NEW"] = []
        await client.get_target_evidences(
            "ENSG00000112164", ["EFO_0000400", "EFO_0001073", "EFO_NEW"]
        )
        assert mock_gql.await_count == 3


async def test_get_target_evidences_empty_response_per_efo(tmp_path):
    """When the API returns no rows for an efo, that efo maps to []."""
    client = OpenTargetsClient(cache_dir=tmp_path)
    mock_gql = _mock_per_efo_response({"EFO_001": [], "EFO_002": []})

    with patch.object(client, "_graphql", mock_gql):
        result = await client.get_target_evidences(
            "ENSG00000000001", ["EFO_001", "EFO_002"]
        )

    assert result == {"EFO_001": [], "EFO_002": []}


async def test_get_target_evidences_drops_cross_disease_rows(tmp_path):
    """Defence in depth: if OT returns a row whose disease_id does not match
    the requested efo_id, drop it — the per-efo bucket stays clean."""
    client = OpenTargetsClient(cache_dir=tmp_path)
    efo_to_rows = {
        "EFO_A": [
            _evidence_row("EFO_A", "GoF", "protect"),
            _evidence_row("EFO_SOMETHING_ELSE", "LoF", "risk"),  # should be dropped
        ],
    }
    mock_gql = _mock_per_efo_response(efo_to_rows)

    with patch.object(client, "_graphql", mock_gql):
        result = await client.get_target_evidences("ENSG00000000001", ["EFO_A"])

    assert len(result["EFO_A"]) == 1
    assert result["EFO_A"][0].disease_id == "EFO_A"


# --- get_target_tissue_expression ---


def _expression_response(count: int, rows: list[dict]) -> dict:
    return {"data": {"target": {"baselineExpression": {"count": count, "rows": rows}}}}


async def test_get_target_tissue_expression_keeps_gtex_rows_only(tmp_path):
    rows = [
        {
            "datasourceId": "gtex",
            "median": 86.5,
            "specificityScore": 0.69,
            "tissueBiosampleFromSource": "Artery - Aorta",
            "tissueBiosampleParent": {"biosampleName": "blood vessel"},
        },
        {
            "datasourceId": "gtex",
            "median": None,
            "specificityScore": None,
            "tissueBiosampleFromSource": "Testis",
            "tissueBiosampleParent": None,
        },
        {
            "datasourceId": "tabula_sapiens",
            "median": 3.0,
            "specificityScore": 0.1,
            "tissueBiosampleFromSource": "lung",
            "tissueBiosampleParent": {"biosampleName": "lung"},
        },
    ]
    client = OpenTargetsClient(cache_dir=tmp_path)
    with patch.object(
        client, "_graphql", new=AsyncMock(return_value=_expression_response(3, rows))
    ):
        result = await client.get_target_tissue_expression("ENSG001")

    assert result == [
        TissueExpression(
            tissue="Artery - Aorta",
            organ="blood vessel",
            median_tpm=86.5,
            specificity_score=0.69,
        ),
        TissueExpression(
            tissue="Testis", organ="", median_tpm=None, specificity_score=None
        ),
    ]


async def test_get_target_tissue_expression_raises_when_rows_truncated(tmp_path):
    client = OpenTargetsClient(cache_dir=tmp_path)
    with patch.object(
        client, "_graphql", new=AsyncMock(return_value=_expression_response(5, []))
    ):
        with pytest.raises(DataSourceError, match="returned 0 of 5 rows"):
            await client.get_target_tissue_expression("ENSG001")


# --- 26.12 paged response shapes ---


def _drug_raw(indications: dict, warnings: dict, adverse_events: dict) -> dict:
    return {
        "id": "CHEMBL1234",
        "drugType": "Small molecule",
        "maximumClinicalStage": "APPROVAL",
        "mechanismsOfAction": None,
        "indications": indications,
        "drugWarnings": warnings,
        "adverseEvents": adverse_events,
    }


def _target_raw(drug_candidates: dict, mouse_phenotypes: dict) -> dict:
    return {
        "id": "ENSG00000000001",
        "approvedSymbol": "TEST",
        "approvedName": "test target",
        "functionDescriptions": [],
        "associatedDiseases": {"rows": []},
        "pathways": [],
        "interactions": {"rows": []},
        "drugAndClinicalCandidates": drug_candidates,
        "mousePhenotypes": mouse_phenotypes,
        "safetyLiabilities": [],
        "geneticConstraint": [],
    }


def test_parse_drug_data_paged_warnings_and_adverse_event_stats(tmp_path):
    """Drug warnings come from the page's rows and the critical value from adverseEvents.stats."""
    raw = _drug_raw(
        indications={"count": 0, "rows": []},
        warnings={
            "count": 1,
            "rows": [
                {
                    "warningType": "Black Box Warning",
                    "description": "Serious infections",
                    "toxicityClass": "infectious disease",
                    "country": "United States",
                    "year": 2014,
                    "efoId": "EFO_0005741",
                    "efoTerm": "infectious disease",
                }
            ],
        },
        adverse_events={
            "rows": [{"name": "neutropenia", "count": 42, "logLR": 109.5}],
            "stats": {"criticalValue": 12.25},
        },
    )

    result = OpenTargetsClient(cache_dir=tmp_path)._parse_drug_data(raw)

    [w] = result.warnings
    assert w.warning_type == "Black Box Warning"
    assert w.description == "Serious infections"
    assert w.toxicity_class == "infectious disease"
    assert w.country == "United States"
    assert w.year == 2014
    assert w.efo_id == "EFO_0005741"
    [ae] = result.adverse_events
    assert ae.name == "neutropenia"
    assert ae.count == 42
    assert ae.log_likelihood_ratio == 109.5
    assert result.adverse_events_critical_value == 12.25


def test_parse_target_data_paged_candidates_and_phenotypes(tmp_path):
    """Drug candidates and mouse phenotypes come from their pages' rows."""
    raw = _target_raw(
        drug_candidates={
            "count": 1,
            "rows": [
                {
                    "id": "hash1",
                    "maxClinicalStage": "PHASE_3",
                    "drug": {
                        "id": "CHEMBL999",
                        "name": "TESTDRUG",
                        "drugType": "Protein",
                    },
                    "diseases": [],
                }
            ],
        },
        mouse_phenotypes={
            "count": 1,
            "rows": [
                {
                    "modelPhenotypeId": "MP:0001234",
                    "modelPhenotypeLabel": "test phenotype",
                    "modelPhenotypeClasses": [
                        {"id": "MP:000", "label": "test category"}
                    ],
                    "biologicalModels": [],
                }
            ],
        },
    )

    result = OpenTargetsClient(cache_dir=tmp_path)._parse_target_data(raw)

    [summary] = result.drug_summaries
    assert summary.id == "hash1"
    assert summary.drug_id == "CHEMBL999"
    assert summary.drug_name == "testdrug"
    assert summary.drug_type == "Protein"
    assert summary.max_clinical_stage == "PHASE_3"
    assert summary.diseases == []
    [p] = result.mouse_phenotypes
    assert p.phenotype_id == "MP:0001234"
    assert p.phenotype_label == "test phenotype"
    assert p.phenotype_categories == ["test category"]
    assert p.biological_models == []


_SHORT_PAGE = {"count": 3, "rows": []}
_EMPTY_PAGE = {"count": 0, "rows": []}
_EMPTY_AE = {"rows": [], "stats": {"criticalValue": None}}


@pytest.mark.parametrize(
    "parse, raw, field",
    [
        (
            "_parse_drug_data",
            _drug_raw(_SHORT_PAGE, _EMPTY_PAGE, _EMPTY_AE),
            "indications",
        ),
        (
            "_parse_drug_data",
            _drug_raw(_EMPTY_PAGE, _SHORT_PAGE, _EMPTY_AE),
            "drugWarnings",
        ),
        (
            "_parse_target_data",
            _target_raw(_SHORT_PAGE, _EMPTY_PAGE),
            "drugAndClinicalCandidates",
        ),
        (
            "_parse_target_data",
            _target_raw(_EMPTY_PAGE, _SHORT_PAGE),
            "mousePhenotypes",
        ),
    ],
)
def test_complete_page_raises_when_rows_truncated(tmp_path, parse, raw, field):
    """A page that must be complete raises when count exceeds the rows returned."""
    client = OpenTargetsClient(cache_dir=tmp_path)
    with pytest.raises(DataSourceError, match=f"{field} returned 0 of 3 rows"):
        getattr(client, parse)(raw)


def test_parse_disease_drugs_raises_when_rows_truncated(tmp_path):
    """Disease drug candidates must be complete too."""
    client = OpenTargetsClient(cache_dir=tmp_path)
    with pytest.raises(
        DataSourceError, match="drugAndClinicalCandidates returned 0 of 3 rows"
    ):
        client._parse_disease_drugs(
            {"disease": {"drugAndClinicalCandidates": _SHORT_PAGE}}
        )


async def test_get_target_evidences_requests_capped_page(tmp_path):
    """Evidences request a 200-row page per pair; a larger count is the cap, not an error."""
    client = OpenTargetsClient(cache_dir=tmp_path)
    mock_gql = AsyncMock(
        return_value={
            "data": {
                "target": {
                    "evidences": {
                        "count": 5000,
                        "rows": [_evidence_row("EFO_A", "GoF", "protect")],
                    }
                }
            }
        }
    )
    with patch.object(client, "_graphql", mock_gql):
        result = await client.get_target_evidences("ENSG00000000001", ["EFO_A"])

    assert mock_gql.await_args.kwargs["variables"] == {
        "id": "ENSG00000000001",
        "efoIds": ["EFO_A"],
        "size": 200,
    }
    [record] = result["EFO_A"]
    assert record.disease_id == "EFO_A"
    assert record.direction_on_target == "GoF"
    assert record.direction_on_trait == "protect"


async def test_get_target_evidences_skips_query_size_error_uncached(tmp_path, caplog):
    """A pair failing with OT's query-size error returns [], logs a warning and is not cached; other pairs are kept."""
    client = OpenTargetsClient(cache_dir=tmp_path)

    async def fake_graphql(url, query, variables=None):
        if variables["efoIds"] == ["MONDO_0005070"]:
            raise DataSourceError(
                "open_targets",
                "GraphQL: ['bad response: Code: 62. DB::Exception: Max query size exceeded']",
            )
        return {
            "data": {
                "target": {
                    "evidences": {"rows": [_evidence_row("EFO_A", "GoF", "protect")]}
                }
            }
        }

    mock_gql = AsyncMock(side_effect=fake_graphql)
    with patch.object(client, "_graphql", mock_gql), caplog.at_level("WARNING"):
        result = await client.get_target_evidences(
            "ENSG00000157404", ["MONDO_0005070", "EFO_A"]
        )
        assert result["MONDO_0005070"] == []
        assert len(result["EFO_A"]) == 1
        assert mock_gql.await_count == 2

        # Second call: EFO_A comes from cache, the skipped pair is fetched again.
        await client.get_target_evidences("ENSG00000157404", ["MONDO_0005070", "EFO_A"])
        assert mock_gql.await_count == 3
        assert mock_gql.await_args.kwargs["variables"]["efoIds"] == ["MONDO_0005070"]

    assert "too large for ENSG00000157404 x MONDO_0005070" in caplog.text


async def test_get_target_evidences_other_graphql_error_raises(tmp_path):
    """Any GraphQL error other than the query-size one still raises."""
    client = OpenTargetsClient(cache_dir=tmp_path)
    mock_gql = AsyncMock(
        side_effect=DataSourceError(
            "open_targets", "GraphQL: ['Query is too complex.']"
        )
    )
    with patch.object(client, "_graphql", mock_gql):
        with pytest.raises(DataSourceError, match="Query is too complex"):
            await client.get_target_evidences("ENSG00000000001", ["EFO_A"])


# --- get_disease_records ---

_MS_NODE = {
    "id": "MONDO_0005301",
    "name": "multiple sclerosis",
    "obsoleteTerms": ["EFO_0003885"],
    "dbXRefs": ["DOID:2377", "MESH:D009103", "UMLS:C0026769"],
    "synonyms": [
        {"relation": "hasExactSynonym", "terms": ["Disseminated Sclerosis", "MS"]},
        {"relation": "hasNarrowSynonym", "terms": ["generalized multiple sclerosis"]},
    ],
}
_MYELOFIBROSIS_NODE = {
    "id": "MONDO_0044903",
    "name": "myelofibrosis",
    "obsoleteTerms": ["HP_0011974"],
    "dbXRefs": [],
    "synonyms": [{"relation": "hasExactSynonym", "terms": ["myelofibrosis"]}],
}


def _diseases_page(rows: list[dict]) -> dict:
    return {"data": {"diseases": {"count": len(rows), "rows": rows}}}


async def test_get_disease_records_parses_rows(tmp_path):
    client = OpenTargetsClient(cache_dir=tmp_path)
    with patch.object(
        client, "_graphql", new=AsyncMock(return_value=_diseases_page([_MS_NODE]))
    ):
        [record] = await client.get_disease_records(["MONDO_0005301"])

    assert record.id == "MONDO_0005301"
    assert record.label == "multiple sclerosis"
    assert record.retired_ids == ["EFO_0003885"]
    assert record.mesh_xrefs == ["D009103"]
    assert record.exact_synonyms == ["Disseminated Sclerosis", "MS"]


async def test_get_disease_records_returns_request_order(tmp_path):
    client = OpenTargetsClient(cache_dir=tmp_path)
    # Open Targets returns rows sorted by ID, not in request order.
    page = _diseases_page([_MS_NODE, _MYELOFIBROSIS_NODE])
    with patch.object(client, "_graphql", new=AsyncMock(return_value=page)):
        records = await client.get_disease_records(["MONDO_0044903", "MONDO_0005301"])

    assert [r.id for r in records] == ["MONDO_0044903", "MONDO_0005301"]
    assert [r.label for r in records] == ["myelofibrosis", "multiple sclerosis"]


async def test_get_disease_records_raises_on_missing_id(tmp_path):
    client = OpenTargetsClient(cache_dir=tmp_path)
    # A retired ID is omitted from the page without an error.
    with (
        patch.object(
            client, "_graphql", new=AsyncMock(return_value=_diseases_page([_MS_NODE]))
        ),
        pytest.raises(
            DataSourceError, match=r"not returned for IDs: \['EFO_0003885'\]"
        ),
    ):
        await client.get_disease_records(["MONDO_0005301", "EFO_0003885"])


async def test_get_disease_records_fetches_only_uncached_ids(tmp_path):
    client = OpenTargetsClient(cache_dir=tmp_path)
    with patch.object(
        client, "_graphql", new=AsyncMock(return_value=_diseases_page([_MS_NODE]))
    ):
        await client.get_disease_records(["MONDO_0005301"])

    second = AsyncMock(return_value=_diseases_page([_MYELOFIBROSIS_NODE]))
    with patch.object(client, "_graphql", new=second):
        records = await client.get_disease_records(["MONDO_0005301", "MONDO_0044903"])

    assert second.await_count == 1
    assert second.await_args.args[2]["ids"] == ["MONDO_0044903"]
    assert [r.id for r in records] == ["MONDO_0005301", "MONDO_0044903"]

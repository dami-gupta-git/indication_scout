"""Unit tests for the Disease models."""

import pytest

from indication_scout.models.model_disease import (
    Disease,
    MeshTerm,
    OpenTargetsDiseaseRecord,
    find_by_ontology_id,
)

MS_RAW = {
    "id": "MONDO_0005301",
    "name": "multiple sclerosis",
    "obsoleteTerms": ["EFO_0003885"],
    "dbXRefs": ["DOID:2377", "ICD10CM:G35", "MESH:D009103", "UMLS:C0026769"],
    "synonyms": [
        {"relation": "hasExactSynonym", "terms": ["Disseminated Sclerosis", "MS"]},
        {"relation": "hasNarrowSynonym", "terms": ["generalized multiple sclerosis"]},
    ],
}
MYELOFIBROSIS_RAW = {
    "id": "MONDO_0044903",
    "name": "myelofibrosis",
    "obsoleteTerms": ["HP_0011974"],
    "dbXRefs": [],
    "synonyms": [{"relation": "hasExactSynonym", "terms": ["myelofibrosis"]}],
}
PRIMARY_MYELOFIBROSIS_RAW = {
    "id": "MONDO_0009692",
    "name": "primary myelofibrosis",
    "obsoleteTerms": ["EFO_0002430"],
    "dbXRefs": ["MESH:D055728"],
    "synonyms": [{"relation": "hasExactSynonym", "terms": ["osteomyelofibrosis"]}],
}
POLYCYTHEMIA_RAW = {
    "id": "MONDO_0009891",
    "name": "acquired polycythemia vera",
    "obsoleteTerms": ["EFO_0002429"],
    "dbXRefs": ["MESH:D011087"],
    "synonyms": [{"relation": "hasExactSynonym", "terms": ["polycythemia vera"]}],
}
# The 26.09 record that replaced MONDO_0005301; 26.12 serves MONDO_0005301 again.
MS_MEASUREMENT_RAW = {
    "id": "EFO_0803536",
    "name": "multiple sclerosis symptom measurement",
    "obsoleteTerms": ["MONDO_0005301", "EFO_0003885"],
    "dbXRefs": [],
    "synonyms": [],
}


def _disease(
    internal_id: str, raw: dict, source: str, label: str | None = None
) -> Disease:
    record = OpenTargetsDiseaseRecord.from_open_targets(raw)
    return Disease.from_records(internal_id, [record], label or record.label, source)


def test_record_from_open_targets_reads_all_fields():
    record = OpenTargetsDiseaseRecord.from_open_targets(MS_RAW)

    assert record.id == "MONDO_0005301"
    assert record.label == "multiple sclerosis"
    assert record.retired_ids == ["EFO_0003885"]
    assert record.mesh_xrefs == ["D009103"]
    assert record.exact_synonyms == ["Disseminated Sclerosis", "MS"]


def test_record_coerces_nulls():
    record = OpenTargetsDiseaseRecord.from_open_targets(
        {
            "id": "MONDO_1",
            "name": "x",
            "obsoleteTerms": None,
            "dbXRefs": None,
            "synonyms": None,
        }
    )

    assert record.id == "MONDO_1"
    assert record.label == "x"
    assert record.retired_ids == []
    assert record.mesh_xrefs == []
    assert record.exact_synonyms == []


def test_from_records_sets_label_and_ids():
    ms = _disease("D0001", MS_RAW, "competitor")

    assert ms.internal_id == "D0001"
    assert ms.display_label == "multiple sclerosis"
    assert ms.source == "competitor"
    assert ms.aliases == []
    assert ms.mesh is None
    assert ms.current_ids() == ["MONDO_0005301"]
    assert ms.retired_ids() == ["EFO_0003885"]


@pytest.mark.parametrize(
    "ontology_id, has_current, has_any",
    [
        ("MONDO_0005301", True, True),
        ("EFO_0003885", False, True),
        ("MONDO_0009891", False, False),
    ],
)
def test_has_id_matches_current_and_retired(ontology_id, has_current, has_any):
    ms = _disease("D0001", MS_RAW, "competitor")

    assert ms.has_current_id(ontology_id) is has_current
    assert ms.has_id(ontology_id) is has_any


def test_current_id_wins_over_retired():
    measurement = _disease("D0001", MS_MEASUREMENT_RAW, "competitor")
    ms = _disease("D0002", MS_RAW, "competitor")
    table = [measurement, ms]

    assert measurement.has_current_id("MONDO_0005301") is False
    assert find_by_ontology_id(table, "MONDO_0005301") is ms
    assert find_by_ontology_id(table, "EFO_0803536") is measurement
    assert find_by_ontology_id(table, "MONDO_0009891") is None


def test_stored_id_retired_on_two_candidates_raises():
    table = [
        _disease("D0001", MS_MEASUREMENT_RAW, "competitor"),
        _disease("D0002", MS_RAW, "competitor"),
    ]

    with pytest.raises(ValueError, match="EFO_0003885 matches 2 candidates"):
        find_by_ontology_id(table, "EFO_0003885")


def test_absorb_keeps_survivor_identity():
    survivor = _disease("D0001", MYELOFIBROSIS_RAW, "competitor")
    survivor.mesh = MeshTerm(
        descriptor_id="D055728", heading="Primary Myelofibrosis", route="label"
    )
    absorbed = _disease("D0002", PRIMARY_MYELOFIBROSIS_RAW, "mechanism")

    survivor.absorb(absorbed)

    assert survivor.internal_id == "D0001"
    assert survivor.display_label == "myelofibrosis"
    assert survivor.mesh == MeshTerm(
        descriptor_id="D055728", heading="Primary Myelofibrosis", route="label"
    )
    assert survivor.current_ids() == ["MONDO_0044903", "MONDO_0009692"]
    assert survivor.retired_ids() == ["HP_0011974", "EFO_0002430"]
    assert survivor.aliases == ["primary myelofibrosis"]
    assert survivor.source == "both"


def test_absorb_skips_duplicate_record():
    survivor = _disease("D0001", MYELOFIBROSIS_RAW, "competitor")
    absorbed = _disease("D0002", PRIMARY_MYELOFIBROSIS_RAW, "mechanism")

    survivor.absorb(absorbed)
    survivor.absorb(absorbed)

    assert survivor.current_ids() == ["MONDO_0044903", "MONDO_0009692"]
    assert survivor.aliases == ["primary myelofibrosis"]


@pytest.mark.parametrize(
    "survivor_source, absorbed_source, expected",
    [
        ("competitor", "mechanism", "both"),
        ("competitor", "competitor", "competitor"),
        ("mechanism", "mechanism", "mechanism"),
        ("both", "mechanism", "both"),
    ],
)
def test_absorb_merges_sources(survivor_source, absorbed_source, expected):
    survivor = _disease("D0001", MYELOFIBROSIS_RAW, survivor_source)

    survivor.absorb(_disease("D0002", PRIMARY_MYELOFIBROSIS_RAW, absorbed_source))

    assert survivor.source == expected


def test_graph_record_is_named_record():
    merged = _disease("D0001", MYELOFIBROSIS_RAW, "competitor")
    merged.absorb(_disease("D0002", PRIMARY_MYELOFIBROSIS_RAW, "mechanism"))
    renamed = _disease(
        "D0003", POLYCYTHEMIA_RAW, "competitor", label="polycythemia vera"
    )
    unnamed = _disease(
        "D0004", MYELOFIBROSIS_RAW, "competitor", label="bone marrow fibrosis"
    )
    unnamed.absorb(_disease("D0005", PRIMARY_MYELOFIBROSIS_RAW, "mechanism"))

    assert merged.graph_record().id == "MONDO_0044903"
    assert renamed.graph_record().id == "MONDO_0009891"
    assert unnamed.graph_record() is None

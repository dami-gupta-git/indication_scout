"""Unit tests for EvidenceSummary — direction modeled separately from strength."""

import pytest

from indication_scout.models.model_evidence_summary import EvidenceSummary


def test_defaults_strength_and_direction_none():
    es = EvidenceSummary()
    assert es.summary == ""
    assert es.study_count == 0
    assert es.strength == "none"
    assert es.direction == "none"
    assert es.is_observational is None
    assert es.is_animal_only is None
    assert es.key_findings == []
    assert es.supporting_pmids == []
    assert es.contradicting_pmids == []
    assert es.safety_summary == ""
    assert es.safety_pmids == []


@pytest.mark.parametrize("value", [True, False, None])
def test_is_observational_preserves_explicit_value(value):
    # The design fact must round-trip exactly — None (undetermined) must NOT be coerced
    # to a guess, since that would let the supervisor mislabel study design.
    es = EvidenceSummary(is_observational=value)
    assert es.is_observational is value


@pytest.mark.parametrize("value", [True, False, None])
def test_is_animal_only_preserves_explicit_value(value):
    # None (nothing to grade) must NOT be coerced — a fabricated animal-only verdict would
    # wrongly demote or rescue a candidate. Round-trips exactly.
    es = EvidenceSummary(is_animal_only=value)
    assert es.is_animal_only is value


def test_missing_is_observational_in_old_cache_defaults_none():
    # Old cached JSON has no `is_observational` key — defaults to None (undetermined),
    # the safe value (never a fabricated "observational").
    es = EvidenceSummary(**{"summary": "x", "strength": "strong"})
    assert es.is_observational is None
    # Same for is_animal_only — a cache written before the field existed defaults to None.
    assert es.is_animal_only is None


def test_strong_contradicts_disproven_hypothesis():
    # The core new state: lots of good evidence that the drug FAILS.
    es = EvidenceSummary(
        summary="Gefitinib showed no benefit in colorectal cancer (PMID: 16062074).",
        study_count=4,
        strength="strong",
        direction="contradicts",
        key_findings=["Phase II RCT: no PFS benefit (PMID: 16062074)"],
        supporting_pmids=[],
        contradicting_pmids=["16062074", "18667394", "16361624", "20204674"],
    )
    assert es.strength == "strong"
    assert es.direction == "contradicts"
    assert es.supporting_pmids == []
    assert es.contradicting_pmids == ["16062074", "18667394", "16361624", "20204674"]


def test_contradicting_pmids_coerced_to_str():
    es = EvidenceSummary(
        strength="moderate",
        direction="contradicts",
        contradicting_pmids=[16062074, 18667394],
    )
    assert es.contradicting_pmids == ["16062074", "18667394"]


def test_missing_direction_in_old_cache_defaults_none():
    # Old cached JSON has no `direction` key — coerce to default "none", not crash.
    old_cache = {
        "summary": "supports (PMID: 12345678)",
        "study_count": 3,
        "strength": "moderate",
        "supporting_pmids": ["12345678"],
    }
    es = EvidenceSummary(**old_cache)
    assert es.direction == "none"
    assert es.strength == "moderate"
    assert es.contradicting_pmids == []


def test_safety_pmids_coerced_to_str():
    es = EvidenceSummary(
        safety_summary="Rofecoxib increased cardiovascular thrombotic events (PMID: 11696466).",
        safety_pmids=[11696466],
    )
    assert es.safety_pmids == ["11696466"]


def test_missing_safety_fields_in_old_cache_defaults_empty():
    # Old cached JSON predates safety_search — no safety_* keys. Must default to ""/[]/None
    # (never assessed), NOT be coerced to a fabricated "no signal"/"no harm" claim.
    old_cache = {
        "summary": "supports (PMID: 12345678)",
        "study_count": 3,
        "strength": "moderate",
        "supporting_pmids": ["12345678"],
    }
    es = EvidenceSummary(**old_cache)
    assert es.safety_summary == ""
    assert es.safety_pmids == []
    assert es.safety_severity is None
    assert es.indication_harm is None
    assert es.indication_harm_summary == ""
    assert es.indication_harm_pmids == []


def test_indication_harm_fields_and_pmid_coercion():
    es = EvidenceSummary(
        indication_harm=True,
        indication_harm_summary="CV events in colorectal adenoma prevention (PMID: 15713943).",
        indication_harm_pmids=[15713943],
    )
    assert es.indication_harm is True
    assert es.indication_harm_summary.startswith("CV events")
    assert es.indication_harm_pmids == ["15713943"]


@pytest.mark.parametrize(
    "evidence_basis, strength, direction, expected",
    [
        ("approved", "none", "none", "Already-approved sub-indication"),
        ("class_level", "none", "none", "Drug class only"),
        ("none", "none", "none", "None"),
        ("drug_specific", "moderate", "none", "Moderate"),
    ],
)
def test_status_basis_and_no_direction(evidence_basis, strength, direction, expected):
    es = EvidenceSummary(
        evidence_basis=evidence_basis, strength=strength, direction=direction
    )
    assert es.status == expected
    assert es.model_dump()["status"] == expected


@pytest.mark.parametrize(
    "strength, direction, is_animal_only, expected",
    [
        ("strong", "supports", False, "Strong · supports"),
        ("moderate", "mixed", None, "Moderate · mixed"),
        ("weak", "contradicts", False, "Weak · against"),
        ("weak", "supports", True, "Weak · supports · animal only"),
    ],
)
def test_status_strength_and_direction(strength, direction, is_animal_only, expected):
    es = EvidenceSummary(
        evidence_basis="drug_specific",
        strength=strength,
        direction=direction,
        is_animal_only=is_animal_only,
    )
    assert es.status == expected
    assert es.model_dump()["status"] == expected

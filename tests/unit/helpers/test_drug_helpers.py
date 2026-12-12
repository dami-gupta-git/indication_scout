"""Unit tests for helpers/drug_helpers."""

from datetime import date
from unittest.mock import AsyncMock, patch

import pytest

from indication_scout.helpers.drug_helpers import (
    DrugIntake,
    normalize_drug_name,
    seed_drug_intake,
)
from indication_scout.models.model_chembl import MoleculeData, MoleculeSynonym


@pytest.mark.parametrize(
    "input_name, expected",
    [
        ("Dextromethorphan Hydrobromide", "dextromethorphan"),
        ("Sertraline Hydrochloride", "sertraline"),
        ("Morphine Sulfate", "morphine"),
        ("Imatinib Mesylate", "imatinib"),
        ("Metoprolol Tartrate", "metoprolol"),
    ],
)
def test_strips_salt_suffix_group1(input_name, expected):
    assert normalize_drug_name(input_name) == expected


@pytest.mark.parametrize(
    "input_name, expected",
    [
        ("Enalapril Maleate", "enalapril"),
        ("Codeine Phosphate", "codeine"),
        ("Metoprolol Succinate", "metoprolol"),
        ("Semaglutide", "semaglutide"),
        ("ibuprofen", "ibuprofen"),
    ],
)
def test_strips_salt_suffix_group2(input_name, expected):
    assert normalize_drug_name(input_name) == expected


@pytest.mark.parametrize(
    "input_name, expected",
    [
        # "sulfate" only stripped at end — "sulfated" should not match
        ("Heparin Sulfated", "heparin sulfated"),
        # "acetate" is not in SALT_SUFFIXES — second word should be kept
        ("Medroxyprogesterone Acetate", "medroxyprogesterone acetate"),
    ],
)
def test_does_not_strip_non_salt_suffix(input_name, expected):
    assert normalize_drug_name(input_name) == expected


def test_drug_intake_populated_fields():
    intake = DrugIntake(
        chembl_id="CHEMBL1431",
        aliases=["metformin", "glucophage"],
        research_codes=["la-6023"],
        molecule_type="Small molecule",
        names_without_codes=["metformin"],
        first_approval=1995,
        approved_indications=["type 2 diabetes mellitus"],
    )
    assert intake.chembl_id == "CHEMBL1431"
    assert intake.aliases == ["metformin", "glucophage"]
    assert intake.research_codes == ["la-6023"]
    assert intake.molecule_type == "Small molecule"
    assert intake.names_without_codes == ["metformin"]
    assert intake.first_approval == 1995
    assert intake.approved_indications == ["type 2 diabetes mellitus"]


def test_drug_intake_defaults_when_empty():
    intake = DrugIntake(chembl_id="CHEMBL25")
    assert intake.chembl_id == "CHEMBL25"
    assert intake.aliases == []
    assert intake.research_codes == []
    assert intake.molecule_type == ""
    assert intake.names_without_codes == []
    assert intake.first_approval is None
    assert intake.approved_indications == []


def test_drug_intake_coerces_none_to_defaults():
    # coerce_nones: None for a field whose default is non-None becomes that default. first_approval's
    # default IS None (genuinely optional), so a None stays None — not fabricated.
    intake = DrugIntake(
        chembl_id="CHEMBL1431",
        aliases=None,
        research_codes=None,
        molecule_type=None,
        names_without_codes=None,
        first_approval=None,
        approved_indications=None,
    )
    assert intake.chembl_id == "CHEMBL1431"
    assert intake.aliases == []
    assert intake.research_codes == []
    assert intake.molecule_type == ""
    assert intake.names_without_codes == []
    assert intake.first_approval is None
    assert intake.approved_indications == []


async def test_seed_drug_intake_research_codes(tmp_path):
    """The intake carries the research codes of the molecule it fetches for first_approval."""
    molecule = MoleculeData(
        molecule_chembl_id="CHEMBL4297477",
        pref_name="brepocitinib",
        molecule_type="Small molecule",
        first_approval=2026,
        molecule_synonyms=[
            MoleculeSynonym(molecule_synonym="brepocitinib", syn_type="INN"),
            MoleculeSynonym(molecule_synonym="pf-06700841", syn_type="RESEARCH_CODE"),
        ],
    )
    with (
        patch(
            "indication_scout.data_sources.chembl.resolve_drug_name",
            new=AsyncMock(return_value="CHEMBL4297477"),
        ),
        patch(
            "indication_scout.data_sources.chembl.get_all_drug_names",
            new=AsyncMock(return_value=["brepocitinib", "pf-06700841"]),
        ),
        patch(
            "indication_scout.data_sources.chembl.ChEMBLClient.get_molecule",
            new=AsyncMock(return_value=molecule),
        ),
    ):
        # A cutoff keeps the approved-indication step on the hardcoded table, so no label lookup runs.
        intake = await seed_drug_intake("brepocitinib", tmp_path, date(2020, 1, 1))

    assert intake.chembl_id == "CHEMBL4297477"
    assert intake.aliases == ["brepocitinib", "pf-06700841"]
    assert intake.research_codes == ["pf-06700841"]
    assert intake.molecule_type == "Small molecule"
    assert intake.names_without_codes == ["brepocitinib"]
    assert intake.first_approval == 2026
    assert intake.approved_indications == []

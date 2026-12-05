import os
from datetime import date
from pathlib import Path

import pytest

from indication_scout.data_sources.open_targets_archive import (
    ArchiveMolecule,
    OpenTargetsArchive,
    select_archive_release,
)
from indication_scout.models.model_open_targets import EvidenceRecord


async def test_archive_contract(tmp_path: Path) -> None:
    archive_root = os.environ.get("SCOUT_TEST_OT_ARCHIVE_ROOT")
    if archive_root is None:
        pytest.skip(
            "Set SCOUT_TEST_OT_ARCHIVE_ROOT to a local Open Targets 24.09 archive."
        )
    release = select_archive_release(date(2025, 2, 15))
    client = OpenTargetsArchive(Path(archive_root), release, tmp_path)

    assert client.resolve_molecule("CHEMBL1195") == ArchiveMolecule(
        id="CHEMBL1195",
        name="PROPOXYCAINE",
        parentId=None,
        childChemblIds=["CHEMBL1769"],
        synonyms=["Propoxycaine"],
        tradeNames=[],
        yearOfFirstApproval=1982,
    )
    evidence = await client.get_target_evidences("ENSG00000010327", ["EFO_0022335"])
    assert (
        EvidenceRecord(
            disease_id="EFO_0022335",
            datatype_id="genetic_association",
            score=0.26977330000128213,
            direction_on_target="LoF",
            direction_on_trait="protect",
            variant_functional_consequence=None,
        )
        in evidence["EFO_0022335"]
    )

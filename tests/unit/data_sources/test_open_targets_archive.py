import asyncio
from dataclasses import replace
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from langchain_core.messages import ToolMessage

from indication_scout.agents.mechanism.mechanism_tools import build_mechanism_tools
from indication_scout.data_sources.open_targets_archive import (
    ArchiveMolecule,
    ArchiveRelease,
    ArchiveUnavailable,
    OpenTargetsArchive,
    select_archive_release,
)
from indication_scout.models.model_disease import Disease
from indication_scout.services.retrieval import RetrievalService
from scripts.validation.gen_seed_candidate_recall import _merged_for_drug


@pytest.mark.parametrize(
    ("cutoff", "release_id", "published_on", "next_published_on"),
    [
        ("2024-06-19", "24.03", "2024-03-20", "2024-06-19"),
        ("2024-09-18", "24.06", "2024-06-19", "2024-09-18"),
        ("2024-09-19", "24.09", "2024-09-18", "2025-03-19"),
        ("2025-03-19", "24.09", "2024-09-18", "2025-03-19"),
        ("2025-12-10", "25.09", "2025-09-17", "2025-12-10"),
    ],
)
def test_selects_latest_release_strictly_before_cutoff(
    cutoff: str, release_id: str, published_on: str, next_published_on: str
) -> None:
    release = select_archive_release(date.fromisoformat(cutoff))
    assert release.release_id == release_id
    assert release.published_on == date.fromisoformat(published_on)
    assert release.next_published_on == date.fromisoformat(next_published_on)


@pytest.mark.parametrize(
    ("cutoff", "release_id", "published_on", "next_published_on"),
    [
        ("2021-02-18", "21.02", "2021-02-17", "2021-04-29"),
        ("2021-11-10", "21.09", "2021-09-30", "2021-11-29"),
        ("2022-02-28", "21.11", "2021-11-29", "2022-02-28"),
        ("2022-12-16", "22.11", "2022-11-24", "2023-02-22"),
        ("2023-03-21", "23.02", "2023-02-22", "2023-06-26"),
    ],
)
def test_selects_competitor_only_release(
    cutoff: str, release_id: str, published_on: str, next_published_on: str
) -> None:
    release = select_archive_release(date.fromisoformat(cutoff))
    assert release.release_id == release_id
    assert release.published_on == date.fromisoformat(published_on)
    assert release.next_published_on == date.fromisoformat(next_published_on)
    assert release.has_direction_of_effect is False


@pytest.mark.parametrize(
    ("cutoff", "release_id", "published_on", "next_published_on"),
    [
        ("2019-09-24", "19.06", "2019-06-27", "2019-09-24"),
        ("2019-11-28", "19.09", "2019-09-24", "2019-11-28"),
        ("2020-09-24", "20.06", "2020-06-17", "2020-09-24"),
        ("2020-11-26", "20.09", "2020-09-24", "2020-11-26"),
        ("2021-02-17", "20.11", "2020-11-26", "2021-02-17"),
    ],
)
def test_selects_packed_competitor_release(
    cutoff: str, release_id: str, published_on: str, next_published_on: str
) -> None:
    release = select_archive_release(date.fromisoformat(cutoff))
    assert release.release_id == release_id
    assert release.published_on == date.fromisoformat(published_on)
    assert release.next_published_on == date.fromisoformat(next_published_on)
    assert release.has_direction_of_effect is False


@pytest.mark.parametrize(
    ("cutoff", "release_id", "published_on", "next_published_on"),
    [
        ("2021-09-30", "21.06", "2021-06-30", "2021-09-30"),
        ("2022-04-29", "22.04", "2022-04-28", "2022-06-24"),
        ("2022-10-01", "22.09", "2022-09-29", "2022-11-24"),
        ("2023-07-01", "23.06", "2023-06-26", "2023-09-21"),
        ("2024-03-20", "23.12", "2023-11-30", "2024-03-20"),
    ],
)
def test_selects_release_filling_a_former_gap(
    cutoff: str, release_id: str, published_on: str, next_published_on: str
) -> None:
    release = select_archive_release(date.fromisoformat(cutoff))
    assert release.release_id == release_id
    assert release.published_on == date.fromisoformat(published_on)
    assert release.next_published_on == date.fromisoformat(next_published_on)
    assert release.has_direction_of_effect is False


@pytest.mark.parametrize(
    "cutoff",
    [
        "2019-11-29",
        "2025-03-20",
        "2025-12-11",
    ],
)
def test_does_not_skip_across_an_unsupported_release(cutoff: str) -> None:
    with pytest.raises(ArchiveUnavailable, match=cutoff):
        select_archive_release(date.fromisoformat(cutoff))


def test_archive_molecule_uses_recorded_names_when_preferred_name_is_null() -> None:
    molecule = ArchiveMolecule(
        id="CHEMBL1",
        name=None,
        parentId=None,
        childChemblIds=None,
        tradeNames=["Trade name"],
        synonyms=["Synonym", "Trade name"],
        yearOfFirstApproval=None,
    )

    assert molecule.names == ["Trade name", "Synonym"]


def test_reports_unavailable_release_or_dataset(tmp_path: Path) -> None:
    pytest.importorskip("pyarrow")
    release = select_archive_release(date(2025, 2, 15))
    with pytest.raises(
        ArchiveUnavailable, match="molecule: expected 200 shards, found 0"
    ):
        OpenTargetsArchive(tmp_path, release, tmp_path / "cache")


def _write_archive(
    root: Path, release: ArchiveRelease, *, phase: float, direction: str | None
) -> ArchiveRelease:
    from pyarrow import Table
    from pyarrow.parquet import write_table

    target = "ENSG00000000001"
    disease = "EFO_0000010"
    other = "EFO_0000020"
    compound = {
        "parentId": None,
        "childChemblIds": [],
        "tradeNames": [],
        "synonyms": [],
        "yearOfFirstApproval": None,
    }
    association = {"targetId": target, "diseaseId": disease, "score": 0.96}
    datasets = {
        "molecule": [
            {
                "id": "CHEMBL1",
                "name": "Benchmark Drug",
                **compound,
                "childChemblIds": ["CHEMBL11"],
            },
            {
                "id": "CHEMBL11",
                "name": "Benchmark Drug Salt",
                **compound,
                "parentId": "CHEMBL1",
            },
        ],
        "mechanismOfAction": [
            {
                "chemblIds": ["CHEMBL1"],
                "targets": [target],
                "actionType": "AGONIST",
                "mechanismOfAction": "Test target agonist",
            }
        ],
        "targets": [
            {
                "id": target,
                "approvedSymbol": "TEST",
                "functionDescriptions": ["Test function."],
            }
        ],
        "diseases": [
            {
                "id": disease,
                "name": "Mechanism disease",
                "description": "Mechanism description.",
            },
            {
                "id": other,
                "name": "Competitor disease",
                "description": "Competitor description.",
            },
        ],
        "knownDrugsAggregated": [
            {
                "drugId": "CHEMBL2",
                "targetId": target,
                "diseaseId": other,
                "phase": phase,
                "prefName": "Rival",
            },
            {
                "drugId": "CHEMBL11",
                "targetId": target,
                "diseaseId": other,
                "phase": 4.0,
                "prefName": "Benchmark Drug Salt",
            },
        ],
        "associationByOverallIndirect": [association],
        "associationByDatatypeIndirect": [
            {**association, "datatypeId": "genetic_association"}
        ],
        "associationByDatasourceIndirect": [
            {**association, "datasourceId": "gene_burden"},
            {**association, "datasourceId": "chembl"},
        ],
        "evidence/sourceId=gene_burden": [
            {
                **association,
                "id": "evidence-id",
                "datatypeId": "genetic_association",
                "variantEffect": "LoF",
                "directionOnTrait": direction,
            }
        ],
    }
    # A study on only the input drug's salt can itself leave a zero-rival candidate.
    # Use a distinct fixture case for family lookup and keep this row scoped to a different target.
    datasets["knownDrugsAggregated"][1]["targetId"] = "ENSG00000000002"
    if not release.has_direction_of_effect:
        legacy_competitors = datasets["knownDrugsAggregated"]
        legacy_competitors.extend(
            [
                {**legacy_competitors[0], "phase": 0.0},
                {
                    "drugId": "CHEMBL3",
                    "targetId": target,
                    "diseaseId": disease,
                    "phase": 0.0,
                    "prefName": "Unresolved stage",
                },
            ]
        )
        datasets = {
            name: rows for name, rows in datasets.items() if name in release.part_counts
        }
    for dataset, rows in datasets.items():
        logical_name, _, partition = dataset.partition("/")
        folder = (
            root
            / release.release_id
            / release.output_directory
            / release.dataset_directories[logical_name]
            / partition
        )
        folder.mkdir(parents=True)
        filename = (
            "disease.parquet" if folder.name == "disease" else "part-00000.parquet"
        )
        write_table(Table.from_pylist(rows), folder / filename)
    return replace(release, part_counts=dict.fromkeys(datasets, 1))


async def test_seed_routes_use_one_archive_and_reject_live_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("pyarrow")
    release = select_archive_release(date(2025, 2, 15))
    earlier = _write_archive(tmp_path, release, phase=2.0, direction=None)
    later = _write_archive(
        tmp_path,
        select_archive_release(date(2025, 10, 30)),
        phase=3.0,
        direction="risk",
    )
    archive_cache = tmp_path / "cache"
    early_client = OpenTargetsArchive(tmp_path, earlier, archive_cache)
    late_client = OpenTargetsArchive(tmp_path, later, archive_cache)
    legacy_release = select_archive_release(date(2022, 3, 28))
    assert legacy_release.release_id == "22.02"
    assert legacy_release.published_on == date(2022, 2, 28)
    assert legacy_release.next_published_on == date(2022, 4, 28)
    legacy = _write_archive(tmp_path, legacy_release, phase=3.0, direction=None)
    legacy_client = OpenTargetsArchive(tmp_path, legacy, archive_cache)

    def stub_agent(
        *, llm: object, date_before: date, archive: OpenTargetsArchive
    ) -> SimpleNamespace:
        assert archive.release.has_direction_of_effect
        tools = {
            tool.name: tool
            for tool in build_mechanism_tools(date_before, archive=archive)
        }

        async def invoke(args: dict) -> dict[str, list[ToolMessage]]:
            del args
            calls = [
                ("get_drug", {"drug_name": "Benchmark Drug"}),
                ("get_target_associations", {"target_symbol": "TEST"}),
                ("finalize_analysis", {"summary": "Archived target."}),
            ]
            return {
                "messages": [
                    await tools[name].ainvoke(
                        {"name": name, "args": values, "id": name, "type": "tool_call"}
                    )
                    for name, values in calls
                ]
            }

        return SimpleNamespace(ainvoke=invoke)

    async def reject_live(*args: object, **kwargs: object) -> None:
        raise AssertionError("Unexpected live database read")

    monkeypatch.setattr(
        "indication_scout.agents.supervisor.supervisor_tools.build_mechanism_agent",
        stub_agent,
    )
    monkeypatch.setattr(
        "indication_scout.services.retrieval.merge_duplicate_diseases",
        AsyncMock(return_value=[]),
    )
    monkeypatch.setattr(
        "indication_scout.agents.supervisor.candidate_dedup.merge_duplicate_diseases",
        AsyncMock(return_value=[]),
    )
    monkeypatch.setattr(
        "indication_scout.data_sources.open_targets.OpenTargetsClient._request",
        reject_live,
    )
    monkeypatch.setattr(
        "indication_scout.data_sources.chembl.resolve_drug_name", reject_live
    )
    monkeypatch.setattr(
        "indication_scout.data_sources.open_targets.get_drug_family_chembl_ids",
        reject_live,
    )

    async def candidates(client: OpenTargetsArchive, cutoff: date) -> list[Disease]:
        return await _merged_for_drug(
            MagicMock(),
            RetrievalService(archive_cache, archive=client),
            MagicMock(),
            "Benchmark Drug",
            cutoff,
            archive=client,
        )

    expected = [
        Disease(
            name="competitor disease",
            internal_id="C0001",
            source="competitor",
            ot_ids=["EFO_0000020"],
        ),
        Disease(
            name="mechanism disease",
            internal_id="M0001",
            source="mechanism",
            ot_ids=["EFO_0000010"],
        ),
    ]
    assert await candidates(late_client, date(2025, 10, 30)) == expected
    assert await candidates(early_client, date(2025, 2, 15)) == []
    assert (
        await asyncio.wait_for(candidates(legacy_client, date(2022, 3, 28)), timeout=5)
        == expected[:1]
    )
    with pytest.raises(ArchiveUnavailable, match="22.02 has no direction-of-effect"):
        await legacy_client.get_target_evidences("ENSG00000000001", ["EFO_0000010"])
    assert await candidates(late_client, date(2025, 10, 30)) == expected
    assert early_client.resolve_molecule("Benchmark Drug Salt") == ArchiveMolecule(
        id="CHEMBL1",
        name="Benchmark Drug",
        parentId=None,
        childChemblIds=["CHEMBL11"],
        tradeNames=[],
        synonyms=[],
        yearOfFirstApproval=None,
    )
    assert await early_client._drug_family_ids("CHEMBL1") == {"CHEMBL1", "CHEMBL11"}

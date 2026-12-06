"""Read the archived Open Targets datasets used by candidate discovery."""

from __future__ import annotations

import asyncio
from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, Field, ValidationError

from indication_scout.config import get_settings
from indication_scout.constants import OPEN_TARGETS_EVIDENCES_PAGE_SIZE
from indication_scout.data_sources.base_client import DataSourceError
from indication_scout.data_sources.open_targets import OpenTargetsClient
from indication_scout.models.model_open_targets import (
    Association,
    ClinicalDisease,
    DrugData,
    DrugSummary,
    EvidenceRecord,
    TargetData,
)

if TYPE_CHECKING:
    from pyarrow import Table
    from pyarrow.dataset import FileSystemDataset


class ArchiveUnavailable(DataSourceError):
    """A benchmark case cannot be reconstructed from the available archive."""

    def __init__(self, message: str) -> None:
        super().__init__("open_targets_archive", message)


@dataclass(frozen=True)
class ArchiveRelease:
    release_id: str
    published_on: date
    next_published_on: date
    output_directory: str
    dataset_directories: dict[str, str]
    part_counts: dict[str, int]
    has_direction_of_effect: bool

    def covers(self, cutoff: date) -> bool:
        return self.published_on < cutoff <= self.next_published_on


_MOLECULE = "molecule"
_MECHANISM = "mechanismOfAction"
_DISEASES = "diseases"
_TARGETS = "targets"
_COMPETITORS = "knownDrugsAggregated"
_OVERALL = "associationByOverallIndirect"
_DATATYPE = "associationByDatatypeIndirect"
_DATASOURCE = "associationByDatasourceIndirect"
_EVIDENCE = "evidence"
_PACKED_DRUGS = "packed_drugs"

_LEGACY_DIRECTORIES = {
    name: name
    for name in (
        _MOLECULE,
        _MECHANISM,
        _DISEASES,
        _TARGETS,
        _COMPETITORS,
        _OVERALL,
        _DATATYPE,
        _DATASOURCE,
        _EVIDENCE,
    )
}
_PACKED_DIRECTORIES = {
    _PACKED_DRUGS: "drug-data",
    _DISEASES: "efo-data",
    _TARGETS: "gene-data",
}
_SNAPSHOT_PART_COUNTS = {_PACKED_DRUGS: 1, _DISEASES: 1, _TARGETS: 1}

_DIRECTORIES_21_02 = {
    _MOLECULE: "drugs/drug",
    _MECHANISM: "drugs/mechanism_of_action",
    _TARGETS: "targets",
    _DISEASES: "diseases",
    _COMPETITORS: "knownDrugs",
}
_MODERN_DIRECTORIES = {
    _MOLECULE: "drug_molecule",
    _MECHANISM: "drug_mechanism_of_action",
    _DISEASES: "disease",
    _TARGETS: "target",
    _COMPETITORS: "known_drug",
    _OVERALL: "association_by_overall_indirect",
    _DATATYPE: "association_by_datatype_indirect",
    _DATASOURCE: "association_by_datasource_indirect",
    _EVIDENCE: "evidence",
}

# Counts from EMBL-EBI's public release listings. Competitor-only releases use
# the five drug, target, and disease datasets read by competitor discovery.
_COUNTS_21_02 = {
    _MOLECULE: 34,
    _MECHANISM: 35,
    _TARGETS: 26,
    _DISEASES: 10,
    _COMPETITORS: 35,
}
_COUNTS_21_09 = {
    _MOLECULE: 102,
    _MECHANISM: 126,
    _DISEASES: 16,
    _TARGETS: 200,
    _COMPETITORS: 123,
}
_COUNTS_21_11 = {
    _MOLECULE: 100,
    _MECHANISM: 127,
    _DISEASES: 16,
    _TARGETS: 200,
    _COMPETITORS: 123,
}
_COUNTS_22_02 = {
    _MOLECULE: 102,
    _MECHANISM: 125,
    _DISEASES: 16,
    _TARGETS: 200,
    _COMPETITORS: 119,
}
_COMPETITOR_COUNTS_200 = dict.fromkeys(
    (_MOLECULE, _MECHANISM, _DISEASES, _TARGETS, _COMPETITORS), 200
)

# Mechanism-capable releases also use the association and evidence datasets.
_COUNTS_2024 = {
    **_COMPETITOR_COUNTS_200,
    _OVERALL: 200,
    _DATATYPE: 200,
    _DATASOURCE: 200,
    **{
        f"{_EVIDENCE}/sourceId={source}": count
        for source, count in {
            "cancer_biomarkers": 200,
            "cancer_gene_census": 200,
            "chembl": 200,
            "clingen": 200,
            "crispr": 187,
            "crispr_screen": 200,
            "europepmc": 200,
            "eva": 200,
            "eva_somatic": 200,
            "expression_atlas": 200,
            "gene2phenotype": 200,
            "gene_burden": 200,
            "genomics_england": 200,
            "impc": 200,
            "intogen": 200,
            "orphanet": 200,
            "ot_genetics_portal": 200,
            "progeny": 168,
            "reactome": 200,
            "slapenrich": 200,
            "sysbio": 171,
            "uniprot_literature": 200,
            "uniprot_variants": 200,
        }.items()
    },
}

_COUNTS_25_09 = {
    _MOLECULE: 1,
    _MECHANISM: 1,
    _DISEASES: 1,
    _TARGETS: 10,
    _COMPETITORS: 2,
    _OVERALL: 20,
    _DATATYPE: 20,
    _DATASOURCE: 20,
    **{
        f"{_EVIDENCE}/sourceId={source}": count
        for source, count in {
            "cancer_biomarkers": 100,
            "cancer_gene_census": 100,
            "chembl": 100,
            "clingen": 100,
            "crispr": 100,
            "crispr_screen": 100,
            "europepmc": 100,
            "eva": 100,
            "eva_somatic": 100,
            "expression_atlas": 100,
            "gene2phenotype": 100,
            "gene_burden": 100,
            "genomics_england": 100,
            "gwas_credible_sets": 100,
            "impc": 100,
            "intogen": 100,
            "orphanet": 100,
            "progeny": 98,
            "reactome": 100,
            "slapenrich": 100,
            "sysbio": 96,
            "uniprot_literature": 100,
            "uniprot_variants": 100,
        }.items()
    },
}

# Publication dates from the Open Targets release notes. Stop at the next actual release,
# including when its data is outside the benchmark's supported set.
_SUPPORTED_RELEASES = (
    ArchiveRelease(
        "19.06",
        date(2019, 6, 27),
        date(2019, 9, 24),
        "output/es_snapshot_parquet",
        _PACKED_DIRECTORIES,
        _SNAPSHOT_PART_COUNTS,
        has_direction_of_effect=False,
    ),
    ArchiveRelease(
        "19.09",
        date(2019, 9, 24),
        date(2019, 11, 28),
        "output/es_snapshot_parquet",
        _PACKED_DIRECTORIES,
        _SNAPSHOT_PART_COUNTS,
        has_direction_of_effect=False,
    ),
    ArchiveRelease(
        "20.06",
        date(2020, 6, 17),
        date(2020, 9, 24),
        "output/parquet",
        {
            _PACKED_DRUGS: "drug_parquet",
            _DISEASES: "efo_parquet",
            _TARGETS: "gene_parquet",
        },
        {_PACKED_DRUGS: 7, _DISEASES: 50, _TARGETS: 64},
        has_direction_of_effect=False,
    ),
    ArchiveRelease(
        "20.09",
        date(2020, 9, 24),
        date(2020, 11, 26),
        "output/etl-input/parquet",
        _PACKED_DIRECTORIES,
        {_PACKED_DRUGS: 12, _DISEASES: 49, _TARGETS: 64},
        has_direction_of_effect=False,
    ),
    ArchiveRelease(
        "20.11",
        date(2020, 11, 26),
        date(2021, 2, 17),
        "output/es_snapshot_parquet",
        _PACKED_DIRECTORIES,
        _SNAPSHOT_PART_COUNTS,
        has_direction_of_effect=False,
    ),
    ArchiveRelease(
        "21.02",
        date(2021, 2, 17),
        date(2021, 4, 29),
        "output/ETL_parquet",
        _DIRECTORIES_21_02,
        _COUNTS_21_02,
        has_direction_of_effect=False,
    ),
    ArchiveRelease(
        "21.04",
        date(2021, 4, 29),
        date(2021, 6, 30),
        "output/etl/parquet",
        _LEGACY_DIRECTORIES,
        {_MOLECULE: 67, _MECHANISM: 76, _DISEASES: 16, _TARGETS: 26, _COMPETITORS: 72},
        has_direction_of_effect=False,
    ),
    ArchiveRelease(
        "21.06",
        date(2021, 6, 30),
        date(2021, 9, 30),
        "output/etl/parquet",
        _LEGACY_DIRECTORIES,
        {
            _MOLECULE: 100,
            _MECHANISM: 128,
            _DISEASES: 16,
            _TARGETS: 17,
            _COMPETITORS: 125,
        },
        has_direction_of_effect=False,
    ),
    ArchiveRelease(
        "21.09",
        date(2021, 9, 30),
        date(2021, 11, 29),
        "output/etl/parquet",
        _LEGACY_DIRECTORIES,
        _COUNTS_21_09,
        has_direction_of_effect=False,
    ),
    ArchiveRelease(
        "21.11",
        date(2021, 11, 29),
        date(2022, 2, 28),
        "output/etl/parquet",
        _LEGACY_DIRECTORIES,
        _COUNTS_21_11,
        has_direction_of_effect=False,
    ),
    ArchiveRelease(
        "22.02",
        date(2022, 2, 28),
        date(2022, 4, 28),
        "output/etl/parquet",
        _LEGACY_DIRECTORIES,
        _COUNTS_22_02,
        has_direction_of_effect=False,
    ),
    ArchiveRelease(
        "22.04",
        date(2022, 4, 28),
        date(2022, 6, 24),
        "output/etl/parquet",
        _LEGACY_DIRECTORIES,
        {
            _MOLECULE: 100,
            _MECHANISM: 126,
            _DISEASES: 16,
            _TARGETS: 200,
            _COMPETITORS: 116,
        },
        has_direction_of_effect=False,
    ),
    ArchiveRelease(
        "22.06",
        date(2022, 6, 24),
        date(2022, 9, 29),
        "output/etl/parquet",
        _LEGACY_DIRECTORIES,
        {_MOLECULE: 34, _MECHANISM: 35, _DISEASES: 16, _TARGETS: 200, _COMPETITORS: 53},
        has_direction_of_effect=False,
    ),
    ArchiveRelease(
        "22.09",
        date(2022, 9, 29),
        date(2022, 11, 24),
        "output/etl/parquet",
        _LEGACY_DIRECTORIES,
        _COMPETITOR_COUNTS_200,
        has_direction_of_effect=False,
    ),
    ArchiveRelease(
        "22.11",
        date(2022, 11, 24),
        date(2023, 2, 22),
        "output/etl/parquet",
        _LEGACY_DIRECTORIES,
        _COMPETITOR_COUNTS_200,
        has_direction_of_effect=False,
    ),
    ArchiveRelease(
        "23.02",
        date(2023, 2, 22),
        date(2023, 6, 26),
        "output/etl/parquet",
        _LEGACY_DIRECTORIES,
        _COMPETITOR_COUNTS_200,
        has_direction_of_effect=False,
    ),
    ArchiveRelease(
        "23.06",
        date(2023, 6, 26),
        date(2023, 9, 21),
        "output/etl/parquet",
        _LEGACY_DIRECTORIES,
        _COMPETITOR_COUNTS_200,
        has_direction_of_effect=False,
    ),
    ArchiveRelease(
        "23.09",
        date(2023, 9, 21),
        date(2023, 11, 30),
        "output/etl/parquet",
        _LEGACY_DIRECTORIES,
        _COMPETITOR_COUNTS_200,
        has_direction_of_effect=False,
    ),
    ArchiveRelease(
        "23.12",
        date(2023, 11, 30),
        date(2024, 3, 20),
        "output/etl/parquet",
        _LEGACY_DIRECTORIES,
        _COMPETITOR_COUNTS_200,
        has_direction_of_effect=False,
    ),
    ArchiveRelease(
        "24.03",
        date(2024, 3, 20),
        date(2024, 6, 19),
        "output/etl/parquet",
        _LEGACY_DIRECTORIES,
        _COUNTS_2024,
        has_direction_of_effect=True,
    ),
    ArchiveRelease(
        "24.06",
        date(2024, 6, 19),
        date(2024, 9, 18),
        "output/etl/parquet",
        _LEGACY_DIRECTORIES,
        _COUNTS_2024,
        has_direction_of_effect=True,
    ),
    ArchiveRelease(
        "24.09",
        date(2024, 9, 18),
        date(2025, 3, 19),
        "output/etl/parquet",
        _LEGACY_DIRECTORIES,
        _COUNTS_2024,
        has_direction_of_effect=True,
    ),
    ArchiveRelease(
        "25.09",
        date(2025, 9, 17),
        date(2025, 12, 10),
        "output",
        _MODERN_DIRECTORIES,
        _COUNTS_25_09,
        has_direction_of_effect=True,
    ),
)

# Numeric phases as recorded in the archived Known Drugs rows. Phase 4 is used
# only for competitor inclusion and does not generate an FDA approval verdict.
_CLINICAL_PHASES: dict[float, str | None] = {
    # ChEMBL releases before 32 grouped phases below one as zero.
    0.0: None,
    0.5: "EARLY_PHASE_1",
    1.0: "PHASE_1",
    2.0: "PHASE_2",
    3.0: "PHASE_3",
    4.0: "PHASE_4",
}


def select_archive_release(cutoff: date) -> ArchiveRelease:
    """Find the supported release that was the newest publication before the cutoff."""
    for release in _SUPPORTED_RELEASES:
        if release.covers(cutoff):
            return release
    raise ArchiveUnavailable(f"No supported Open Targets release for cutoff {cutoff}")


class ArchiveMolecule(BaseModel):
    id: str
    name: str | None
    parent_id: str | None = Field(alias="parentId")
    child_ids: list[str] | None = Field(alias="childChemblIds")
    trade_names: list[str] | None = Field(alias="tradeNames")
    synonyms: list[str] | None
    first_approval: int | None = Field(alias="yearOfFirstApproval")

    @property
    def names(self) -> list[str]:
        return list(
            dict.fromkeys(
                name
                for name in [
                    self.name,
                    *(self.trade_names or []),
                    *(self.synonyms or []),
                ]
                if name is not None
            )
        )


class OpenTargetsArchive(OpenTargetsClient):
    """Release-scoped, local reader implementing the candidate-discovery client methods."""

    def __init__(self, root: Path, release: ArchiveRelease, cache_dir: Path) -> None:
        try:
            from pyarrow.dataset import dataset
        except ModuleNotFoundError as exc:
            raise ArchiveUnavailable(
                "Reading an archive requires the archive extra"
            ) from exc

        self.release = release
        self.root = root / release.release_id / release.output_directory
        super().__init__(
            cache_dir=cache_dir / "open_targets_archive" / release.release_id
        )
        paths: dict[str, list[Path]] = defaultdict(list)
        for name, expected in release.part_counts.items():
            dataset_name, _, partition = name.partition("/")
            folder = self.root / release.dataset_directories[dataset_name] / partition
            files = sorted(folder.glob("*.parquet"))
            if len(files) != expected:
                raise ArchiveUnavailable(
                    f"{release.release_id} {name}: expected {expected} shards, found {len(files)} at {folder}"
                )
            paths[dataset_name].extend(files)
        try:
            self._datasets: dict[str, FileSystemDataset] = {
                name: dataset([str(path) for path in files], format="parquet")
                for name, files in paths.items()
            }
        except (OSError, ValueError) as exc:
            raise ArchiveUnavailable(
                f"Cannot open release {release.release_id}: {exc}"
            ) from exc
        if _PACKED_DRUGS in self._datasets:
            self._normalize_packed_drugs()
        try:
            self._molecules = {
                row["id"]: ArchiveMolecule.model_validate(row)
                for row in self._table(
                    _MOLECULE,
                    [
                        "id",
                        "name",
                        "parentId",
                        "childChemblIds",
                        "tradeNames",
                        "synonyms",
                        "yearOfFirstApproval",
                    ],
                ).to_pylist()
            }
        except ValidationError as exc:
            raise ArchiveUnavailable(
                f"Invalid molecule data in release {release.release_id}"
            ) from exc

    def _normalize_packed_drugs(self) -> None:
        """Normalize the archived nested compound export for competitor discovery."""
        from pyarrow import Table
        from pyarrow.dataset import dataset

        drugs = self._table(
            _PACKED_DRUGS,
            [
                "id",
                "pref_name",
                "child_chembl_ids",
                "trade_names",
                "synonyms",
                "year_first_approved",
                "mechanisms_of_action",
                "indications",
            ],
        ).to_pylist()
        parents: dict[str, str] = {}
        for drug in drugs:
            for child in drug["child_chembl_ids"] or []:
                if child == drug["id"]:
                    continue
                if parents.setdefault(child, drug["id"]) != drug["id"]:
                    raise ArchiveUnavailable(
                        f"Conflicting archived parents for {child} in {self.release.release_id}"
                    )
        molecules = []
        mechanisms = []
        competitors = []
        for drug in drugs:
            drug_id = drug["id"]
            molecules.append(
                {
                    "id": drug_id,
                    "name": drug["pref_name"],
                    "parentId": parents.get(drug_id),
                    "childChemblIds": drug["child_chembl_ids"],
                    "tradeNames": drug["trade_names"],
                    "synonyms": drug["synonyms"],
                    "yearOfFirstApproval": drug["year_first_approved"],
                }
            )
            targets = set()
            for mechanism in drug["mechanisms_of_action"] or []:
                target_ids = [
                    component["ensembl"]
                    for component in mechanism["target_components"] or []
                    if component["ensembl"] is not None
                ]
                targets.update(target_ids)
                mechanisms.append(
                    {
                        "chemblIds": [drug_id],
                        "targets": target_ids,
                        "actionType": mechanism["action_type"],
                        "mechanismOfAction": mechanism["description"],
                    }
                )
            for target in sorted(targets):
                for indication in drug["indications"] or []:
                    competitors.append(
                        {
                            "drugId": drug_id,
                            "targetId": target,
                            "diseaseId": indication["efo_id"],
                            "phase": indication["max_phase_for_indication"],
                            "prefName": drug["pref_name"],
                        }
                    )

        diseases = self._table(_DISEASES, ["code", "label", "definition"]).to_pylist()
        targets_table = self._table(_TARGETS, ["id", "approved_symbol"])
        self._datasets.update(
            {
                _MOLECULE: dataset(Table.from_pylist(molecules)),
                _MECHANISM: dataset(Table.from_pylist(mechanisms)),
                _COMPETITORS: dataset(Table.from_pylist(competitors)),
                _TARGETS: dataset(
                    targets_table.rename_columns(["id", "approvedSymbol"])
                ),
                _DISEASES: dataset(
                    Table.from_pylist(
                        [
                            {
                                "id": row["code"].rsplit("/", 1)[-1],
                                "name": row["label"],
                                "description": row["definition"],
                            }
                            for row in diseases
                        ]
                    )
                ),
            }
        )

    async def _request(self, method: str, url: str, **kwargs: Any) -> Any:
        raise ArchiveUnavailable(
            f"Live {method} request disallowed in release {self.release.release_id}"
        )

    def _table(
        self, name: str, columns: list[str], **filters: str | list[str]
    ) -> Table:
        from pyarrow.dataset import field

        expression = None
        for key, value in filters.items():
            clause = (
                field(key).isin(value)
                if isinstance(value, list)
                else field(key) == value
            )
            expression = clause if expression is None else expression & clause
        archive_dataset = self._datasets.get(name)
        if archive_dataset is None:
            raise ArchiveUnavailable(
                f"{name} is unavailable in release {self.release.release_id} for this benchmark"
            )
        try:
            return archive_dataset.to_table(columns=columns, filter=expression)
        except (OSError, ValueError) as exc:
            raise ArchiveUnavailable(
                f"Cannot read {name} from release {self.release.release_id}: {exc}"
            ) from exc

    def _molecule(self, chembl_id: str) -> ArchiveMolecule:
        molecule = self._molecules.get(chembl_id)
        if molecule is None:
            raise ArchiveUnavailable(
                f"{chembl_id} is absent from release {self.release.release_id}"
            )
        return molecule

    def resolve_molecule(self, drug_name: str) -> ArchiveMolecule:
        """Resolve an exact archived name or ChEMBL ID and follow its archived parent."""
        key = drug_name.strip().casefold()
        ids = {
            molecule.parent_id if molecule.parent_id is not None else molecule.id
            for molecule in self._molecules.values()
            if key == molecule.id.casefold()
            or any(key == name.casefold() for name in molecule.names)
        }
        if len(ids) != 1:
            raise ArchiveUnavailable(
                f"{drug_name!r} has {len(ids)} parent matches in release {self.release.release_id}"
                f" ({', '.join(sorted(ids))})"
            )
        return self._molecule(ids.pop())

    async def _drug_family_ids(self, chembl_id: str) -> set[str]:
        return {chembl_id, *(self._molecule(chembl_id).child_ids or [])}

    async def get_drug(self, chembl_id: str) -> DrugData:
        return await asyncio.to_thread(self._drug, chembl_id)

    def _drug(self, chembl_id: str) -> DrugData:
        import pyarrow.compute as pc

        self._molecule(chembl_id)
        moa = self._table(
            _MECHANISM, ["chemblIds", "targets", "actionType", "mechanismOfAction"]
        )
        parent_rows = pc.equal(pc.list_flatten(moa["chemblIds"]), chembl_id)
        row_indices = pc.list_parent_indices(moa["chemblIds"]).filter(parent_rows)
        matches = moa.take(pc.unique(row_indices)).to_pylist()
        target_ids = sorted(
            {target for row in matches for target in (row["targets"] or [])}
        )
        if target_ids:
            symbols = {
                row["id"]: row
                for row in self._table(
                    _TARGETS, ["id", "approvedSymbol"], id=target_ids
                ).to_pylist()
                if row["approvedSymbol"]
            }
            missing = set(target_ids) - symbols.keys()
            if missing:
                raise ArchiveUnavailable(
                    f"Missing targets in {self.release.release_id} for {chembl_id}: {', '.join(sorted(missing))}"
                )
        else:
            symbols = {}
        return self._parse_drug_data(
            {
                "id": chembl_id,
                "mechanismsOfAction": {
                    "rows": [
                        {
                            "mechanismOfAction": row["mechanismOfAction"],
                            "actionType": row["actionType"],
                            "targets": [
                                symbols[target_id] for target_id in row["targets"] or []
                            ],
                        }
                        for row in matches
                    ],
                },
            }
        )

    async def get_target_data_drug_summaries(self, target_id: str) -> list[DrugSummary]:
        return await asyncio.to_thread(self._competitors, target_id)

    def _competitors(self, target_id: str) -> list[DrugSummary]:
        rows = self._table(
            _COMPETITORS,
            ["drugId", "diseaseId", "phase", "prefName"],
            targetId=target_id,
        ).to_pylist()
        if not rows:
            return []
        by_drug: dict[str, list[dict]] = defaultdict(list)
        for row in rows:
            by_drug[row["drugId"]].append(row)
        diseases = self._diseases(sorted({row["diseaseId"] for row in rows}))
        summaries = []
        for drug_id, entries in sorted(by_drug.items()):
            phases = [entry["phase"] for entry in entries if entry["phase"] is not None]
            if any(phase not in _CLINICAL_PHASES for phase in phases):
                raise ArchiveUnavailable(
                    f"Unmapped clinical phase in {self.release.release_id} for {drug_id}"
                )
            names = {entry["prefName"] for entry in entries if entry["prefName"]}
            if len(names) != 1:
                raise ArchiveUnavailable(
                    f"Expected one clinical drug name in {self.release.release_id} for {drug_id}"
                )
            summaries.append(
                DrugSummary(
                    drug_id=drug_id,
                    drug_name=names.pop(),
                    max_clinical_stage=(
                        _CLINICAL_PHASES[max(phases)] if phases else None
                    ),
                    diseases=[
                        ClinicalDisease(
                            disease_id=disease_id,
                            disease_name=diseases[disease_id]["name"],
                        )
                        for disease_id in sorted(
                            {entry["diseaseId"] for entry in entries}
                        )
                    ],
                )
            )
        return summaries

    def _diseases(self, ids: list[str]) -> dict[str, dict]:
        records = {
            row["id"]: row
            for row in self._table(
                _DISEASES, ["id", "name", "description"], id=ids
            ).to_pylist()
            if row["name"]
        }
        missing = set(ids) - records.keys()
        if missing:
            raise ArchiveUnavailable(
                f"Missing disease labels in {self.release.release_id}: {', '.join(sorted(missing))}"
            )
        return records

    async def get_target_data_associations(self, target_id: str) -> list[Association]:
        return await asyncio.to_thread(self._associations, target_id)

    def _associations(self, target_id: str) -> list[Association]:
        rows = self._table(
            _OVERALL, ["diseaseId", "score"], targetId=target_id
        ).to_pylist()
        minimum = get_settings().open_targets_association_min_score
        selected = [
            row for row in rows if row["score"] is not None and row["score"] >= minimum
        ]
        if not selected:
            return []
        ids = [row["diseaseId"] for row in selected]
        diseases = self._diseases(ids)

        def scores(table: str, key: str) -> dict[str, dict[str, float]]:
            by_id: dict[str, dict[str, float]] = defaultdict(dict)
            for row in self._table(
                table, ["diseaseId", key, "score"], targetId=target_id, diseaseId=ids
            ).to_pylist():
                if row["score"] is None:
                    continue
                source = row[key]
                # The legacy ChEMBL clinical scores use the current holdout exclusion key.
                if key == "datasourceId" and source == "chembl":
                    source = "clinical_precedence"
                by_id[row["diseaseId"]][source] = row["score"]
            return by_id

        by_datatype = scores(_DATATYPE, "datatypeId")
        by_datasource = scores(_DATASOURCE, "datasourceId")
        return [
            Association(
                disease_id=row["diseaseId"],
                disease_name=diseases[row["diseaseId"]]["name"].lower(),
                disease_description=diseases[row["diseaseId"]]["description"],
                overall_score=row["score"],
                datatype_scores=by_datatype[row["diseaseId"]],
                datasource_scores=by_datasource[row["diseaseId"]],
            )
            for row in sorted(
                selected, key=lambda row: (-row["score"], row["diseaseId"])
            )
        ]

    async def get_target_data(self, target_id: str) -> TargetData:
        return await asyncio.to_thread(self._target, target_id)

    def _target(self, target_id: str) -> TargetData:
        records = self._table(
            _TARGETS, ["approvedSymbol", "functionDescriptions"], id=target_id
        ).to_pylist()
        if len(records) != 1:
            raise ArchiveUnavailable(
                f"Target {target_id} is unavailable in release {self.release.release_id}"
            )
        record = records[0]
        return TargetData(
            target_id=target_id,
            symbol=record["approvedSymbol"],
            function_descriptions=record["functionDescriptions"] or [],
            associations=self._associations(target_id),
        )

    async def get_target_evidences(
        self, target_id: str, efo_ids: list[str]
    ) -> dict[str, list[EvidenceRecord]]:
        if not self.release.has_direction_of_effect:
            raise ArchiveUnavailable(
                f"Release {self.release.release_id} has no direction-of-effect data"
            )
        return await asyncio.to_thread(self._evidences, target_id, efo_ids)

    def _evidences(
        self, target_id: str, efo_ids: list[str]
    ) -> dict[str, list[EvidenceRecord]]:
        result: dict[str, list[EvidenceRecord]] = {
            disease_id: [] for disease_id in efo_ids
        }
        if not efo_ids:
            return result
        evidence = self._table(
            _EVIDENCE,
            [
                "id",
                "diseaseId",
                "datatypeId",
                "score",
                "variantEffect",
                "directionOnTrait",
            ],
            targetId=target_id,
            diseaseId=efo_ids,
        )
        for row in evidence.sort_by(
            [("score", "descending"), ("id", "ascending")]
        ).to_pylist():
            records = result[row["diseaseId"]]
            if len(records) < OPEN_TARGETS_EVIDENCES_PAGE_SIZE:
                records.append(
                    EvidenceRecord(
                        disease_id=row["diseaseId"],
                        datatype_id=row["datatypeId"],
                        score=row["score"],
                        direction_on_target=row["variantEffect"],
                        direction_on_trait=row["directionOnTrait"],
                    )
                )
        return result

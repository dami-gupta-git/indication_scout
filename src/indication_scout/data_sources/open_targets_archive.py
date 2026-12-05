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

# Counts from the public EMBL-EBI release listings. Evidence has one set of shards per source.
_COUNTS_2024 = {
    _MOLECULE: 200,
    _MECHANISM: 200,
    _DISEASES: 200,
    _TARGETS: 200,
    _COMPETITORS: 200,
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
        "24.03",
        date(2024, 3, 20),
        date(2024, 6, 19),
        "output/etl/parquet",
        _LEGACY_DIRECTORIES,
        _COUNTS_2024,
    ),
    ArchiveRelease(
        "24.06",
        date(2024, 6, 19),
        date(2024, 9, 18),
        "output/etl/parquet",
        _LEGACY_DIRECTORIES,
        _COUNTS_2024,
    ),
    ArchiveRelease(
        "24.09",
        date(2024, 9, 18),
        date(2025, 3, 19),
        "output/etl/parquet",
        _LEGACY_DIRECTORIES,
        _COUNTS_2024,
    ),
    ArchiveRelease(
        "25.09",
        date(2025, 9, 17),
        date(2025, 12, 10),
        "output",
        _MODERN_DIRECTORIES,
        _COUNTS_25_09,
    ),
)

# Numeric phases as recorded in the archived Known Drugs rows. Phase 4 is used
# only for competitor inclusion and does not generate an FDA approval verdict.
_CLINICAL_PHASES = {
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
    name: str
    parent_id: str | None = Field(alias="parentId")
    child_ids: list[str] | None = Field(alias="childChemblIds")
    trade_names: list[str] | None = Field(alias="tradeNames")
    synonyms: list[str] | None
    first_approval: int | None = Field(alias="yearOfFirstApproval")

    @property
    def names(self) -> list[str]:
        return list(
            dict.fromkeys(
                [self.name, *(self.trade_names or []), *(self.synonyms or [])]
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
        try:
            return self._datasets[name].to_table(columns=columns, filter=expression)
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

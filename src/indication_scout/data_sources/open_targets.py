"""
Open Targets Platform GraphQL client.

Two primary methods:
  1. get_drug        — Fetch drug data (indications, targets, warnings, adverse events)
  2. get_target_data — Fetch target data (associations, pathways, interactions)

Plus convenience accessors for specific target data slices.
"""

import asyncio
import json
import logging
from datetime import date, datetime
from pathlib import Path
from typing import Any, TypedDict

from indication_scout.config import get_settings
from indication_scout.constants import (
    BROADENING_BLOCKLIST,
    CACHE_TTL,
    CLINICAL_STAGE_RANK,
    DEFAULT_CACHE_DIR,
    INTERACTION_TYPE_MAP,
    OPEN_TARGETS_ADVERSE_EVENTS_PAGE_SIZE,
    OPEN_TARGETS_BASE_URL,
    OPEN_TARGETS_BASELINE_EXPRESSION_SIZE,
    OPEN_TARGETS_COMPETITOR_LOGIC_VERSION,
    OPEN_TARGETS_COMPLETE_PAGE_SIZE,
    OPEN_TARGETS_EVIDENCES_PAGE_SIZE,
    OPEN_TARGETS_EVIDENCES_QUERY_SIZE_ERROR,
    OPEN_TARGETS_GTEX_DATASOURCE,
)
from indication_scout.data_sources.base_client import BaseClient, DataSourceError
from indication_scout.data_sources.chembl import (
    ChEMBLClient,
    get_all_drug_names,
    get_drug_family_chembl_ids,
)
from indication_scout.helpers.drug_helpers import normalize_drug_name
from indication_scout.models.model_disease import OpenTargetsDiseaseRecord
from indication_scout.models.model_open_targets import (
    AdverseEvent,
    Association,
    BiologicalModel,
    ClinicalDisease,
    DiseaseSynonyms,
    DrugData,
    DrugSummary,
    DrugTarget,
    DrugWarning,
    EvidenceRecord,
    GeneticConstraint,
    Indication,
    Interaction,
    MechanismOfAction,
    MousePhenotype,
    Pathway,
    RichDrugData,
    SafetyEffect,
    SafetyLiability,
    TargetData,
    TissueExpression,
    VariantFunctionalConsequence,
)
from indication_scout.utils.cache import cache_get, cache_set

logger = logging.getLogger(__name__)

_settings = get_settings()

# Per-target evidences cache: one file per target_id holding {efo_id: {records, cached_at, ttl}}. TTL is per pair so a
# newly added efo_id doesn't reset existing entries. Reads are concurrent-safe; writes are serialized in
# get_target_evidences (one merge+write after all fetches gather).
_TARGET_EVIDENCES_NS = "target_evidences"


def _target_evidences_path(target_id: str, cache_dir: Path) -> Path:
    """Return the per-target cache file path for the evidences namespace."""
    return cache_dir / _TARGET_EVIDENCES_NS / f"{target_id}.json"


def _load_target_evidences(
    target_id: str, cache_dir: Path
) -> dict[str, dict[str, Any]]:
    """Load the per-target evidences file as {efo_id: {records, cached_at, ttl}}.

    Returns an empty dict if the file is missing or unparseable. Expired entries are dropped lazily; the file is only
    rewritten by _save_target_evidences.
    """
    path = _target_evidences_path(target_id, cache_dir)
    if not path.exists():
        return {}
    try:
        raw = json.loads(path.read_text())
    except (json.JSONDecodeError, ValueError):
        return {}
    entries = raw.get("entries")
    if not isinstance(entries, dict):
        return {}

    fresh: dict[str, dict[str, Any]] = {}
    now = datetime.now()
    for efo_id, entry in entries.items():
        if not isinstance(entry, dict):
            continue
        try:
            cached_at = datetime.fromisoformat(entry["cached_at"])
            ttl = int(entry.get("ttl", CACHE_TTL))
            records = entry["records"]
        except (KeyError, TypeError, ValueError):
            continue
        if (now - cached_at).total_seconds() > ttl:
            continue
        if not isinstance(records, list):
            continue
        fresh[efo_id] = {
            "records": records,
            "cached_at": entry["cached_at"],
            "ttl": ttl,
        }
    return fresh


def _save_target_evidences(
    target_id: str,
    new_records: dict[str, list[dict[str, Any]]],
    cache_dir: Path,
    ttl: int = CACHE_TTL,
) -> None:
    """Merge new_records into the per-target file and write it back.

    Existing unexpired entries are preserved; new EFO entries overwrite any
    prior entry for the same efo_id (refreshing its cached_at).
    """
    if not new_records:
        return
    path = _target_evidences_path(target_id, cache_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = _load_target_evidences(target_id, cache_dir)
    now_iso = datetime.now().isoformat()
    for efo_id, records in new_records.items():
        existing[efo_id] = {
            "records": records,
            "cached_at": now_iso,
            "ttl": ttl,
        }
    payload = {
        "ns": _TARGET_EVIDENCES_NS,
        "target_id": target_id,
        "entries": existing,
    }
    path.write_text(json.dumps(payload, default=str, indent=2))


class CompetitorRawData(TypedDict):
    diseases: dict[str, set[str]]
    disease_efo_ids: dict[str, str]
    drug_indications: list[str]


class CompetitorRanking(TypedDict):
    """Full sibling-disease ranking, before the prefetch truncation.

    `siblings` is ordered by competitor count, descending. `disease_efo_ids` maps each surviving
    disease name to its EFO id. `approved_indications` is the drug's own approved-indication names
    (empty under a holdout cutoff), already removed from `siblings`.
    """

    siblings: dict[str, set[str]]
    disease_efo_ids: dict[str, str]
    approved_indications: set[str]


class OpenTargetsClient(BaseClient):
    BASE_URL = OPEN_TARGETS_BASE_URL
    PAGE_SIZE = _settings.open_targets_page_size

    def __init__(self, cache_dir: Path = DEFAULT_CACHE_DIR):
        super().__init__()
        self.cache_dir = cache_dir
        if cache_dir:
            cache_dir.mkdir(parents=True, exist_ok=True)

    @property
    def _source_name(self) -> str:
        return "open_targets"

    # ------------------------------------------------------------------
    # Public: get_drug and get_target and get_rich_drug_data
    # ------------------------------------------------------------------

    async def get_rich_drug_data(self, chembl_id: str) -> RichDrugData:
        """Fetch drug data and all associated target data in parallel."""
        drug = await self.get_drug(chembl_id)
        targets = await asyncio.gather(
            *[self.get_target_data(t.target_id) for t in drug.targets]
        )
        return RichDrugData(drug=drug, targets=list(targets))

    async def get_drug(self, chembl_id: str) -> DrugData:
        """Fetch drug data by ChEMBL ID, enriched with ATC codes from ChEMBL.

        Also warms the chembl_id_to_names cache (the reverse index for resolve_drug_name) so get_all_drug_names lookups
        don't re-hit the API.
        """
        cached = cache_get("drug", {"chembl_id": chembl_id}, self.cache_dir)
        if cached:
            return DrugData.model_validate(cached)

        async with ChEMBLClient() as chembl_client:
            drug_data, molecule, names_result = await asyncio.gather(
                self._fetch_drug(chembl_id),
                chembl_client.get_molecule(chembl_id),
                get_all_drug_names(chembl_id, self.cache_dir),
                return_exceptions=True,
            )

        if isinstance(drug_data, BaseException):
            raise DataSourceError(
                self._source_name,
                f"Failed to fetch drug data for '{chembl_id}': {drug_data}",
            )

        if isinstance(molecule, BaseException):
            logger.warning("ChEMBL ATC lookup failed for %s: %s", chembl_id, molecule)
        else:
            drug_data.atc_classifications = molecule.atc_classifications

        if isinstance(names_result, BaseException):
            logger.warning(
                "ChEMBL drug-names warmup failed for %s: %s", chembl_id, names_result
            )

        cache_set(
            "drug",
            {"chembl_id": chembl_id},
            drug_data.model_dump(),
            self.cache_dir,
            ttl=CACHE_TTL,
        )

        return drug_data

    async def rank_competitor_siblings(
        self,
        chembl_id: str,
        min_stage: str = "PHASE_3",
        date_before: date | None = None,
    ) -> CompetitorRanking:
        """Rank sibling diseases by how many competitor drugs share this drug's targets.

        This is the full ranking before `open_targets_competitor_prefetch_max` truncation. `get_drug_competitors` truncates
        it; validation probes call it to see where a disease fell. `date_before` behaves as on `get_drug_competitors`.
        """
        min_rank = CLINICAL_STAGE_RANK.get(min_stage, 0)

        drug = await self.get_drug(chembl_id)
        targets = drug.targets

        # Approved indication names to exclude from repurposing candidates (skipped under date_before; see method docstring).
        if date_before is None:
            approved_indications: set[str] = {
                i.disease_name.lower()
                for i in drug.indications
                if i.max_clinical_stage == "APPROVAL" and i.disease_name is not None
            }
        else:
            approved_indications = set()

        siblings_with_stage: dict[str, dict[str, int]] = {}
        id_to_canonical: dict[str, str] = {}
        source_drug_ids = await get_drug_family_chembl_ids(chembl_id, self.cache_dir)

        all_summaries = await asyncio.gather(
            *[self.get_target_data_drug_summaries(t.target_id) for t in targets]
        )
        for t, summaries in zip(targets, all_summaries, strict=True):
            logger.debug(t.mechanism_of_action)
            for summary in summaries:
                stage = summary.max_clinical_stage or ""
                if stage not in CLINICAL_STAGE_RANK:
                    logger.warning(
                        "Unrecognised Open Targets clinical stage %r for %s on %s; treating as below any threshold",
                        stage,
                        summary.drug_id,
                        t.target_id,
                    )
                stage_rank = CLINICAL_STAGE_RANK.get(stage, 0)
                if stage_rank >= min_rank:
                    competitor_name: str | None = None
                    if not summary.drug_id:
                        logger.warning(
                            "Open Targets competitor row %r has no ChEMBL ID; retaining diseases but omitting rival",
                            summary.id,
                        )
                    elif summary.drug_id not in source_drug_ids:
                        if summary.drug_name:
                            competitor_name = normalize_drug_name(summary.drug_name)
                        else:
                            logger.warning(
                                "Open Targets competitor %s has no display name; retaining diseases but omitting rival",
                                summary.drug_id,
                            )
                    for cd in summary.diseases:
                        if cd.disease_name is None:
                            continue
                        if cd.disease_id and cd.disease_id in id_to_canonical:
                            disease = id_to_canonical[cd.disease_id]
                        else:
                            disease = cd.disease_name.lower()
                            if cd.disease_id:
                                id_to_canonical[cd.disease_id] = disease
                        if disease not in siblings_with_stage:
                            siblings_with_stage[disease] = {}
                        if competitor_name is not None:
                            existing = siblings_with_stage[disease].get(
                                competitor_name, 0
                            )
                            siblings_with_stage[disease][competitor_name] = max(
                                existing, stage_rank
                            )

        # Remove diseases that are already approved indications for this drug.
        for key in list(siblings_with_stage):
            if key in approved_indications:
                del siblings_with_stage[key]

        siblings: dict[str, set[str]] = {
            disease: set(drugs.keys()) for disease, drugs in siblings_with_stage.items()
        }

        # Remove overly broad disease terms (e.g. "cancer", "carcinoma") that produce noisy PubMed queries.
        for key in list(siblings):
            words = {w.lower() for w in key.split()}
            if words <= BROADENING_BLOCKLIST:
                del siblings[key]

        sorted_siblings = dict(
            sorted(siblings.items(), key=lambda item: len(item[1]), reverse=True)
        )

        return CompetitorRanking(
            siblings=sorted_siblings,
            disease_efo_ids={
                canonical: efo_id for efo_id, canonical in id_to_canonical.items()
            },
            approved_indications=approved_indications,
        )

    async def get_drug_competitors(
        self,
        chembl_id: str,
        min_stage: str = "PHASE_3",
        date_before: date | None = None,
    ) -> CompetitorRawData:
        """Fetch competitor drugs for a given drug, grouped by disease.

        When `date_before` is set (temporal holdout), the OT-derived approved-indications strip is suppressed: OT's
        `drug.indications` reflects today's approvals and would leak post-cutoff ones. The caller applies its own
        cutoff-aware approval filter (the hardcoded approvals table) to the returned list.
        """
        cache_params = {
            "chembl_id": chembl_id,
            "min_stage": min_stage,
            "date_before": date_before.isoformat() if date_before else None,
            "prefetch_max": _settings.open_targets_competitor_prefetch_max,
            "logic_version": OPEN_TARGETS_COMPETITOR_LOGIC_VERSION,
        }
        cached = cache_get("competitors_raw", cache_params, self.cache_dir)
        if cached is not None:
            return CompetitorRawData(
                diseases={
                    disease: set(drugs) for disease, drugs in cached["diseases"].items()
                },
                disease_efo_ids=dict(cached.get("disease_efo_ids") or {}),
                drug_indications=cached["drug_indications"],
            )

        ranking = await self.rank_competitor_siblings(
            chembl_id, min_stage=min_stage, date_before=date_before
        )
        sorted_siblings = ranking["siblings"]
        approved_indications = ranking["approved_indications"]

        drug_indications = sorted(approved_indications)
        top_40 = dict(
            list(sorted_siblings.items())[
                : _settings.open_targets_competitor_prefetch_max
            ]
        )

        # Scope the ranking's EFO map to the diseases that survived the prefetch truncation.
        disease_efo_ids = {
            canonical: efo_id
            for canonical, efo_id in ranking["disease_efo_ids"].items()
            if canonical in top_40
        }

        result = CompetitorRawData(
            diseases=top_40,
            disease_efo_ids=disease_efo_ids,
            drug_indications=drug_indications,
        )

        cache_set(
            "competitors_raw",
            cache_params,
            {
                "diseases": {d: list(drugs) for d, drugs in top_40.items()},
                "disease_efo_ids": disease_efo_ids,
                "drug_indications": drug_indications,
            },
            self.cache_dir,
            ttl=CACHE_TTL,
        )

        return result

    async def get_drug_indications(self, chembl_id: str) -> list[Indication]:
        drug = await self.get_drug(chembl_id)
        return drug.indications

    async def get_drug_target_competitors(
        self, chembl_id: str
    ) -> dict[str, list[DrugSummary]]:
        """For each target of a drug, fetch all drugs acting on that target.

        Returns a dict mapping target symbol (e.g. "GLP1R") to the list of
        DrugSummary objects from Open Targets' drugAndClinicalCandidates for that target.
        """
        drug = await self.get_drug(chembl_id)
        result: dict[str, list[DrugSummary]] = {}
        for target in drug.targets:
            drug_summaries = await self.get_target_data_drug_summaries(target.target_id)
            result[target.target_symbol] = drug_summaries
        return result

    async def get_target_data(self, target_id: str) -> TargetData:
        """Fetch target data by ID."""
        cached = cache_get("target", {"target_id": target_id}, self.cache_dir)
        if cached:
            return TargetData.model_validate(cached)

        target_data = await self._fetch_target(target_id)

        cache_set(
            "target",
            {"target_id": target_id},
            target_data.model_dump(),
            self.cache_dir,
            ttl=CACHE_TTL,
        )

        return target_data

    async def get_target_tissue_expression(
        self, target_id: str
    ) -> list[TissueExpression]:
        """GTEx baseline RNA expression per tissue for a target, in Open Targets order."""
        cached = cache_get(
            "target_expression", {"target_id": target_id}, self.cache_dir
        )
        if cached:
            return [TissueExpression.model_validate(t) for t in cached]

        data = await self._graphql(
            self.BASE_URL,
            BASELINE_EXPRESSION_QUERY,
            variables={"id": target_id, "size": OPEN_TARGETS_BASELINE_EXPRESSION_SIZE},
        )
        raw_target = data["data"]["target"]
        if raw_target is None:
            raise DataSourceError(
                self._source_name, f"No target found for '{target_id}'"
            )
        baseline = raw_target["baselineExpression"]
        rows = baseline["rows"]
        if len(rows) < baseline["count"]:
            raise DataSourceError(
                self._source_name,
                f"baselineExpression for '{target_id}' returned {len(rows)} of {baseline['count']} rows",
            )

        expression = [
            TissueExpression(
                tissue=row.get("tissueBiosampleFromSource"),
                organ=(row.get("tissueBiosampleParent") or {}).get("biosampleName"),
                median_tpm=row.get("median"),
                specificity_score=row.get("specificityScore"),
            )
            for row in rows
            if row.get("datasourceId") == OPEN_TARGETS_GTEX_DATASOURCE
        ]

        cache_set(
            "target_expression",
            {"target_id": target_id},
            [t.model_dump() for t in expression],
            self.cache_dir,
            ttl=CACHE_TTL,
        )
        return expression

    # ------------------------------------------------------------------
    # Public accessors — convenience methods using get_drug/get_target
    # ------------------------------------------------------------------

    async def get_target_data_associations(self, target_id: str) -> list[Association]:
        target = await self.get_target_data(target_id)
        return [
            a
            for a in target.associations
            if a.overall_score is not None
            and a.overall_score >= _settings.open_targets_association_min_score
        ]

    async def get_target_data_pathways(self, target_id: str) -> list[Pathway]:
        target = await self.get_target_data(target_id)
        return target.pathways

    async def get_target_data_interactions(self, target_id: str) -> list[Interaction]:
        target = await self.get_target_data(target_id)
        return target.interactions

    async def get_target_data_drug_summaries(self, target_id: str) -> list[DrugSummary]:
        target = await self.get_target_data(target_id)
        return target.drug_summaries

    async def get_target_data_mouse_phenotypes(
        self, target_id: str
    ) -> list[MousePhenotype]:
        target = await self.get_target_data(target_id)
        return target.mouse_phenotypes

    async def get_target_data_safety_liabilities(
        self, target_id: str
    ) -> list[SafetyLiability]:
        target = await self.get_target_data(target_id)
        return target.safety_liabilities

    async def get_target_data_genetic_constraints(
        self, target_id: str
    ) -> list[GeneticConstraint]:
        target = await self.get_target_data(target_id)
        return target.genetic_constraint

    async def get_target_evidences(
        self, target_id: str, efo_ids: list[str]
    ) -> dict[str, list[EvidenceRecord]]:
        """Fetch per-(target, disease) evidence records.

        Returns a dict keyed by disease_id mapping to a list of evidence records, each carrying the directionality fields
        used to classify whether the drug's action aligns with or opposes the disease mechanism. Empty list for any efo_id
        with no evidence.

        Fans out per efo so each (target, disease) pair gets its own 200-record budget from OT; a batched query shares one
        budget and starves rare diseases. Fetches run in parallel via asyncio.gather.

        Cache is one file per target_id (`target_evidences/<target_id>.json`) holding {efo_id: records}. Reads happen
        once at the top; writes are batched into one merge+rewrite after all fresh fetches complete, so concurrent EFO
        fetches for the same target cannot stomp the file.
        """
        if not efo_ids:
            return {}

        cached = _load_target_evidences(target_id, self.cache_dir)

        results: dict[str, list[EvidenceRecord]] = {}
        missing: list[str] = []
        for efo_id in efo_ids:
            entry = cached.get(efo_id)
            if entry is None:
                missing.append(efo_id)
            else:
                results[efo_id] = [
                    EvidenceRecord.model_validate(r) for r in entry["records"]
                ]

        if missing:
            fresh = await asyncio.gather(
                *[self._fetch_evidences_single(target_id, efo) for efo in missing]
            )
            new_serialized: dict[str, list[dict[str, Any]]] = {}
            for efo_id, records in zip(missing, fresh, strict=True):
                if records is None:
                    # Skipped pair: no evidence this run, and left uncached so a later run refetches it.
                    results[efo_id] = []
                    continue
                results[efo_id] = records
                new_serialized[efo_id] = [r.model_dump() for r in records]
            _save_target_evidences(
                target_id, new_serialized, self.cache_dir, ttl=CACHE_TTL
            )

        return {efo_id: results[efo_id] for efo_id in efo_ids}

    async def _fetch_evidences_single(
        self, target_id: str, efo_id: str
    ) -> list[EvidenceRecord] | None:
        """Fetch evidence records for a single (target, disease) pair (no cache).

        Returns None when OT fails the pair with its query-size server error (opentargets/issues#4770); any other error
        raises.
        """
        try:
            data = await self._graphql(
                self.BASE_URL,
                EVIDENCES_QUERY,
                variables={
                    "id": target_id,
                    "efoIds": [efo_id],
                    "size": OPEN_TARGETS_EVIDENCES_PAGE_SIZE,
                },
            )
        except DataSourceError as e:
            if OPEN_TARGETS_EVIDENCES_QUERY_SIZE_ERROR not in str(e):
                raise
            logger.warning(
                "Open Targets evidences query too large for %s x %s; skipping this pair",
                target_id,
                efo_id,
            )
            return None
        raw_target = (data.get("data") or {}).get("target") or {}
        rows = (raw_target.get("evidences") or {}).get("rows") or []

        records = [self._parse_evidence(r) for r in rows]
        # Keep only records whose disease_id matches the request (guards against cross-linked disease rows).
        records = [r for r in records if r.disease_id == efo_id]
        return records

    async def get_disease_drugs(self, disease_id: str) -> list[DrugSummary]:
        """All drugs for a disease, any target, any mechanism."""
        cached = cache_get("disease_drugs", {"disease_id": disease_id}, self.cache_dir)
        if cached:
            return [DrugSummary.model_validate(d) for d in cached]

        data = await self._graphql(
            self.BASE_URL,
            DISEASE_DRUGS_QUERY,
            {"id": disease_id, "completeSize": OPEN_TARGETS_COMPLETE_PAGE_SIZE},
        )
        result = self._parse_disease_drugs(data["data"])

        cache_set(
            "disease_drugs",
            {"disease_id": disease_id},
            [d.model_dump() for d in result],
            self.cache_dir,
        )

        return result

    async def get_disease_records(
        self, disease_ids: list[str]
    ) -> list[OpenTargetsDiseaseRecord]:
        """Fetch disease records by ID, in request order, asking Open Targets only for the IDs not yet cached.

        Raises DataSourceError naming every requested ID that Open Targets did not return. A retired ID is not served, so
        a missing ID means a retired one reached the client.
        """
        wanted = list(dict.fromkeys(disease_ids))
        records: dict[str, OpenTargetsDiseaseRecord] = {}
        uncached: list[str] = []
        for disease_id in wanted:
            cached = cache_get(
                "disease_record", {"disease_id": disease_id}, self.cache_dir
            )
            if cached:
                records[disease_id] = OpenTargetsDiseaseRecord.model_validate(cached)
            else:
                uncached.append(disease_id)

        if uncached:
            data = await self._graphql(
                self.BASE_URL,
                DISEASE_RECORDS_QUERY,
                {"ids": uncached, "completeSize": OPEN_TARGETS_COMPLETE_PAGE_SIZE},
            )
            rows = self._complete_rows(data["data"]["diseases"], "diseases")
            requested = set(uncached)
            for raw in rows:
                # Open Targets returns rows sorted by ID; keep only what was asked for.
                if raw["id"] not in requested:
                    continue
                record = OpenTargetsDiseaseRecord.from_open_targets(raw)
                records[record.id] = record
                cache_set(
                    "disease_record",
                    {"disease_id": record.id},
                    record.model_dump(),
                    self.cache_dir,
                    ttl=CACHE_TTL,
                )
            missing = [
                disease_id for disease_id in uncached if disease_id not in records
            ]
            if missing:
                raise DataSourceError(
                    self._source_name,
                    f"disease records not returned for IDs: {missing}",
                )

        return [records[disease_id] for disease_id in wanted]

    async def get_disease_synonyms(self, disease_name: str) -> DiseaseSynonyms:
        """Fetch exact and related synonyms for a disease by name."""
        disease_id = await self._resolve_disease_name(disease_name)

        cached = cache_get(
            "disease_synonyms", {"disease_id": disease_id}, self.cache_dir
        )
        if cached:
            return DiseaseSynonyms.model_validate(cached)

        data = await self._graphql(
            self.BASE_URL, DISEASE_SYNONYMS_QUERY, {"id": disease_id}
        )
        raw_disease = data["data"]["disease"]
        if raw_disease is None:
            raise DataSourceError(
                self._source_name,
                f"No disease found for '{disease_name}'",
            )
        relation_map: dict[str, str] = {
            "hasExactSynonym": "exact",
            "hasRelatedSynonym": "related",
            "hasNarrowSynonym": "narrow",
            "hasBroadSynonym": "broad",
        }
        grouped: dict[str, list[str]] = {v: [] for v in relation_map.values()}
        for entry in raw_disease.get("synonyms", []) or []:
            field = relation_map.get(entry.get("relation", ""))
            if field:
                grouped[field].extend(entry.get("terms", []) or [])

        parent_names = [p["name"] for p in raw_disease.get("parents", []) or []]

        result = DiseaseSynonyms(
            disease_id=raw_disease["id"],
            disease_name=raw_disease["name"].lower(),
            parent_names=parent_names,
            **grouped,
        )

        cache_set(
            "disease_synonyms",
            {"disease_id": disease_id},
            result.model_dump(),
            self.cache_dir,
        )

        return result

    # ------------------------------------------------------------------
    # Private: network calls
    # ------------------------------------------------------------------

    async def _resolve_disease_name(self, name: str) -> str:
        """Search by name → return EFO/MONDO disease ID."""
        data = await self._graphql(self.BASE_URL, DISEASE_SEARCH_QUERY, {"q": name})
        hits = data["data"]["search"]["hits"]
        disease_hits = [h for h in hits if h["entity"] == "disease"]
        if not disease_hits:
            raise DataSourceError(
                self._source_name,
                f"No disease found for '{name}'",
            )
        return disease_hits[0]["id"]

    async def resolve_disease_id(self, name: str) -> str | None:
        """Public, cached, non-raising wrapper around _resolve_disease_name.

        Returns OT's canonical disease ID for the given name, or None when no hit
        is found. Intended for dedup paths where a missing resolution is non-fatal.
        """
        cache_params = {"name": name.strip().lower()}
        cached = cache_get("disease_id_resolver", cache_params, self.cache_dir)
        if cached is not None:
            return cached or None
        try:
            disease_id = await self._resolve_disease_name(name)
        except DataSourceError:
            cache_set("disease_id_resolver", cache_params, "", self.cache_dir)
            return None
        cache_set("disease_id_resolver", cache_params, disease_id, self.cache_dir)
        return disease_id

    async def _fetch_drug(self, chembl_id: str) -> DrugData:
        """Fetch full drug node from Open Targets."""
        data = await self._graphql(
            self.BASE_URL,
            DRUG_QUERY,
            variables={
                "id": chembl_id,
                "completeSize": OPEN_TARGETS_COMPLETE_PAGE_SIZE,
                "aeSize": OPEN_TARGETS_ADVERSE_EVENTS_PAGE_SIZE,
            },
        )
        raw_drug = data["data"]["drug"]
        if raw_drug is None:
            raise DataSourceError(
                self._source_name,
                f"No drug found for ChEMBL ID '{chembl_id}'",
            )
        return self._parse_drug_data(raw_drug)

    async def _fetch_target(self, target_id: str) -> TargetData:
        """Fetch full target node. Paginates associations if needed."""
        data = await self._graphql(
            self.BASE_URL,
            TARGET_QUERY,
            variables={
                "id": target_id,
                "size": self.PAGE_SIZE,
                "completeSize": OPEN_TARGETS_COMPLETE_PAGE_SIZE,
            },
        )
        raw_target = data["data"]["target"]
        if raw_target is None:
            raise DataSourceError(
                self._source_name,
                f"No target found for '{target_id}'",
            )
        target_data = self._parse_target_data(raw_target)

        # Paginate if we hit the association page limit
        if len(target_data.associations) >= self.PAGE_SIZE:
            target_data.associations = await self._paginate_associations(target_id)

        return target_data

    async def _paginate_associations(self, target_id: str) -> list[Association]:
        """Fetch all associations when count exceeds single page."""
        all_associations: list[Association] = []
        page_index = 0

        while True:
            data = await self._graphql(
                self.BASE_URL,
                ASSOCIATIONS_PAGE_QUERY,
                variables={
                    "id": target_id,
                    "index": page_index,
                    "size": self.PAGE_SIZE,
                },
            )

            rows = data["data"]["target"]["associatedDiseases"]["rows"]
            all_associations.extend(self._parse_association(r) for r in rows)

            if len(rows) < self.PAGE_SIZE:
                break
            page_index += 1

        return all_associations

    # ------------------------------------------------------------------
    # Parsers: raw GraphQL response → Pydantic models
    # ------------------------------------------------------------------

    def _parse_drug_data(self, raw: dict) -> DrugData:
        targets: list[DrugTarget] = []
        mechanisms_of_action: list[MechanismOfAction] = []
        # OT aggregates MoA rows across source databases (ChEMBL, DrugBank, etc.), yielding rows with identical
        # (mechanism, action_type, targets); dedupe on that key so a MoA isn't reported multiple times.
        seen_moa: set[tuple] = set()
        seen_target: set[tuple] = set()
        for row in (raw.get("mechanismsOfAction") or {}).get("rows", []):
            moa = row["mechanismOfAction"]
            action_type = row.get("actionType")
            row_targets = row.get("targets", [])
            target_ids = [t["id"] for t in row_targets]
            target_symbols = [t["approvedSymbol"] for t in row_targets]
            moa_key = (moa, action_type, tuple(target_ids))
            if moa_key not in seen_moa:
                seen_moa.add(moa_key)
                mechanisms_of_action.append(
                    MechanismOfAction(
                        mechanism_of_action=moa,
                        action_type=action_type,
                        target_ids=target_ids,
                        target_symbols=target_symbols,
                    )
                )
            for t in row_targets:
                target_key = (t["id"], moa, action_type)
                if target_key in seen_target:
                    continue
                seen_target.add(target_key)
                targets.append(
                    DrugTarget(
                        target_id=t["id"],
                        target_symbol=t["approvedSymbol"],
                        mechanism_of_action=moa,
                        action_type=action_type,
                    )
                )

        warnings = [
            DrugWarning(
                warning_type=w.get("warningType", ""),
                description=w.get("description"),
                toxicity_class=w.get("toxicityClass"),
                country=w.get("country"),
                year=w.get("year"),
                efo_id=w.get("efoId"),
            )
            for w in self._complete_rows(raw.get("drugWarnings"), "drugWarnings")
        ]

        indications = [
            Indication(
                id=row.get("id", ""),
                disease_id=row["disease"]["id"],
                disease_name=(row["disease"]["name"] or "").lower(),
                max_clinical_stage=row.get("maxClinicalStage"),
            )
            for row in self._complete_rows(raw.get("indications"), "indications")
        ]

        adverse_events = [
            self._parse_adverse_event(ae)
            for ae in (raw.get("adverseEvents") or {}).get("rows", [])
        ]

        return DrugData(
            chembl_id=raw["id"],
            drug_type=raw.get("drugType"),
            maximum_clinical_stage=raw.get("maximumClinicalStage"),
            mechanisms_of_action=mechanisms_of_action,
            warnings=warnings,
            indications=indications,
            targets=targets,
            adverse_events=adverse_events,
            adverse_events_critical_value=(
                (raw.get("adverseEvents") or {}).get("stats") or {}
            ).get("criticalValue"),
        )

    def _parse_target_data(self, raw: dict) -> TargetData:
        return TargetData(
            target_id=raw["id"],
            symbol=raw["approvedSymbol"],
            name=raw.get("approvedName", ""),
            function_descriptions=raw.get("functionDescriptions") or [],
            associations=[
                self._parse_association(r)
                for r in (raw.get("associatedDiseases") or {}).get("rows", [])
            ],
            pathways=[self._parse_pathway(p) for p in raw.get("pathways", [])],
            interactions=[
                self._parse_interaction(i)
                for i in (raw.get("interactions") or {}).get("rows", [])
            ],
            drug_summaries=[
                self._parse_drug_summary(d)
                for d in self._complete_rows(
                    raw.get("drugAndClinicalCandidates"), "drugAndClinicalCandidates"
                )
            ],
            mouse_phenotypes=[
                self._parse_phenotype(p)
                for p in self._complete_rows(
                    raw.get("mousePhenotypes"), "mousePhenotypes"
                )
            ],
            safety_liabilities=[
                self._parse_safety_liability(sl)
                for sl in raw.get("safetyLiabilities", [])
            ],
            genetic_constraint=[
                self._parse_constraint(c) for c in raw.get("geneticConstraint", [])
            ],
        )

    def _parse_association(self, raw: dict) -> Association:
        datatype_scores = {s["id"]: s["score"] for s in raw.get("datatypeScores", [])}
        datasource_scores = {
            s["id"]: s["score"] for s in raw.get("datasourceScores", [])
        }
        disease = raw["disease"]
        therapeutic_areas = [ta["name"] for ta in disease.get("therapeuticAreas", [])]
        return Association(
            disease_id=disease["id"],
            disease_name=(disease["name"] or "").lower(),
            disease_description=disease.get("description") or "",
            overall_score=raw["score"],
            datatype_scores=datatype_scores,
            datasource_scores=datasource_scores,
            therapeutic_areas=therapeutic_areas,
        )

    def _parse_evidence(self, raw: dict) -> EvidenceRecord:
        disease = raw.get("disease") or {}
        vfc_raw = raw.get("variantFunctionalConsequence") or {}
        vfc = (
            VariantFunctionalConsequence(
                id=vfc_raw.get("id") or "",
                label=vfc_raw.get("label") or "",
            )
            if vfc_raw
            else None
        )
        return EvidenceRecord(
            disease_id=disease.get("id") or "",
            datatype_id=raw.get("datatypeId") or "",
            score=raw.get("score"),
            direction_on_target=raw.get("directionOnTarget"),
            direction_on_trait=raw.get("directionOnTrait"),
            variant_functional_consequence=vfc,
        )

    def _parse_pathway(self, raw: dict) -> Pathway:
        return Pathway(
            pathway_id=raw.get("pathwayId", ""),
            pathway_name=raw.get("pathway", ""),
            top_level_pathway=raw.get("topLevelTerm", ""),
        )

    def _parse_interaction(self, raw: dict) -> Interaction:
        source = raw.get("sourceDatabase", "")
        target_b = raw.get("targetB", {}) or {}
        return Interaction(
            interacting_target_id=target_b.get("id", raw.get("intB", "")),
            interacting_target_symbol=target_b.get("approvedSymbol", ""),
            interaction_score=raw.get("score"),
            source_database=source,
            biological_role=raw.get("intBBiologicalRole", ""),
            evidence_count=raw.get("count", 0),
            interaction_type=INTERACTION_TYPE_MAP.get(source.lower()),
        )

    def _parse_drug_summary(self, raw: dict) -> DrugSummary:
        drug = raw.get("drug") or {}
        diseases = []
        for d in raw.get("diseases", []):
            d_node = d.get("disease") or {}
            d_name = d_node.get("name")
            diseases.append(
                ClinicalDisease(
                    disease_from_source=d.get("diseaseFromSource", ""),
                    disease_id=d_node.get("id"),
                    disease_name=d_name.lower() if d_name else None,
                )
            )
        return DrugSummary(
            id=raw.get("id", ""),
            drug_id=drug.get("id", ""),
            drug_name=drug.get("name", "").lower(),
            drug_type=drug.get("drugType"),
            max_clinical_stage=raw.get("maxClinicalStage"),
            diseases=diseases,
        )

    def _parse_phenotype(self, raw: dict) -> MousePhenotype:
        categories = [c["label"] for c in raw.get("modelPhenotypeClasses", [])]
        models = [
            BiologicalModel(
                allelic_composition=m.get("allelicComposition") or "",
                genetic_background=m.get("geneticBackground") or "",
                literature=m.get("literature") or [],
                model_id=m.get("id") or "",
            )
            for m in raw.get("biologicalModels") or []
        ]
        return MousePhenotype(
            phenotype_id=raw.get("modelPhenotypeId") or "",
            phenotype_label=raw.get("modelPhenotypeLabel") or "",
            phenotype_categories=categories,
            biological_models=models,
        )

    def _parse_adverse_event(self, raw: dict) -> AdverseEvent:
        return AdverseEvent(
            name=raw["name"],
            count=raw["count"],
            log_likelihood_ratio=raw["logLR"],
        )

    def _parse_safety_liability(self, raw: dict) -> SafetyLiability:
        effects = [
            SafetyEffect(
                direction=e.get("direction", ""),
                dosing=e.get("dosing"),
            )
            for e in raw.get("effects", [])
        ]
        return SafetyLiability(
            event=raw.get("event"),
            event_id=raw.get("eventId"),
            effects=effects,
            datasource=raw.get("datasource"),
            literature=raw.get("literature"),
            url=raw.get("url"),
        )

    def _parse_constraint(self, raw: dict) -> GeneticConstraint:
        return GeneticConstraint(
            constraint_type=raw["constraintType"],
            exp=raw.get("exp"),
            obs=raw.get("obs"),
            oe=raw.get("oe"),
            oe_lower=raw.get("oeLower"),
            oe_upper=raw.get("oeUpper"),
            score=raw.get("score"),
            upper_bin=raw.get("upperBin"),
            upper_bin6=raw.get("upperBin6"),
        )

    def _parse_disease_drugs(self, data: dict) -> list[DrugSummary]:
        """Parse disease drugs — one entry per drug."""
        disease = data.get("disease") or {}
        rows = self._complete_rows(
            disease.get("drugAndClinicalCandidates"), "drugAndClinicalCandidates"
        )
        return [self._parse_drug_summary(row) for row in rows]

    def _complete_rows(self, page: dict | None, field: str) -> list[dict]:
        """Rows of a paged field that must be complete; raises when the page holds fewer rows than its count."""
        if not page:
            return []
        rows = page.get("rows") or []
        count = page.get("count")
        if count is not None and count > len(rows):
            raise DataSourceError(
                self._source_name,
                f"{field} returned {len(rows)} of {count} rows; raise OPEN_TARGETS_COMPLETE_PAGE_SIZE",
            )
        return rows


# ------------------------------------------------------------------
# GraphQL queries
# ------------------------------------------------------------------

DISEASE_SEARCH_QUERY = """
query($q: String!) {
    search(queryString: $q, entityNames: ["disease"], page: {index: 0, size: 1}) {
        hits { id entity }
    }
}
"""

DRUG_QUERY = """
query($id: String!, $completeSize: Int!, $aeSize: Int!) {
    drug(chemblId: $id) {
        id drugType
        maximumClinicalStage

        mechanismsOfAction {
            rows {
                mechanismOfAction actionType
                targets { id approvedSymbol }
            }
        }

        indications(page: {index: 0, size: $completeSize}) {
            count
            rows {
                id maxClinicalStage
                disease { id name }
            }
        }

        drugWarnings(page: {index: 0, size: $completeSize}) {
            count
            rows {
                warningType description toxicityClass
                country year efoId efoTerm
            }
        }

        adverseEvents(page: {index: 0, size: $aeSize}) {
            rows { name count logLR }
            stats { criticalValue }
        }
    }
}
"""

TARGET_QUERY = """
query($id: String!, $size: Int!, $completeSize: Int!) {
    target(ensemblId: $id) {
        id approvedSymbol approvedName functionDescriptions

        associatedDiseases(page: {index: 0, size: $size}) {
            rows {
                disease {
                    id name description
                    therapeuticAreas { id name }
                }
                score
                datatypeScores { id score }
                datasourceScores { id score }
            }
        }

        pathways { pathwayId pathway topLevelTerm }

        interactions(page: {index: 0, size: 200}) {
            rows {
                intB intBBiologicalRole score
                sourceDatabase count
                targetB { id approvedSymbol }
            }
        }

        drugAndClinicalCandidates(page: {index: 0, size: $completeSize}) {
            count
            rows {
                id maxClinicalStage
                drug {
                    id name drugType
                    mechanismsOfAction {
                        rows {
                            mechanismOfAction actionType
                            targets { id approvedSymbol }
                        }
                    }
                }
                diseases { diseaseFromSource disease { id name } }
            }
        }

        mousePhenotypes(page: {index: 0, size: $completeSize}) {
            count
            rows {
                modelPhenotypeId modelPhenotypeLabel
                modelPhenotypeClasses { id label }
                biologicalModels {
                    allelicComposition geneticBackground
                    id literature
                }
            }
        }

        safetyLiabilities {
            event
            eventId
            effects { direction dosing }
            datasource
            literature
            url
        }

        geneticConstraint {
            constraintType score exp obs
            oe oeLower oeUpper upperBin upperBin6
        }
    }
}
"""

BASELINE_EXPRESSION_QUERY = """
query BaselineExpression($id: String!, $size: Int!) {
  target(ensemblId: $id) {
    baselineExpression(page: {index: 0, size: $size}) {
      count
      rows {
        datasourceId
        median
        specificityScore
        tissueBiosampleFromSource
        tissueBiosampleParent { biosampleName }
      }
    }
  }
}
"""

ASSOCIATIONS_PAGE_QUERY = """
query($id: String!, $index: Int!, $size: Int!) {
    target(ensemblId: $id) {
        associatedDiseases(page: {index: $index, size: $size}) {
            rows {
                disease {
                    id name description
                    therapeuticAreas { id name }
                }
                score
                datatypeScores { id score }
                datasourceScores { id score }
            }
        }
    }
}
"""

EVIDENCES_QUERY = """
query($id: String!, $efoIds: [String!]!, $size: Int!) {
    target(ensemblId: $id) {
        evidences(efoIds: $efoIds, page: {index: 0, size: $size}) {
            rows {
                datatypeId
                score
                directionOnTarget
                directionOnTrait
                disease { id name }
                variantFunctionalConsequence { id label }
            }
        }
    }
}
"""

DISEASE_DRUGS_QUERY = """
query($id: String!, $completeSize: Int!) {
    disease(efoId: $id) {
        drugAndClinicalCandidates(page: {index: 0, size: $completeSize}) {
            count
            rows {
                id maxClinicalStage
                drug {
                    id name drugType
                    mechanismsOfAction {
                        rows {
                            mechanismOfAction actionType
                            targets { id approvedSymbol }
                        }
                    }
                }
            }
        }
    }
}
"""

DISEASE_RECORDS_QUERY = """
query($ids: [String!]!, $completeSize: Int!) {
    diseases(efoIds: $ids, page: {index: 0, size: $completeSize}) {
        count
        rows {
            id
            name
            obsoleteTerms
            dbXRefs
            synonyms {
                relation
                terms
            }
        }
    }
}
"""

DISEASE_SYNONYMS_QUERY = """
query($id: String!) {
    disease(efoId: $id) {
        id
        name
        parents { name }
        synonyms {
            relation
            terms
        }
    }
}
"""

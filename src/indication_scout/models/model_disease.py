"""A candidate disease and the Open Targets records behind it."""

from typing import Literal

from pydantic import BaseModel, model_validator

# Which step of resolve_mesh_id produced the descriptor.
MeshRoute = Literal["label", "canonical", "ot_synonym"]

DiseaseSource = Literal["competitor", "mechanism", "both"]

MESH_XREF_PREFIX = "MESH:"
EXACT_SYNONYM_RELATION = "hasExactSynonym"


class OpenTargetsDiseaseRecord(BaseModel):
    """One Open Targets disease record as served."""

    id: str = ""
    label: str = ""
    # obsoleteTerms: the IDs this record replaced. A retired ID is not served, so this is the only link from an old ID.
    retired_ids: list[str] = []
    # The MESH: entries of dbXRefs, prefix removed. Other vocabularies are dropped.
    mesh_xrefs: list[str] = []
    exact_synonyms: list[str] = []

    @model_validator(mode="before")
    @classmethod
    def coerce_nones(cls, values: dict) -> dict:
        for field_name, field_info in cls.model_fields.items():
            if values.get(field_name) is None and field_info.default is not None:
                values[field_name] = field_info.default
        return values

    @classmethod
    def from_open_targets(cls, raw: dict) -> "OpenTargetsDiseaseRecord":
        """Build from a raw `{ id name obsoleteTerms dbXRefs synonyms { relation terms } }` disease node."""
        return cls(
            id=raw.get("id"),
            label=raw.get("name"),
            retired_ids=raw.get("obsoleteTerms"),
            mesh_xrefs=[
                xref[len(MESH_XREF_PREFIX) :]
                for xref in (raw.get("dbXRefs") or [])
                if xref.startswith(MESH_XREF_PREFIX)
            ],
            exact_synonyms=list(
                dict.fromkeys(
                    term
                    for group in (raw.get("synonyms") or [])
                    if group.get("relation") == EXACT_SYNONYM_RELATION
                    for term in (group.get("terms") or [])
                    if term
                )
            ),
        )


class MeshTerm(BaseModel):
    """The term used to query ClinicalTrials.gov and PubMed."""

    descriptor_id: str = ""
    heading: str = ""
    route: MeshRoute | None = None

    @model_validator(mode="before")
    @classmethod
    def coerce_nones(cls, values: dict) -> dict:
        for field_name, field_info in cls.model_fields.items():
            if values.get(field_name) is None and field_info.default is not None:
                values[field_name] = field_info.default
        return values


class Disease(BaseModel):
    """One candidate disease, shown as one card."""

    # Unique within a run, assigned in creation order. Not stable across runs.
    internal_id: str
    # One record per Open Targets record merged into this candidate, in merge order.
    records: list[OpenTargetsDiseaseRecord] = []
    display_label: str = ""
    # Names of candidates merged into this one. Open Targets synonyms are not copied here.
    aliases: list[str] = []
    source: DiseaseSource
    mesh: MeshTerm | None = None

    @model_validator(mode="before")
    @classmethod
    def coerce_nones(cls, values: dict) -> dict:
        for field_name, field_info in cls.model_fields.items():
            if values.get(field_name) is None and field_info.default is not None:
                values[field_name] = field_info.default
        return values

    @classmethod
    def from_records(
        cls,
        internal_id: str,
        records: list[OpenTargetsDiseaseRecord],
        display_label: str,
        source: DiseaseSource,
    ) -> "Disease":
        return cls(
            internal_id=internal_id,
            records=list(records),
            display_label=display_label,
            source=source,
        )

    def current_ids(self) -> list[str]:
        return [record.id for record in self.records]

    def retired_ids(self) -> list[str]:
        return list(
            dict.fromkeys(
                retired for record in self.records for retired in record.retired_ids
            )
        )

    def has_current_id(self, ontology_id: str) -> bool:
        """True when a record has this ID as its current ID. The only ID test used to merge within a run."""
        return ontology_id in self.current_ids()

    def has_id(self, ontology_id: str) -> bool:
        """True for a current or a retired ID, so an ID stored under an earlier release still matches."""
        return ontology_id in self.current_ids() or ontology_id in self.retired_ids()

    def graph_record(self) -> OpenTargetsDiseaseRecord | None:
        """The record the mechanism graph is built from: the one the card is named after.

        A single record is that record, whatever a merge renamed the card to. With several records it is the one whose
        Open Targets label equals the display label; None when no record or more than one does.
        """
        if len(self.records) == 1:
            return self.records[0]
        label = self.display_label.lower().strip()
        named = [r for r in self.records if r.label.lower().strip() == label]
        return named[0] if len(named) == 1 else None

    def absorb(self, other: "Disease") -> None:
        """Take on another candidate's records and names; this candidate's ID, label and MeSH term are unchanged."""
        present = set(self.current_ids())
        for record in other.records:
            if record.id not in present:
                self.records.append(record)
                present.add(record.id)
        self.aliases = list(
            dict.fromkeys(
                name
                for name in [*self.aliases, other.display_label, *other.aliases]
                if name and name != self.display_label
            )
        )
        if other.source != self.source:
            self.source = "both"


def find_by_ontology_id(diseases: list[Disease], ontology_id: str) -> Disease | None:
    """The candidate a stored ID points at: a current-ID match wins over a retired-ID match.

    For IDs stored under any release (runbook rows), never for merging. Raises ValueError when the winning kind
    matches more than one candidate.
    """
    current = [d for d in diseases if d.has_current_id(ontology_id)]
    matches = current or [d for d in diseases if ontology_id in d.retired_ids()]
    if len(matches) > 1:
        raise ValueError(
            f"{ontology_id} matches {len(matches)} candidates: {[d.display_label for d in matches]}"
        )
    return matches[0] if matches else None

import logging
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, model_validator

if TYPE_CHECKING:
    from indication_scout.data_sources.open_targets_archive import OpenTargetsArchive

logger = logging.getLogger(__name__)

SALT_SUFFIXES = [
    " hydrochloride",
    " hydrobromide",
    " sulfate",
    " succinate",
    " chloride",
    " dimesylate",
    " tartrate",
    " citrate",
    " tosylate",
    " mesylate",
    " saccharate",
    " hemihydrate",
    " maleate",
    " phosphate",
    " malate",
    " esylate",
    " anhydrous",
]


def normalize_drug_name(name: str) -> str:
    name_lower = name.lower()
    for suffix in SALT_SUFFIXES:
        if name_lower.endswith(suffix):
            return name_lower[: -len(suffix)].strip()
    return name_lower


class DrugIntake(BaseModel):
    """Drug-level facts seeded before the per-pair sub-agents run.

    Shared by find_candidates (supervisor path) and run_pair_analysis (CLI pair path). Holds the
    ChEMBL id plus the facts the clinical-trials / literature sub-agents read: aliases, research codes,
    first_approval, and the drug's own FDA-approved indications. No competitor diseases, no
    approved-DROP — that stays in find_candidates.
    """

    chembl_id: str = ""
    aliases: list[str] = []
    # ChEMBL research codes the trial registry is searched with, beside the drug name.
    research_codes: list[str] = []
    # ChEMBL molecule type and the drug's own names without research codes; they tell a trial of this drug from a trial
    # of another product registered under the same code.
    molecule_type: str = ""
    names_without_codes: list[str] = []
    first_approval: int | None = (
        None  # year first approved anywhere; None if unresolved
    )
    approved_indications: list[str] = []

    @model_validator(mode="before")
    @classmethod
    def coerce_nones(cls, values: dict[str, Any]) -> dict[str, Any]:
        for field_name, field_info in cls.model_fields.items():
            if values.get(field_name) is None and field_info.default is not None:
                values[field_name] = field_info.default
        return values


async def seed_drug_intake(
    drug_name: str,
    cache_dir: Path,
    date_before: date | None = None,
    *,
    archive: "OpenTargetsArchive | None" = None,
) -> DrugIntake:
    """Resolve a drug and gather its drug-level facts (aliases, research codes, first_approval, approved indications).

    Closure-free extraction of the drug-level seeding formerly inlined in find_candidates. Resolves the ChEMBL id itself.
    Each external call is guarded — a failure logs and leaves the corresponding field at its empty/None default (no
    fabricated values, per project rules).

    When `date_before` is set, the approved-indication path swaps live openFDA for the hardcoded approvals table (the live
    path leaks approvals past the cutoff); mirrors the swap find_candidates performed inline.
    """
    # Deferred imports: these modules pull in data-source clients that read settings at import time. Keeping them local
    # avoids import-time settings access in this otherwise-pure helper module.
    from indication_scout.data_sources.chembl import (
        ChEMBLClient,
        get_all_drug_names,
        names_without_codes,
        research_codes,
        resolve_drug_name,
    )
    from indication_scout.data_sources.fda import FDAClient
    from indication_scout.services.approval_check import (
        list_approved_indications_at,
        list_approved_indications_from_labels,
    )

    drug_name = normalize_drug_name(drug_name)
    if archive is not None:
        if date_before is None:
            raise ValueError("Archived drug intake requires a cutoff")
        archived_molecule = archive.resolve_molecule(drug_name)
        return DrugIntake(
            chembl_id=archived_molecule.id,
            aliases=archived_molecule.names,
            first_approval=archived_molecule.first_approval,
            approved_indications=list_approved_indications_at(drug_name, date_before),
        )

    # Raises DataSourceError if the drug is unknown — caller relies on this as a fail-fast existence check.
    chembl_id = await resolve_drug_name(drug_name, cache_dir)

    aliases: list[str] = []
    try:
        aliases = await get_all_drug_names(chembl_id, cache_dir)
    except Exception as e:
        logger.warning(
            "seed_drug_intake: get_all_drug_names failed for %s: %s", chembl_id, e
        )

    first_approval: int | None = None
    codes: list[str] = []
    molecule_type = ""
    own_names: list[str] = []
    try:
        async with ChEMBLClient(cache_dir=cache_dir) as chembl_client:
            molecule = await chembl_client.get_molecule(chembl_id)
        first_approval = molecule.first_approval
        codes = research_codes(molecule)
        molecule_type = molecule.molecule_type
        own_names = names_without_codes(molecule)
    except Exception as e:
        logger.warning(
            "seed_drug_intake: get_molecule(first_approval, research codes, identity) failed for %s: %s",
            chembl_id,
            e,
        )

    # Seed approved_indications from the drug's own FDA label, independent of any candidate list.
    seed_aliases = aliases or [drug_name]
    approved_indications: list[str] = []
    try:
        if date_before is not None:
            approved_indications = list_approved_indications_at(drug_name, date_before)
        else:
            async with FDAClient(cache_dir=cache_dir) as fda_client:
                label_texts = await fda_client.get_all_label_indications(seed_aliases)
            label_indications = await list_approved_indications_from_labels(
                label_texts=label_texts,
                cache_dir=cache_dir,
            )
            # The hardcoded table backs up the label: openFDA can drop a current label from its name index.
            table_indications = list_approved_indications_at(drug_name, date.today())
            seen = {i.lower().strip() for i in label_indications}
            approved_indications = label_indications + [
                i for i in table_indications if i.lower().strip() not in seen
            ]
    except Exception as e:
        logger.warning(
            "seed_drug_intake: approved-indication seed failed for %s: %s", drug_name, e
        )

    return DrugIntake(
        chembl_id=chembl_id,
        aliases=aliases,
        research_codes=codes,
        molecule_type=molecule_type,
        names_without_codes=own_names,
        first_approval=first_approval,
        approved_indications=approved_indications,
    )

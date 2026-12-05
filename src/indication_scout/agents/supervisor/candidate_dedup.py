"""Hierarchical LLM dedup pass for candidate diseases.

`merge_and_dedup()` calls `run_hierarchical_dedup` after the exact-match passes (ID, name, OT name-resolve). The LLM
identifies super/subtype pairs those passes miss (e.g. "ulcerative colitis" ⊂ "inflammatory bowel disease") and picks
ONE survivor per pair by which level is most actionable for the drug's mechanism. On any failure it logs a WARNING and
yields zero decisions, so the caller keeps all candidates (error by omission).
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any, Literal, cast

from pydantic import BaseModel, Field, model_validator

from indication_scout.constants import DISEASE_SYNONYM_CANONICAL
from indication_scout.data_sources.base_client import DataSourceError
from indication_scout.services.disease_helper import merge_duplicate_diseases
from indication_scout.services.llm import parse_last_json_object, query_llm

logger = logging.getLogger(__name__)

DiseaseSource = Literal["competitor", "mechanism", "both"]


class HierarchyDecision(BaseModel):
    """One survivor + the entries it subsumes (super- or subtypes)."""

    survivor: str = ""
    dropped: list[str] = Field(default_factory=list)
    reason: str = ""

    @model_validator(mode="before")
    @classmethod
    def coerce_nones(cls, values: dict) -> dict:
        for field_name, field_info in cls.model_fields.items():
            if values.get(field_name) is None:
                if field_info.default_factory is not None:
                    values[field_name] = cast(
                        Callable[[], Any], field_info.default_factory
                    )()
                elif field_info.default is not None:
                    values[field_name] = field_info.default
        return values


class HierarchyDedupOutput(BaseModel):
    """Decisions returned by the hierarchical LLM pass."""

    decisions: list[HierarchyDecision] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def coerce_nones(cls, values: dict) -> dict:
        for field_name, field_info in cls.model_fields.items():
            if values.get(field_name) is None:
                if field_info.default_factory is not None:
                    values[field_name] = cast(
                        Callable[[], Any], field_info.default_factory
                    )()
                elif field_info.default is not None:
                    values[field_name] = field_info.default
        return values


async def run_hierarchical_dedup(
    drug_name: str,
    mechanism_targets: list[tuple[str, str]],
    candidates: list[tuple[str, str, str | None]],
) -> HierarchyDedupOutput:
    """Ask an LLM to identify hierarchical (super/subtype) overlaps among candidates.

    Args:
        drug_name: the drug under analysis (for MoA-aware survivor selection).
        mechanism_targets: (gene, action_type) pairs from the mechanism agent.
        candidates: merged list of (canonical_name, source, efo_id_or_None); source ∈ {"competitor", "mechanism", "both"}.

    Returns:
        HierarchyDedupOutput. On any failure, `decisions=[]` with a WARNING; the caller keeps every candidate.

    Guards applied here: decisions naming an unknown survivor are dropped; in `dropped`, the survivor's own name and
    unknown names are filtered out, and the decision is kept only if a valid drop remains. A name dropped across
    several decisions is removed once by the caller at apply time.
    """
    if len(candidates) < 2:
        return HierarchyDedupOutput(decisions=[])

    prompt = _build_prompt(drug_name, mechanism_targets, candidates)
    try:
        raw = await query_llm(prompt)
    except Exception as e:
        logger.warning(
            "hierarchical dedup LLM call failed for drug=%r (%d candidates): %r — "
            "keeping all candidates",
            drug_name,
            len(candidates),
            e,
        )
        return HierarchyDedupOutput(decisions=[])

    parsed = parse_last_json_object(raw)
    if parsed is None:
        logger.warning(
            "hierarchical dedup returned unparseable JSON for drug=%r: %r — "
            "keeping all candidates",
            drug_name,
            raw[:300],
        )
        return HierarchyDedupOutput(decisions=[])

    decisions_raw = parsed.get("decisions")
    if not isinstance(decisions_raw, list):
        logger.warning(
            "hierarchical dedup JSON missing 'decisions' list for drug=%r: %r — "
            "keeping all candidates",
            drug_name,
            parsed,
        )
        return HierarchyDedupOutput(decisions=[])

    known_names = {name for (name, _src, _eid) in candidates}
    cleaned: list[HierarchyDecision] = []
    for item in decisions_raw:
        if not isinstance(item, dict):
            continue
        survivor = (item.get("survivor") or "").strip()
        dropped_raw = item.get("dropped") or []
        reason = (item.get("reason") or "").strip()

        if survivor not in known_names:
            logger.warning(
                "hierarchical dedup names unknown survivor %r for drug=%r — "
                "ignoring decision",
                survivor,
                drug_name,
            )
            continue
        if not isinstance(dropped_raw, list):
            continue

        dropped = [
            d.strip()
            for d in dropped_raw
            if isinstance(d, str) and d.strip() in known_names and d.strip() != survivor
        ]
        if not dropped:
            continue

        cleaned.append(
            HierarchyDecision(survivor=survivor, dropped=dropped, reason=reason)
        )

    return HierarchyDedupOutput(decisions=cleaned)


def _build_prompt(
    drug_name: str,
    mechanism_targets: list[tuple[str, str]],
    candidates: list[tuple[str, str, str | None]],
) -> str:
    """Build the hierarchical-dedup prompt."""
    target_str = (
        ", ".join(f"{g} ({a})" for g, a in mechanism_targets)
        if mechanism_targets
        else "(no mechanism targets recorded)"
    )
    rows = "\n".join(
        f"- name: {name!r}, source: {source}, efo_id: {efo_id or '(unknown)'}"
        for (name, source, efo_id) in candidates
    )
    return f"""Task: identify hierarchical (super/subtype) overlaps among the candidate
diseases below and decide which single entry to KEEP per overlap. Return
decisions so a downstream filter can drop the rest.

Drug under analysis: {drug_name!r}
Drug mechanism targets: {target_str}

Candidate list (each line is one entry):
{rows}

Rules:
- A "hierarchical overlap" is any pair where one entry is a clinical SUBTYPE of
  another (e.g. ulcerative colitis ⊂ inflammatory bowel disease; type 2
  diabetes mellitus ⊂ diabetes mellitus; non-alcoholic steatohepatitis ⊂
  non-alcoholic fatty liver disease).
- Synonyms (NAFLD ↔ non-alcoholic fatty liver disease) are also overlaps and
  should produce one decision picking either spelling.
- DO NOT group sibling diseases (two distinct subtypes of the same parent) —
  only true super/subtype relationships.
- HARD RULE: every entry in a decision's `dropped` list MUST be either a
  super/subtype or a synonym of that decision's `survivor`. Never put a
  sibling, cousin, or otherwise unrelated entry in `dropped`, even if the
  entry seems clinically irrelevant to the drug's mechanism. Clinical
  relevance is NOT your concern here — this step ONLY removes redundant
  hierarchical overlaps. A different downstream step filters by relevance.
  Example: with candidates {{diabetes mellitus, type 2 diabetes mellitus,
  type 1 diabetes mellitus}}, the ONLY valid decision is
  {{survivor: "type 2 diabetes mellitus" OR "diabetes mellitus",
   dropped: [the other one]}}. T1DM is a SIBLING of T2DM and MUST be left
  alone, regardless of how poorly it fits the drug.
- For each overlap, pick the ONE survivor. DEFAULT: prefer the SUBTYPE — it is
  more actionable as a repurposing candidate than its parent. The parent only
  wins when the subtype is itself an approved/standard indication for this
  drug (so dropping it removes a non-opportunity) AND the parent has a
  clinically distinct uncovered population not subsumed by the subtype.
  Heuristics:
    * Default: keep the subtype, drop the parent. Broad parent terms like
      "metabolic disease", "cancer", "autoimmune disease" are rarely useful
      as repurposing candidates and should lose to any specific child.
    * Exception: if the subtype IS the drug's approved indication (e.g.
      type 2 diabetes for metformin) AND the parent encompasses additional
      uncovered populations, prefer the parent.
    * For synonyms (NAFLD ↔ non-alcoholic fatty liver disease), either
      spelling is fine — pick the more clinically standard form.
    * Source tag is informative but not decisive: "both" entries are slightly
      preferred (they had independent support) but can still be dropped if
      another entry is the better match.
- One decision per overlap. Do not produce decisions that don't drop anyone.
- Use the EXACT canonical names shown in the candidate list above (do not
  reword, abbreviate, or add/remove articles).

Return a single JSON object:

{{"decisions": [
  {{"survivor": "<canonical name>",
    "dropped": ["<canonical name>", ...],
    "reason": "<short clinical reason, log-only>"}}
]}}

If there are NO hierarchical overlaps, return {{"decisions": []}}.

Return only the JSON object. Do not include any other text.
"""


def _apply_collapse(
    allowed_diseases: dict[str, tuple[str, DiseaseSource]],
    allowed_efo_ids: dict[str, str],
    survivor_key: str,
    dropped_keys: list[str],
) -> list[tuple[str, str]]:
    """Fold `dropped_keys` into `survivor_key`, mutating both dicts. Returns (dropped_name, survivor_name) pairs.

    Sources merge to "both" when the collapsed entries came from different routes, matching the exact-match passes.
    An EFO ID pointing at a dropped key is repointed at the survivor so later ID lookups still resolve.
    The survivor takes the earliest list slot of the group, so a collapse never demotes a disease the competitor
    route ranked high.
    """
    survivor_name, survivor_source = allowed_diseases[survivor_key]
    group = {survivor_key, *dropped_keys}
    sources = {allowed_diseases[k][1] for k in group}
    if len(sources) > 1:
        survivor_source = "both"

    collapsed: list[tuple[str, str]] = []
    for key in dropped_keys:
        if key == survivor_key:
            continue
        for efo_id in [e for e, v in allowed_efo_ids.items() if v == key]:
            allowed_efo_ids[efo_id] = survivor_key
        collapsed.append((allowed_diseases[key][0], survivor_name))

    # Rebuild in place: the survivor goes where the group's first entry was; the group's other entries are dropped.
    rebuilt: dict[str, tuple[str, DiseaseSource]] = {}
    for key, value in allowed_diseases.items():
        if key not in group:
            rebuilt[key] = value
        elif survivor_key not in rebuilt:
            rebuilt[survivor_key] = (survivor_name, survivor_source)
    allowed_diseases.clear()
    allowed_diseases.update(rebuilt)
    return collapsed


def collapse_synonym_entries(
    allowed_diseases: dict[str, tuple[str, DiseaseSource]],
    allowed_efo_ids: dict[str, str],
) -> list[tuple[str, str]]:
    """Collapse allowlist entries that are the same disease under two names.

    Deterministic counterpart to `run_hierarchical_dedup`, driven by the hardcoded `DISEASE_SYNONYM_CANONICAL` table.
    Only exact synonyms collapse; parent/child pairs are left alone. Acts only where a group has two or more entries,
    so a lone entry is never renamed.

    Survivor is the entry carrying the group's canonical name, else the earliest entry. Either way it takes the
    group's earliest list slot (competitor entries are inserted in score order, so this keeps the best rank). Sources merge to "both" when the entries came
    from different routes, and EFO IDs pointing at a dropped key are repointed at the survivor.

    Mutates both dicts in place. Returns (dropped_name, survivor_name) pairs in collapse order, for logging.
    """
    groups: dict[str, list[str]] = {}
    for key in allowed_diseases:
        canonical = DISEASE_SYNONYM_CANONICAL.get(key)
        if canonical is not None:
            groups.setdefault(canonical, []).append(key)

    collapsed: list[tuple[str, str]] = []
    for canonical, keys in groups.items():
        if len(keys) < 2:
            continue

        canonical_key = canonical.lower().strip()
        survivor_key = canonical_key if canonical_key in keys else keys[0]
        collapsed.extend(
            _apply_collapse(
                allowed_diseases,
                allowed_efo_ids,
                survivor_key,
                [k for k in keys if k != survivor_key],
            )
        )

    return collapsed


async def merge_mechanism_entries(
    drug_name: str,
    allowed_diseases: dict[str, tuple[str, DiseaseSource]],
    allowed_efo_ids: dict[str, str],
) -> list[tuple[str, str]]:
    """Ask the merge LLM to fold mechanism-route names into an existing candidate under another name.

    The mechanism route's names reach the allowlist after the competitor merge and are matched only by ontology ID
    and exact name, so the same disease under a second name survives as its own candidate. This runs the merge over
    the full list.

    Only cards with at least one mechanism-sourced entry are applied; competitor names were decided upstream. The
    survivor is the non-mechanism entry when the card has one.

    A merge failure leaves every candidate in place, at the cost of a duplicate name.
    """
    mechanism_keys = {
        key for key, (_, source) in allowed_diseases.items() if source == "mechanism"
    }
    if not mechanism_keys or len(allowed_diseases) < 2:
        return []

    names = [name for name, _ in allowed_diseases.values()]
    try:
        result = await merge_duplicate_diseases(names)
    except DataSourceError as e:
        logger.warning(
            "merge_mechanism_entries: merge failed for drug=%r (%d candidates): %s — keeping all candidates",
            drug_name,
            len(names),
            e,
        )
        return []

    same: set[frozenset[str]] = set()
    for name_a, name_b in result:
        a, b = name_a.lower().strip(), name_b.lower().strip()
        if a != b and a in allowed_diseases and b in allowed_diseases:
            same.add(frozenset({a, b}))

    # A name joins an earlier card only when the model paired it with every name already on that card. Never on one
    # shared link alone: given only A-B and A-C, C stays apart from A and B because B-C was never judged.
    paired = {k for pair in same for k in pair}
    cards: list[list[str]] = []
    for key in allowed_diseases:
        if key not in paired:
            continue
        card = next(
            (c for c in cards if all(frozenset({m, key}) in same for m in c)), None
        )
        if card is None:
            cards.append([key])
        else:
            card.append(key)

    collapsed: list[tuple[str, str]] = []
    for keys in cards:
        if len(keys) < 2 or not any(k in mechanism_keys for k in keys):
            continue

        established = [k for k in keys if k not in mechanism_keys]
        survivor_key = established[0] if established else keys[0]
        collapsed.extend(
            _apply_collapse(
                allowed_diseases,
                allowed_efo_ids,
                survivor_key,
                [k for k in keys if k != survivor_key],
            )
        )

    return collapsed

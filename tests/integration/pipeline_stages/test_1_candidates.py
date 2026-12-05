"""Stage 1 — candidate list: competitor + mechanism seeding, merge/dedup, and the FDA-approved drop.

Hits real Open Targets, ChEMBL, openFDA and Anthropic. Uses the test database (scout_test).

Diseases are matched by Open Targets ID, not name: Open Targets renames diseases between releases ("stroke" became
"stroke disorder", "obesity" became "obesity disorder"), and a name check silently stops matching. IDs were taken from
semaglutide's own candidates on 2026-12-05.
"""

import asyncio
import itertools

from langchain_core.messages.tool import ToolCall

from indication_scout.agents.supervisor.supervisor_tools import build_supervisor_tools
from indication_scout.services.retrieval import RetrievalService

from .conftest import DRUG

_tc_id = itertools.count()

# Surfaced in every gold run (spec candidate_set_contains). Each entry lists the accepted IDs of one disease; a
# candidate counts when any of its IDs, including those it absorbed in a merge, is accepted.
_REQUIRED = {
    "heart failure": {"MONDO_0005252"},
    "type 1 diabetes mellitus": {"MONDO_0005147"},
    "myocardial infarction": {"MONDO_0005068"},
    "stroke disorder": {"MONDO_0005098"},
    "alcohol abuse or dependence": {"MONDO_0002046", "MONDO_0007079"},
}

# On-label semaglutide uses (openFDA label + CURATED_FDA_APPROVED_CANDIDATES). An approved use is not a repurposing
# candidate and must be dropped before the list is published.
_APPROVED = {
    "MONDO_0005148": "type 2 diabetes mellitus",
    "MONDO_0011122": "obesity disorder",
    "MONDO_0005139": "morbid obesity",
    "MONDO_0005300": "chronic kidney disease",
    "MONDO_0007027": "metabolic dysfunction-associated steatohepatitis",
}


def _tc(name: str, **args) -> ToolCall:
    return ToolCall(name=name, args=args, id=f"tc{next(_tc_id)}", type="tool_call")


async def test_semaglutide_candidate_list(llm, db_session_truncating, test_cache_dir):
    svc = RetrievalService(test_cache_dir)
    tools_list, get_merged_allowlist, _, _ = build_supervisor_tools(
        llm=llm, svc=svc, db=db_session_truncating
    )
    tools = {t.name: t for t in tools_list}

    # find_candidates waits for analyze_mechanism before merging, so both run together as in a real run.
    await asyncio.gather(
        tools["find_candidates"].ainvoke(_tc("find_candidates", drug_name=DRUG)),
        tools["analyze_mechanism"].ainvoke(_tc("analyze_mechanism", drug_name=DRUG)),
    )

    allowlist = get_merged_allowlist()
    all_ids = {ot_id for d in allowlist.values() for ot_id in d.ot_ids}
    listed = sorted((d.name, d.ot_ids) for d in allowlist.values())

    missing = [name for name, ids in _REQUIRED.items() if not ids & all_ids]
    assert missing == [], f"required candidates missing: {missing}; got {listed}"

    # A candidate is checked under the ID it was created as. A broader disease that absorbed an approved one in a merge
    # keeps its own approval verdict and is not a leak. A mechanism candidate can arrive without an ID; it has nothing
    # to check here.
    leaked = sorted(
        _APPROVED[d.ot_ids[0]]
        for d in allowlist.values()
        if d.ot_ids and d.ot_ids[0] in _APPROVED
    )
    assert leaked == [], f"approved uses left in the candidate list: {leaked}"

    # Every entry is a real source route, never an invented one.
    assert {d.source for d in allowlist.values()} <= {
        "competitor",
        "mechanism",
        "both",
    }

"""Stage 1 — candidate list: competitor + mechanism seeding, merge/dedup, and the FDA-approved drop.

Hits real Open Targets, ChEMBL, openFDA and Anthropic. Uses the test database (scout_test).
"""

import asyncio
import itertools

from langchain_core.messages.tool import ToolCall

from indication_scout.agents.supervisor.supervisor_tools import build_supervisor_tools
from indication_scout.services.retrieval import RetrievalService

from .conftest import DRUG

_tc_id = itertools.count()

# Surfaced in every gold run (spec candidate_set_contains). Each entry lists the accepted spellings of one disease.
_REQUIRED = [
    {"heart failure"},
    {"type 1 diabetes mellitus"},
    {"myocardial infarction"},
    {"stroke", "stroke disorder"},
    {"alcohol abuse", "alcohol use disorder", "alcohol dependence"},
]

# On-label semaglutide uses (openFDA label + CURATED_FDA_APPROVED_CANDIDATES). An approved use is not a repurposing
# candidate and must be dropped before the list is published.
_APPROVED = {
    "type 2 diabetes mellitus",
    "obesity",
    "morbid obesity",
    "chronic kidney disease",
    "metabolic dysfunction-associated steatohepatitis",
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
    names = {canonical.lower() for canonical, _, _ in allowlist.values()}

    missing = [sorted(spellings) for spellings in _REQUIRED if not spellings & names]
    assert missing == [], f"required candidates missing: {missing}; got {sorted(names)}"

    leaked = _APPROVED & names
    assert (
        leaked == set()
    ), f"approved uses left in the candidate list: {sorted(leaked)}"

    # Every entry is a real source route, never an invented one.
    assert {source for _, source, _ in allowlist.values()} <= {
        "competitor",
        "mechanism",
        "both",
    }

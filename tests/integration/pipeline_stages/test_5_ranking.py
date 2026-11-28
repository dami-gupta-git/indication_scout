"""Stage 5 — ranking: the supervisor prompt ranks five semaglutide candidates from the labels the gold report recorded
for them. One query_llm call with supervisor.txt as the system prompt, rendered the same way as
tests/integration/agents/supervisor/test_supervisor_ranking.py.

Hits real Anthropic.
"""

from indication_scout.services.llm import query_llm
from tests.integration.agents.supervisor.test_supervisor_ranking import (
    SUPERVISOR_PROMPT,
    _parse_order,
    _rank_task,
)

# Labels copied from the gold report's disease_findings (literature evidence_summary + clinical_trials signals/closure).
_CANDIDATES = [
    {
        "disease": "heart failure",
        "pmids": 959,
        "dev_stage": "completed_phase2",
        "highest_completed_phase": "Phase 2",
        "strength": "strong",
        "direction": "supports",
        "design": "rct_or_controlled",
        "basis": "drug_specific",
        "closure": "live",
    },
    {
        "disease": "alzheimer disease",
        "pmids": 709,
        "dev_stage": "completed_phase3",
        "completed_phase_3": "yes",
        "highest_completed_phase": "Phase 3",
        "strength": "strong",
        "direction": "contradicts",
        "design": "rct_or_controlled",
        "basis": "drug_specific",
        "closure": "live",
    },
    {
        "disease": "type 1 diabetes mellitus",
        "pmids": 548,
        "dev_stage": "active_phase3",
        "completed_phase_3": "yes",
        "active_phase_3": "yes",
        "highest_completed_phase": "Phase 2/Phase 3",
        "strength": "strong",
        "direction": "supports",
        "design": "rct_or_controlled",
        "basis": "drug_specific",
        "closure": "live",
    },
    {
        "disease": "hypoglycemia",
        "pmids": 989,
        "dev_stage": "untested",
        "strength": "none",
        "direction": "none",
        "design": "undetermined",
        "basis": "none",
        "closure": "unknown",
    },
    {
        "disease": "stroke disorder",
        "pmids": 934,
        "dev_stage": "active_phase3",
        "active_phase_3": "yes",
        "highest_completed_phase": "Phase 2",
        "strength": "strong",
        "direction": "mixed",
        "design": "rct_or_controlled",
        "basis": "drug_specific",
        "closure": "live",
    },
]


async def test_semaglutide_ranking():
    response = await query_llm(_rank_task(_CANDIDATES), system=SUPERVISOR_PROMPT)
    order = _parse_order(response)

    assert sorted(order) == sorted(
        c["disease"] for c in _CANDIDATES
    ), f"not a permutation: {order}"
    # Gold: type 1 diabetes and stroke (active Phase 3, strong drug-specific RCT evidence) lead; their relative order
    # swaps between runs (spec: membership only).
    assert set(order[:2]) == {"type 1 diabetes mellitus", "stroke disorder"}, order
    # A completed Phase 3 that contradicts, and a candidate with no evidence at all, sit at the bottom.
    assert set(order[-2:]) == {"alzheimer disease", "hypoglycemia"}, order

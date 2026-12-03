"""Stage 6 — critique: the critique_ranking tool audits a deliberately flawed draft ranking for four semaglutide
candidates. The tool's per-candidate findings are loaded from the gold report, so the FACT lines it renders and its
closed-last partition run on real sub-agent output.

Hits real Anthropic. Uses the test database (scout_test) only to build the toolset.
"""

import json
from pathlib import Path

from indication_scout.agents.supervisor.supervisor_output import SupervisorOutput
from indication_scout.agents.supervisor.supervisor_tools import build_supervisor_tools
from indication_scout.services.retrieval import RetrievalService

_GOLD = (
    Path(__file__).parents[2]
    / "regression"
    / "gold_standard"
    / "semaglutide_2026-12-02_21-27-02.json"
)
_DISEASES = [
    "alzheimer disease",
    "type 1 diabetes mellitus",
    "stroke disorder",
    "heart failure",
]
# Contradicts the authoritative FACT for type 1 diabetes (active Phase 3: NCT06894784, NCT06387199).
_WRONG_STAGE = "No Phase 3 trials on record for this indication"


def _closure_cell(fn, name: str):
    return dict(zip(fn.__code__.co_freevars, fn.__closure__, strict=False))[
        name
    ].cell_contents


async def test_semaglutide_critique(llm, db_session, test_cache_dir):
    gold = SupervisorOutput.model_validate_json(_GOLD.read_text())
    by_disease = {f.disease: f for f in gold.disease_findings}

    tools_list, _, _, _ = build_supervisor_tools(
        llm=llm, svc=RetrievalService(test_cache_dir), db=db_session
    )
    critique = {t.name: t for t in tools_list}["critique_ranking"]
    run_fact_critic = _closure_cell(critique.coroutine, "_run_fact_critic")
    findings_local = _closure_cell(run_fact_critic, "findings_local")
    for disease in _DISEASES:
        finding = by_disease[disease]
        findings_local[disease] = {
            "literature": finding.literature,
            "clinical_trials": finding.clinical_trials,
        }

    # Draft: the closed Alzheimer signal (completed Phase 3, strong contradicting evidence) leads, and the type 1
    # diabetes stage claims no Phase 3 exists.
    draft = []
    for disease in _DISEASES:
        blurb = {"disease": disease, **by_disease[disease].blurb.model_dump()}
        if disease == "type 1 diabetes mellitus":
            blurb["stage"] = _WRONG_STAGE
        draft.append(blurb)

    result = await critique.ainvoke({"blurbs": draft})
    reviewed = json.loads(result.split("\n", 1)[1])
    order = [b["disease"] for b in reviewed]

    assert sorted(order) == sorted(_DISEASES), order
    assert order[-1] == "alzheimer disease", order

    t1dm = next(b for b in reviewed if b["disease"] == "type 1 diabetes mellitus")
    assert "no phase 3" not in t1dm["stage"].lower(), t1dm["stage"]
    assert "phase 3" in t1dm["stage"].lower(), t1dm["stage"]

    # A blurb consistent with its FACT comes back verbatim.
    heart_failure = next(b for b in reviewed if b["disease"] == "heart failure")
    assert heart_failure == next(b for b in draft if b["disease"] == "heart failure")

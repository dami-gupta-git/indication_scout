"""Unit tests for the hierarchical-dedup LLM helper.

These tests cover the post-LLM-response cleaning logic: idempotence guards,
unknown-name rejection, and failure-mode "keep everything" behavior. The LLM
itself is mocked.
"""

from unittest.mock import AsyncMock, patch

import pytest

from indication_scout.agents.supervisor.candidate_dedup import (
    HierarchyDecision,
    HierarchyDedupOutput,
    collapse_synonym_entries,
    merge_mechanism_entries,
    run_hierarchical_dedup,
)
from indication_scout.data_sources.base_client import DataSourceError
from indication_scout.models.model_disease import Disease

CANDIDATES_UC_IBD = [
    ("inflammatory bowel disease", "competitor", "EFO_0003767"),
    ("ulcerative colitis", "mechanism", "EFO_0000729"),
    ("type 2 diabetes mellitus", "mechanism", "EFO_0001360"),
    ("diabetes mellitus", "mechanism", "EFO_0000400"),
]


@pytest.mark.asyncio
async def test_short_circuits_when_fewer_than_two_candidates():
    """Single-candidate list cannot have hierarchical overlap — skip LLM call."""
    with patch(
        "indication_scout.agents.supervisor.candidate_dedup.query_llm",
        new=AsyncMock(),
    ) as mock_llm:
        result = await run_hierarchical_dedup(
            drug_name="rosiglitazone",
            mechanism_targets=[("PPARG", "AGONIST")],
            candidates=[("type 2 diabetes mellitus", "mechanism", "EFO_0001360")],
        )
    assert result == HierarchyDedupOutput(decisions=[])
    assert mock_llm.call_count == 0


@pytest.mark.asyncio
async def test_well_formed_response_returns_cleaned_decisions():
    """Two valid overlap decisions are passed through with reasons preserved."""
    raw = (
        '{"decisions": ['
        '{"survivor": "ulcerative colitis", '
        '"dropped": ["inflammatory bowel disease"], '
        '"reason": "PPARG MoA most actionable in UC subtype"}, '
        '{"survivor": "type 2 diabetes mellitus", '
        '"dropped": ["diabetes mellitus"], '
        '"reason": "rosiglitazone approved for T2DM specifically"}'
        "]}"
    )
    with patch(
        "indication_scout.agents.supervisor.candidate_dedup.query_llm",
        new=AsyncMock(return_value=raw),
    ):
        result = await run_hierarchical_dedup(
            drug_name="rosiglitazone",
            mechanism_targets=[("PPARG", "AGONIST")],
            candidates=CANDIDATES_UC_IBD,
        )

    assert len(result.decisions) == 2
    d0 = result.decisions[0]
    assert d0.survivor == "ulcerative colitis"
    assert d0.dropped == ["inflammatory bowel disease"]
    assert d0.reason == "PPARG MoA most actionable in UC subtype"
    d1 = result.decisions[1]
    assert d1.survivor == "type 2 diabetes mellitus"
    assert d1.dropped == ["diabetes mellitus"]
    assert d1.reason == "rosiglitazone approved for T2DM specifically"


@pytest.mark.asyncio
async def test_unknown_survivor_decision_is_dropped():
    """A decision naming a survivor not in the candidate list is rejected."""
    raw = (
        '{"decisions": ['
        '{"survivor": "crohn disease", '
        '"dropped": ["inflammatory bowel disease"], "reason": "..."}, '
        '{"survivor": "type 2 diabetes mellitus", '
        '"dropped": ["diabetes mellitus"], "reason": "ok"}'
        "]}"
    )
    with patch(
        "indication_scout.agents.supervisor.candidate_dedup.query_llm",
        new=AsyncMock(return_value=raw),
    ):
        result = await run_hierarchical_dedup(
            drug_name="rosiglitazone",
            mechanism_targets=[],
            candidates=CANDIDATES_UC_IBD,
        )
    assert len(result.decisions) == 1
    assert result.decisions[0].survivor == "type 2 diabetes mellitus"


@pytest.mark.asyncio
async def test_unknown_names_inside_dropped_are_filtered_per_decision():
    """`dropped` entries not in the input candidate list get filtered out;
    the decision is kept only if at least one valid drop remains."""
    raw = (
        '{"decisions": ['
        '{"survivor": "ulcerative colitis", '
        '"dropped": ["inflammatory bowel disease", "crohn disease"], '
        '"reason": "valid + unknown — keep the valid drop"}, '
        '{"survivor": "type 2 diabetes mellitus", '
        '"dropped": ["unknown disease 1", "unknown disease 2"], '
        '"reason": "all unknown — drop the whole decision"}'
        "]}"
    )
    with patch(
        "indication_scout.agents.supervisor.candidate_dedup.query_llm",
        new=AsyncMock(return_value=raw),
    ):
        result = await run_hierarchical_dedup(
            drug_name="rosiglitazone",
            mechanism_targets=[],
            candidates=CANDIDATES_UC_IBD,
        )
    assert len(result.decisions) == 1
    assert result.decisions[0].survivor == "ulcerative colitis"
    assert result.decisions[0].dropped == ["inflammatory bowel disease"]


@pytest.mark.asyncio
async def test_survivor_appearing_in_own_dropped_list_is_filtered():
    """A self-referential `dropped` entry (survivor == dropped) is removed; if
    that leaves no valid drops the decision is rejected."""
    raw = (
        '{"decisions": ['
        '{"survivor": "ulcerative colitis", '
        '"dropped": ["ulcerative colitis"], "reason": "self-ref only"}'
        "]}"
    )
    with patch(
        "indication_scout.agents.supervisor.candidate_dedup.query_llm",
        new=AsyncMock(return_value=raw),
    ):
        result = await run_hierarchical_dedup(
            drug_name="rosiglitazone",
            mechanism_targets=[],
            candidates=CANDIDATES_UC_IBD,
        )
    assert result.decisions == []


@pytest.mark.asyncio
async def test_llm_call_failure_returns_empty_decisions():
    """An exception in the LLM call yields an empty HierarchyDedupOutput, not a raise."""
    with patch(
        "indication_scout.agents.supervisor.candidate_dedup.query_llm",
        new=AsyncMock(side_effect=RuntimeError("Anthropic 529")),
    ):
        result = await run_hierarchical_dedup(
            drug_name="rosiglitazone",
            mechanism_targets=[],
            candidates=CANDIDATES_UC_IBD,
        )
    assert result == HierarchyDedupOutput(decisions=[])


@pytest.mark.asyncio
async def test_unparseable_json_returns_empty_decisions():
    """Garbage in the LLM response yields empty decisions, with a log warning."""
    with patch(
        "indication_scout.agents.supervisor.candidate_dedup.query_llm",
        new=AsyncMock(return_value="this is not JSON at all"),
    ):
        result = await run_hierarchical_dedup(
            drug_name="rosiglitazone",
            mechanism_targets=[],
            candidates=CANDIDATES_UC_IBD,
        )
    assert result == HierarchyDedupOutput(decisions=[])


@pytest.mark.asyncio
async def test_missing_decisions_key_returns_empty():
    """JSON object missing the 'decisions' list is treated as failure."""
    with patch(
        "indication_scout.agents.supervisor.candidate_dedup.query_llm",
        new=AsyncMock(return_value='{"foo": "bar"}'),
    ):
        result = await run_hierarchical_dedup(
            drug_name="rosiglitazone",
            mechanism_targets=[],
            candidates=CANDIDATES_UC_IBD,
        )
    assert result == HierarchyDedupOutput(decisions=[])


@pytest.mark.asyncio
async def test_no_overlaps_returns_empty_decisions():
    """LLM returning empty decisions list (no overlaps found) is valid output."""
    with patch(
        "indication_scout.agents.supervisor.candidate_dedup.query_llm",
        new=AsyncMock(return_value='{"decisions": []}'),
    ):
        result = await run_hierarchical_dedup(
            drug_name="rosiglitazone",
            mechanism_targets=[],
            candidates=CANDIDATES_UC_IBD,
        )
    assert result == HierarchyDedupOutput(decisions=[])


def test_hierarchy_decision_coerce_nones():
    """coerce_nones validator replaces None with defaults for str/list fields."""
    d = HierarchyDecision(survivor=None, dropped=None, reason=None)
    assert d.survivor == ""
    assert d.dropped == []
    assert d.reason == ""


def test_hierarchy_dedup_output_coerce_nones():
    """coerce_nones validator replaces None decisions with empty list."""
    o = HierarchyDedupOutput(decisions=None)
    assert o.decisions == []


def _disease(internal_id: str, name: str, source: str, ot_id: str) -> Disease:
    return Disease(internal_id=internal_id, name=name, ot_ids=[ot_id], source=source)


def _table(*diseases: Disease) -> dict[str, Disease]:
    return {d.name.lower().strip(): d for d in diseases}


def _rows(allowed: dict[str, Disease]) -> list[tuple]:
    """Every field a collapse can change, per entry, in list order."""
    return [
        (key, d.internal_id, d.name, d.source, d.ot_ids, d.aliases)
        for key, d in allowed.items()
    ]


def test_collapse_merges_two_names_for_one_disease():
    """Two names in one synonym group collapse onto the canonical entry, which takes both IDs and merges sources."""
    allowed = _table(
        _disease("C0001", "Obesity", "competitor", "EFO_0001073"),
        _disease("M0001", "Obesity Disorder", "mechanism", "MONDO_0011122"),
        _disease("C0002", "Psoriasis", "competitor", "EFO_0000676"),
    )

    collapsed = collapse_synonym_entries(allowed)

    assert collapsed == [("Obesity Disorder", "Obesity")]
    assert _rows(allowed) == [
        (
            "obesity",
            "C0001",
            "Obesity",
            "both",
            ["EFO_0001073", "MONDO_0011122"],
            ["Obesity Disorder"],
        ),
        ("psoriasis", "C0002", "Psoriasis", "competitor", ["EFO_0000676"], []),
    ]


def test_collapse_leaves_lone_and_distinct_entries_untouched():
    """A lone alias and clinically distinct disease terms are never collapsed."""
    allowed = _table(
        _disease("M0001", "Obesity Disorder", "mechanism", "MONDO_0011122"),
        _disease("C0001", "Type 2 Diabetes Mellitus", "competitor", "MONDO_0005148"),
        _disease("C0002", "Diabetes Mellitus", "competitor", "EFO_0000400"),
        _disease("C0003", "Anxiety", "competitor", "EFO_0005230"),
        _disease("M0002", "Anxiety Disorder", "mechanism", "MONDO_0005618"),
    )
    before = _rows(allowed)

    collapsed = collapse_synonym_entries(allowed)

    assert collapsed == []
    assert _rows(allowed) == before


def test_collapse_without_canonical_name_keeps_earliest_entry():
    """When no entry carries the canonical name, the earliest-inserted alias survives under its own name."""
    allowed = _table(
        _disease("C0001", "Graft vs Host Disease", "competitor", "MONDO_0013730"),
        _disease("M0001", "Graft-Versus-Host Disease", "mechanism", "EFO_0000530"),
    )

    collapsed = collapse_synonym_entries(allowed)

    assert collapsed == [("Graft-Versus-Host Disease", "Graft vs Host Disease")]
    assert _rows(allowed) == [
        (
            "graft vs host disease",
            "C0001",
            "Graft vs Host Disease",
            "both",
            ["MONDO_0013730", "EFO_0000530"],
            ["Graft-Versus-Host Disease"],
        ),
    ]


def test_collapse_onto_late_canonical_entry_keeps_earliest_slot():
    """A canonical-named survivor inserted late takes the slot of the group's top-ranked entry."""
    allowed = _table(
        _disease("C0001", "multiple myeloma", "competitor", "HP_0006775"),
        _disease("C0002", "non-hodgkin lymphoma", "competitor", "EFO_0005952"),
        _disease("M0001", "plasma cell myeloma", "mechanism", "MONDO_0009693"),
        _disease("M0002", "breast cancer", "mechanism", "MONDO_0007254"),
    )

    collapsed = collapse_synonym_entries(allowed)

    assert collapsed == [("multiple myeloma", "plasma cell myeloma")]
    assert _rows(allowed) == [
        (
            "plasma cell myeloma",
            "M0001",
            "plasma cell myeloma",
            "both",
            ["MONDO_0009693", "HP_0006775"],
            ["multiple myeloma"],
        ),
        (
            "non-hodgkin lymphoma",
            "C0002",
            "non-hodgkin lymphoma",
            "competitor",
            ["EFO_0005952"],
            [],
        ),
        ("breast cancer", "M0002", "breast cancer", "mechanism", ["MONDO_0007254"], []),
    ]


async def test_mechanism_merge_folds_alias_into_established_candidate():
    """A mechanism name the merge calls a duplicate folds into the existing candidate, which keeps its own name."""
    allowed = _table(
        _disease("C0001", "narcolepsy", "competitor", "MONDO_0021107"),
        _disease(
            "M0001", "narcolepsy-cataplexy syndrome", "mechanism", "MONDO_0016158"
        ),
    )

    with patch(
        "indication_scout.agents.supervisor.candidate_dedup.merge_duplicate_diseases",
        new=AsyncMock(return_value=[["narcolepsy-cataplexy syndrome", "narcolepsy"]]),
    ):
        collapsed = await merge_mechanism_entries("modafinil", allowed)

    assert collapsed == [("narcolepsy-cataplexy syndrome", "narcolepsy")]
    assert _rows(allowed) == [
        (
            "narcolepsy",
            "C0001",
            "narcolepsy",
            "both",
            ["MONDO_0021107", "MONDO_0016158"],
            ["narcolepsy-cataplexy syndrome"],
        ),
    ]


@pytest.mark.parametrize(
    "merge_result, expected_collapsed, expected_rows",
    [
        # Only A-B and A-C judged: C never joins the card holding A and B, because B-C was never judged.
        (
            [("a disease", "b disease"), ("a disease", "c disease")],
            [("b disease", "a disease")],
            [
                (
                    "a disease",
                    "C0001",
                    "a disease",
                    "both",
                    ["EFO_A", "EFO_B"],
                    ["b disease"],
                ),
                ("c disease", "M0002", "c disease", "mechanism", ["EFO_C"], []),
            ],
        ),
        # All three pairs judged: one card.
        (
            [
                ("a disease", "b disease"),
                ("a disease", "c disease"),
                ("b disease", "c disease"),
            ],
            [("b disease", "a disease"), ("c disease", "a disease")],
            [
                (
                    "a disease",
                    "C0001",
                    "a disease",
                    "both",
                    ["EFO_A", "EFO_B", "EFO_C"],
                    ["b disease", "c disease"],
                ),
            ],
        ),
    ],
)
async def test_mechanism_merge_joins_a_card_only_when_paired_with_every_member(
    merge_result, expected_collapsed, expected_rows
):
    """A name joins a card only when the merge paired it with every name already on that card."""
    allowed = _table(
        _disease("C0001", "a disease", "competitor", "EFO_A"),
        _disease("M0001", "b disease", "mechanism", "EFO_B"),
        _disease("M0002", "c disease", "mechanism", "EFO_C"),
    )

    with patch(
        "indication_scout.agents.supervisor.candidate_dedup.merge_duplicate_diseases",
        new=AsyncMock(return_value=merge_result),
    ):
        collapsed = await merge_mechanism_entries("testdrug", allowed)

    assert collapsed == expected_collapsed
    assert _rows(allowed) == expected_rows


@pytest.mark.parametrize(
    "merge_result, joins",
    [
        # Only A-C judged: B, already folded into A by the competitor merge, was never checked against C.
        ([("a disease", "c disease")], False),
        # A-C and B-C both judged: C joins.
        ([("a disease", "c disease"), ("b disease", "c disease")], True),
    ],
)
async def test_mechanism_merge_checks_names_already_folded_into_a_card(
    merge_result, joins
):
    """A card's earlier names are sent to the merge, and a candidate joins only if paired with each of them."""
    a = _disease("C0001", "a disease", "competitor", "EFO_A")
    a.absorb(_disease("C0002", "b disease", "competitor", "EFO_B"))
    allowed = _table(a, _disease("M0001", "c disease", "mechanism", "EFO_C"))
    merge = AsyncMock(return_value=merge_result)

    with patch(
        "indication_scout.agents.supervisor.candidate_dedup.merge_duplicate_diseases",
        new=merge,
    ):
        collapsed = await merge_mechanism_entries("testdrug", allowed)

    assert merge.await_args.args[0] == ["a disease", "b disease", "c disease"]
    assert collapsed == ([("c disease", "a disease")] if joins else [])
    assert list(allowed) == (["a disease"] if joins else ["a disease", "c disease"])


async def test_mechanism_merge_ignores_competitor_only_groups():
    """Groups without a mechanism entry are left alone."""
    allowed = _table(
        _disease("C0001", "stroke", "competitor", "EFO_0000712"),
        _disease("C0002", "stroke disorder", "competitor", "MONDO_0005098"),
        _disease("M0001", "cough", "mechanism", "HP_0012735"),
    )
    before = _rows(allowed)

    with patch(
        "indication_scout.agents.supervisor.candidate_dedup.merge_duplicate_diseases",
        new=AsyncMock(return_value=[["stroke", "stroke disorder"]]),
    ):
        collapsed = await merge_mechanism_entries("bupropion", allowed)

    assert collapsed == []
    assert _rows(allowed) == before


async def test_mechanism_merge_keeps_all_candidates_when_merge_fails():
    """A merge failure leaves the allowlist untouched rather than dropping or renaming candidates."""
    allowed = _table(
        _disease("C0001", "narcolepsy", "competitor", "MONDO_0021107"),
        _disease(
            "M0001", "narcolepsy-cataplexy syndrome", "mechanism", "MONDO_0016158"
        ),
    )
    before = _rows(allowed)

    with patch(
        "indication_scout.agents.supervisor.candidate_dedup.merge_duplicate_diseases",
        new=AsyncMock(side_effect=DataSourceError("llm", "unparseable response")),
    ):
        collapsed = await merge_mechanism_entries("modafinil", allowed)

    assert collapsed == []
    assert _rows(allowed) == before

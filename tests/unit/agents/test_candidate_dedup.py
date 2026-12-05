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


def test_collapse_merges_two_names_for_one_disease():
    """Two names in one synonym group collapse onto the canonical entry, merging source and EFO IDs."""
    allowed = {
        "obesity": ("Obesity", "competitor"),
        "obesity disorder": ("Obesity Disorder", "mechanism"),
        "psoriasis": ("Psoriasis", "competitor"),
    }
    efo_ids = {
        "EFO_0001073": "obesity",
        "MONDO_0011122": "obesity disorder",
        "EFO_0000676": "psoriasis",
    }

    collapsed = collapse_synonym_entries(allowed, efo_ids)

    assert collapsed == [("Obesity Disorder", "Obesity")]
    assert allowed == {
        "obesity": ("Obesity", "both"),
        "psoriasis": ("Psoriasis", "competitor"),
    }
    assert efo_ids == {
        "EFO_0001073": "obesity",
        "MONDO_0011122": "obesity",
        "EFO_0000676": "psoriasis",
    }


def test_collapse_leaves_lone_and_distinct_entries_untouched():
    """A lone alias and clinically distinct disease terms are never collapsed."""
    allowed = {
        "obesity disorder": ("Obesity Disorder", "mechanism"),
        "type 2 diabetes mellitus": ("Type 2 Diabetes Mellitus", "competitor"),
        "diabetes mellitus": ("Diabetes Mellitus", "competitor"),
        "anxiety": ("Anxiety", "competitor"),
        "anxiety disorder": ("Anxiety Disorder", "mechanism"),
        "non-alcoholic fatty liver disease": (
            "Non-alcoholic Fatty Liver Disease",
            "competitor",
        ),
        "metabolic dysfunction-associated fatty liver disease": (
            "Metabolic Dysfunction-associated Fatty Liver Disease",
            "mechanism",
        ),
    }
    efo_ids = {"MONDO_0011122": "obesity disorder"}

    collapsed = collapse_synonym_entries(allowed, efo_ids)

    assert collapsed == []
    assert allowed == {
        "obesity disorder": ("Obesity Disorder", "mechanism"),
        "type 2 diabetes mellitus": ("Type 2 Diabetes Mellitus", "competitor"),
        "diabetes mellitus": ("Diabetes Mellitus", "competitor"),
        "anxiety": ("Anxiety", "competitor"),
        "anxiety disorder": ("Anxiety Disorder", "mechanism"),
        "non-alcoholic fatty liver disease": (
            "Non-alcoholic Fatty Liver Disease",
            "competitor",
        ),
        "metabolic dysfunction-associated fatty liver disease": (
            "Metabolic Dysfunction-associated Fatty Liver Disease",
            "mechanism",
        ),
    }
    assert efo_ids == {"MONDO_0011122": "obesity disorder"}


def test_collapse_without_canonical_name_keeps_earliest_entry():
    """When no entry carries the canonical name, the earliest-inserted alias survives under its own name."""
    allowed = {
        "graft vs host disease": ("Graft vs Host Disease", "competitor"),
        "graft-versus-host disease": ("Graft-Versus-Host Disease", "mechanism"),
    }
    efo_ids = {"EFO_0000530": "graft-versus-host disease"}

    collapsed = collapse_synonym_entries(allowed, efo_ids)

    assert collapsed == [("Graft-Versus-Host Disease", "Graft vs Host Disease")]
    assert allowed == {
        "graft vs host disease": ("Graft vs Host Disease", "both"),
    }
    assert efo_ids == {"EFO_0000530": "graft vs host disease"}


def test_collapse_onto_late_canonical_entry_keeps_earliest_slot():
    """A canonical-named survivor inserted late takes the slot of the group's top-ranked entry."""
    allowed = {
        "multiple myeloma": ("multiple myeloma", "competitor"),
        "non-hodgkin lymphoma": ("non-hodgkin lymphoma", "competitor"),
        "plasma cell myeloma": ("plasma cell myeloma", "mechanism"),
        "breast cancer": ("breast cancer", "mechanism"),
    }
    efo_ids = {
        "MONDO_0009693": "multiple myeloma",
        "EFO_0005952": "non-hodgkin lymphoma",
        "EFO_0001378": "plasma cell myeloma",
        "MONDO_0007254": "breast cancer",
    }

    collapsed = collapse_synonym_entries(allowed, efo_ids)

    assert collapsed == [("multiple myeloma", "plasma cell myeloma")]
    assert list(allowed.items()) == [
        ("plasma cell myeloma", ("plasma cell myeloma", "both")),
        ("non-hodgkin lymphoma", ("non-hodgkin lymphoma", "competitor")),
        ("breast cancer", ("breast cancer", "mechanism")),
    ]
    assert efo_ids == {
        "MONDO_0009693": "plasma cell myeloma",
        "EFO_0005952": "non-hodgkin lymphoma",
        "EFO_0001378": "plasma cell myeloma",
        "MONDO_0007254": "breast cancer",
    }


async def test_mechanism_merge_folds_alias_into_established_candidate():
    """A mechanism name the merge calls an alias folds into the existing candidate, which keeps its own name."""
    allowed = {
        "narcolepsy": ("narcolepsy", "competitor"),
        "narcolepsy-cataplexy syndrome": ("narcolepsy-cataplexy syndrome", "mechanism"),
    }
    efo_ids = {
        "MONDO_0004804": "narcolepsy",
        "MONDO_0016158": "narcolepsy-cataplexy syndrome",
    }
    merge_result = [["narcolepsy-cataplexy syndrome", "narcolepsy"]]

    with patch(
        "indication_scout.agents.supervisor.candidate_dedup.merge_duplicate_diseases",
        new=AsyncMock(return_value=merge_result),
    ):
        collapsed = await merge_mechanism_entries("modafinil", allowed, efo_ids)

    assert collapsed == [("narcolepsy-cataplexy syndrome", "narcolepsy")]
    assert allowed == {"narcolepsy": ("narcolepsy", "both")}
    assert efo_ids == {
        "MONDO_0004804": "narcolepsy",
        "MONDO_0016158": "narcolepsy",
    }


@pytest.mark.parametrize(
    "merge_result, expected_collapsed, expected_allowed",
    [
        # Only A-B and A-C judged: C never joins the card holding A and B, because B-C was never judged.
        (
            [("a disease", "b disease"), ("a disease", "c disease")],
            [("b disease", "a disease")],
            {
                "a disease": ("a disease", "both"),
                "c disease": ("c disease", "mechanism"),
            },
        ),
        # All three pairs judged: one card.
        (
            [
                ("a disease", "b disease"),
                ("a disease", "c disease"),
                ("b disease", "c disease"),
            ],
            [("b disease", "a disease"), ("c disease", "a disease")],
            {"a disease": ("a disease", "both")},
        ),
    ],
)
async def test_mechanism_merge_joins_a_card_only_when_paired_with_every_member(
    merge_result, expected_collapsed, expected_allowed
):
    """A name joins a card only when the merge paired it with every name already on that card."""
    allowed = {
        "a disease": ("a disease", "competitor"),
        "b disease": ("b disease", "mechanism"),
        "c disease": ("c disease", "mechanism"),
    }

    with patch(
        "indication_scout.agents.supervisor.candidate_dedup.merge_duplicate_diseases",
        new=AsyncMock(return_value=merge_result),
    ):
        collapsed = await merge_mechanism_entries("testdrug", allowed, {})

    assert collapsed == expected_collapsed
    assert allowed == expected_allowed


async def test_mechanism_merge_ignores_competitor_only_groups():
    """Groups without a mechanism entry are left alone."""
    allowed = {
        "stroke": ("stroke", "competitor"),
        "stroke disorder": ("stroke disorder", "competitor"),
        "cough": ("cough", "mechanism"),
    }
    efo_ids = {"EFO_0000712": "stroke"}
    merge_result = [["stroke", "stroke disorder"]]

    with patch(
        "indication_scout.agents.supervisor.candidate_dedup.merge_duplicate_diseases",
        new=AsyncMock(return_value=merge_result),
    ):
        collapsed = await merge_mechanism_entries("bupropion", allowed, efo_ids)

    assert collapsed == []
    assert allowed == {
        "stroke": ("stroke", "competitor"),
        "stroke disorder": ("stroke disorder", "competitor"),
        "cough": ("cough", "mechanism"),
    }
    assert efo_ids == {"EFO_0000712": "stroke"}


async def test_mechanism_merge_keeps_all_candidates_when_merge_fails():
    """A merge failure leaves the allowlist untouched rather than dropping or renaming candidates."""
    allowed = {
        "narcolepsy": ("narcolepsy", "competitor"),
        "narcolepsy-cataplexy syndrome": ("narcolepsy-cataplexy syndrome", "mechanism"),
    }
    efo_ids = {"MONDO_0004804": "narcolepsy"}

    with patch(
        "indication_scout.agents.supervisor.candidate_dedup.merge_duplicate_diseases",
        new=AsyncMock(side_effect=DataSourceError("llm", "unparseable response")),
    ):
        collapsed = await merge_mechanism_entries("modafinil", allowed, efo_ids)

    assert collapsed == []
    assert allowed == {
        "narcolepsy": ("narcolepsy", "competitor"),
        "narcolepsy-cataplexy syndrome": ("narcolepsy-cataplexy syndrome", "mechanism"),
    }
    assert efo_ids == {"MONDO_0004804": "narcolepsy"}

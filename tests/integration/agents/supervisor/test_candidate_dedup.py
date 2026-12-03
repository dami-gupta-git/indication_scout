"""Integration test for the hierarchical-dedup LLM helper — hits real Anthropic.

Verifies the rosiglitazone regression: UC ⊂ IBD and T2DM ⊂ DM each collapse
into a single survivor when the helper is asked to dedup the full merged
candidate list.
"""

import logging

from indication_scout.agents.supervisor.candidate_dedup import (
    DiseaseSource,
    merge_mechanism_entries,
    run_hierarchical_dedup,
)

logger = logging.getLogger(__name__)


_ROSIGLITAZONE_CANDIDATES: list[tuple[str, str, str | None]] = [
    ("inflammatory bowel disease", "competitor", "EFO_0003767"),
    ("non-alcoholic steatohepatitis", "competitor", "EFO_1001249"),
    ("non-alcoholic fatty liver disease", "competitor", "EFO_0003095"),
    ("type 1 diabetes mellitus", "competitor", "EFO_0001359"),
    ("liver disease", "competitor", "EFO_0001421"),
    ("type 2 diabetes mellitus", "mechanism", "EFO_0001360"),
    ("pparg-related familial partial lipodystrophy", "mechanism", "Orphanet_79083"),
    ("diabetes mellitus", "mechanism", "EFO_0000400"),
    ("ulcerative colitis", "mechanism", "EFO_0000729"),
    ("morbid obesity", "mechanism", "EFO_0001074"),
]


async def test_rosiglitazone_hierarchical_dedup_collapses_uc_and_t2dm():
    """Real LLM must collapse UC + IBD into one entry, and T2DM + DM into one.

    Also expects NASH + NAFLD to collapse (NASH ⊂ NAFLD). Distinct subtypes
    of different parents (e.g. T1DM is a sibling of T2DM, not a sub/super
    of either) must NOT be grouped.

    The exact survivor each decision picks depends on the LLM's clinical
    judgment about which level is most actionable for a PPARγ agonist. The
    test asserts on the SET of dropped names per overlap rather than pinning
    the survivor, so the test stays meaningful as the prompt evolves.
    """
    output = await run_hierarchical_dedup(
        drug_name="rosiglitazone",
        mechanism_targets=[("PPARG", "AGONIST")],
        candidates=_ROSIGLITAZONE_CANDIDATES,
    )

    all_names = {name for name, _, _ in _ROSIGLITAZONE_CANDIDATES}
    all_dropped: set[str] = set()
    all_survivors: set[str] = set()
    for d in output.decisions:
        assert d.survivor in all_names, (
            f"survivor {d.survivor!r} not in candidate list — dedup helper "
            f"should have filtered this. decisions={output.decisions!r}"
        )
        for name in d.dropped:
            assert name in all_names, (
                f"dropped {name!r} not in candidate list — dedup helper "
                f"should have filtered this"
            )
            assert name != d.survivor, "self-reference in dropped should be filtered"
        all_survivors.add(d.survivor)
        all_dropped.update(d.dropped)

    # UC + IBD must collapse — exactly one of the two should be dropped.
    uc_ibd_dropped = all_dropped & {"ulcerative colitis", "inflammatory bowel disease"}
    assert len(uc_ibd_dropped) == 1, (
        f"expected exactly one of UC/IBD dropped, got {uc_ibd_dropped!r}; "
        f"full decisions={output.decisions!r}"
    )

    # T2DM + DM must collapse — exactly one of the two should be dropped.
    dm_dropped = all_dropped & {"type 2 diabetes mellitus", "diabetes mellitus"}
    assert len(dm_dropped) == 1, (
        f"expected exactly one of T2DM/DM dropped, got {dm_dropped!r}; "
        f"full decisions={output.decisions!r}"
    )

    # NASH + NAFLD should also collapse (NASH ⊂ NAFLD).
    nash_dropped = all_dropped & {
        "non-alcoholic steatohepatitis",
        "non-alcoholic fatty liver disease",
    }
    assert len(nash_dropped) == 1, (
        f"expected exactly one of NASH/NAFLD dropped, got {nash_dropped!r}; "
        f"full decisions={output.decisions!r}"
    )

    # T1DM is a sibling of T2DM, not a super/subtype — must NOT be dropped.
    assert "type 1 diabetes mellitus" not in all_dropped, (
        "T1DM is a sibling of T2DM, not a sub/super type — should not be "
        f"dropped. decisions={output.decisions!r}"
    )

    # PPARG-related familial partial lipodystrophy is a distinct entity from
    # the other lipid/glucose candidates and must not be folded into any
    # broader category by the LLM.
    assert (
        "pparg-related familial partial lipodystrophy" not in all_dropped
    ), f"unrelated rare lipodystrophy must not be dropped. decisions={output.decisions!r}"


async def test_no_overlaps_returns_no_decisions():
    """When the candidate list has no super/subtype pairs, the LLM should
    return an empty decisions list."""
    candidates: list[tuple[str, str, str | None]] = [
        ("psoriasis", "competitor", "EFO_0000676"),
        ("rheumatoid arthritis", "competitor", "EFO_0000685"),
        ("alzheimer disease", "mechanism", "EFO_0000249"),
    ]
    output = await run_hierarchical_dedup(
        drug_name="placebo",
        mechanism_targets=[],
        candidates=candidates,
    )
    assert (
        output.decisions == []
    ), f"expected no overlaps in this candidate list, got {output.decisions!r}"


async def test_merge_mechanism_entries_folds_aliases_into_established_candidates():
    """Real merge LLM: a mechanism-route alias folds into the competitor entry for the same disease; clinically
    distinct diseases stay separate. The survivor is the non-mechanism entry, and the group's source becomes "both".
    """
    allowed_diseases: dict[str, tuple[str, DiseaseSource]] = {
        "narcolepsy": ("narcolepsy", "competitor"),
        "narcolepsy-cataplexy syndrome": ("narcolepsy-cataplexy syndrome", "mechanism"),
        "obesity": ("obesity", "competitor"),
        "overweight body mass index status": (
            "overweight body mass index status",
            "mechanism",
        ),
        "mood disorder": ("mood disorder", "competitor"),
        "bipolar disorder": ("bipolar disorder", "mechanism"),
    }
    allowed_efo_ids: dict[str, str] = {}

    collapsed = await merge_mechanism_entries(
        drug_name="modafinil",
        allowed_diseases=allowed_diseases,
        allowed_efo_ids=allowed_efo_ids,
        approved_indications=[],
    )

    assert set(collapsed) == {
        ("narcolepsy-cataplexy syndrome", "narcolepsy"),
        ("overweight body mass index status", "obesity"),
    }
    assert allowed_diseases == {
        "narcolepsy": ("narcolepsy", "both"),
        "obesity": ("obesity", "both"),
        "mood disorder": ("mood disorder", "competitor"),
        "bipolar disorder": ("bipolar disorder", "mechanism"),
    }
    assert allowed_efo_ids == {}


# Real candidate names from the 2026-12-02 sildenafil report. Each pair is a true super/subtype pair; the rest are
# unrelated to each other and to the pairs.
_SILDENAFIL_OVERLAP_PAIRS: list[frozenset[str]] = [
    frozenset({"chronic kidney disease", "stage 5 chronic kidney disease"}),
    frozenset({"heart failure", "systolic heart failure"}),
    frozenset({"muscular dystrophy", "duchenne muscular dystrophy"}),
    frozenset({"glioblastoma", "malignant glioma"}),
    frozenset({"pancreatic neoplasm", "pancreatic adenocarcinoma"}),
    frozenset({"diabetes mellitus", "type 2 diabetes mellitus"}),
]
_SILDENAFIL_UNRELATED: list[str] = [
    "parkinson disease",
    "alzheimer disease",
    "rheumatoid arthritis",
    "alopecia areata",
    "cystic fibrosis",
    "sickle cell disease",
    "priapism",
]


async def test_sildenafil_hierarchical_dedup_collapses_each_pair_and_keeps_unrelated():
    """Each super/subtype pair loses exactly one entry; unrelated diseases are never dropped. The survivor per pair
    is the LLM's call and is not pinned."""
    candidates: list[tuple[str, str, str | None]] = [
        (name, "competitor" if i % 2 else "mechanism", None)
        for i, name in enumerate(
            [n for pair in _SILDENAFIL_OVERLAP_PAIRS for n in sorted(pair)]
            + _SILDENAFIL_UNRELATED
        )
    ]

    output = await run_hierarchical_dedup(
        drug_name="sildenafil",
        mechanism_targets=[("PDE5A", "INHIBITOR")],
        candidates=candidates,
    )

    all_dropped = {name for d in output.decisions for name in d.dropped}
    for pair in _SILDENAFIL_OVERLAP_PAIRS:
        assert len(all_dropped & pair) == 1, (
            f"expected exactly one of {sorted(pair)} dropped, got {all_dropped & pair!r}; "
            f"decisions={output.decisions!r}"
        )
    assert all_dropped <= set().union(*_SILDENAFIL_OVERLAP_PAIRS), (
        f"only pair members may be dropped, got {all_dropped - set().union(*_SILDENAFIL_OVERLAP_PAIRS)!r}; "
        f"decisions={output.decisions!r}"
    )


async def test_merge_mechanism_entries_keeps_distinct_dependence_disorders_separate():
    """Real merge LLM: distinct substance-dependence disorders (bupropion candidates) are never folded into each
    other. Only the two umbrella synonyms may merge, so nothing else may appear in the collapsed list.
    """
    allowed_diseases: dict[str, tuple[str, DiseaseSource]] = {
        "cocaine dependence": ("cocaine dependence", "competitor"),
        "methamphetamine dependence": ("methamphetamine dependence", "mechanism"),
        "nicotine dependence": ("nicotine dependence", "mechanism"),
        "alcohol dependence": ("alcohol dependence", "competitor"),
        "cannabis dependence": ("cannabis dependence", "mechanism"),
        "opioid use disorder": ("opioid use disorder", "competitor"),
    }
    expected_untouched = dict(allowed_diseases)

    collapsed = await merge_mechanism_entries(
        drug_name="bupropion",
        allowed_diseases=allowed_diseases,
        allowed_efo_ids={},
        approved_indications=[],
    )

    assert collapsed == []
    assert allowed_diseases == expected_untouched

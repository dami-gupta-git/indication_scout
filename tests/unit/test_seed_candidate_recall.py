import pytest

from indication_scout.models.model_disease import Disease
from scripts.validation.gen_seed_candidate_recall import (
    _load_disease_id_migrations,
    _report_score,
    _score_row,
)


def test_archive_results_keep_unavailable_cases_separate() -> None:
    assert [_report_score(result) for result in ("in", "out", "unavailable")] == [
        "1",
        "0",
        "Unavailable",
    ]


@pytest.mark.parametrize(
    ("row", "expected"),
    [
        (
            {"indication": "earlier label", "accepted_ids": " MONDO_0000010 "},
            (None, 0, "MONDO_0000010", None),
        ),
        (
            {
                "indication": "earlier label",
                "accepted": " Different label ; Current label ",
            },
            (0, 0, None, None),
        ),
        (
            {
                "indication": "earlier label",
                "accepted_ids": "MONDO_0000020;MONDO_0000030",
            },
            (None, 0, "MONDO_0000020", None),
        ),
        (
            {"indication": "current label", "accepted_ids": "MONDO_0000030"},
            (0, None, None, None),
        ),
        (
            {"indication": "current label", "accepted_ids": " "},
            (0, 0, None, None),
        ),
    ],
    ids=["accepted-id", "old-runbook", "absorbed-id", "id-miss", "blank-ids"],
)
def test_score_row(
    row: dict[str, str], expected: tuple[int | None, int | None, str | None, str | None]
) -> None:
    survivor = Disease(
        internal_id="C0001",
        name="current label",
        ot_ids=["MONDO_0000010"],
        source="competitor",
    )
    survivor.absorb(
        Disease(
            internal_id="M0001",
            name="earlier label",
            ot_ids=["MONDO_0000020"],
            source="mechanism",
        )
    )

    assert _score_row(row, [survivor], {}) == expected


@pytest.mark.parametrize(
    ("candidate_id", "accepted_id", "expected"),
    [
        ("EFO_0000341", "MONDO_0005002", (None, 0, "EFO_0000341", "MONDO_0005002")),
        ("EFO_0003884", "MONDO_0005300", (None, 0, "EFO_0003884", "MONDO_0005300")),
        ("EFO_1001249", "MONDO_0007027", (None, 0, "EFO_1001249", "MONDO_0007027")),
        ("MONDO_0007027", "EFO_1001249", (None, 0, "MONDO_0007027", "EFO_1001249")),
        ("EFO_0000341", "MONDO_0005300", (None, None, None, None)),
    ],
)
def test_archived_id_migrations(
    candidate_id: str,
    accepted_id: str,
    expected: tuple[int | None, int | None, str | None, str | None],
) -> None:
    candidate = Disease(
        internal_id="C0001",
        name="Archived label",
        ot_ids=[candidate_id],
        source="competitor",
    )
    row = {"indication": "Review label", "accepted_ids": accepted_id}
    assert _score_row(row, [candidate], _load_disease_id_migrations()) == expected


@pytest.mark.parametrize(
    ("candidate_id", "accepted_id", "expected"),
    [
        # Two retired EFO terms that EFO merged into one MONDO term.
        ("EFO_1000868", "MONDO_0006702", (None, 0, "EFO_1000868", "MONDO_0006702")),
        ("EFO_0009538", "EFO_1000868", (None, 0, "EFO_0009538", "EFO_1000868")),
        # Retired in Open Targets 25.09, absent from the EFO table.
        ("EFO_0000289", "MONDO_0004985", (None, 0, "EFO_0000289", "MONDO_0004985")),
        ("Orphanet_2053", "MONDO_0008675", (None, 0, "Orphanet_2053", "MONDO_0008675")),
    ],
)
def test_merged_and_open_targets_retired_ids(
    candidate_id: str,
    accepted_id: str,
    expected: tuple[int | None, int | None, str | None, str | None],
) -> None:
    candidate = Disease(
        internal_id="C0001",
        name="Archived label",
        ot_ids=[candidate_id],
        source="competitor",
    )
    row = {"indication": "Review label", "accepted_ids": accepted_id}
    assert _score_row(row, [candidate], _load_disease_id_migrations()) == expected

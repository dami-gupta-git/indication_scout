import pytest

from indication_scout.models.model_disease import Disease
from scripts.validation.gen_seed_candidate_recall import _score_row


@pytest.mark.parametrize(
    ("row", "expected"),
    [
        (
            {"indication": "earlier label", "accepted_ids": " MONDO_0000010 "},
            (None, 0, "MONDO_0000010"),
        ),
        (
            {
                "indication": "earlier label",
                "accepted": " Different label ; Current label ",
            },
            (0, 0, None),
        ),
        (
            {
                "indication": "earlier label",
                "accepted_ids": "MONDO_0000020;MONDO_0000030",
            },
            (None, 0, "MONDO_0000020"),
        ),
        (
            {"indication": "current label", "accepted_ids": "MONDO_0000030"},
            (0, None, None),
        ),
        (
            {"indication": "current label", "accepted_ids": " "},
            (0, 0, None),
        ),
    ],
    ids=["accepted-id", "old-runbook", "absorbed-id", "id-miss", "blank-ids"],
)
def test_score_row(
    row: dict[str, str], expected: tuple[int | None, int | None, str | None]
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

    assert _score_row(row, [survivor]) == expected

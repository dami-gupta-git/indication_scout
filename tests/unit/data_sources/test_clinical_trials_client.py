"""Unit tests for ClinicalTrialsClient methods."""

from unittest.mock import AsyncMock, patch

import pytest

from indication_scout.data_sources.base_client import DataSourceError
from indication_scout.data_sources.clinical_trials import (
    ClinicalTrialsClient,
    _pair_cond,
    intervention_query,
)
from indication_scout.models.model_clinical_trials import (
    Intervention,
    Trial,
)


def _make_study(
    nct_id: str,
    why_stopped: str | None = None,
    overall_status: str = "TERMINATED",
    phases: list[str] | None = None,
    intervention_name: str = "Drug A",
) -> dict:
    """Minimal study dict that _parse_trial can handle."""
    return {
        "protocolSection": {
            "identificationModule": {"nctId": nct_id, "briefTitle": f"Trial {nct_id}"},
            "statusModule": {
                "overallStatus": overall_status,
                "whyStopped": why_stopped,
            },
            "designModule": {
                "phases": phases if phases is not None else ["PHASE2"],
                "enrollmentInfo": {"count": 100},
            },
            "conditionsModule": {"conditions": ["Test Indication"]},
            "sponsorCollaboratorsModule": {"leadSponsor": {"name": "Test Sponsor"}},
            "armsInterventionsModule": {
                "interventions": [{"type": "DRUG", "name": intervention_name}]
            },
            "outcomesModule": {},
            "referencesModule": {},
            "descriptionModule": {},
        }
    }


def test_parse_trial_keeps_external_protocol_ids(tmp_path):
    """The sponsor's protocol id and secondary ids survive into the typed contract.

    These carry the EU CT / EudraCT number that links sibling registrations of one protocol, so
    dropping them would make superseded_registrations unable to resolve a successor.
    """
    study = _make_study("NCT05973786")
    study["protocolSection"]["identificationModule"].update(
        {
            "orgStudyIdInfo": {"id": "2023-506605-19-00 (EU CT#)"},
            "secondaryIdInfos": [{"id": "2023", "type": "NIH"}, {"id": ""}],
        }
    )

    trial = ClinicalTrialsClient(cache_dir=tmp_path)._parse_trial(study)

    assert trial.org_study_id == "2023-506605-19-00 (EU CT#)"
    assert trial.secondary_ids == ["2023"]


def test_parse_trial_defaults_external_ids_when_absent(tmp_path):
    """A record with no id modules yields empty values, never None."""
    trial = ClinicalTrialsClient(cache_dir=tmp_path)._parse_trial(
        _make_study("NCT00000001")
    )

    assert trial.org_study_id == ""
    assert trial.secondary_ids == []


def test_parse_trial_preserves_arm_intervention_assignments(tmp_path):
    """Separate active-drug arms remain separate in the typed trial contract."""
    study = _make_study("NCT01359670")
    module = study["protocolSection"]["armsInterventionsModule"]
    module["armGroups"] = [
        {
            "label": "Tadalafil",
            "type": "EXPERIMENTAL",
            "interventionNames": ["Drug: Tadalafil"],
        },
        {
            "label": "Sildenafil",
            "type": "EXPERIMENTAL",
            "interventionNames": ["Drug: Sildenafil"],
        },
    ]
    module["interventions"] = [
        {
            "type": "DRUG",
            "name": "Tadalafil",
            "description": "Once daily",
            "armGroupLabels": ["Tadalafil"],
        },
        {
            "type": "DRUG",
            "name": "Sildenafil",
            "description": "Four times daily",
            "armGroupLabels": ["Sildenafil"],
        },
    ]

    trial = ClinicalTrialsClient(cache_dir=tmp_path)._parse_trial(study)

    assert [arm.model_dump() for arm in trial.arm_groups] == [
        {
            "label": "Tadalafil",
            "arm_type": "Experimental",
            "intervention_names": ["Drug: Tadalafil"],
        },
        {
            "label": "Sildenafil",
            "arm_type": "Experimental",
            "intervention_names": ["Drug: Sildenafil"],
        },
    ]
    assert [intervention.model_dump() for intervention in trial.interventions] == [
        {
            "intervention_type": "Drug",
            "intervention_name": "Tadalafil",
            "description": "Once daily",
            "arm_group_labels": ["Tadalafil"],
            "other_names": [],
        },
        {
            "intervention_type": "Drug",
            "intervention_name": "Sildenafil",
            "description": "Four times daily",
            "arm_group_labels": ["Sildenafil"],
            "other_names": [],
        },
    ]


def test_parse_trial_keeps_study_type_and_intervention_other_names(tmp_path):
    """NCT04747314 names bupropion only among the other names of a generic "Antidepressant" intervention, and
    NCT02893371 is an observational record; both facts must survive parsing for the relevance checks to see them.
    """
    study = _make_study("NCT04747314")
    study["protocolSection"]["designModule"]["studyType"] = "INTERVENTIONAL"
    study["protocolSection"]["armsInterventionsModule"]["interventions"] = [
        {
            "type": "DRUG",
            "name": "Antidepressant",
            "otherNames": [
                "AD: aripiprazole, bupropion, duloxetine, escitalopram, mirtazapine, sertraline, venlafaxine"
            ],
        },
        {
            "type": "OTHER",
            "name": "Enhanced Fear Avoidance Rehabilitation",
            "otherNames": ["EFAR", ""],
        },
    ]

    trial = ClinicalTrialsClient(cache_dir=tmp_path)._parse_trial(study)

    assert trial.study_type == "INTERVENTIONAL"
    assert [iv.other_names for iv in trial.interventions] == [
        [
            "AD: aripiprazole, bupropion, duloxetine, escitalopram, mirtazapine, sertraline, venlafaxine"
        ],
        ["EFAR"],
    ]


def test_parse_trial_leaves_study_type_empty_when_absent(tmp_path):
    trial = ClinicalTrialsClient(cache_dir=tmp_path)._parse_trial(
        _make_study("NCT00000001")
    )

    assert trial.study_type == ""
    assert trial.interventions[0].other_names == []


# ------------------------------------------------------------------
# _count_trials_total — single-call countTotal
# ------------------------------------------------------------------


async def test_count_trials_total_returns_total_count_with_pagesize_one(tmp_path):
    """_count_trials_total issues one HTTP call with pageSize=1 and returns totalCount."""
    client = ClinicalTrialsClient(cache_dir=tmp_path)
    with patch.object(
        client,
        "_rest_get",
        new=AsyncMock(return_value={"studies": [], "totalCount": 4200}),
    ) as mock_get:
        count = await client._count_trials_total(
            drug="metformin", indication='AREA[ConditionMeshTerm]"Hypertension"'
        )

    assert count == 4200
    assert mock_get.await_count == 1
    args, _ = mock_get.await_args
    params = args[1]
    assert params["pageSize"] == 1
    assert params["countTotal"] == "true"
    assert params["query.intr"] == "metformin"
    assert params["query.cond"] == 'AREA[ConditionMeshTerm]"Hypertension"'


async def test_count_trials_total_zero_when_missing_total(tmp_path):
    """When the API response lacks totalCount, _count_trials_total returns 0."""
    client = ClinicalTrialsClient(cache_dir=tmp_path)
    with patch.object(client, "_rest_get", new=AsyncMock(return_value={"studies": []})):
        count = await client._count_trials_total(
            drug="x", indication='AREA[ConditionMeshTerm]"Y"'
        )
    assert count == 0


async def test_count_trials_total_passes_status_and_phase_filters(tmp_path):
    """status_filter goes to filter.overallStatus; phase_filter is appended via AREA[Phase]."""
    client = ClinicalTrialsClient(cache_dir=tmp_path)
    with patch.object(
        client,
        "_rest_get",
        new=AsyncMock(return_value={"totalCount": 7}),
    ) as mock_get:
        count = await client._count_trials_total(
            drug="metformin",
            indication='AREA[ConditionMeshTerm]"Hypertension"',
            status_filter="COMPLETED",
            phase_filter="PHASE3",
        )

    assert count == 7
    args, _ = mock_get.await_args
    params = args[1]
    assert params["filter.overallStatus"] == "COMPLETED"
    assert params["query.term"] == "AREA[Phase]PHASE3"


# ------------------------------------------------------------------
# search_trials — 5 counts + exemplar and ongoing fetches, MeSH server-side
# ------------------------------------------------------------------


async def test_search_trials_assembles_counts_and_fetch(tmp_path):
    """search_trials unions enrollment exemplars with every ongoing record."""
    client = ClinicalTrialsClient(cache_dir=tmp_path)
    fake_trial = Trial(
        nct_id="NCT11111111",
        title="T",
        phase="Phase 2",
        overall_status="RECRUITING",
        sponsor="S",
    )
    small_active_trial = Trial(
        nct_id="NCT22222222",
        title="Small active trial",
        phase="Phase 3",
        overall_status="ACTIVE_NOT_RECRUITING",
        sponsor="Active sponsor",
        enrollment=8,
    )

    with (
        patch.object(
            client,
            "_count_trials_total",
            new=AsyncMock(side_effect=[131, 12, 4, 1, 7]),
        ) as mock_count,
        patch.object(
            client,
            "_paginated_search",
            new=AsyncMock(
                side_effect=[
                    ([fake_trial], True),
                    ([fake_trial, small_active_trial], False),
                ]
            ),
        ) as mock_fetch,
    ):
        result = await client.search_trials(
            "bupropion", "Depressive Disorder", "depression"
        )

    assert result.model_dump() == {
        "total_count": 131,
        "by_status": {
            "RECRUITING": 12,
            "ACTIVE_NOT_RECRUITING": 4,
            "WITHDRAWN": 1,
            "UNKNOWN": 7,
        },
        "trials": [
            {
                "nct_id": "NCT11111111",
                "org_study_id": "",
                "secondary_ids": [],
                "title": "T",
                "brief_summary": None,
                "study_type": "",
                "phase": "Phase 2",
                "overall_status": "RECRUITING",
                "why_stopped": None,
                "indications": [],
                "mesh_conditions": [],
                "mesh_ancestors": [],
                "interventions": [],
                "arm_groups": [],
                "sponsor": "S",
                "sponsor_class": "",
                "enrollment": None,
                "start_date": None,
                "completion_date": None,
                "primary_outcomes": [],
                "references": [],
            },
            {
                "nct_id": "NCT22222222",
                "org_study_id": "",
                "secondary_ids": [],
                "title": "Small active trial",
                "brief_summary": None,
                "study_type": "",
                "phase": "Phase 3",
                "overall_status": "ACTIVE_NOT_RECRUITING",
                "why_stopped": None,
                "indications": [],
                "mesh_conditions": [],
                "mesh_ancestors": [],
                "interventions": [],
                "arm_groups": [],
                "sponsor": "Active sponsor",
                "sponsor_class": "",
                "enrollment": 8,
                "start_date": None,
                "completion_date": None,
                "primary_outcomes": [],
                "references": [],
            },
        ],
        "resolution_status": "resolved",
        "resolution_route": None,
        "resolution_term": None,
    }

    # 5 counts: total + recruiting + active + withdrawn + unknown
    assert mock_count.await_count == 5
    # Enrollment exemplars stay capped, but the active-status fetch is exhaustive.
    assert mock_fetch.await_count == 2
    exemplar_kwargs = mock_fetch.await_args_list[0].kwargs
    assert exemplar_kwargs["drug"] == "bupropion"
    expected_cond = (
        'AREA[ConditionMeshTerm]"Depressive Disorder" '
        'OR AREA[BriefTitle]"depression" OR AREA[OfficialTitle]"depression"'
    )
    assert exemplar_kwargs["indication"] == expected_cond
    assert exemplar_kwargs["sort"] == "EnrollmentCount:desc"
    assert exemplar_kwargs["max_results"] == 50
    ongoing_kwargs = mock_fetch.await_args_list[1].kwargs
    assert ongoing_kwargs["drug"] == "bupropion"
    assert ongoing_kwargs["indication"] == expected_cond
    assert ongoing_kwargs["status_filter"] == (
        "RECRUITING|ACTIVE_NOT_RECRUITING|NOT_YET_RECRUITING|"
        "ENROLLING_BY_INVITATION|SUSPENDED"
    )
    assert ongoing_kwargs["sort"] == "StartDate:desc"
    assert ongoing_kwargs["max_results"] is None


async def test_search_trials_uses_same_mesh_cond_for_count_and_fetch(tmp_path):
    """The same tag-or-title filter is applied to every count call and the fetch."""
    client = ClinicalTrialsClient(cache_dir=tmp_path)
    expected_cond = (
        'AREA[ConditionMeshTerm]"Hypertension" '
        'OR AREA[BriefTitle]"hypertension" OR AREA[OfficialTitle]"hypertension"'
    )

    with (
        patch.object(
            client,
            "_count_trials_total",
            new=AsyncMock(return_value=0),
        ) as mock_count,
        patch.object(
            client,
            "_paginated_search",
            new=AsyncMock(return_value=([], False)),
        ) as mock_fetch,
    ):
        await client.search_trials("metformin", "Hypertension", "hypertension")

    for call in mock_count.await_args_list:
        assert call.kwargs["indication"] == expected_cond
    for call in mock_fetch.await_args_list:
        assert call.kwargs["indication"] == expected_cond


def test_pair_cond_joins_mesh_tag_and_title_phrases():
    """A quote in the disease name is removed so it cannot close the phrase early."""
    assert _pair_cond("Heart Failure", ' heart "failure" ') == (
        'AREA[ConditionMeshTerm]"Heart Failure" '
        'OR AREA[BriefTitle]"heart failure" OR AREA[OfficialTitle]"heart failure"'
    )


def test_pair_cond_rejects_empty_disease_name():
    with pytest.raises(DataSourceError, match="empty disease name"):
        _pair_cond("Heart Failure", ' "" ')


async def test_search_trials_cache_is_keyed_on_disease_name(tmp_path):
    """Two disease names resolving to one MeSH term send different title phrases, so they do not share an entry."""
    client = ClinicalTrialsClient(cache_dir=tmp_path)

    with (
        patch.object(
            client, "_count_trials_total", new=AsyncMock(return_value=0)
        ) as mock_count,
        patch.object(
            client, "_paginated_search", new=AsyncMock(return_value=([], False))
        ),
    ):
        await client.search_trials("sildenafil", "Hypertension", "hypertension")
        await client.search_trials("sildenafil", "Hypertension", "hypertension")
        await client.search_trials(
            "sildenafil", "Hypertension", "hypertensive disorder"
        )

    # 5 count calls per uncached lookup; the repeated name is served from cache.
    assert mock_count.await_count == 10


# ------------------------------------------------------------------
# get_completed_trials — 2 counts + 1 fetch
# ------------------------------------------------------------------


async def test_get_completed_trials_returns_total_and_trials(tmp_path):
    """get_completed_trials issues one total count call and a COMPLETED fetch."""
    client = ClinicalTrialsClient(cache_dir=tmp_path)
    fake_trial = Trial(
        nct_id="NCT22222222",
        title="T",
        phase="Phase 3",
        overall_status="COMPLETED",
        sponsor="S",
    )

    with (
        patch.object(
            client,
            "_count_trials_total",
            new=AsyncMock(return_value=20),
        ) as mock_count,
        patch.object(
            client,
            "_paginated_search",
            new=AsyncMock(return_value=([fake_trial], False)),
        ) as mock_fetch,
        patch.object(
            client,
            "_augment_references_via_pubmed",
            new=AsyncMock(return_value=None),
        ),
    ):
        result = await client.get_completed_trials(
            "semaglutide", "Diabetes Mellitus, Type 2", "type 2 diabetes"
        )

    assert result.total_count == 20
    assert len(result.trials) == 1
    assert result.trials[0].nct_id == "NCT22222222"

    assert mock_count.await_count == 1
    count_kwargs = mock_count.await_args.kwargs
    expected_cond = (
        'AREA[ConditionMeshTerm]"Diabetes Mellitus, Type 2" '
        'OR AREA[BriefTitle]"type 2 diabetes" OR AREA[OfficialTitle]"type 2 diabetes"'
    )
    assert count_kwargs["indication"] == expected_cond
    assert count_kwargs["status_filter"] == "COMPLETED"
    assert count_kwargs.get("phase_filter") is None

    assert mock_fetch.await_count == 1
    fetch_kwargs = mock_fetch.await_args.kwargs
    assert fetch_kwargs["indication"] == expected_cond
    assert fetch_kwargs["status_filter"] == "COMPLETED"
    assert fetch_kwargs["max_results"] == 50
    assert fetch_kwargs["sort"] == "EnrollmentCount:desc"


# ------------------------------------------------------------------
# get_terminated_trials — 1 count + 1 fetch
# ------------------------------------------------------------------


async def test_get_terminated_trials_returns_total_and_trials(tmp_path):
    """get_terminated_trials issues a TERMINATED count and a TERMINATED fetch."""
    client = ClinicalTrialsClient(cache_dir=tmp_path)
    fake_trial = Trial(
        nct_id="NCT33333333",
        title="T",
        phase="Phase 2",
        overall_status="TERMINATED",
        why_stopped="Lack of efficacy",
        sponsor="S",
    )

    with (
        patch.object(
            client,
            "_count_trials_total",
            new=AsyncMock(return_value=3),
        ) as mock_count,
        patch.object(
            client,
            "_paginated_search",
            new=AsyncMock(return_value=([fake_trial], False)),
        ) as mock_fetch,
        patch.object(
            client,
            "_augment_references_via_pubmed",
            new=AsyncMock(return_value=None),
        ),
    ):
        result = await client.get_terminated_trials(
            "metformin", "Hypertension", "hypertension"
        )

    assert result.total_count == 3
    assert len(result.trials) == 1
    assert result.trials[0].nct_id == "NCT33333333"
    assert result.trials[0].why_stopped == "Lack of efficacy"

    assert mock_count.await_count == 1
    expected_cond = (
        'AREA[ConditionMeshTerm]"Hypertension" '
        'OR AREA[BriefTitle]"hypertension" OR AREA[OfficialTitle]"hypertension"'
    )
    assert mock_count.await_args.kwargs["indication"] == expected_cond
    assert mock_count.await_args.kwargs["status_filter"] == "TERMINATED"

    assert mock_fetch.await_count == 1
    fetch_kwargs = mock_fetch.await_args.kwargs
    assert fetch_kwargs["indication"] == expected_cond
    assert fetch_kwargs["status_filter"] == "TERMINATED"
    assert fetch_kwargs["max_results"] == 50
    assert fetch_kwargs["sort"] == "EnrollmentCount:desc"


# ------------------------------------------------------------------
# _aggregate_landscape — true total count
# ------------------------------------------------------------------


def _make_drug_trial(
    nct_id: str, phase: str = "Phase 2", enrollment: int = 100
) -> Trial:
    """Minimal Trial with a Drug intervention for landscape aggregation."""
    return Trial(
        nct_id=nct_id,
        title=f"Trial {nct_id}",
        phase=phase,
        overall_status="COMPLETED",
        interventions=[
            Intervention(intervention_type="Drug", intervention_name="DrugA")
        ],
        sponsor="Sponsor A",
        enrollment=enrollment,
    )


def test_aggregate_landscape_uses_passed_total_count(tmp_path):
    """_aggregate_landscape stores passed total_count, not len(trials).

    50 trials fetched but the API reported 330 total → total_trial_count == 330.
    """
    trials = [_make_drug_trial(f"NCT{i:08d}") for i in range(50)]
    client = ClinicalTrialsClient(cache_dir=tmp_path)

    result = client._aggregate_landscape(trials, total_count=330, top_n=10)

    assert result.total_trial_count == 330


async def test_get_landscape_calls_fetch_and_count_total(tmp_path):
    """get_landscape calls both _fetch_all_indication_trials and _count_trials_total."""
    fake_trials = [_make_drug_trial("NCT00000001")]

    client = ClinicalTrialsClient(cache_dir=tmp_path)
    with (
        patch.object(
            client,
            "_fetch_all_indication_trials",
            new=AsyncMock(return_value=(fake_trials, False)),
        ) as mock_fetch,
        patch.object(
            client,
            "_count_trials_total",
            new=AsyncMock(return_value=330),
        ) as mock_count,
    ):
        result = await client.get_landscape("Gastroparesis")

    mock_fetch.assert_awaited_once()
    mock_count.assert_awaited_once()
    assert result.total_trial_count == 330
    # Server-side MeSH filter is applied to both fetch and count
    expected_cond = 'AREA[ConditionMeshTerm]"Gastroparesis"'
    assert mock_fetch.await_args.args[0] == expected_cond
    assert mock_count.await_args.kwargs["indication"] == expected_cond


# ------------------------------------------------------------------
# get_trial — file cache
# ------------------------------------------------------------------


async def test_get_trial_serves_second_call_from_cache(tmp_path):
    """A repeat get_trial for the same NCT ID returns an equal Trial without a second request."""
    client = ClinicalTrialsClient(cache_dir=tmp_path)
    study = _make_study("NCT04971785", overall_status="COMPLETED")

    with patch.object(
        client, "_rest_get", new=AsyncMock(return_value=study)
    ) as mock_get:
        first = await client.get_trial("NCT04971785")
        second = await client.get_trial("NCT04971785")

    assert mock_get.await_count == 1
    assert first == second
    assert second.nct_id == "NCT04971785"
    assert (tmp_path / "ct_trial").is_dir()


async def test_get_trial_does_not_collide_across_nct_ids(tmp_path):
    """Two different NCT IDs cache separately and each issues its own request."""
    client = ClinicalTrialsClient(cache_dir=tmp_path)
    studies = {
        "NCT00000001": _make_study("NCT00000001", intervention_name="Drug A"),
        "NCT00000002": _make_study("NCT00000002", intervention_name="Drug B"),
    }

    async def fake_rest_get(url, params):
        return studies[url.rsplit("/", 1)[1]]

    with patch.object(
        client, "_rest_get", new=AsyncMock(side_effect=fake_rest_get)
    ) as mock_get:
        first = await client.get_trial("NCT00000001")
        second = await client.get_trial("NCT00000002")
        first_again = await client.get_trial("NCT00000001")

    assert mock_get.await_count == 2
    assert first.nct_id == "NCT00000001"
    assert second.nct_id == "NCT00000002"
    assert first_again == first
    assert len(list((tmp_path / "ct_trial").glob("*.json"))) == 2


async def test_get_trial_does_not_cache_missing_trial(tmp_path):
    """An empty response raises every time — absence is never cached."""
    client = ClinicalTrialsClient(cache_dir=tmp_path)

    with patch.object(client, "_rest_get", new=AsyncMock(return_value={})) as mock_get:
        with pytest.raises(DataSourceError):
            await client.get_trial("NCT99999999")
        with pytest.raises(DataSourceError):
            await client.get_trial("NCT99999999")

    assert mock_get.await_count == 2
    assert not (tmp_path / "ct_trial").exists()


@pytest.mark.parametrize(
    "drug, codes, expected",
    [
        # No research codes: the bare name, as sent before codes were searched.
        ("metformin", [], "metformin"),
        ("brepocitinib", ["pf-06700841"], '"brepocitinib" OR "pf-06700841"'),
        (
            "sprifermin",
            ["as-902330", "as902330"],
            '"sprifermin" OR "as-902330" OR "as902330"',
        ),
    ],
)
def test_intervention_query(drug, codes, expected):
    assert intervention_query(drug, codes) == expected

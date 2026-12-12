"""Unit tests for the per-trial relevance checks (PLAN_per_trial_relevance): the drug-role and approved-subtype checks'
caching and failure handling, and how services/trial_relevance combines the four checks.
"""

import json
from unittest.mock import AsyncMock, patch

import pytest

from indication_scout.data_sources.base_client import DataSourceError
from indication_scout.models.model_clinical_trials import Intervention, Trial
from indication_scout.services.trial_approved_subtype import (
    judge_trials_approved_subtype,
)
from indication_scout.services.trial_drug_role import judge_trial_drug_roles
from indication_scout.services.trial_relevance import (
    TrialRelevance,
    classify_trials,
    is_different_product,
)

TRIAL = Trial(nct_id="NCT00000001", title="Metformin in prediabetes")


async def test_failed_disease_check_excludes_trial_until_retry(tmp_path):
    # The drug-role check runs on the small model; the treats-disease check runs on its own model through query_llm.
    small_llm = AsyncMock(return_value=json.dumps({"drug_role": "studied"}))
    treats_llm = AsyncMock(
        side_effect=[
            DataSourceError("llm", "empty response"),
            json.dumps({"verdict": "treats"}),
        ]
    )
    with (
        patch("indication_scout.services.llm.query_small_llm", new=small_llm),
        patch("indication_scout.services.llm.query_llm", new=treats_llm),
        patch(
            "indication_scout.services.trial_relevance.find_combination_only_trials",
            new=AsyncMock(return_value=set()),
        ),
    ):
        failed = await classify_trials(
            "metformin", "prediabetes", [TRIAL], [], tmp_path
        )
        assert failed == TrialRelevance(
            verdicts={TRIAL.nct_id: "excluded"},
            excluded_by={TRIAL.nct_id: "treats the disease (no usable answer)"},
        )
        assert list((tmp_path / "trial_treats_disease").glob("*.json")) == []
        recovered = await classify_trials(
            "metformin", "prediabetes", [TRIAL], [], tmp_path
        )
        assert recovered == TrialRelevance(verdicts={TRIAL.nct_id: "relevant"})
    assert small_llm.await_count == 1
    assert treats_llm.await_count == 2


# --- drug role ---------------------------------------------------------------------------------------------------


async def test_drug_role_is_cached_and_served_from_cache(tmp_path):
    first = AsyncMock(return_value=json.dumps({"reason": "r", "drug_role": "studied"}))
    with patch("indication_scout.services.llm.query_small_llm", new=first):
        assert await judge_trial_drug_roles("metformin", [TRIAL], tmp_path) == {
            "NCT00000001": "studied"
        }
    second = AsyncMock(
        return_value=json.dumps({"reason": "r", "drug_role": "comparator"})
    )
    with patch("indication_scout.services.llm.query_small_llm", new=second):
        assert await judge_trial_drug_roles("metformin", [TRIAL], tmp_path) == {
            "NCT00000001": "studied"
        }
    second.assert_not_awaited()


async def test_drug_role_unreadable_answer_is_none_and_not_cached(tmp_path):
    bad = AsyncMock(return_value="no json here")
    with patch("indication_scout.services.llm.query_small_llm", new=bad):
        assert await judge_trial_drug_roles("metformin", [TRIAL], tmp_path) == {
            "NCT00000001": None
        }
    good = AsyncMock(return_value=json.dumps({"reason": "r", "drug_role": "absent"}))
    with patch("indication_scout.services.llm.query_small_llm", new=good):
        assert await judge_trial_drug_roles("metformin", [TRIAL], tmp_path) == {
            "NCT00000001": "absent"
        }
    good.assert_awaited_once()


# --- approved subtype -----------------------------------------------------------------------------------------------


async def test_approved_subtype_cache_is_keyed_on_the_approved_list(tmp_path):
    yes = AsyncMock(
        return_value=json.dumps({"reason": "r", "verdict": "approved_subtype"})
    )
    with patch("indication_scout.services.llm.query_llm", new=yes):
        assert await judge_trials_approved_subtype(
            "semaglutide", "heart failure", [TRIAL], ["MASH", "obesity"], tmp_path
        ) == {"NCT00000001": True}
    no = AsyncMock(
        return_value=json.dumps({"reason": "r", "verdict": "not_approved_subtype"})
    )
    with patch("indication_scout.services.llm.query_llm", new=no):
        # Same list in another order: served from the cache.
        assert await judge_trials_approved_subtype(
            "semaglutide", "heart failure", [TRIAL], ["obesity", "MASH"], tmp_path
        ) == {"NCT00000001": True}
        no.assert_not_awaited()
        # A changed list asks again.
        assert await judge_trials_approved_subtype(
            "semaglutide", "heart failure", [TRIAL], ["obesity"], tmp_path
        ) == {"NCT00000001": False}
        no.assert_awaited_once()


async def test_approved_subtype_with_no_approved_list_makes_no_call(tmp_path):
    llm = AsyncMock()
    with patch("indication_scout.services.llm.query_llm", new=llm):
        assert await judge_trials_approved_subtype(
            "metformin", "prediabetes", [TRIAL], [], tmp_path
        ) == {"NCT00000001": False}
    llm.assert_not_awaited()


async def test_approved_subtype_unreadable_answer_is_none(tmp_path):
    with patch(
        "indication_scout.services.llm.query_llm",
        new=AsyncMock(return_value="not json"),
    ):
        assert await judge_trials_approved_subtype(
            "metformin", "prediabetes", [TRIAL], ["type 2 diabetes"], tmp_path
        ) == {"NCT00000001": None}


# --- combining the four checks ---------------------------------------------------------------------------------


def _patch_checks(role, treats, subtype, combination):
    """Stub the four checks with fixed answers for TRIAL; returns the mocks to inspect calls."""
    mocks = {
        "role": AsyncMock(return_value={"NCT00000001": role}),
        "treats": AsyncMock(return_value={"NCT00000001": treats}),
        "subtype": AsyncMock(return_value={"NCT00000001": subtype}),
        "isolation": AsyncMock(return_value={"NCT00000001"} if combination else set()),
    }
    base = "indication_scout.services.trial_relevance."
    patches = [
        patch(base + "judge_trial_drug_roles", new=mocks["role"]),
        patch(base + "judge_trials_treat_disease", new=mocks["treats"]),
        patch(base + "judge_trials_approved_subtype", new=mocks["subtype"]),
        patch(base + "find_combination_only_trials", new=mocks["isolation"]),
    ]
    return patches, mocks


@pytest.mark.parametrize(
    "role, treats, subtype, combination, verdict, excluded_by, checks_called",
    [
        (
            "studied",
            True,
            False,
            False,
            "relevant",
            None,
            ["role", "treats", "subtype", "isolation"],
        ),
        (
            "comparator",
            True,
            False,
            False,
            "excluded",
            "drug only the comparator",
            ["role"],
        ),
        (
            "studied",
            False,
            False,
            False,
            "excluded",
            "does not test the drug as a treatment for this disease",
            ["role", "treats"],
        ),
        (
            "studied",
            True,
            True,
            False,
            "excluded",
            "studies an approved use",
            ["role", "treats", "subtype"],
        ),
        (
            "studied",
            True,
            False,
            True,
            "combination",
            None,
            ["role", "treats", "subtype", "isolation"],
        ),
    ],
)
async def test_classify_trials_combines_the_checks_in_order(
    role, treats, subtype, combination, verdict, excluded_by, checks_called, tmp_path
):
    patches, mocks = _patch_checks(role, treats, subtype, combination)
    for p in patches:
        p.start()
    try:
        result = await classify_trials(
            "metformin", "prediabetes", [TRIAL], ["type 2 diabetes"], tmp_path
        )
    finally:
        for p in patches:
            p.stop()

    assert result == TrialRelevance(
        verdicts={"NCT00000001": verdict},
        excluded_by={"NCT00000001": excluded_by} if excluded_by else {},
    )
    trial_arg = {"role": 1, "treats": 2, "subtype": 2, "isolation": 1}
    reached = [
        name
        for name, m in mocks.items()
        if m.await_count and TRIAL in m.await_args.args[trial_arg[name]]
    ]
    assert reached == checks_called
    if "subtype" in reached:
        mocks["subtype"].assert_awaited_once_with(
            "metformin", "prediabetes", [TRIAL], ["type 2 diabetes"], tmp_path
        )


@pytest.mark.parametrize(
    "role, excluded_by",
    [
        ("absent", "drug not given"),
        ("comparator", "drug only the comparator"),
        ("background", "drug only background treatment"),
        ("one_of_several", "drug only one of several options or optional"),
    ],
)
async def test_classify_trials_names_the_drug_role_that_excluded_a_trial(
    role, excluded_by, tmp_path
):
    patches, _ = _patch_checks(role, True, False, False)
    for p in patches:
        p.start()
    try:
        result = await classify_trials(
            "metformin", "prediabetes", [TRIAL], ["type 2 diabetes"], tmp_path
        )
    finally:
        for p in patches:
            p.stop()

    assert result == TrialRelevance(
        verdicts={"NCT00000001": "excluded"},
        excluded_by={"NCT00000001": excluded_by},
    )


@pytest.mark.parametrize(
    "study_type, verdict, excluded_by, checks_called",
    [
        ("OBSERVATIONAL", "excluded", "not an interventional trial", []),
        ("EXPANDED_ACCESS", "excluded", "not an interventional trial", []),
        (
            "INTERVENTIONAL",
            "relevant",
            None,
            ["role", "treats", "subtype", "isolation"],
        ),
        ("", "relevant", None, ["role", "treats", "subtype", "isolation"]),
    ],
)
async def test_classify_trials_excludes_a_non_interventional_record_before_any_check(
    study_type, verdict, excluded_by, checks_called, tmp_path
):
    trial = TRIAL.model_copy(update={"study_type": study_type})
    patches, mocks = _patch_checks("studied", True, False, False)
    for p in patches:
        p.start()
    try:
        result = await classify_trials(
            "metformin", "prediabetes", [trial], ["type 2 diabetes"], tmp_path
        )
    finally:
        for p in patches:
            p.stop()

    assert result == TrialRelevance(
        verdicts={"NCT00000001": verdict},
        excluded_by={"NCT00000001": excluded_by} if excluded_by else {},
    )
    trial_arg = {"role": 1, "treats": 2, "subtype": 2, "isolation": 1}
    reached = [
        name
        for name, m in mocks.items()
        if m.await_count and trial in m.await_args.args[trial_arg[name]]
    ]
    assert reached == checks_called


@pytest.mark.parametrize(
    "role,subtype,failed_reason",
    [
        (None, False, "drug role (no usable answer)"),
        ("studied", None, "approved subtype (no usable answer)"),
    ],
)
async def test_classify_trials_excludes_on_an_unusable_check(
    role, subtype, failed_reason, tmp_path
):
    patches, _ = _patch_checks(role, True, subtype, False)
    for p in patches:
        p.start()
    try:
        result = await classify_trials(
            "metformin", "prediabetes", [TRIAL], ["type 2 diabetes"], tmp_path
        )
    finally:
        for p in patches:
            p.stop()
    assert result == TrialRelevance(
        verdicts={"NCT00000001": "excluded"},
        excluded_by={"NCT00000001": failed_reason},
    )


def _coded_trial(
    kind: str, name: str, title: str = "A study in basal cell carcinoma"
) -> Trial:
    return Trial(
        nct_id="NCT03208296",
        title=title,
        interventions=[Intervention(intervention_type=kind, intervention_name=name)],
    )


@pytest.mark.parametrize(
    "trial, molecule_type, expected",
    [
        # Ascend's ASN-002 gene therapy under gusacitinib's code: named only by code, registered as a biological.
        (_coded_trial("Biological", "ASN-002"), "Small molecule", True),
        # The drug's own trial registered under its code as a drug (brepocitinib as PF-06700841) is kept.
        (_coded_trial("Drug", "ASN002"), "Small molecule", False),
        # A sponsor mislabelling the drug itself as a biological: the trial names the drug, so it is kept.
        (_coded_trial("Biological", "ASN002 (gusacitinib)"), "Small molecule", False),
        (
            _coded_trial("Biological", "ASN-002", title="Gusacitinib in hand eczema"),
            "Small molecule",
            False,
        ),
        # Registry types do not separate products for an antibody or protein drug.
        (_coded_trial("Biological", "ASN-002"), "Antibody", False),
    ],
)
def test_is_different_product(trial, molecule_type, expected):
    assert (
        is_different_product(
            trial, molecule_type, ["gusacitinib"], ["asn-002", "asn002"]
        )
        is expected
    )


async def test_classify_trials_excludes_a_different_product_before_any_model_check(
    tmp_path,
):
    trial = _coded_trial("Biological", "ASN-002")
    patches, mocks = _patch_checks("studied", True, False, False)
    for p in patches:
        p.start()
    try:
        result = await classify_trials(
            "gusacitinib",
            "basal cell carcinoma",
            [trial],
            [],
            tmp_path,
            molecule_type="Small molecule",
            drug_names=["gusacitinib"],
            research_codes=["asn-002", "asn002"],
        )
    finally:
        for p in patches:
            p.stop()

    assert result == TrialRelevance(
        verdicts={"NCT03208296": "excluded"},
        excluded_by={
            "NCT03208296": "a different product registered under the drug's research code"
        },
    )
    mocks["role"].assert_awaited_once_with("gusacitinib", [], tmp_path)

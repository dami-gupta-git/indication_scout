"""Pin the existing trial-format variants and full model prompts."""

from collections.abc import Awaitable, Callable
from hashlib import sha256
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from indication_scout.models.model_clinical_trials import (
    ArmGroup,
    Intervention,
    PrimaryOutcome,
    Trial,
)
from indication_scout.services import (
    llm,
    trial_approved_subtype,
    trial_drug_isolation,
    trial_drug_role,
    trial_formatting,
    trial_target,
)

# Synthetic frozen record with multiple interventions in one arm and input on both sides of the length limits.
_TRIAL = Trial(
    nct_id="NCT00000001",
    title="Formatting fixture",
    brief_summary="s" * 1500 + "summary past the cap",
    indications=["example disease", "another condition"],
    interventions=[
        Intervention(
            intervention_name="Example drug",
            intervention_type="Drug",
            description="d" * 300 + "description past the cap",
        ),
        Intervention(intervention_name="Placebo"),
    ],
    arm_groups=[
        ArmGroup(
            label="Treatment",
            arm_type="EXPERIMENTAL",
            intervention_names=["Drug: Example drug", "Other: Placebo"],
        ),
        ArmGroup(label="Observation"),
        ArmGroup(),
    ],
    primary_outcomes=[
        PrimaryOutcome(
            measure="Score", description="Change from baseline", time_frame="12 weeks"
        ),
        PrimaryOutcome(time_frame="24 weeks"),
        PrimaryOutcome(),
    ],
)


def _prompt_cases(cache_dir: Path) -> dict[str, Callable[[], Awaitable[object]]]:
    return {
        "target": lambda: trial_target.judge_trials_treat_disease(
            "example drug", "example disease", [_TRIAL], cache_dir
        ),
        "role": lambda: trial_drug_role.judge_trial_drug_roles(
            "example drug", [_TRIAL], cache_dir
        ),
        "approved_subtype": lambda: trial_approved_subtype.judge_trials_approved_subtype(
            "example drug",
            "example disease",
            [_TRIAL],
            ["another condition"],
            cache_dir,
        ),
        "isolation": lambda: trial_drug_isolation._judge_isolation(
            "example drug", _TRIAL, cache_dir
        ),
        "ingredients": lambda: trial_drug_isolation._list_intervention_agents(
            _TRIAL, cache_dir
        ),
    }


def test_intervention_formatters_show_registry_other_names() -> None:
    """A generic intervention's other names reach both the drug-role and isolation prompts."""
    trial = Trial(
        nct_id="NCT04747314",
        interventions=[
            Intervention(
                intervention_name="Antidepressant",
                intervention_type="Drug",
                description="Clinician selects the antidepressant.",
                other_names=["AD: aripiprazole, bupropion, duloxetine"],
            )
        ],
    )
    line = (
        "Antidepressant (Drug; other names: AD: aripiprazole, bupropion, duloxetine): "
        "Clinician selects the antidepressant."
    )

    assert trial_formatting.format_role_interventions(trial) == f"- {line}"
    assert (
        trial_formatting.format_isolation_interventions(trial, numbered=False)
        == f"- {line}"
    )
    assert (
        trial_formatting.format_isolation_interventions(trial, numbered=True)
        == f"1. {line}"
    )


def test_trial_formatters_preserve_arm_and_intervention_variants() -> None:
    assert trial_formatting.format_arms_inline(_TRIAL) == (
        "Treatment [EXPERIMENTAL]: Drug: Example drug, Other: Placebo; "
        "Observation [type not reported]: no intervention"
    )
    assert trial_formatting.format_arms_bulleted(_TRIAL) == (
        "- Treatment [EXPERIMENTAL]: Drug: Example drug, Other: Placebo\n"
        "- Observation [type not reported]: no intervention\n"
        "-  [type not reported]: no intervention"
    )
    assert trial_formatting.format_primary_outcomes(_TRIAL) == (
        "Score — Change from baseline — 12 weeks; 24 weeks"
    )
    bulleted = f"- Example drug (Drug): {'d' * 300}\n- Placebo (type not reported): "
    assert trial_formatting.format_role_interventions(_TRIAL) == bulleted
    assert (
        trial_formatting.format_isolation_interventions(_TRIAL, numbered=False)
        == bulleted
    )
    assert trial_formatting.format_isolation_interventions(_TRIAL, numbered=True) == (
        f"1. Example drug (Drug): {'d' * 300}\n2. Placebo (type not reported): "
    )


def test_trial_formatters_preserve_each_empty_output() -> None:
    empty = Trial(nct_id="NCT00000002", title="Empty formatting fixture")
    assert trial_formatting.format_arms_inline(empty) == "(not reported)"
    assert trial_formatting.format_arms_bulleted(empty) == "(none reported)"
    assert trial_formatting.format_primary_outcomes(empty) == "(none listed)"
    assert trial_formatting.format_role_interventions(empty) == "(none reported)"
    assert trial_formatting.format_isolation_interventions(empty, numbered=False) == ""
    assert trial_formatting.format_isolation_interventions(empty, numbered=True) == ""


# Captured prompt bytes from before the formatter move, except for the revised candidate-specific subtype prompt.
@pytest.mark.parametrize(
    "check, expected_sha256",
    [
        ("target", "d550503b6c330336ccb2cf357e92dc64d8069b64bdd61cee9bc6f3126e2753dd"),
        ("role", "042cc008ff51397f68bef8bac77cbb5e5ca7f3dc9c15ff475da07c0e5ce0da1b"),
        (
            "approved_subtype",
            "eece191f66c7363db5233c612a27c822f07877f98ddcfaedf16237899d36599f",
        ),
        (
            "isolation",
            "f3441b678e65d76f8fbc9d3fd99987eab3da0c5e2a3bd4dd4d68a4b345487260",
        ),
        (
            "ingredients",
            "c4a120cd9ef6b9ff07f53c6a41b586facd14c74e959050b2bbbfa5c72f720e31",
        ),
    ],
)
async def test_trial_check_prompt_matches_baseline(
    check: str,
    expected_sha256: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = AsyncMock(return_value="{}")
    # The approved-use check goes to its own model through query_llm; the others to query_small_llm.
    monkeypatch.setattr(llm, "query_small_llm", model)
    monkeypatch.setattr(llm, "query_llm", model)

    await _prompt_cases(tmp_path)[check]()

    model.assert_awaited_once()
    assert (
        sha256(model.await_args.args[0].encode("utf-8")).hexdigest() == expected_sha256
    )

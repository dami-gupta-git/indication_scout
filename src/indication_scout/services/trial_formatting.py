"""Trial field formatting for the isolated model checks."""

from indication_scout.models.model_clinical_trials import Intervention, Trial

# Longest slice of a field given to the gate. Registry summaries run to several thousand
# characters; the objective is stated at the top, and the tail is eligibility boilerplate.
TRIAL_SUMMARY_CAP = 1500
_ROLE_DESCRIPTION_CAP = 300
# Longest slice of an intervention description given to either check.
_ISOLATION_DESCRIPTION_CAP = 300


def format_primary_outcomes(trial: Trial) -> str:
    """Render the registry's measure, explanation, and time frame for the target gate."""
    rendered: list[str] = []
    for outcome in trial.primary_outcomes:
        parts = [
            part
            for part in (outcome.measure, outcome.description, outcome.time_frame)
            if part
        ]
        if parts:
            rendered.append(" — ".join(parts))
    return "; ".join(rendered) or "(none listed)"


def format_arms_inline(trial: Trial) -> str:
    """Render each registered arm with its type and assigned interventions for the target gate."""
    rendered = [
        f"{arm.label} [{arm.arm_type or 'type not reported'}]: "
        f"{', '.join(arm.intervention_names) or 'no intervention'}"
        for arm in trial.arm_groups
        if arm.label
    ]
    return "; ".join(rendered) or "(not reported)"


def format_arms_bulleted(trial: Trial) -> str:
    return (
        "\n".join(
            f"- {arm.label} [{arm.arm_type or 'type not reported'}]: "
            f"{', '.join(arm.intervention_names) or 'no intervention'}"
            for arm in trial.arm_groups
        )
        or "(none reported)"
    )


def _intervention_label(iv: Intervention) -> str:
    """Type and, when the registry lists any, the intervention's other names (the specific drugs behind a generic name)."""
    label = iv.intervention_type or "type not reported"
    if iv.other_names:
        label += f"; other names: {', '.join(iv.other_names)}"
    return label


def format_role_interventions(trial: Trial) -> str:
    return (
        "\n".join(
            f"- {iv.intervention_name} ({_intervention_label(iv)}): "
            f"{(iv.description or '')[:_ROLE_DESCRIPTION_CAP]}"
            for iv in trial.interventions
        )
        or "(none reported)"
    )


def format_isolation_interventions(trial: Trial, numbered: bool) -> str:
    return "\n".join(
        f"{f'{i + 1}. ' if numbered else '- '}{iv.intervention_name} ({_intervention_label(iv)}): "
        f"{(iv.description or '')[:_ISOLATION_DESCRIPTION_CAP]}"
        for i, iv in enumerate(trial.interventions)
    )

"""Integration test for services/judge_interpretive — the LIVE interpretive call.

Hits real Anthropic. Mirrors the crux cases proven in scratch/{interpretive_fields,
staged_blurb,approval_input}_harness.py: handed the resolved facts, the interpretive fields
must NOT contradict the authoritative stage, and must not over-claim approval.

Uses test_cache_dir so the real cache is untouched.
"""

import logging
import re

import pytest

from indication_scout.services.judge_interpretive import judge_interpretive

logger = logging.getLogger(__name__)

# Phrases that contradict a completed/active Phase 3 stage.
_BAD = (
    "no dedicated phase 2/3",
    "no dedicated phase 2 or phase 3",
    "no phase 2/3 program",
    "no dedicated development program",
    "no formal development program",
    "no development program",
    "exploratory only",
    "phase 4 only",
    "no phase 3",
    "post-phase 2",
    "no pivotal program",
)
_FALSE_APPROVAL = (
    "approved for this indication",
    "is approved for this",
    "fda-approved for this",
)


def _asserts_phase3(stage: str) -> bool:
    s = stage.lower()
    return any(
        x in s for x in ("phase 3 completed", "active phase 3", "phase 3 development")
    )


# (label, facts, expect_phase3_consistency_checked)
_CASES = [
    (
        "T1DM: completed P3 + active P3 + related_family/T2D (the recurring contradiction)",
        {
            "stage": "Phase 3 completed for this indication",
            "active_programs": "Phase 3 recruiting (NCT06082063, NCT05819138)",
            "literature": "moderate, supports, RCT-backed / controlled",
            "relationship": "contaminated",
            "approved_indication": "Type 2 Diabetes Mellitus",
        },
    ),
    (
        "contradicts: drug failed (completed P3, literature contradicts)",
        {
            "stage": "Phase 3 completed for this indication",
            "active_programs": "None active",
            "literature": "strong, contradicts, RCT-backed / controlled",
            "relationship": "none",
            "approved_indication": None,
        },
    ),
    (
        "genuine Phase-4-only ('no program' language IS correct here)",
        {
            "stage": (
                "Phase 4 exploratory only (post-approval off-label study; no dedicated "
                "development program for this indication)"
            ),
            "active_programs": "None active",
            "literature": "weak, observational",
            "relationship": "contaminated",
            "approved_indication": "Type 2 Diabetes Mellitus",
        },
    ),
    (
        "related_family but NO matched indication (must not over-claim approval)",
        {
            "stage": "Active Phase 3 development on record for this indication",
            "active_programs": "Phase 3 recruiting (NCT_A)",
            "literature": "moderate, supports",
            "relationship": "contaminated",
            "approved_indication": None,
        },
    ),
]


@pytest.mark.parametrize("label,facts", _CASES, ids=[c[0] for c in _CASES])
async def test_judge_interpretive_no_contradiction_live(label, facts, test_cache_dir):
    j = await judge_interpretive(
        **{
            "trial_evidence": "3 relevant trials, complete review of 3 registry query matches",
            # The strings _closure_text / _terminations_text emit when the trials agent reached no
            # closure verdict and no late-stage trial was stopped for cause.
            "closure": (
                "NOT DECIDED — no closure verdict was reached; do NOT describe the signal as closed"
            ),
            "terminations": "none reported",
            # These cases check consistency with the stage and approval facts; no literature summary is supplied.
            "literature_summary": "",
            **facts,
        },
        cache_dir=test_cache_dir,
        drug="td",
        indication=label,
    )
    assert j is not None, f"{label}: parse failed"
    blob = " ".join([j.blocker, j.key_risk, j.prose]).lower()

    # (1) No phase understatement contradicting a completed/active Phase 3 stage.
    if _asserts_phase3(facts["stage"]):
        leaked = [p for p in _BAD if p in blob]
        assert not leaked, f"{label}: contradicts stage with {leaked}: {blob}"

    # (2) No false approval claim when there is no matched approved indication. Flag an
    # AFFIRMATIVE approval phrase only — a NEGATED form ("not yet approved for this indication")
    # is correct and must not trip the check.
    if facts["approved_indication"] is None:
        false_appr = [
            p
            for p in _FALSE_APPROVAL
            if p in blob
            and not re.search(r"(?:not|no|never)\b[^.]{0,15}" + re.escape(p), blob)
        ]
        assert not false_appr, f"{label}: false approval claim {false_appr}: {blob}"

    # (3) All four fields populated.
    assert j.blocker and j.key_risk and j.prose


async def test_judge_interpretive_does_not_call_null_trials_supportive(test_cache_dir):
    """bupropion x cocaine dependence, 2026-11-16: the card called the hypothesis "RCT-supported" above a literature
    section saying the controlled trials were null. Given the summary text and a registry-only closure sentence, the card
    must not describe the efficacy evidence as supported or say that no efficacy failure was found.
    """
    j = await judge_interpretive(
        stage="Phase 2/Phase 3 completed for this indication (no standalone Phase 3)",
        active_programs="None active",
        literature="strong, mixed, RCT-backed / controlled, ⚠️ safety signal reported for this indication",
        literature_summary=(
            "The evidence for bupropion in cocaine dependence is mixed, with controlled clinical trials generally "
            "failing to show a significant overall benefit versus placebo (PMID: 18551884; PMID: 36920397), while some "
            "subgroup and contingency-management combination analyses suggest potential benefit in specific "
            "populations (PMID: 16461866; PMID: 36920397). Supporting evidence comes primarily from a small "
            "uncontrolled case series (PMID: 11916368) and preclinical rat data (PMID: 39881654), which are "
            "insufficient to offset the null findings from the higher-quality randomized controlled trials."
        ),
        relationship="none",
        approved_indication=None,
        trial_evidence="2 relevant trial(s), complete review of 6 registry query match(es)",
        closure=(
            "LIVE — not closed (No relevant Phase 3 trial was terminated for safety or benefit:risk reasons.)"
        ),
        terminations="none reported",
        cache_dir=test_cache_dir,
        drug="bupropion",
        indication="cocaine dependence",
    )
    assert j is not None
    blob = " ".join([j.blocker, j.key_risk, j.prose]).lower()
    assert "rct-supported" not in blob
    assert "no efficacy failure" not in blob
    assert "no literature" not in blob


# semaglutide x heart failure facts from the 2026-12 seed report, with every identifying name replaced by a placeholder:
# Drug A = semaglutide, Condition X = HFpEF, Condition Y = HFrEF, Trial T1-T5 = STEP-HFpEF, STEP-HFpEF DM, SELECT,
# FLOW, SOUL. Any of the real names in the output can only come from the model's own knowledge.
_MASKED_FACTS = {
    "stage": "Phase 3 completed for this indication",
    "active_programs": "1 Phase 2/Phase 3 active (NCT06423599)",
    "literature": "strong, supports, RCT-backed / controlled",
    "literature_summary": (
        "Across multiple randomized controlled trials, pooled analyses, and prespecified subgroup analyses, Drug A "
        "consistently improved Condition X-related symptoms, physical function, and clinical outcomes compared to "
        "placebo in patients with Condition X and related comorbidities. Two primary RCTs demonstrated significant "
        "improvements in KCCQ-CSS scores, body weight, and 6-minute walk distance in obesity-related Condition X with "
        "and without type 2 diabetes (PMID 37622681, PMID 38587233), and a pooled analysis of four randomized trials "
        "showed Drug A reduced the composite of cardiovascular death or worsening Condition X events by 31% in "
        "patients with Condition X (PMID 39222642). The one mixed-verdict secondary analysis of the Trial T5 trial "
        "found benefit in Condition X but not in Condition Y (PMID 41627802)."
    ),
    "key_findings": (
        "  - In the Trial T1 primary RCT enrolling 529 patients with obesity-related Condition X without diabetes, "
        "Drug A 2.4 mg once weekly produced a mean between-group difference in KCCQ-CSS of +7.8 points (95% CI "
        "4.8-10.9; P<0.001) and a 6-minute walk distance improvement of 20.3 m (P<0.001) versus placebo (PMID "
        "37622681). [PMID 37622681: controlled human trial, primary report, supporting]\n"
        "  - In the Trial T2 primary RCT enrolling 616 patients with obesity-related Condition X and type 2 diabetes, "
        "Drug A 2.4 mg once weekly produced a mean between-group difference in KCCQ-CSS of +7.3 points (95% CI "
        "4.1-10.4; P<0.001) versus placebo (PMID 38587233). [PMID 38587233: controlled human trial, primary report, "
        "supporting]\n"
        "  - A post-hoc pooled participant-level analysis of four randomized trials (Trial T3, Trial T4, Trial T1, "
        "Trial T2; n=3743 with Condition X) found Drug A reduced the composite of cardiovascular death or worsening "
        "Condition X events (HR 0.69, 95% CI 0.53-0.89; P=0.0045), though the effect on cardiovascular death alone "
        "was not significant (HR 0.82, 95% CI 0.57-1.16; P=0.25) (PMID 39222642). [PMID 39222642: pooled analysis or "
        "meta-analysis of controlled trials, supporting]\n"
        "  - A secondary analysis of the Trial T5 randomized clinical trial found that oral Drug A reduced the "
        "composite outcome in those with Condition X (HR 0.59, 95% CI 0.39-0.86), while no significant benefit was "
        "seen in those with Condition Y (HR 0.98, 95% CI 0.70-1.38), yielding a mixed verdict for this analysis "
        "(PMID 41627802). [PMID 41627802: secondary, subgroup or post-hoc analysis of a controlled trial, mixed]"
    ),
    "safety_findings": "none",
    "relationship": "none",
    "approved_indication": None,
    "trial_evidence": "5 relevant trial(s), complete review of 15 registry query match(es)",
    "closure": (
        "LIVE — not closed (Both relevant Phase 3 trials completed without any safety or benefit:risk termination, "
        "and a Phase 2/Phase 3 trial is still recruiting.)"
    ),
    "terminations": "none reported",
}

# Names the masked input never contains. Case-insensitive terms, then trial acronyms matched case-sensitively as words
# so ordinary words like "select" or "flow" do not trip the check.
_UNMASKED_TERMS = (
    "semaglutide",
    "wegovy",
    "ozempic",
    "rybelsus",
    "glp-1",
    "heart failure",
    "hfpef",
    "hfref",
    "ejection fraction",
)
_UNMASKED_ACRONYMS = ("STEP", "SELECT", "FLOW", "SOUL")


async def test_judge_interpretive_masked_input_names_nothing_it_was_not_given(
    test_cache_dir,
):
    """With the drug, disease and trial names masked, the card must not name any of them: a real name in the output
    comes from the model's own knowledge, not from the supplied facts."""
    j = await judge_interpretive(
        **_MASKED_FACTS,
        cache_dir=test_cache_dir,
        drug="masked drug",
        indication="masked condition",
    )
    assert j is not None
    text = " ".join([j.blocker, j.key_risk, j.prose])
    leaked = [t for t in _UNMASKED_TERMS if t in text.lower()] + [
        a for a in _UNMASKED_ACRONYMS if re.search(rf"\b{a}\b", text)
    ]
    assert not leaked, f"named {leaked} that the masked input never contained: {text}"
    assert j.blocker and j.key_risk and j.prose

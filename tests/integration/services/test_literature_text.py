"""Integration test: the literature verdict and the literature text agree, on the exact synthesis inputs of live runs.

Each input file under literature_text_inputs/ holds the 25 papers a live run handed to RetrievalService.synthesize for
one pair (the run's semantic_search_results), with the run's approved-indication list. Expected values are the labels
those runs produced. Before the fix, the text above each label was written for a different conclusion:

- bupropion x binge eating disorder: "moderate, contradicts" above "The evidence ... is mixed" (a cohort graded as
  having no efficacy result was counted as support);
- sildenafil x acute kidney injury: "strong, contradicts" above "the evidence ... is mixed" (rat studies weighed against
  the negative human trials);
- bupropion x schizophrenia: evidence "none" above a paragraph describing "marked clinical improvement".

Hits real Anthropic (gates, grades, synthesis, text) and ChEMBL for drug names; uses the test cache.
"""

import json
import re
from pathlib import Path

import pytest

from indication_scout.services.retrieval import AbstractResult, RetrievalService

_INPUTS = Path(__file__).parent / "literature_text_inputs"
_PMID = re.compile(r"\b\d{6,9}\b")


async def _synthesize(name: str, cache_dir: Path):
    run = json.loads((_INPUTS / name).read_text())
    abstracts = [AbstractResult(**a) for a in run["abstracts"]]
    return await RetrievalService(cache_dir).synthesize(
        run["chembl_id"],
        run["disease"],
        abstracts,
        approved_indications=run["approved_indications"],
    )


@pytest.mark.parametrize(
    "name, strength, supporting, contradicting, neutral, cited_in_summary",
    [
        (
            "bupropion_binge_eating_disorder.json",
            "moderate",
            [],
            ["23656848"],
            ["21927936", "41679557"],
            "23656848",
        ),
        (
            "sildenafil_acute_kidney_injury.json",
            "strong",
            ["26850186", "38748227", "19474186", "26377490"],
            ["27613357", "32245569", "40968005"],
            ["27779776"],
            None,
        ),
    ],
)
async def test_one_sided_verdict_text_states_the_verdict(
    name, strength, supporting, contradicting, neutral, cited_in_summary, test_cache_dir
):
    summary = await _synthesize(name, test_cache_dir)

    assert summary.evidence_basis == "drug_specific"
    assert summary.direction == "contradicts"
    assert summary.strength == strength
    assert summary.supporting_pmids == supporting
    assert summary.contradicting_pmids == contradicting
    assert summary.neutral_pmids == neutral
    assert summary.study_count == len(set(supporting) | set(contradicting))
    # The text is written for the verdict: it never calls the evidence mixed.
    assert "mixed" not in summary.summary.lower()
    assert summary.summary.strip()
    if cited_in_summary is not None:
        assert cited_in_summary in summary.summary
    else:
        assert set(_PMID.findall(summary.summary)) & set(contradicting)
    relevant = set(summary.relevant_pmids)
    assert summary.key_findings
    for finding in summary.key_findings:
        cited = set(_PMID.findall(finding))
        assert cited and cited <= relevant


async def test_no_efficacy_verdict_has_the_fixed_text(test_cache_dir):
    summary = await _synthesize("bupropion_schizophrenia.json", test_cache_dir)

    assert summary.evidence_basis == "drug_specific"
    assert summary.direction == "none"
    assert summary.strength == "none"
    assert summary.study_count == 0
    assert summary.supporting_pmids == []
    assert summary.contradicting_pmids == []
    assert summary.neutral_pmids == ["24201231"]
    assert summary.summary == (
        "No relevant paper reports an efficacy result for bupropion in schizophrenia; the papers listed are context "
        "(pharmacokinetics, safety, mechanism or reviews)."
    )
    assert summary.key_findings == []

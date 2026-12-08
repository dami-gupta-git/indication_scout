"""Shared fixtures for the semaglutide pipeline-stage tests.

Each test in this folder runs one stage of the pipeline for semaglutide, starting from fixed inputs, and checks it
against the pinned gold report (tests/regression/gold_standard/semaglutide_2026-12-08_00-05-13.json) and the invariants
in tests/regression/specs/semaglutide.yaml. A failure points at the stage that produced it, not an upstream one.

The model comes from settings.llm_model (LLM_MODEL in .env), the same setting query_llm reads, so one env change
switches every stage to another model.
"""

import os
from pathlib import Path

import pytest
from langchain_anthropic import ChatAnthropic

from indication_scout.config import get_settings
from indication_scout.constants import TEST_CACHE_DIR
from indication_scout.helpers.drug_helpers import DrugIntake, seed_drug_intake
from indication_scout.services.llm import sampling_temperature, thinking_off

DRUG = "semaglutide"
# The candidate exercised by the literature and trials stages: ranked in the top two of the gold report, with drug-specific RCTs and
# active Phase 3 programmes on record.
DISEASE = "type 1 diabetes mellitus"


@pytest.fixture
def test_cache_dir() -> Path:
    """Cache for this folder: PIPELINE_STAGES_CACHE_DIR when set (e.g. one folder per model under comparison), else the
    shared integration cache."""
    override = os.environ.get("PIPELINE_STAGES_CACHE_DIR")
    return Path(override) if override else TEST_CACHE_DIR


@pytest.fixture
def llm() -> ChatAnthropic:
    model = get_settings().llm_model
    return ChatAnthropic(
        model=model,
        temperature=sampling_temperature(model),
        thinking=thinking_off(model),
        max_tokens=4096,
    )


@pytest.fixture
async def intake(test_cache_dir) -> DrugIntake:
    """Drug-level facts (ChEMBL id, aliases, first approval, approved indications), as find_candidates seeds them."""
    return await seed_drug_intake(DRUG, test_cache_dir)

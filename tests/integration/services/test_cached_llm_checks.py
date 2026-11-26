"""Live cache round trips for the three stored LLM-check formats."""

import json
from collections.abc import Awaitable, Callable
from datetime import datetime
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from anthropic.types import Message

from indication_scout.config import get_settings
from indication_scout.constants import CACHE_TTL
from indication_scout.data_sources.clinical_trials import ClinicalTrialsClient
from indication_scout.models.model_clinical_trials import Trial
from indication_scout.services import llm, retrieval
from indication_scout.services.trial_drug_isolation import _list_intervention_agents
from indication_scout.services.trial_target import judge_trials_treat_disease
from indication_scout.utils.cache import cache_key

from ._metformin_parkinson_abstracts import GLP1_VS_METFORMIN

pytestmark = pytest.mark.asyncio(loop_scope="module")


async def _trial(nct_id: str, cache_dir: Path) -> Trial:
    async with ClinicalTrialsClient(cache_dir=cache_dir) as client:
        return await client.get_trial(nct_id)


async def _round_trip[T](
    invoke: Callable[[], Awaitable[T]],
    namespace: str,
    params: dict[str, object],
    cache_dir: Path,
) -> tuple[T, object]:
    assert list(cache_dir.rglob("*.json")) == []
    messages = llm.client.messages
    create = messages.create

    async def forward(**kwargs: Any) -> Message:
        return await create(**kwargs)

    cold_call = AsyncMock(side_effect=forward)
    with patch.object(messages, "create", cold_call):
        result = await invoke()
    cold_call.assert_awaited_once()
    # The key carries the fingerprint of the exact request the check sent (these checks send no system text).
    sent = cold_call.await_args.kwargs
    params = {
        **params,
        "prompt_fingerprint": llm.prompt_fingerprint(
            sent["model"], "", sent["messages"][0]["content"]
        ),
    }

    path = cache_dir / namespace / f"{cache_key(namespace, params)}.json"
    assert list(cache_dir.rglob("*.json")) == [path]
    original = path.read_bytes()
    entry = json.loads(original)
    datetime.fromisoformat(entry["cached_at"])
    assert entry["ns"] == namespace
    assert entry["params"] == params
    assert entry["ttl"] == CACHE_TTL

    blocked_call = AsyncMock(side_effect=AssertionError("expected a cache hit"))
    with patch.object(messages, "create", blocked_call):
        assert await invoke() == result
    blocked_call.assert_not_awaited()
    assert path.read_bytes() == original
    return result, entry["data"]


async def test_trial_target_cache_round_trip(tmp_path: Path) -> None:
    trial = await _trial("NCT00644605", tmp_path / "registry")
    cache_dir = tmp_path / "checks"
    result, stored = await _round_trip(
        lambda: judge_trials_treat_disease(
            "sildenafil", "hypertensive disorder", [trial], cache_dir
        ),
        "trial_treats_disease",
        {
            "nct": "NCT00644605",
            "disease": "hypertensive disorder",
            "small_llm_model": get_settings().small_llm_model,
        },
        cache_dir,
    )
    assert result == {"NCT00644605": False}
    assert stored == "not_treats"


async def test_trial_ingredients_cache_round_trip(tmp_path: Path) -> None:
    trial = await _trial("NCT03539900", tmp_path / "registry")
    cache_dir = tmp_path / "checks"
    result, stored = await _round_trip(
        lambda: _list_intervention_agents(trial, cache_dir),
        "trial_intervention_agents",
        {
            "nct": "NCT03539900",
            "small_llm_model": get_settings().small_llm_model,
        },
        cache_dir,
    )
    assert result is not None
    assert {name: sorted(agents) for name, agents in result.items()} == {
        "bupropion hydrochloride, naltrexone hydrochoride drug combination": [
            "bupropion",
            "naltrexone",
        ],
        "placebo": [],
    }
    assert stored == result


async def test_paper_grade_cache_round_trip(tmp_path: Path) -> None:
    paper = retrieval.AbstractResult(**GLP1_VS_METFORMIN, similarity=0.9)
    result, stored = await _round_trip(
        lambda: retrieval._judge_pmid_grades(
            "CHEMBL1431", "metformin", "Parkinson disease", [paper], tmp_path
        ),
        "pmid_grade",
        {
            "chembl_id": "CHEMBL1431",
            "pmid": "41582696",
            "disease": "Parkinson disease",
            "small_llm_model": get_settings().small_llm_model,
        },
        tmp_path,
    )
    assert list(result) == ["41582696"]
    judgment = result["41582696"]
    assert judgment.verdict == "neutral"
    assert stored == judgment.model_dump(mode="json")

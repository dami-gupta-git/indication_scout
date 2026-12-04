"""Characterization checks shared by the existing cached LLM callers."""

import json
from collections.abc import Awaitable, Callable
from datetime import datetime
from pathlib import Path
from types import ModuleType
from unittest.mock import AsyncMock

import pytest
from anthropic import APIConnectionError
from httpx import Request

from indication_scout.constants import CACHE_TTL
from indication_scout.data_sources.base_client import DataSourceError
from indication_scout.services import llm as llm_service
from indication_scout.utils.cache import cache_key, cache_set

CACHED_CHECK_SCENARIOS = [
    "round_trip",
    "wrong_cache",
    "invalid_reply",
    "data_source_error",
    "sdk_error",
]


async def assert_cached_check(
    *,
    module: ModuleType,
    invoke: Callable[[], Awaitable[object]],
    namespace: str,
    params: dict[str, object],
    reply: dict[str, object],
    cached_value: object,
    result: object,
    invalid_reply: dict[str, object],
    failure_result: object,
    wrong_cache: object,
    scenario: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    accepts_wrong_cache: bool = False,
    model: str | None = None,
) -> None:
    """Assert the caller's result, model calls and exact on-disk cache contract.

    ``params`` are the identity params; the key also carries the fingerprint of the prompt the caller sends, which a probe
    call with an unusable reply (never cached) captures first. ``model`` is the model a caller sends its check to through
    ``query_llm``; without it the check goes to ``query_small_llm``.
    """
    query_name = "query_small_llm" if model is None else "query_llm"
    call_kwargs = {} if model is None else {"model": model}
    probe = AsyncMock(return_value=json.dumps(invalid_reply))
    monkeypatch.setattr(llm_service, query_name, probe)
    monkeypatch.setattr(module, query_name, probe, raising=False)
    await invoke()
    assert list(tmp_path.rglob("*.json")) == []
    prompt = probe.await_args.args[0]
    params = {
        **params,
        "prompt_fingerprint": llm_service.prompt_fingerprint(
            model or llm_service._small_model, "", prompt
        ),
    }

    llm = AsyncMock(return_value=json.dumps(reply))
    monkeypatch.setattr(llm_service, query_name, llm)
    monkeypatch.setattr(module, query_name, llm, raising=False)
    path = tmp_path / namespace / f"{cache_key(namespace, params)}.json"

    if scenario == "wrong_cache":
        cache_set(namespace, params, wrong_cache, tmp_path)
        if accepts_wrong_cache:
            original = path.read_bytes()
            assert await invoke() == wrong_cache
            llm.assert_not_awaited()
            assert path.read_bytes() == original
            assert list(tmp_path.rglob("*.json")) == [path]
            return
    elif scenario == "invalid_reply":
        llm.return_value = json.dumps(invalid_reply)
    elif scenario == "data_source_error":
        llm.side_effect = DataSourceError("llm", "empty response")
    elif scenario == "sdk_error":
        error = APIConnectionError(
            request=Request("POST", "https://example.invalid/messages")
        )
        llm.side_effect = error
        with pytest.raises(APIConnectionError) as raised:
            await invoke()
        assert raised.value is error
        llm.assert_awaited_once()
        assert list(tmp_path.rglob("*.json")) == []
        return

    if scenario in {"invalid_reply", "data_source_error"}:
        assert await invoke() == failure_result
        llm.assert_awaited_once()
        assert list(tmp_path.rglob("*.json")) == []
        return

    assert await invoke() == result
    llm.assert_awaited_once_with(prompt, **call_kwargs)
    assert list(tmp_path.rglob("*.json")) == [path]
    entry = json.loads(path.read_text())
    datetime.fromisoformat(entry.pop("cached_at"))
    assert entry == {
        "ns": namespace,
        "params": params,
        "data": cached_value,
        "ttl": CACHE_TTL,
    }

    if scenario == "round_trip":
        llm.reset_mock()
        assert await invoke() == result
        llm.assert_not_awaited()

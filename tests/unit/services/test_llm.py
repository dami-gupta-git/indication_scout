"""Pin the sampling settings on the direct SDK helpers.

The 1.x SDK dropped ``temperature`` from the create signature, so it travels in ``extra_body``. A
non-zero temperature makes the critic, gates and judgments non-deterministic run to run.
"""

import logging
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import pytest
from anthropic import APIConnectionError
from anthropic.types import TextBlock
from httpx import Request

from indication_scout.data_sources.base_client import DataSourceError
from indication_scout.services import llm
from indication_scout.utils.cache import cache_get, cache_set


def _response(text: str):
    return type(
        "R",
        (),
        {"content": [TextBlock(type="text", text=text)], "stop_reason": "end_turn"},
    )()


class _Stream:
    def __init__(self, response) -> None:
        self._response = response

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc) -> None:
        return None

    async def get_final_message(self):
        return self._response


@pytest.mark.parametrize(
    "max_tokens, expected_max_tokens",
    [(None, llm._settings.llm_max_tokens), (32000, 32000)],
)
async def test_query_llm_streams_with_temperature_zero(max_tokens, expected_max_tokens):
    stream = MagicMock(return_value=_Stream(_response("ok")))
    with patch.object(llm.client.messages, "stream", stream):
        out = await llm.query_llm("prompt", system="sys", max_tokens=max_tokens)
    assert out == "ok"
    kwargs = stream.call_args.kwargs
    assert kwargs["model"] == llm._model
    assert kwargs["max_tokens"] == expected_max_tokens
    assert kwargs["system"] == "sys"
    assert kwargs["messages"] == [{"role": "user", "content": "prompt"}]
    assert kwargs["extra_body"] == {"temperature": 0}


@pytest.mark.parametrize(
    "fn, model, max_tokens",
    [
        (llm.query_small_llm, llm._small_model, llm._settings.small_llm_max_tokens),
        (llm.query_big_llm, llm._big_model, llm._settings.llm_max_tokens),
    ],
)
async def test_helpers_send_temperature_zero(fn, model, max_tokens):
    create = AsyncMock(return_value=_response("ok"))
    with patch.object(llm.client.messages, "create", create):
        out = await fn("prompt", system="sys")
    assert out == "ok"
    kwargs = create.call_args.kwargs
    assert kwargs["model"] == model
    assert kwargs["max_tokens"] == max_tokens
    assert kwargs["system"] == "sys"
    assert kwargs["messages"] == [{"role": "user", "content": "prompt"}]
    assert kwargs["extra_body"] == {"temperature": 0}


async def test_cached_small_llm_check_reads_cache_without_parsing_a_reply(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache_set("test_check", {"key": "a"}, [], tmp_path)
    render = Mock(side_effect=AssertionError("cache hit rendered a prompt"))
    parse = Mock(side_effect=AssertionError("cache hit invoked reply parser"))
    read = Mock(return_value=[])
    query = AsyncMock(side_effect=AssertionError("cache hit called the model"))
    monkeypatch.setattr(llm, "query_small_llm", query)

    assert (
        await llm.cached_small_llm_check(
            namespace="test_check",
            cache_params={"key": "a"},
            render_prompt=render,
            parse_reply=parse,
            read_cache=read,
            cache_dir=tmp_path,
            log_label="test check",
        )
        == []
    )
    read.assert_called_once_with([])
    parse.assert_not_called()
    render.assert_not_called()
    query.assert_not_awaited()


async def test_cached_small_llm_check_requeries_rejected_cache_and_stores_parsed_value(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache_set("test_check", {"key": "a"}, {"stale": True}, tmp_path)
    read = Mock(return_value=None)
    parse = Mock(return_value=(True, "treats"))
    query = AsyncMock(return_value='```json\n{"verdict": "TREATS"}\n```')
    monkeypatch.setattr(llm, "query_small_llm", query)

    assert (
        await llm.cached_small_llm_check(
            namespace="test_check",
            cache_params={"key": "a"},
            render_prompt=lambda: "test prompt",
            parse_reply=parse,
            read_cache=read,
            cache_dir=tmp_path,
            log_label="test check",
        )
        is True
    )
    query.assert_awaited_once_with("test prompt")
    read.assert_called_once_with({"stale": True})
    parse.assert_called_once_with({"verdict": "TREATS"})
    assert cache_get("test_check", {"key": "a"}, tmp_path) == "treats"


@pytest.mark.parametrize(
    "response, failure_message",
    [
        ("not json\nsecond line", "unparseable LLM reply"),
        ('{"verdict": "out of set"}', "LLM reply rejected by validator"),
        (DataSourceError("llm", "empty content"), "LLM call failed"),
    ],
)
async def test_cached_small_llm_check_rejects_unusable_answers_without_writing_cache(
    response: str | DataSourceError,
    failure_message: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    query = (
        AsyncMock(side_effect=response)
        if isinstance(response, DataSourceError)
        else AsyncMock(return_value=response)
    )
    monkeypatch.setattr(llm, "query_small_llm", query)
    parse, read = llm.fixed_set_readers("verdict", {"treats", "not_treats"})

    with caplog.at_level(logging.WARNING, logger=llm.__name__):
        assert (
            await llm.cached_small_llm_check(
                namespace="test_check",
                cache_params={"key": "a"},
                render_prompt=lambda: "test prompt",
                parse_reply=parse,
                read_cache=read,
                cache_dir=tmp_path,
                log_label="test check",
            )
            is None
        )
    query.assert_awaited_once_with("test prompt")
    assert f"test check: {failure_message}" in caplog.text
    if isinstance(response, str):
        assert repr(response) in caplog.text
    assert list(tmp_path.rglob("*.json")) == []


async def test_cached_small_llm_check_propagates_sdk_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    error = APIConnectionError(request=Request("POST", "https://example.invalid"))
    query = AsyncMock(side_effect=error)
    monkeypatch.setattr(llm, "query_small_llm", query)
    parse, read = llm.fixed_set_readers("verdict", {"treats", "not_treats"})

    with pytest.raises(APIConnectionError) as raised:
        await llm.cached_small_llm_check(
            namespace="test_check",
            cache_params={"key": "a"},
            render_prompt=lambda: "test prompt",
            parse_reply=parse,
            read_cache=read,
            cache_dir=tmp_path,
            log_label="test check",
        )
    assert raised.value is error
    query.assert_awaited_once_with("test prompt")
    assert list(tmp_path.rglob("*.json")) == []

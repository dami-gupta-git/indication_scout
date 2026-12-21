"""Generic LLM call helpers."""

import asyncio
import hashlib
import json
import logging
import re
from collections.abc import Callable, Set
from contextlib import nullcontext
from pathlib import Path
from typing import Any, cast

from anthropic import AsyncAnthropic, omit
from anthropic.types import TextBlock
from dotenv import load_dotenv

from indication_scout.config import get_settings
from indication_scout.constants import (
    CACHE_TTL,
    MODELS_WITHOUT_SAMPLING_PARAMS,
    THINKING_OFF_BY_MODEL,
)
from indication_scout.data_sources.base_client import DataSourceError
from indication_scout.services.cost_tracking import record_anthropic_response
from indication_scout.utils.cache import cache_get, cache_set

load_dotenv()

logger = logging.getLogger(__name__)

_settings = get_settings()
_model = _settings.llm_model
_small_model = _settings.small_llm_model
_big_model = _settings.big_llm_model
client = AsyncAnthropic()


def sampling_temperature(model: str) -> float | None:
    """Temperature 0, or None for a model that rejects sampling parameters (the field is then left out)."""
    return None if model in MODELS_WITHOUT_SAMPLING_PARAMS else 0


def thinking_off(model: str) -> dict[str, str] | None:
    """The thinking setting that keeps `model` from reasoning, or None when it does not reason unless asked."""
    return THINKING_OFF_BY_MODEL.get(model)


def _request_body(model: str) -> dict[str, Any]:
    # The 1.x SDK dropped temperature from the create signature; the API still accepts it in the body.
    body: dict[str, Any] = {}
    temperature = sampling_temperature(model)
    if temperature is not None:
        body["temperature"] = temperature
    thinking = thinking_off(model)
    if thinking is not None:
        body["thinking"] = thinking
    return body


def strip_markdown_fences(text: str) -> str:
    """Remove markdown code fences (```json ... ``` or ``` ... ```) from LLM output."""
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = stripped.split("```", 2)[1]
        if stripped.startswith("json"):
            stripped = stripped[4:].lstrip()
        stripped = stripped.rsplit("```", 1)[0].strip()
    return stripped


def parse_llm_response(response: str) -> list[str]:
    # Try to find a JSON array anywhere in the response
    match = re.search(r"\[.*?\]", response, re.DOTALL)
    if match:
        return json.loads(match.group())
    # Fallback: return the raw response as a single-item list
    return [response.strip()]


def _scan_json_blocks(text: str, opener: str, closer: str) -> list[str]:
    """Return all balanced JSON blocks of the given bracket type, in source order.

    Walks the text once, tracking depth and string-quote state so brackets inside
    strings don't break balance. Skips escaped quotes. Returns each complete
    top-level block as a substring; nested blocks are not separately returned.
    """
    blocks: list[str] = []
    depth = 0
    start = -1
    in_string = False
    escape = False
    for i, ch in enumerate(text):
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == opener:
            if depth == 0:
                start = i
            depth += 1
        elif ch == closer and depth > 0:
            depth -= 1
            if depth == 0 and start >= 0:
                blocks.append(text[start : i + 1])
                start = -1
    return blocks


def parse_last_json_array(response: str) -> list | None:
    """Find the LAST complete JSON array in `response` and return it as a list.

    Tolerant of LLM responses that include reasoning text, self-corrections, or
    multiple candidate arrays. The last balanced `[...]` block that parses as a
    list wins. Returns None if no parseable array is found.
    """
    text = strip_markdown_fences(response)
    for block in reversed(_scan_json_blocks(text, "[", "]")):
        try:
            parsed = json.loads(block)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, list):
            return parsed
    return None


def parse_last_json_object(response: str) -> dict | None:
    """Find the LAST complete JSON object in `response` and return it as a dict.

    Same tolerance as parse_last_json_array but for `{...}` blocks. Returns None
    if no parseable object is found.
    """
    text = strip_markdown_fences(response)
    for block in reversed(_scan_json_blocks(text, "{", "}")):
        try:
            parsed = json.loads(block)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


class LLMRefusal(DataSourceError):
    """The model declined to answer (stop_reason "refusal"); the response carries no answer text."""

    def __init__(self, model: str) -> None:
        super().__init__(
            "llm", f"Model {model} refused to answer (stop_reason=refusal)"
        )


def _raise_if_refused(response: Any, model: str) -> None:
    # Checked before the empty-content check: a refusal may arrive with no content blocks at all.
    if response.stop_reason == "refusal":
        raise LLMRefusal(model)


def _answer_text(content: list[Any], stop_reason: str | None) -> str:
    """Text of the first text block. Models that always reason (Opus 5.5) put a thinking block ahead of it."""
    for block in content:
        if isinstance(block, TextBlock):
            return block.text
    raise DataSourceError(
        "llm", f"No text block in LLM response (stop_reason={stop_reason})"
    )


async def query_llm(
    prompt: str,
    system: str = "",
    max_tokens: int | None = None,
    model: str | None = None,
) -> str:
    # Streamed so a caller can raise max_tokens past the SDK's non-streaming ceiling (the synthesis call does).
    # `model` overrides the configured model for this call.
    model = model or _model
    async with client.messages.stream(
        model=model,
        max_tokens=max_tokens or _settings.llm_max_tokens,
        system=system or omit,
        messages=[{"role": "user", "content": prompt}],
        extra_body=_request_body(model),
    ) as stream:
        response = await stream.get_final_message()
    record_anthropic_response(response)
    _raise_if_refused(response, model)
    if response.stop_reason == "max_tokens":
        # The text is returned as is; the caller's parse decides what a cut-off response is worth.
        logger.error(
            "query_llm: response cut off at max_tokens=%d",
            max_tokens or _settings.llm_max_tokens,
        )
    if not response.content:
        raise DataSourceError(
            "llm", f"Empty content in LLM response (stop_reason={response.stop_reason})"
        )
    return _answer_text(response.content, response.stop_reason)


async def query_big_llm(prompt: str, system: str = "", model: str | None = None) -> str:
    """Query the big (Opus-tier) model. Used where a judgement must be stable and Sonnet's is not:
    the competitor merge's REMOVE rule (Sonnet removed type 1 diabetes 3/3 and Eisenmenger 2/3 on
    identical input; Opus kept both 3/3 with identical remove lists). `model` overrides the configured big model for
    this call."""
    model = model or _big_model
    response = await client.messages.create(
        model=model,
        max_tokens=_settings.llm_max_tokens,
        system=system or omit,
        messages=[{"role": "user", "content": prompt}],
        extra_body=_request_body(model),
    )
    record_anthropic_response(response)
    _raise_if_refused(response, model)
    if not response.content:
        raise DataSourceError(
            "llm", f"Empty content in LLM response (stop_reason={response.stop_reason})"
        )
    return _answer_text(response.content, response.stop_reason)


async def query_small_llm(
    prompt: str, system: str = "", max_tokens: int | None = None
) -> str:
    response = await client.messages.create(
        model=_small_model,
        max_tokens=max_tokens or _settings.small_llm_max_tokens,
        system=system or omit,
        messages=[{"role": "user", "content": prompt}],
        extra_body=_request_body(_small_model),
    )
    record_anthropic_response(response)
    _raise_if_refused(response, _small_model)
    if not response.content:
        raise DataSourceError(
            "llm", f"Empty content in LLM response (stop_reason={response.stop_reason})"
        )
    # The first block is read as text today; a non-text first block raises AttributeError either way.
    return cast(TextBlock, response.content[0]).text


def prompt_fingerprint(model: str, system: str, user: str) -> str:
    """SHA-256 of the exact request a cached model answer depends on.

    Each part is length-prefixed so two different system/user splits of the same text cannot collide.
    """
    digest = hashlib.sha256()
    for part in (model, system, user):
        encoded = part.encode()
        digest.update(f"{len(encoded)}:".encode())
        digest.update(encoded)
    return digest.hexdigest()


def fixed_set_readers(key: str, allowed: Set[str]) -> tuple[
    Callable[[dict[str, Any]], tuple[str, str] | None],
    Callable[[object], str | None],
]:
    """Read a normalized reply field and an already-normalized cached string."""

    def read_cache(cached: object) -> str | None:
        return cached if isinstance(cached, str) and cached in allowed else None

    def parse_reply(reply: dict[str, Any]) -> tuple[str, str] | None:
        value = str(reply.get(key, "")).strip().lower()
        return (value, value) if value in allowed else None

    return parse_reply, read_cache


async def cached_small_llm_check[T](
    *,
    namespace: str,
    cache_params: dict[str, Any],
    prompt: str,
    parse_reply: Callable[[dict[str, Any]], tuple[T, object] | None],
    read_cache: Callable[[object], T | None],
    cache_dir: Path,
    log_label: str,
    semaphore: asyncio.Semaphore | None = None,
    model: str | None = None,
) -> T | None:
    """Return a cached or judged value. A reply parser returns the value and its disk representation.

    The key carries the fingerprint of the rendered prompt and model, so an edit to the template or to the data formatted
    into it misses the old entry. `model` sends the call to that model through `query_llm` instead of the small model.
    """
    cache_params = {
        **cache_params,
        "prompt_fingerprint": prompt_fingerprint(model or _small_model, "", prompt),
    }
    cached = read_cache(cache_get(namespace, cache_params, cache_dir))
    if cached is not None:
        return cached

    async with semaphore if semaphore is not None else nullcontext():
        try:
            if model is None:
                response = await query_small_llm(prompt)
            else:
                response = await query_llm(prompt, model=model)
        except DataSourceError as exc:
            logger.warning("%s: LLM call failed: %s", log_label, exc)
            return None

    reply = parse_last_json_object(response)
    if reply is None:
        logger.warning("%s: unparseable LLM reply: %r", log_label, response)
        return None
    parsed = parse_reply(reply)
    if parsed is None:
        logger.warning("%s: LLM reply rejected by validator: %r", log_label, response)
        return None

    value, stored = parsed
    cache_set(namespace, cache_params, stored, cache_dir, ttl=CACHE_TTL)
    return value

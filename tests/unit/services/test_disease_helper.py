"""Unit tests for disease_helper blocklist logic."""

import json
import logging
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from indication_scout.constants import BROADENING_BLOCKLIST
from indication_scout.data_sources.base_client import DataSourceError
from indication_scout.models.model_open_targets import DiseaseSynonyms
from indication_scout.services.disease_helper import (
    llm_normalize_disease,
    llm_normalize_disease_batch,
    match_approved_indications,
    merge_duplicate_diseases,
    normalize_for_pubmed,
    resolve_mesh_id,
)

logger = logging.getLogger(__name__)


# ── normalize_for_pubmed happy path ──────────────────────────────────────────


@pytest.mark.parametrize(
    "raw_term, llm_output, expected",
    [
        ("narcolepsy-cataplexy syndrome", "narcolepsy", "narcolepsy"),
        ("atopic eczema", "eczema OR dermatitis", "eczema OR dermatitis"),
        (
            "non-small cell lung carcinoma",
            "lung cancer OR lung neoplasm",
            "lung cancer OR lung neoplasm",
        ),
        (
            "hepatocellular carcinoma",
            "liver cancer OR hepatocellular carcinoma",
            "liver cancer OR hepatocellular carcinoma",
        ),
        (
            "myocardial infarction",
            "heart attack OR myocardial infarction",
            "heart attack OR myocardial infarction",
        ),
    ],
)
async def test_normalize_for_pubmed_returns_llm_output(raw_term, llm_output, expected):
    """normalize_for_pubmed passes LLM output through when it is not blocklisted."""
    with patch(
        "indication_scout.services.disease_helper.llm_normalize_disease",
        new=AsyncMock(return_value=llm_output),
    ):
        result = await normalize_for_pubmed(raw_term, drug_name=None)
        assert result == expected


# ── Blocklist guard on initial normalization ──────────────────────────────────


@pytest.mark.parametrize(
    "raw_term, llm_output",
    [
        ("neoplasm", "cancer"),
        ("malignant neoplasm", "neoplasm"),
        ("tumor", "tumor"),
        ("malignancy", "malignancy"),
        ("cancer OR neoplasm", "cancer OR neoplasm"),
    ],
)
async def test_blocklist_rejects_overly_broad_initial_normalization(
    raw_term, llm_output
):
    """If LLM returns only blocklisted terms, raw_term is returned unchanged."""
    with patch(
        "indication_scout.services.disease_helper.llm_normalize_disease",
        new=AsyncMock(return_value=llm_output),
    ):
        result = await normalize_for_pubmed(raw_term, drug_name=None)
        assert result == raw_term


# ── Organ specificity preserved ───────────────────────────────────────────────


@pytest.mark.parametrize(
    "raw_term, llm_output, forbidden_exact",
    [
        ("non-small cell lung carcinoma", "lung cancer OR lung neoplasm", "cancer"),
        (
            "hepatocellular carcinoma",
            "liver cancer OR hepatocellular carcinoma",
            "cancer",
        ),
    ],
)
async def test_organ_specificity_preserved(raw_term, llm_output, forbidden_exact):
    """Result must retain organ context and not collapse to a bare blocklisted term."""
    with patch(
        "indication_scout.services.disease_helper.llm_normalize_disease",
        new=AsyncMock(return_value=llm_output),
    ):
        result = await normalize_for_pubmed(raw_term, drug_name=None)
        terms = [t.strip().lower() for t in result.split("OR")]
        # Must not be a bare blocklisted term
        assert not (set(terms) <= BROADENING_BLOCKLIST)
        # Must not have collapsed to only the forbidden term
        assert forbidden_exact not in terms or len(terms) > 1


# ── Fallback blocklist guard ──────────────────────────────────────────────────


async def test_fallback_blocklist_rejects_overly_broad_broader_term():
    """If the fallback LLM generalizes to a blocklisted term, it is discarded."""
    call_count = 0

    async def mock_llm_normalize(term: str) -> str:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return "renal tubular dysgenesis"  # first call: specific
        return "disease"  # second call (fallback): blocklisted

    with (
        patch(
            "indication_scout.services.disease_helper.llm_normalize_disease",
            new=mock_llm_normalize,
        ),
        patch(
            "indication_scout.services.disease_helper.pubmed_count",
            new=AsyncMock(return_value=0),  # force fallback path
        ),
    ):
        result = await normalize_for_pubmed(
            "renal tubular dysgenesis", drug_name="metformin"
        )
        # Fallback was blocked; should keep the first LLM result
        assert result == "renal tubular dysgenesis"


async def test_fallback_accepted_when_not_blocklisted():
    """If the fallback term is specific enough, it is accepted."""
    call_count = 0

    async def mock_llm_normalize(term: str) -> str:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return "renal tubular dysgenesis"
        return "kidney disease"  # not in blocklist

    with (
        patch(
            "indication_scout.services.disease_helper.llm_normalize_disease",
            new=mock_llm_normalize,
        ),
        patch(
            "indication_scout.services.disease_helper.pubmed_count",
            new=AsyncMock(side_effect=[0, 10]),  # first: too few; second: enough
        ),
    ):
        result = await normalize_for_pubmed(
            "renal tubular dysgenesis", drug_name="metformin"
        )
        assert result == "kidney disease"


# ── llm_normalize_disease unit tests ─────────────────────────────────────────


@pytest.mark.parametrize(
    "raw_term, llm_response, expected",
    [
        ("atopic eczema", "eczema OR dermatitis", "eczema OR dermatitis"),
        ("narcolepsy-cataplexy syndrome", "narcolepsy", "narcolepsy"),
        (
            "non-small cell lung carcinoma",
            "lung cancer OR lung neoplasm",
            "lung cancer OR lung neoplasm",
        ),
        (
            "myocardial infarction",
            "heart attack OR myocardial infarction",
            "heart attack OR myocardial infarction",
        ),
        ('"CML"', "chronic myeloid leukemia", "chronic myeloid leukemia"),
    ],
)
async def test_llm_normalize_disease_returns_cleaned_llm_output(
    raw_term, llm_response, expected, tmp_path, monkeypatch
):
    """llm_normalize_disease strips quotes/whitespace and returns the LLM output."""
    monkeypatch.setattr(
        "indication_scout.services.disease_helper.DEFAULT_CACHE_DIR", tmp_path
    )
    with patch(
        "indication_scout.services.disease_helper.query_small_llm",
        new=AsyncMock(return_value=llm_response),
    ):
        result = await llm_normalize_disease(raw_term)
        assert result == expected


@pytest.mark.parametrize(
    "raw_term, llm_response, expected",
    [
        ("narcolepsy-cataplexy syndrome", '"narcolepsy"', "narcolepsy"),
        ("atopic eczema", "  eczema OR dermatitis  ", "eczema OR dermatitis"),
    ],
)
async def test_llm_normalize_disease_strips_llm_response(
    raw_term, llm_response, expected, tmp_path, monkeypatch
):
    """Leading/trailing quotes and whitespace in the LLM response are stripped."""
    monkeypatch.setattr(
        "indication_scout.services.disease_helper.DEFAULT_CACHE_DIR", tmp_path
    )
    with patch(
        "indication_scout.services.disease_helper.query_small_llm",
        new=AsyncMock(return_value=llm_response),
    ):
        result = await llm_normalize_disease(raw_term)
        assert result == expected


# ── merge_duplicate_diseases unit tests ──────────────────────────────────────


@pytest.mark.parametrize(
    "llm_response",
    [
        '[["narcolepsy", "narcolepsy-cataplexy syndrome"]]',
        '```json\n[["narcolepsy", "narcolepsy-cataplexy syndrome"]]\n```',
        '```\n[["narcolepsy", "narcolepsy-cataplexy syndrome"]]\n```',
        # The model routinely explains itself before answering; the JSON block is still the answer.
        "I will apply the prohibition rules first.\n\n**MERGE:**\n- narcolepsy variants are one"
        ' condition\n\n```json\n[["narcolepsy", "narcolepsy-cataplexy syndrome"]]\n```',
    ],
)
async def test_merge_duplicate_diseases_parses_response_formats(
    llm_response, tmp_path, monkeypatch
):
    """merge_duplicate_diseases handles raw JSON and markdown code fences."""
    monkeypatch.setattr(
        "indication_scout.services.disease_helper.DEFAULT_CACHE_DIR", tmp_path
    )
    with patch(
        "indication_scout.services.disease_helper.query_big_llm",
        new=AsyncMock(return_value=llm_response),
    ) as mock_llm:
        result = await merge_duplicate_diseases(
            ["narcolepsy", "narcolepsy-cataplexy syndrome"]
        )
        mock_llm.assert_awaited_once()
        assert result == [("narcolepsy", "narcolepsy-cataplexy syndrome")]


async def test_merge_duplicate_diseases_raises_on_invalid_json():
    """An unparseable response raises rather than passing as "nothing to merge"."""
    with patch(
        "indication_scout.services.disease_helper.query_big_llm",
        new=AsyncMock(return_value="not valid json at all"),
    ):
        with pytest.raises(DataSourceError, match="unparseable response"):
            await merge_duplicate_diseases(["narcolepsy"])


# ── llm_normalize_disease_batch unit tests ───────────────────────────────────


async def test_batch_all_cached_no_llm_call():
    """If all terms are cached, no LLM call is made and cached values are returned."""
    cache_values = {
        "narcolepsy-cataplexy syndrome": "narcolepsy",
        "type 2 diabetes mellitus": "type 2 diabetes",
    }

    def fake_cache_get(namespace, params, cache_dir):
        return cache_values.get(params["raw_term"])

    with (
        patch(
            "indication_scout.services.disease_helper.cache_get",
            side_effect=fake_cache_get,
        ),
        patch(
            "indication_scout.services.disease_helper.query_small_llm",
        ) as mock_llm,
    ):
        result = await llm_normalize_disease_batch(
            ["narcolepsy-cataplexy syndrome", "type 2 diabetes mellitus"]
        )

    mock_llm.assert_not_called()
    assert result == {
        "narcolepsy-cataplexy syndrome": "narcolepsy",
        "type 2 diabetes mellitus": "type 2 diabetes",
    }


async def test_batch_only_cache_misses_sent_to_llm():
    """Only the terms not in cache are included in the LLM batch call."""
    cache_values = {"type 2 diabetes mellitus": "type 2 diabetes"}
    llm_response = json.dumps({"narcolepsy-cataplexy syndrome": "narcolepsy"})

    def fake_cache_get(namespace, params, cache_dir):
        return cache_values.get(params["raw_term"])

    with (
        patch(
            "indication_scout.services.disease_helper.cache_get",
            side_effect=fake_cache_get,
        ),
        patch(
            "indication_scout.services.disease_helper.cache_set",
        ),
        patch(
            "indication_scout.services.disease_helper.query_small_llm",
            new=AsyncMock(return_value=llm_response),
        ) as mock_llm,
    ):
        result = await llm_normalize_disease_batch(
            ["narcolepsy-cataplexy syndrome", "type 2 diabetes mellitus"]
        )

    # LLM was called once with only the uncached term
    mock_llm.assert_awaited_once()
    prompt_arg = mock_llm.call_args[0][0]
    assert "narcolepsy-cataplexy syndrome" in prompt_arg
    assert "type 2 diabetes mellitus" not in prompt_arg

    assert result == {
        "narcolepsy-cataplexy syndrome": "narcolepsy",
        "type 2 diabetes mellitus": "type 2 diabetes",
    }


async def test_batch_results_cached_individually():
    """After the LLM batch call, each result is written to cache individually."""
    llm_response = json.dumps(
        {
            "narcolepsy-cataplexy syndrome": "narcolepsy",
            "type 2 diabetes mellitus": "type 2 diabetes",
        }
    )

    with (
        patch(
            "indication_scout.services.disease_helper.cache_get",
            return_value=None,
        ),
        patch(
            "indication_scout.services.disease_helper.cache_set",
        ) as mock_cache_set,
        patch(
            "indication_scout.services.disease_helper.query_small_llm",
            new=AsyncMock(return_value=llm_response),
        ),
    ):
        await llm_normalize_disease_batch(
            ["narcolepsy-cataplexy syndrome", "type 2 diabetes mellitus"]
        )

    assert mock_cache_set.call_count == 2
    cached_keys = {c.args[1]["raw_term"] for c in mock_cache_set.call_args_list}
    assert cached_keys == {"narcolepsy-cataplexy syndrome", "type 2 diabetes mellitus"}


async def test_batch_returned_keys_match_all_input_terms():
    """Returned dict contains every input term as a key, whether cached or not."""
    cache_values = {"type 2 diabetes mellitus": "type 2 diabetes"}
    llm_response = json.dumps({"narcolepsy-cataplexy syndrome": "narcolepsy"})

    def fake_cache_get(namespace, params, cache_dir):
        return cache_values.get(params["raw_term"])

    with (
        patch(
            "indication_scout.services.disease_helper.cache_get",
            side_effect=fake_cache_get,
        ),
        patch(
            "indication_scout.services.disease_helper.cache_set",
        ),
        patch(
            "indication_scout.services.disease_helper.query_small_llm",
            new=AsyncMock(return_value=llm_response),
        ),
    ):
        result = await llm_normalize_disease_batch(
            ["narcolepsy-cataplexy syndrome", "type 2 diabetes mellitus"]
        )

    assert set(result.keys()) == {
        "narcolepsy-cataplexy syndrome",
        "type 2 diabetes mellitus",
    }


# ── resolve_mesh_id unit tests ───────────────────────────────────────────────


def _fake_ot_client(
    synonyms: DiseaseSynonyms | None = None, error: Exception | None = None
) -> MagicMock:
    """An OpenTargetsClient stand-in whose get_disease_synonyms returns `synonyms` or raises `error`."""
    client = MagicMock()
    client.get_disease_synonyms = AsyncMock(return_value=synonyms, side_effect=error)
    client.__aenter__ = AsyncMock(return_value=client)
    client.__aexit__ = AsyncMock(return_value=None)
    return client


_HYPERTENSION = ("D006973", "Hypertension")
_COCAINE = ("D019970", "Cocaine-Related Disorders")
_AMPHETAMINE = ("D019969", "Amphetamine-Related Disorders")


@pytest.mark.parametrize(
    "indication, direct_hits, synonyms, expected, expected_direct_calls, synonym_lookup_called",
    [
        # label hit: no canonical retry, no synonym lookup
        (
            "hypertension",
            {"hypertension": _HYPERTENSION},
            DiseaseSynonyms(exact=["high blood pressure"]),
            (*_HYPERTENSION, "label"),
            ["hypertension"],
            False,
        ),
        # canonical hit: label misses, DISEASE_SYNONYM_CANONICAL maps to "cocaine dependence"
        (
            "cocaine use disorder",
            {"cocaine dependence": _COCAINE},
            DiseaseSynonyms(exact=["cocaine addiction"]),
            (*_COCAINE, "canonical"),
            ["cocaine use disorder", "cocaine dependence"],
            False,
        ),
        # Open Targets exact synonyms tried in order; the first hit wins
        (
            "methamphetamine dependence",
            {"amphetamine-related disorders": _AMPHETAMINE},
            DiseaseSynonyms(
                exact=["methamphetamine addiction", "amphetamine-related disorders"]
            ),
            (*_AMPHETAMINE, "ot_synonym"),
            [
                "methamphetamine dependence",
                "methamphetamine addiction",
                "amphetamine-related disorders",
            ],
            True,
        ),
        # related, narrow and broad synonyms are never tried
        (
            "methamphetamine dependence",
            {"amphetamine-related disorders": _AMPHETAMINE},
            DiseaseSynonyms(
                related=["amphetamine-related disorders"],
                narrow=["amphetamine-related disorders"],
                broad=["amphetamine-related disorders"],
            ),
            None,
            ["methamphetamine dependence"],
            True,
        ),
        # a measurement trait is not resolved through its synonyms
        (
            "multiple sclerosis symptom measurement",
            {"multiple sclerosis": ("D009103", "Multiple Sclerosis")},
            DiseaseSynonyms(exact=["multiple sclerosis"]),
            None,
            ["multiple sclerosis symptom measurement"],
            False,
        ),
    ],
)
async def test_resolve_mesh_id_routes(
    indication,
    direct_hits,
    synonyms,
    expected,
    expected_direct_calls,
    synonym_lookup_called,
):
    """The three routes run in order (label, canonical, exact Open Targets synonyms), each returning its route."""
    direct = AsyncMock(side_effect=lambda name: direct_hits.get(name))
    ot_client = _fake_ot_client(synonyms)
    with (
        patch(
            "indication_scout.services.disease_helper._resolve_mesh_id_direct",
            new=direct,
        ),
        patch(
            "indication_scout.services.disease_helper.OpenTargetsClient",
            return_value=ot_client,
        ),
    ):
        result = await resolve_mesh_id(indication)

    assert result == expected
    assert [call.args[0] for call in direct.call_args_list] == expected_direct_calls
    if synonym_lookup_called:
        ot_client.get_disease_synonyms.assert_awaited_once_with(indication)
    else:
        ot_client.get_disease_synonyms.assert_not_awaited()


async def test_resolve_mesh_id_synonym_lookup_failure_leaves_unresolved():
    """An Open Targets error during the synonym lookup returns None instead of raising."""
    ot_client = _fake_ot_client(
        error=DataSourceError("open_targets", "No disease found")
    )
    with (
        patch(
            "indication_scout.services.disease_helper._resolve_mesh_id_direct",
            new=AsyncMock(return_value=None),
        ),
        patch(
            "indication_scout.services.disease_helper.OpenTargetsClient",
            return_value=ot_client,
        ),
    ):
        result = await resolve_mesh_id("methamphetamine dependence")

    assert result is None
    ot_client.get_disease_synonyms.assert_awaited_once_with(
        "methamphetamine dependence"
    )


async def test_resolve_mesh_id_cached_hit_skips_network():
    """A cached (D-number, preferred_term) tuple is returned without aiohttp."""
    with (
        patch(
            "indication_scout.services.disease_helper.cache_get",
            return_value=("D006973", "Hypertension"),
        ),
        patch(
            "indication_scout.services.disease_helper.aiohttp.ClientSession"
        ) as mock_session,
    ):
        result = await resolve_mesh_id("hypertension")

    assert result == ("D006973", "Hypertension", "label")
    mock_session.assert_not_called()


async def test_resolve_mesh_id_returns_none_when_esearch_empty():
    """No esearch hit → None returned and nothing written to cache."""
    esearch_response = {"esearchresult": {"idlist": []}}

    mock_resp = MagicMock()
    mock_resp.raise_for_status = MagicMock()
    mock_resp.json = AsyncMock(return_value=esearch_response)
    mock_resp.__aenter__ = AsyncMock(return_value=mock_resp)
    mock_resp.__aexit__ = AsyncMock(return_value=None)

    mock_session = MagicMock()
    mock_session.get = MagicMock(return_value=mock_resp)
    mock_session.__aenter__ = AsyncMock(return_value=mock_session)
    mock_session.__aexit__ = AsyncMock(return_value=None)

    with (
        patch(
            "indication_scout.services.disease_helper.cache_get",
            return_value=None,
        ),
        patch(
            "indication_scout.services.disease_helper.cache_set",
        ) as mock_cache_set,
        patch(
            "indication_scout.services.disease_helper.aiohttp.ClientSession",
            return_value=mock_session,
        ),
        patch(
            "indication_scout.services.disease_helper.OpenTargetsClient",
            return_value=_fake_ot_client(DiseaseSynonyms()),
        ),
    ):
        result = await resolve_mesh_id("totally-fake-indication-xyz")

    assert result is None
    mock_cache_set.assert_not_called()


async def test_resolve_mesh_id_writes_cache_on_success():
    """On a successful resolution, (descriptor_id, preferred_term) is cached.

    esearch returns candidate UIDs; esummary on those yields the descriptor
    D-number (`ds_meshui`) and preferred heading (`ds_meshterms[0]`).
    """
    from indication_scout.constants import MESH_RESOLVER_TTL_SECONDS

    esearch_response = {"esearchresult": {"idlist": ["68006973"]}}
    esummary_response = {
        "result": {
            "68006973": {
                "ds_recordtype": "descriptor",
                "ds_meshui": "D006973",
                "ds_meshterms": ["Hypertension"],
            }
        }
    }

    def make_resp(payload):
        resp = MagicMock()
        resp.raise_for_status = MagicMock()
        resp.json = AsyncMock(return_value=payload)
        resp.__aenter__ = AsyncMock(return_value=resp)
        resp.__aexit__ = AsyncMock(return_value=None)
        return resp

    def fake_get(url, *args, **kwargs):
        if "esearch" in url:
            return make_resp(esearch_response)
        if "esummary" in url:
            return make_resp(esummary_response)
        raise AssertionError(f"Unexpected URL in test: {url}")

    mock_session = MagicMock()
    mock_session.get = MagicMock(side_effect=fake_get)
    mock_session.__aenter__ = AsyncMock(return_value=mock_session)
    mock_session.__aexit__ = AsyncMock(return_value=None)

    with (
        patch(
            "indication_scout.services.disease_helper.cache_get",
            return_value=None,
        ),
        patch(
            "indication_scout.services.disease_helper.cache_set",
        ) as mock_cache_set,
        patch(
            "indication_scout.services.disease_helper.aiohttp.ClientSession",
            return_value=mock_session,
        ),
    ):
        result = await resolve_mesh_id("hypertension")

    assert result == ("D006973", "Hypertension", "label")
    mock_cache_set.assert_called_once()
    args, kwargs = mock_cache_set.call_args
    assert args[0] == "mesh_resolver"
    assert args[1] == {"indication": "hypertension"}
    assert args[2] == ("D006973", "Hypertension")
    assert kwargs["ttl"] == MESH_RESOLVER_TTL_SECONDS


async def test_resolve_mesh_id_round_trip_through_real_cache(tmp_path, monkeypatch):
    """End-to-end: a successful resolution lands on disk, and a second call
    reads it back without touching the network.

    Uses the real cache.py module — no mocking of cache_get/cache_set — and
    monkeypatches DEFAULT_CACHE_DIR (used directly by resolve_mesh_id) to
    point at tmp_path. The aiohttp session is replaced with a counter so we
    can assert the second call performs zero HTTP requests.
    """
    monkeypatch.setattr(
        "indication_scout.services.disease_helper.DEFAULT_CACHE_DIR", tmp_path
    )

    esearch_response = {"esearchresult": {"idlist": ["68006973"]}}
    esummary_response = {
        "result": {
            "68006973": {
                "ds_recordtype": "descriptor",
                "ds_meshui": "D006973",
                "ds_meshterms": ["Hypertension"],
            }
        }
    }

    call_log: list[str] = []

    def make_resp(payload):
        resp = MagicMock()
        resp.raise_for_status = MagicMock()
        resp.json = AsyncMock(return_value=payload)
        resp.__aenter__ = AsyncMock(return_value=resp)
        resp.__aexit__ = AsyncMock(return_value=None)
        return resp

    def fake_get(url, *args, **kwargs):
        call_log.append(url)
        if "esearch" in url:
            return make_resp(esearch_response)
        if "esummary" in url:
            return make_resp(esummary_response)
        raise AssertionError(f"Unexpected URL in test: {url}")

    def make_session():
        session = MagicMock()
        session.get = MagicMock(side_effect=fake_get)
        session.__aenter__ = AsyncMock(return_value=session)
        session.__aexit__ = AsyncMock(return_value=None)
        return session

    with patch(
        "indication_scout.services.disease_helper.aiohttp.ClientSession",
        side_effect=lambda *a, **kw: make_session(),
    ):
        first = await resolve_mesh_id("hypertension")
        calls_after_first = len(call_log)
        second = await resolve_mesh_id("hypertension")
        calls_after_second = len(call_log)

    assert first == ("D006973", "Hypertension", "label")
    assert second == ("D006973", "Hypertension", "label")
    # First call: esearch + esummary = 2 HTTP requests
    assert calls_after_first == 2
    # Second call: must hit the cache and skip the network entirely
    assert calls_after_second == 2, (
        f"Cache miss on second call — saw {calls_after_second - calls_after_first} "
        f"extra HTTP requests on what should have been a cache hit"
    )

    # Confirm the file actually landed on disk in the expected namespace
    cache_files = list((tmp_path / "mesh_resolver").glob("*.json"))
    assert (
        len(cache_files) == 1
    ), f"Expected exactly one cache file under mesh_resolver/, found {len(cache_files)}"

    # Confirm the on-disk payload deserialises back to the expected tuple
    raw = json.loads(cache_files[0].read_text())
    assert raw["ns"] == "mesh_resolver"
    assert raw["params"] == {"indication": "hypertension"}
    assert raw["data"] == ["D006973", "Hypertension"]


async def test_resolve_mesh_id_does_not_cache_failures(tmp_path, monkeypatch):
    """A None result must not be written to disk, so a later run can retry NCBI.

    This is the documented behaviour ("Does NOT cache None results") and is
    important: if a transient esearch miss got cached, every subsequent call
    for that indication would silently return None forever.
    """
    monkeypatch.setattr(
        "indication_scout.services.disease_helper.DEFAULT_CACHE_DIR", tmp_path
    )

    empty_esearch = {"esearchresult": {"idlist": [], "querytranslation": ""}}

    def make_resp():
        resp = MagicMock()
        resp.raise_for_status = MagicMock()
        resp.json = AsyncMock(return_value=empty_esearch)
        resp.__aenter__ = AsyncMock(return_value=resp)
        resp.__aexit__ = AsyncMock(return_value=None)
        return resp

    session = MagicMock()
    session.get = MagicMock(side_effect=lambda *a, **kw: make_resp())
    session.__aenter__ = AsyncMock(return_value=session)
    session.__aexit__ = AsyncMock(return_value=None)

    with (
        patch(
            "indication_scout.services.disease_helper.aiohttp.ClientSession",
            return_value=session,
        ),
        patch(
            "indication_scout.services.disease_helper.OpenTargetsClient",
            return_value=_fake_ot_client(DiseaseSynonyms()),
        ),
    ):
        result = await resolve_mesh_id("totally-fake-indication-xyz")

    assert result is None
    # Nothing should have been written to disk
    assert not (tmp_path / "mesh_resolver").exists() or not list(
        (tmp_path / "mesh_resolver").glob("*.json")
    ), "Failures were cached — this means every later call for the same string returns None forever"


@pytest.mark.parametrize(
    "bad_response",
    [
        '["narcolepsy"]',  # pairs are not lists
        '[["narcolepsy"]]',  # one name, not a pair
        '[["narcolepsy", "narcolepsy-cataplexy syndrome", "cataplexy"]]',  # a group of three, not a pair
        '[["narcolepsy", 3]]',  # a name is not a string
        '{"merge": {}}',  # an object, not an array
    ],
)
async def test_merge_duplicate_diseases_raises_on_wrong_shape(
    bad_response, tmp_path, monkeypatch
):
    """Valid JSON of the wrong shape raises rather than degrading to an empty result.

    An unvalidated bad shape would silently become "nothing to merge" — the same hazard as an
    unparseable response, reached by a different route.
    """
    monkeypatch.setattr(
        "indication_scout.services.disease_helper.DEFAULT_CACHE_DIR", tmp_path
    )
    with patch(
        "indication_scout.services.disease_helper.query_big_llm",
        new=AsyncMock(return_value=bad_response),
    ):
        with pytest.raises(DataSourceError):
            await merge_duplicate_diseases(["narcolepsy"])


async def test_merge_duplicate_diseases_asks_the_model_every_time(monkeypatch):
    """The merge answer is not cached: an identical list asks the model again."""
    from indication_scout.services import disease_helper

    llm = AsyncMock(return_value="[]")
    monkeypatch.setattr(disease_helper, "query_big_llm", llm)

    await merge_duplicate_diseases(["narcolepsy", "insomnia"])
    await merge_duplicate_diseases(["narcolepsy", "insomnia"])
    assert llm.await_count == 2


@pytest.mark.parametrize(
    "llm_response, expected",
    [
        ('{"approved": ["Weight Loss"]}', {"weight loss"}),
        ('{"approved": []}', set()),
        (
            'Reasoning first.\n```json\n{"approved": ["weight loss", "not a candidate"]}\n```',
            {"weight loss"},
        ),
    ],
)
async def test_match_approved_indications_returns_matched_candidates(
    llm_response, expected, tmp_path, monkeypatch
):
    """Matches come back spelled as the candidate list has them; names not in the list are ignored."""
    monkeypatch.setattr(
        "indication_scout.services.disease_helper.DEFAULT_CACHE_DIR", tmp_path
    )
    with patch(
        "indication_scout.services.disease_helper.query_big_llm",
        new=AsyncMock(return_value=llm_response),
    ):
        result = await match_approved_indications(
            ["weight loss", "diabetic nephropathy"], ["obesity"]
        )
    assert result == expected


@pytest.mark.parametrize(
    "bad_response", ["not json", '{"approved": "weight loss"}', '{"merge": {}}']
)
async def test_match_approved_indications_raises_on_bad_reply(
    bad_response, tmp_path, monkeypatch
):
    """An unusable reply raises rather than passing as "nothing approved"."""
    monkeypatch.setattr(
        "indication_scout.services.disease_helper.DEFAULT_CACHE_DIR", tmp_path
    )
    with patch(
        "indication_scout.services.disease_helper.query_big_llm",
        new=AsyncMock(return_value=bad_response),
    ):
        with pytest.raises(DataSourceError):
            await match_approved_indications(["weight loss"], ["obesity"])


async def test_match_approved_indications_skips_the_model_without_approvals():
    """No approved indications means nothing can match; the model is not asked."""
    llm = AsyncMock()
    with patch("indication_scout.services.disease_helper.query_big_llm", new=llm):
        assert await match_approved_indications(["weight loss"], []) == set()
    llm.assert_not_awaited()


def test_same_disease_pairs_are_recorded_both_ways(tmp_path):
    """Saving a pair records it under both IDs and adds to what was there."""
    from indication_scout.services.disease_helper import (
        load_same_diseases,
        save_same_disease_pair,
    )

    save_same_disease_pair("MONDO_A", "MONDO_B", tmp_path)
    save_same_disease_pair("MONDO_A", "MONDO_C", tmp_path)

    assert load_same_diseases("MONDO_A", tmp_path) == {"MONDO_B", "MONDO_C"}
    assert load_same_diseases("MONDO_B", tmp_path) == {"MONDO_A"}
    assert load_same_diseases("MONDO_C", tmp_path) == {"MONDO_A"}
    assert load_same_diseases("MONDO_D", tmp_path) == set()

"""Unit tests for seeding the example cache from committed seed snapshots."""

import json
import os
from pathlib import Path

import pytest

from indication_scout.api.routes import examples

CAPTURED = 1_700_000_000.0


@pytest.fixture
def dirs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    seed_dir = tmp_path / "seed"
    cache_dir = tmp_path / "cache"
    seed_dir.mkdir()
    monkeypatch.setattr(examples, "EXAMPLE_SEED_DIR", seed_dir)
    monkeypatch.setattr(examples, "EXAMPLE_CACHE_DIR", cache_dir)
    monkeypatch.setattr(examples, "EXAMPLE_DRUGS", ("metformin",))
    (seed_dir / "metformin.json").write_text("new seed")
    return seed_dir, cache_dir


def _write_manifest(seed_dir: Path, captured: dict[str, float]) -> None:
    (seed_dir / "captured_at.json").write_text(json.dumps(captured))


def _write_cached(cache_dir: Path, text: str, mtime: float) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / "metformin.json"
    path.write_text(text)
    os.utime(path, (mtime, mtime))
    return path


def test_seed_fills_missing_entry_with_capture_mtime(dirs):
    seed_dir, cache_dir = dirs
    _write_manifest(seed_dir, {"metformin": CAPTURED})

    examples.seed_example_cache()

    path = cache_dir / "metformin.json"
    assert path.read_text() == "new seed"
    assert path.stat().st_mtime == CAPTURED


def test_seed_replaces_entry_older_than_seed(dirs):
    seed_dir, cache_dir = dirs
    _write_manifest(seed_dir, {"metformin": CAPTURED})
    path = _write_cached(cache_dir, "old cached", CAPTURED - 86400)

    examples.seed_example_cache()

    assert path.read_text() == "new seed"
    assert path.stat().st_mtime == CAPTURED


def test_seed_keeps_entry_newer_than_seed(dirs):
    seed_dir, cache_dir = dirs
    _write_manifest(seed_dir, {"metformin": CAPTURED})
    path = _write_cached(cache_dir, "live re-run", CAPTURED + 86400)

    examples.seed_example_cache()

    assert path.read_text() == "live re-run"


def test_seed_without_capture_date_keeps_existing_entry(dirs):
    seed_dir, cache_dir = dirs
    _write_manifest(seed_dir, {})
    path = _write_cached(cache_dir, "old cached", CAPTURED - 86400)

    examples.seed_example_cache()

    assert path.read_text() == "old cached"

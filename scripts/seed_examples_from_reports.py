"""Populate seed_examples/ from the latest test_reports/{drug}_{timestamp}.json per drug.

Validates each payload as SupervisorOutput, copies it to seed_examples/{drug}.json, and records its capture time in
seed_examples/captured_at.json. Only reports captured within SEED_REPORT_TTL_SECONDS are copied, and any seed already in
the folder that is older than that is removed with its manifest entry.

Usage:
    python scripts/seed_examples_from_reports.py                 # every drug in test_reports/
    python scripts/seed_examples_from_reports.py metformin bupropion
"""

import json
import logging
import sys
import time
from datetime import datetime
from pathlib import Path

from indication_scout.agents.supervisor.supervisor_output import SupervisorOutput
from indication_scout.constants import EXAMPLE_SEED_DIR, SEED_REPORT_TTL_SECONDS
from indication_scout.helpers.drug_helpers import normalize_drug_name

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
TEST_REPORTS_DIR = _PROJECT_ROOT / "test_reports"
# Timestamp suffix written by `scout find` (e.g. metformin_2026-06-12_17-21-39.json).
_TIMESTAMP_FMT = "%Y-%m-%d_%H-%M-%S"


def _is_holdout(path: Path) -> bool:
    """True if the payload is a holdout report (date_before set in the JSON body).

    The body field is authoritative; the _holdout_ filename tag is only a hint.
    Unreadable/invalid JSON is treated as holdout (excluded) so a broken payload
    is never seeded.
    """
    try:
        return json.loads(path.read_text()).get("date_before") is not None
    except (
        Exception
    ):  # noqa: BLE001 — never seed a payload we can't confirm is production
        logger.warning(
            "Could not read %s to check holdout status; excluding", path.name
        )
        return True


def _latest_report(drug: str) -> tuple[Path, float] | None:
    """Return (path, capture_epoch) for the newest non-holdout test_reports payload, or None.

    The capture epoch is parsed from the filename timestamp (naive local time),
    matching what seed_reports/examples expect in captured_at.json. Holdout
    reports are excluded — only production runs seed examples.
    """
    latest: tuple[Path, float] | None = None
    for path in TEST_REPORTS_DIR.glob(f"{drug}_*.json"):
        if _is_holdout(path):
            logger.info("Skipping holdout report %s", path.name)
            continue
        stamp = path.stem[len(drug) + 1 :]  # strip "{drug}_"
        try:
            epoch = datetime.strptime(stamp, _TIMESTAMP_FMT).timestamp()
        except ValueError:
            logger.warning("Skipping unparseable filename %s", path.name)
            continue
        if latest is None or epoch > latest[1]:
            latest = (path, epoch)
    return latest


def _all_report_drugs() -> list[str]:
    """Return every distinct drug with a parseable, non-holdout test_reports payload, sorted."""
    drugs: set[str] = set()
    for path in TEST_REPORTS_DIR.glob("*.json"):
        if _is_holdout(path):
            logger.info("Skipping holdout report %s", path.name)
            continue
        stem = path.stem
        sep = stem.rfind("_", 0, stem.rfind("_"))  # split before the date_time stamp
        if sep == -1:
            logger.warning("Skipping unparseable filename %s", path.name)
            continue
        drug, stamp = stem[:sep], stem[sep + 1 :]
        try:
            datetime.strptime(stamp, _TIMESTAMP_FMT)
        except ValueError:
            logger.warning("Skipping unparseable filename %s", path.name)
            continue
        drugs.add(drug)
    return sorted(drugs)


def seed_from_reports(drugs: list[str]) -> None:
    """Copy the latest payload for each drug into the seed dir and update the manifest."""
    EXAMPLE_SEED_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = EXAMPLE_SEED_DIR / "captured_at.json"
    captured_at: dict[str, float] = {}
    if manifest_path.exists():
        captured_at = json.loads(manifest_path.read_text())

    now = time.time()
    for raw in drugs:
        drug = normalize_drug_name(raw)
        found = _latest_report(drug)
        if found is None:
            logger.warning(
                "No test_reports payload for %s; leaving existing seed", drug
            )
            continue
        src, epoch = found
        if now - epoch > SEED_REPORT_TTL_SECONDS:
            logger.info(
                "Skipping %s: latest report %s is older than the seed window",
                drug,
                src.name,
            )
            continue

        payload = src.read_text()
        try:
            SupervisorOutput.model_validate_json(payload)
        except (
            Exception
        ):  # noqa: BLE001 — never seed a payload that won't load at serve time
            logger.exception(
                "Payload for %s failed to validate; skipping %s", drug, src.name
            )
            continue

        (EXAMPLE_SEED_DIR / f"{drug}.json").write_text(payload)
        captured_at[drug] = epoch
        logger.info(
            "Seeded %s from %s (captured %s)",
            drug,
            src.name,
            datetime.fromtimestamp(epoch).isoformat(),
        )

    _prune_expired(captured_at, now)
    manifest_path.write_text(json.dumps(captured_at, indent=2, sort_keys=True) + "\n")
    logger.info("Updated manifest %s", manifest_path)


def _prune_expired(captured_at: dict[str, float], now: float) -> None:
    """Delete every seed (file and manifest entry) captured longer ago than the seed window. Mutates captured_at."""
    for drug, epoch in sorted(captured_at.items()):
        if now - epoch <= SEED_REPORT_TTL_SECONDS:
            continue
        (EXAMPLE_SEED_DIR / f"{drug}.json").unlink(missing_ok=True)
        del captured_at[drug]
        logger.info(
            "Removed expired seed %s (captured %s)",
            drug,
            datetime.fromtimestamp(epoch).isoformat(),
        )


def main() -> None:
    drugs = sys.argv[1:] or _all_report_drugs()
    seed_from_reports(drugs)


if __name__ == "__main__":
    main()

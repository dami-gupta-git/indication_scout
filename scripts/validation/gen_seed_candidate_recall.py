"""Generate a holdout candidate-recall markdown table (seed phase only).

Per runbook row, runs `analyze_mechanism` and `find_candidates` with `date_before=cutoff`, snapshots
`get_merged_allowlist()`, and checks whether the target indication is in it. One run per distinct (drug, cutoff).
The `#` column is the 1-based data-row index used by `--lines`.

Rows with `accepted_ids` score by Open Targets ID, including IDs absorbed in a merge. Archive runs also accept
retired disease IDs that a pinned table maps to their current ID. Other rows score by `indication` or an
`accepted` name (semicolon-separated), after lowercasing and trimming. The report also shows the name score from
the same candidate list for comparison. A failed run scores ERROR.

Args: <runbook.txt> [output.md] [--lines 3-7,12]. Runbook columns: drug,indication,date,accepted[,accepted_ids].
Without output.md, writes the next free results/holdout_validation/validation_results_N.md.

Use --archive-root DIR to evaluate against the latest supported Open Targets release published strictly before
each cutoff. Install the archive extra. Preserve the original Parquet layout under DIR/<release>/output/etl/parquet
for legacy releases and under DIR/25.09/output for 25.09. Competitor discovery requires the drug molecule,
mechanism of action, target, disease, and known drug datasets. Mechanism-capable releases additionally require
the three indirect association datasets and all evidence partitions. Supported releases before 24.03 run
competitor discovery only because their evidence lacks the direction-of-effect fields used by this benchmark.

Run:
    MECHANISM_ASSOCIATIONS_PER_TARGET=30 CONSTANTS_FILE=.env.constants \\
        .venv/bin/python scripts/validation/gen_seed_candidate_recall.py \\
        scripts/validation/runbook_v2.txt --lines 1-5,48
"""

import argparse
import asyncio
import csv
import logging
import os
from datetime import date
from pathlib import Path

from langchain_anthropic import ChatAnthropic
from langchain_core.tools import BaseTool
from sqlalchemy.orm import sessionmaker

from indication_scout.agents.supervisor.supervisor_tools import (
    build_supervisor_tools,
    select_for_investigation,
)
from indication_scout.config import get_settings
from indication_scout.constants import DEFAULT_CACHE_DIR
from indication_scout.data_sources.open_targets_archive import (
    ArchiveRelease,
    ArchiveUnavailable,
    OpenTargetsArchive,
    select_archive_release,
)
from indication_scout.db.session import _make_engine
from indication_scout.helpers.drug_helpers import normalize_drug_name
from indication_scout.models.model_disease import Disease
from indication_scout.services.precision_metrics import (
    CandidatePrediction,
    stable_review_id,
)
from indication_scout.services.retrieval import RetrievalService

logging.basicConfig(level=logging.ERROR, format="%(message)s")
logger = logging.getLogger("gen_seed_candidate_recall")

VALIDATION_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = VALIDATION_DIR.parent.parent
RESULTS_DIR = PROJECT_ROOT / "results" / "holdout_validation"
DISEASE_ID_MIGRATIONS = VALIDATION_DIR / "disease_id_migrations.tsv"
EFO_MONDO_REVISION = "837eea05c6a6520e468c4058a1bffd783afc2939"


def _next_out_md() -> Path:
    """First unused validation_results_N.md (N starts at 11)."""
    n = 11
    while (RESULTS_DIR / f"validation_results_{n}.md").exists():
        n += 1
    return RESULTS_DIR / f"validation_results_{n}.md"


OUT_MD = _next_out_md()


def _tool_call(tool: BaseTool, drug: str) -> dict:
    """ToolCall-shaped input so .ainvoke returns a ToolMessage (matches the ReAct loop)."""
    return {
        "name": tool.name,
        "args": {"drug_name": drug},
        "id": f"probe_{tool.name}",
        "type": "tool_call",
    }


async def _merged_for_drug(
    llm: ChatAnthropic,
    svc: RetrievalService,
    session_factory: sessionmaker,
    drug: str,
    cutoff: date,
    *,
    archive: OpenTargetsArchive | None = None,
) -> list[Disease]:
    """Return the post-merge candidates in allowlist order."""
    drug = normalize_drug_name(drug)
    db = session_factory()
    try:
        tools, get_merged_allowlist, _, _ = build_supervisor_tools(
            llm=llm,
            svc=svc,
            db=db,
            session_factory=session_factory,
            date_before=cutoff,
            archive=archive,
        )
        by_name = {t.name: t for t in tools}
        seed_tools = [by_name["find_candidates"]]
        if archive is None or archive.release.has_direction_of_effect:
            seed_tools.insert(0, by_name["analyze_mechanism"])

        # Concurrent, like the ReAct loop; the mechanism gate enforces ordering.
        outputs = await asyncio.gather(
            *(tool.ainvoke(_tool_call(tool, drug)) for tool in seed_tools),
            return_exceptions=True,
        )
        for output in outputs:
            if isinstance(output, BaseException):
                raise output

        return list(get_merged_allowlist().values())
    finally:
        db.close()


def _match_accepted(accepted: list[str], names: list[str]) -> int | None:
    """Index of the first candidate whose name equals one of the accepted names (lowercased, trimmed)."""
    wanted = {a.strip().lower() for a in accepted if a.strip()}
    for i, name in enumerate(names):
        if name.strip().lower() in wanted:
            return i
    return None


def _load_disease_id_migrations() -> dict[str, str]:
    """Load the retired-to-current disease ID table distributed with this benchmark."""
    mappings: dict[str, str] = {}
    with DISEASE_ID_MIGRATIONS.open(newline="", encoding="utf-8") as stream:
        rows = csv.DictReader(
            (line for line in stream if not line.startswith("#")), delimiter="\t"
        )
        for row in rows:
            retired, current = row["retired_id"], row["current_id"]
            if not retired or not current or retired == current or retired in mappings:
                raise ValueError(
                    f"Invalid or ambiguous disease ID migration {retired} to {current}"
                )
            mappings[retired] = current
    if not mappings:
        raise ValueError(f"No disease ID migrations in {DISEASE_ID_MIGRATIONS}")
    return mappings


def _current_id(disease_id: str, migrations: dict[str, str]) -> str:
    """Follow retired-ID migrations to the ID in use today."""
    seen = {disease_id}
    while disease_id in migrations:
        disease_id = migrations[disease_id]
        if disease_id in seen:
            raise ValueError(f"Cyclic disease ID migration through {disease_id}")
        seen.add(disease_id)
    return disease_id


def _score_row(
    row: dict[str, str], candidates: list[Disease], migrations: dict[str, str]
) -> tuple[int | None, int | None, str | None, str | None]:
    """Return the name and scoring positions, the candidate ID, and its accepted equivalent."""
    accepted_names = [row["indication"], *(row.get("accepted") or "").split(";")]
    name_index = _match_accepted(accepted_names, [d.name for d in candidates])
    accepted_ids = {
        part.strip()
        for part in (row.get("accepted_ids") or "").split(";")
        if part.strip()
    }
    if not accepted_ids:
        return name_index, name_index, None, None
    for index, candidate in enumerate(candidates):
        for ot_id in candidate.ot_ids:
            if ot_id in accepted_ids:
                return name_index, index, ot_id, None
    # Two IDs match when both migrate to the same current ID, e.g. two retired EFO terms merged into one MONDO term.
    accepted_current = {
        _current_id(accepted, migrations): accepted for accepted in sorted(accepted_ids)
    }
    for index, candidate in enumerate(candidates):
        for ot_id in candidate.ot_ids:
            accepted = accepted_current.get(_current_id(ot_id, migrations))
            if accepted is not None:
                return name_index, index, ot_id, accepted
    return name_index, None, None, None


def _rows(path: str) -> list[dict[str, str]]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _parse_lines(spec: str) -> set[int]:
    """Parse a 1-based selector like '3-7,12,15' into a set of data-row numbers."""
    wanted: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            lo, hi = (int(x) for x in part.split("-", 1))
            wanted.update(range(lo, hi + 1))
        elif part:
            wanted.add(int(part))
    return wanted


def _ensure_header(cap: int, *, archive_mode: bool) -> None:
    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    s = get_settings()
    # A CLI env override beats the constants file.
    per_target = int(
        os.environ.get(
            "MECHANISM_ASSOCIATIONS_PER_TARGET", s.mechanism_associations_per_target
        )
    )
    env_line = (
        f"### env constants : SUPERVISOR_CANDIDATE_CAP={s.supervisor_candidate_cap} "
        f"SUPERVISOR_INVESTIGATION_CAP={s.supervisor_investigation_cap}, "
        f"SUPERVISOR_MECHANISM_RESERVED_SLOTS={s.supervisor_mechanism_reserved_slots}, "
        f"MECHANISM_ASSOCIATIONS_PER_TARGET={per_target}, "
        f"MECHANISM_TOP_CANDIDATES={s.mechanism_top_candidates}"
    )
    lines = [
        "# Holdout candidate recall (seed phase only)",
        "",
        env_line,
        "",
        (
            "Candidate discovery uses the archived Open Targets release named on each row."
            if archive_mode
            else "Candidate discovery uses the configured Open Targets API with date-filtered approvals."
        ),
        "",
        "Mechanism ranking excludes the clinical-precedence datasource. "
        f"The investigation cap is {cap}.",
        "",
        "`Score` is 1 when a candidate holds an ID in `accepted_ids`, including an ID absorbed in a merge. "
        "If that column is blank or absent, an exact match to `indication` or `accepted` counts instead. "
        "`Name score` applies the name rule to the same candidate list. "
        "`Matched ID` shows the candidate's original Open Targets ID. "
        "`Notes` records any mapped accepted ID and differences between name and ID scoring. "
        "Holdout measures presence only (no ranking), so position does not affect the score. "
        "`List position`/`Source` = the target's 1-based spot in the merged list and its origin "
        "(competitor/mechanism/both), for context only. "
        "`Investigated` = yes when the matched candidate is one the fan-out would investigate: inside the "
        "investigation cap, or a mechanism-only candidate taking a reserved slot.",
        "",
        "`Unavailable` indicates missing archive coverage.",
        "",
    ]
    if archive_mode:
        lines.extend(
            [
                "Archive scoring also accepts a retired disease ID whose current ID is accepted, using the "
                f"`{DISEASE_ID_MIGRATIONS.name}` table built from the "
                "[pinned EMBL-EBI EFO to MONDO mappings](https://github.com/EBISPOT/efo/blob/"
                f"{EFO_MONDO_REVISION}/src/ontology/components/mondo_efo_mappings.tsv) "
                "and the obsolete terms in the Open Targets 25.09 disease data.",
                "`Competitor-only` identifies scored rows from an archive without direction-of-effect data.",
                "",
            ]
        )
    lines.extend(
        [
            "| # | Drug | Indication | Cutoff | Release | Release date | Score | List position | Investigated | "
            "Notes | Source | Matched | Name score | Name match | Matched ID |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    OUT_MD.write_text("\n".join(lines) + "\n")


def _report_score(present: str) -> str:
    return {"in": "1", "out": "0", "unavailable": "Unavailable", "error": "Error"}[
        present
    ]


def _append_row(r: dict, release: ArchiveRelease | None) -> None:
    release_id = release.release_id if release is not None else ""
    release_date = release.published_on.isoformat() if release is not None else ""
    score = _report_score(r["present"])
    note = r.get("note", "").replace("|", "\\|").replace("\n", " ")
    with OUT_MD.open("a") as f:
        f.write(
            f"| {r['n']} | {r['drug']} | {r['indication']} | {r['cutoff']} | {release_id} | {release_date} | {score} "
            f"| {r['rank']} | {r.get('investigated', '')} | {note} | {r['source']} "
            f"| {r.get('matched', '')} | {r['name_score']} | {r.get('name_match', '')} | {r.get('matched_id', '')} |\n"
        )


def _investigated(merged: list[Disease]) -> list[Disease]:
    """The candidates the fan-out would investigate. Holdout runs have no approval labels, so none are skipped."""
    settings = get_settings()
    return select_for_investigation(
        merged,
        settings.supervisor_investigation_cap,
        settings.supervisor_mechanism_reserved_slots,
    )


def _write_candidate_predictions(
    writer: csv.DictWriter,
    drug: str,
    cutoff: str,
    merged: list[Disease],
) -> None:
    """Write the candidates eligible to enter the configured investigation fan-out."""
    settings = get_settings()
    # Position is the candidate's spot in the merged list, so a reserved mechanism entry keeps its own.
    positions = {
        candidate.internal_id: i for i, candidate in enumerate(merged, start=1)
    }
    for candidate in _investigated(merged):
        position = positions[candidate.internal_id]
        prediction = CandidatePrediction(
            review_id=stable_review_id(drug, cutoff, candidate.name),
            drug=drug,
            cutoff=date.fromisoformat(cutoff),
            position=position,
            source=candidate.source,
            disease=candidate.name,
            investigation_limit=settings.supervisor_investigation_cap
            + settings.supervisor_mechanism_reserved_slots,
            supervisor_candidate_cap=settings.supervisor_candidate_cap,
            mechanism_associations_per_target=settings.mechanism_associations_per_target,
            mechanism_top_candidates=settings.mechanism_top_candidates,
        )
        writer.writerow(
            {
                **prediction.model_dump(mode="json"),
            }
        )


async def main() -> None:
    global OUT_MD
    parser = argparse.ArgumentParser(
        description="Evaluate candidate discovery at named cutoffs."
    )
    parser.add_argument("runbook")
    parser.add_argument("output", nargs="?", type=Path)
    parser.add_argument("--lines", help="Select 1-based runbook rows, e.g. 3-7,12.")
    parser.add_argument("--candidate-out", type=Path)
    parser.add_argument("--candidates-only", action="store_true")
    parser.add_argument(
        "--archive-root",
        type=Path,
        help="Directory containing versioned Open Targets release folders.",
    )
    args = parser.parse_args()
    if args.candidates_only and args.candidate_out is None:
        parser.error("--candidates-only requires --candidate-out")
    archive_mode = args.archive_root is not None
    migrations = (
        _load_disease_id_migrations()
        if archive_mode and not args.candidates_only
        else {}
    )
    rows = _rows(args.runbook)
    if args.output is not None:
        OUT_MD = args.output

    # The number is the 1-based runbook data-row index, so it survives --lines and stays the
    # selector you would pass back to re-run that row.
    numbered = list(enumerate(rows, start=1))
    if args.lines:
        wanted = _parse_lines(args.lines)
        numbered = [(i, r) for i, r in numbered if i in wanted]

    settings = get_settings()
    cap = settings.supervisor_investigation_cap
    llm = ChatAnthropic(
        model=settings.llm_model,
        temperature=0,
        max_tokens=4096,
        anthropic_api_key=settings.anthropic_api_key,
    )
    svc = RetrievalService(DEFAULT_CACHE_DIR)
    session_factory = sessionmaker(
        autocommit=False, autoflush=False, bind=_make_engine()
    )
    archives: dict[str, OpenTargetsArchive] = {}
    unavailable_archives: dict[str, ArchiveUnavailable] = {}

    async def run_seed(
        drug: str, cutoff: date, release: ArchiveRelease | None
    ) -> list[Disease]:
        if release is None:
            return await _merged_for_drug(llm, svc, session_factory, drug, cutoff)
        archive = archives.get(release.release_id)
        if archive is None:
            if release.release_id in unavailable_archives:
                raise unavailable_archives[release.release_id]
            try:
                archive = OpenTargetsArchive(
                    args.archive_root, release, DEFAULT_CACHE_DIR
                )
            except ArchiveUnavailable as exc:
                unavailable_archives[release.release_id] = exc
                raise
            archives[release.release_id] = archive
        return await _merged_for_drug(
            llm,
            RetrievalService(DEFAULT_CACHE_DIR, archive=archive),
            session_factory,
            drug,
            cutoff,
            archive=archive,
        )

    candidate_handle = None
    candidate_writer = None
    candidate_out = args.candidate_out
    if candidate_out is not None:
        candidate_out.parent.mkdir(parents=True, exist_ok=True)
        candidate_handle = candidate_out.open("w", newline="", encoding="utf-8")
        candidate_writer = csv.DictWriter(
            candidate_handle,
            fieldnames=list(CandidatePrediction.model_fields),
        )
        candidate_writer.writeheader()

    if args.candidates_only:
        if candidate_writer is None or candidate_handle is None:
            raise ValueError("--candidates-only requires --candidate-out")
        unique_runs = list(
            dict.fromkeys((r["drug"].strip(), r["date"].strip()) for _, r in numbered)
        )
        semaphore = asyncio.Semaphore(settings.supervisor_investigation_concurrency)

        async def export_one(
            drug: str, cutoff: str
        ) -> tuple[str, str, list[Disease] | None, Exception | None]:
            async with semaphore:
                try:
                    day = date.fromisoformat(cutoff)
                    release = select_archive_release(day) if archive_mode else None
                    merged = await run_seed(drug, day, release)
                except Exception as error:  # noqa: BLE001 - record failure and continue
                    return drug, cutoff, None, error
                return drug, cutoff, merged, None

        try:
            tasks = [export_one(drug, cutoff) for drug, cutoff in unique_runs]
            for completed in asyncio.as_completed(tasks):
                drug, cutoff, merged, error = await completed
                if error is not None or merged is None:
                    status = (
                        "UNAVAILABLE"
                        if isinstance(error, ArchiveUnavailable)
                        else "ERROR"
                    )
                    logger.error("%s / %s -> %s: %s", drug, cutoff, status, error)
                    continue
                _write_candidate_predictions(candidate_writer, drug, cutoff, merged)
                candidate_handle.flush()
                logger.error(
                    "%s / %s -> exported %d candidates",
                    drug,
                    cutoff,
                    len(_investigated(merged)),
                )
        finally:
            candidate_handle.close()
        return

    _ensure_header(cap, archive_mode=archive_mode)

    # One seed-phase run per distinct (drug, cutoff).
    cache: dict[tuple[str, str], list[Disease]] = {}
    covered = unavailable = errors = 0
    try:
        for n, r in numbered:
            drug, indication, cutoff = (
                r["drug"].strip(),
                r["indication"].strip(),
                r["date"].strip(),
            )
            key = (drug, cutoff)
            release: ArchiveRelease | None = None
            try:
                day = date.fromisoformat(cutoff)
                if archive_mode:
                    release = select_archive_release(day)
                if key not in cache:
                    cache[key] = await run_seed(drug, day, release)
                    if candidate_writer is not None and candidate_handle is not None:
                        _write_candidate_predictions(
                            candidate_writer, drug, cutoff, cache[key]
                        )
                        candidate_handle.flush()
            except Exception as e:  # noqa: BLE001 - record ERROR, keep going
                status = "unavailable" if isinstance(e, ArchiveUnavailable) else "error"
                unavailable += int(status == "unavailable")
                errors += int(status == "error")
                logger.error("%s / %s -> %s: %s", drug, indication, status, e)
                _append_row(
                    {
                        "n": n,
                        "drug": drug,
                        "indication": indication,
                        "cutoff": cutoff,
                        "present": status,
                        "name_score": "",
                        "rank": "",
                        "source": "",
                        "note": str(e),
                    },
                    release,
                )
                continue
            merged = cache[key]
            name_idx, idx, matched_id, mapped_id = _score_row(r, merged, migrations)
            covered += 1
            row = {
                "n": n,
                "drug": drug,
                "indication": indication,
                "cutoff": cutoff,
                "present": "out",
                "rank": "",
                "source": "",
                "name_score": int(name_idx is not None),
            }
            if name_idx is not None:
                row["name_match"] = merged[name_idx].name
            if idx is not None:
                candidate = merged[idx]
                row.update(
                    present="in",
                    rank=str(idx + 1),
                    source=candidate.source,
                    matched=candidate.name,
                    investigated=(
                        "yes"
                        if any(
                            d.internal_id == candidate.internal_id
                            for d in _investigated(merged)
                        )
                        else ""
                    ),
                )
            if matched_id is not None:
                row["matched_id"] = matched_id
            notes = []
            if release is not None and not release.has_direction_of_effect:
                notes.append("Competitor-only (archive lacks direction-of-effect data)")
            if name_idx is None and idx is not None:
                notes.append("Name miss → ID hit")
            elif name_idx is not None and idx is None:
                notes.append("Name hit → ID miss")
            if mapped_id is not None:
                notes.append(f"Mapped to {mapped_id}")
            if notes:
                row["note"] = ". ".join(notes)
            _append_row(row, release)  # write as we go
            logger.error(
                "%s / %s -> %s", drug, indication, row.get("rank") or row["present"]
            )
    finally:
        if candidate_handle is not None:
            candidate_handle.close()
    with OUT_MD.open("a") as f:
        f.write(
            f"\nScored cases {covered}. Archive unavailable {unavailable}. Errors {errors}.\n"
        )
    logger.error("Wrote %s", OUT_MD)


if __name__ == "__main__":
    asyncio.run(main())

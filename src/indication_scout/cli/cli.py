"""IndicationScout CLI entry point.

Exposes the `scout` command declared in `pyproject.toml` under `[project.scripts]`.

Usage:
    scout find -d <drug> [--out-dir DIR] [--no-write]
    scout investigate -d <drug> -i <indication> [--out-dir DIR] [--no-write]
    scout render -i <payload.json> [--out-dir DIR] [--no-write]
    scout graph (--run-id ID | --from-file <payload.json>) [--out-dir DIR]
"""

import asyncio
import logging
import os
import re
from datetime import date, datetime
from pathlib import Path

import click
from dotenv import load_dotenv

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
DEFAULT_OUT_DIR = PROJECT_ROOT / "snapshots"
TEST_REPORTS_DIR = PROJECT_ROOT / "test_reports"
GOLD_STANDARD_DIR = PROJECT_ROOT / "tests" / "regression" / "gold_standard"

# Default constants profile for CLI runs: production values, since the CLI writes into the shared production cache and
# must not populate it with test-profile data. Override per invocation with CONSTANTS_FILE (resolved from PROJECT_ROOT).
CONSTANTS_FILE = ".env.constants"


def _load_env() -> None:
    """Load .env files before importing modules that read settings at import time."""
    load_dotenv(PROJECT_ROOT / ".env")
    # Shell-level CONSTANTS_FILE wins over the module default so the CLI and regression test can share constants.
    constants_file = os.environ.get("CONSTANTS_FILE", CONSTANTS_FILE)
    constants_path = PROJECT_ROOT / constants_file
    load_dotenv(constants_path)
    # Also export so config.py's pydantic Settings picks up the same file.
    os.environ["CONSTANTS_FILE"] = str(constants_path)


async def _run_for_drug(
    drug: str, out_dir: Path, write: bool, date_before: date | None = None
) -> None:
    # Imports are deferred until after _load_env() runs in main(), because base_client.py calls get_settings() at import.
    from indication_scout.db.session import make_session_factory
    from indication_scout.helpers.drug_helpers import normalize_drug_name
    from indication_scout.observability import bind_log_context, reset_log_context
    from indication_scout.services.analysis_runner import run_analysis
    from indication_scout.services.cost_tracking import (
        CostTracker,
        bind_cost_tracker,
        format_cost_summary,
        reset_cost_tracker,
    )
    from indication_scout.services.progress import reset_emitter, set_emitter
    from indication_scout.services.run_repository import AnalysisRunRepository
    from indication_scout.tracing import setup_tracing, shutdown_tracing

    session_factory = make_session_factory()
    log_token = None
    cost_token = None
    cost_tracker: CostTracker | None = None
    setup_tracing()
    try:
        # Normalize at the entry point so filenames/logs match what run_analysis derives (normalize_drug_name is idempotent).
        drug = normalize_drug_name(drug)

        logger.info("Starting %s (date_before=%s)", drug, date_before)
        with session_factory() as db:
            repository = AnalysisRunRepository(db)
            run = repository.create_run(
                drug,
                "live",
                submission_source="cli",
                analysis_kind="find",
                disease_name=None,
                date_before=date_before,
            )
            run_id = run.run_id
            attempt = repository.start_attempt(
                run_id,
                worker_id=os.environ.get("RAILWAY_REPLICA_ID"),
                deployment_id=os.environ.get("RAILWAY_DEPLOYMENT_ID"),
                release=os.environ.get("RAILWAY_GIT_COMMIT_SHA"),
            )
            attempt_id = attempt.attempt_id
        log_token = bind_log_context(
            run_id=run_id,
            attempt_id=attempt_id,
            execution_mode="live",
            submission_source="cli",
        )
        logger.info("Created durable CLI run %s", run_id)
        cost_tracker = CostTracker()
        cost_token = bind_cost_tracker(cost_tracker)

        def persist_progress(phase: str, message: str) -> None:
            with session_factory() as db:
                AnalysisRunRepository(db).append_event(
                    run_id,
                    "analysis.progress",
                    "info",
                    attempt_id=attempt_id,
                    stage=phase,
                    attributes={"message": message},
                )

        token = set_emitter(persist_progress)
        try:
            output, report_md = await run_analysis(drug, date_before=date_before)
        except asyncio.CancelledError:
            with session_factory() as db:
                repository = AnalysisRunRepository(db)
                repository.record_attempt_cost(
                    run_id, attempt_id, cost_tracker.snapshot()
                )
                repository.cancel_attempt(run_id, attempt_id)
            raise
        except Exception as exc:
            with session_factory() as db:
                repository = AnalysisRunRepository(db)
                repository.record_attempt_cost(
                    run_id, attempt_id, cost_tracker.snapshot()
                )
                repository.fail_attempt(
                    run_id,
                    attempt_id,
                    error_code=type(exc).__name__,
                    error_message=f"{type(exc).__name__}: {exc}",
                    retryable=False,
                    integrity_failed=False,
                )
            raise
        else:
            with session_factory() as db:
                repository = AnalysisRunRepository(db)
                repository.record_attempt_cost(
                    run_id, attempt_id, cost_tracker.snapshot()
                )
                repository.complete_validated_attempt(run_id, attempt_id, output)
        finally:
            reset_emitter(token)

        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

        # Persist the SupervisorOutput payload so `scout render` can re-render the report without re-running the pipeline.
        # Holdout runs get a _holdout_<cutoff> filename tag and a populated date_before field.
        TEST_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        payload_tag = f"_holdout_{date_before.isoformat()}" if date_before else ""
        payload_path = TEST_REPORTS_DIR / f"{drug}{payload_tag}_{timestamp}.json"
        payload_path.write_text(output.model_dump_json(indent=2), encoding="utf-8")
        logger.info("Saved payload -> %s", payload_path)
        click.echo(f"Payload:   {payload_path}")

        if not write:
            click.echo(report_md)
            return

        write_dir = out_dir / "holdouts" if date_before else out_dir
        write_dir.mkdir(parents=True, exist_ok=True)
        cutoff_tag = f"_holdout_{date_before.isoformat()}" if date_before else ""
        md_path = write_dir / f"{drug}{cutoff_tag}_{timestamp}.md"
        if date_before is not None:
            banner = f"> **HOLDOUT** — date_before={date_before.isoformat()}\n\n"
            report_md = banner + report_md
        md_path.write_text(report_md, encoding="utf-8")
        logger.info("Finished %s -> %s", drug, md_path)
        click.echo(f"Report:    {md_path}")

    finally:
        if cost_tracker is not None:
            click.echo(format_cost_summary(cost_tracker.snapshot()))
        if cost_token is not None:
            reset_cost_tracker(cost_token)
        if log_token is not None:
            reset_log_context(log_token)
        session_factory.kw["bind"].dispose()
        shutdown_tracing()


async def _run_for_pair(
    drug: str,
    disease: str,
    out_dir: Path,
    write: bool,
    date_before: date | None = None,
) -> None:
    # Imports deferred until after _load_env() runs in main() (base_client.py reads settings at import time).
    from indication_scout.db.session import make_session_factory
    from indication_scout.helpers.drug_helpers import normalize_drug_name
    from indication_scout.observability import bind_log_context, reset_log_context
    from indication_scout.services.analysis_runner import run_pair_analysis
    from indication_scout.services.cost_tracking import (
        CostTracker,
        bind_cost_tracker,
        format_cost_summary,
        reset_cost_tracker,
    )
    from indication_scout.services.progress import reset_emitter, set_emitter
    from indication_scout.services.run_repository import AnalysisRunRepository
    from indication_scout.tracing import setup_tracing, shutdown_tracing

    session_factory = make_session_factory()
    log_token = None
    cost_token = None
    cost_tracker: CostTracker | None = None
    setup_tracing()
    try:
        drug = normalize_drug_name(drug)
        disease = disease.strip()
        logger.info(
            "Starting pair %s x %s (date_before=%s)", drug, disease, date_before
        )
        with session_factory() as db:
            repository = AnalysisRunRepository(db)
            run = repository.create_run(
                drug,
                "live",
                submission_source="cli",
                analysis_kind="investigate",
                disease_name=disease,
                date_before=date_before,
            )
            run_id = run.run_id
            attempt = repository.start_attempt(
                run_id,
                worker_id=os.environ.get("RAILWAY_REPLICA_ID"),
                deployment_id=os.environ.get("RAILWAY_DEPLOYMENT_ID"),
                release=os.environ.get("RAILWAY_GIT_COMMIT_SHA"),
            )
            attempt_id = attempt.attempt_id
        log_token = bind_log_context(
            run_id=run_id,
            attempt_id=attempt_id,
            execution_mode="live",
            submission_source="cli",
        )
        logger.info("Created durable CLI run %s", run_id)
        cost_tracker = CostTracker()
        cost_token = bind_cost_tracker(cost_tracker)

        def persist_progress(phase: str, message: str) -> None:
            with session_factory() as db:
                AnalysisRunRepository(db).append_event(
                    run_id,
                    "analysis.progress",
                    "info",
                    attempt_id=attempt_id,
                    stage=phase,
                    attributes={"message": message},
                )

        token = set_emitter(persist_progress)
        try:
            output, report_md = await run_pair_analysis(
                drug, disease, date_before=date_before
            )
        except asyncio.CancelledError:
            with session_factory() as db:
                repository = AnalysisRunRepository(db)
                repository.record_attempt_cost(
                    run_id, attempt_id, cost_tracker.snapshot()
                )
                repository.cancel_attempt(run_id, attempt_id)
            raise
        except Exception as exc:
            with session_factory() as db:
                repository = AnalysisRunRepository(db)
                repository.record_attempt_cost(
                    run_id, attempt_id, cost_tracker.snapshot()
                )
                repository.fail_attempt(
                    run_id,
                    attempt_id,
                    error_code=type(exc).__name__,
                    error_message=f"{type(exc).__name__}: {exc}",
                    retryable=False,
                    integrity_failed=False,
                )
            raise
        else:
            with session_factory() as db:
                repository = AnalysisRunRepository(db)
                repository.record_attempt_cost(
                    run_id, attempt_id, cost_tracker.snapshot()
                )
                repository.complete_validated_attempt(run_id, attempt_id, output)
        finally:
            reset_emitter(token)

        if not write:
            click.echo(report_md)
            return

        # Pair runs write under snapshots/with_disease/ (snapshots/holdouts/with_disease/ for holdouts), tagging the
        # filename and prepending a banner for holdouts.
        write_dir = (
            out_dir / "holdouts" / "with_disease"
            if date_before
            else out_dir / "with_disease"
        )
        write_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        disease_slug = disease.lower().replace(" ", "_")
        cutoff_tag = f"_holdout_{date_before.isoformat()}" if date_before else ""
        md_path = write_dir / f"{drug}_{disease_slug}{cutoff_tag}_{timestamp}.md"
        if date_before is not None:
            banner = f"> **HOLDOUT** — date_before={date_before.isoformat()}\n\n"
            report_md = banner + report_md
        md_path.write_text(report_md, encoding="utf-8")
        logger.info("Finished pair %s x %s -> %s", drug, disease, md_path)
        click.echo(f"Report:    {md_path}")
    finally:
        if cost_tracker is not None:
            click.echo(format_cost_summary(cost_tracker.snapshot()))
        if cost_token is not None:
            reset_cost_tracker(cost_token)
        if log_token is not None:
            reset_log_context(log_token)
        session_factory.kw["bind"].dispose()
        shutdown_tracing()


@click.group()
@click.option("-v", "--verbose", is_flag=True, help="Enable debug logging.")
def cli(verbose: bool) -> None:
    """IndicationScout — agentic drug repurposing."""
    from indication_scout.config import get_settings
    from indication_scout.observability import configure_logging

    configure_logging(logging.DEBUG if verbose else get_settings().log_level)


@cli.command()
@click.option(
    "-d",
    "--drug",
    required=True,
    help="Drug name to run the supervisor pipeline on.",
)
@click.option(
    "--out-dir",
    type=click.Path(file_okay=False, path_type=Path),
    default=DEFAULT_OUT_DIR,
    show_default=True,
    help="Directory to write the report into.",
)
@click.option(
    "--no-write",
    is_flag=True,
    help="Print the markdown report to stdout instead of writing to disk.",
)
@click.option(
    "--date-before",
    "date_before",
    type=click.DateTime(formats=["%Y-%m-%d"]),
    default=None,
    help=(
        "Temporal cutoff (YYYY-MM-DD). PubMed and ClinicalTrials.gov queries are restricted to "
        "records dated strictly before this date. Mechanism (OpenTargets) data has no date "
        "filter and is always current."
    ),
)
def find(
    drug: str, out_dir: Path, no_write: bool, date_before: datetime | None
) -> None:
    """Run the supervisor pipeline on DRUG and produce a repurposing report."""
    if "ANTHROPIC_API_KEY" not in os.environ:
        raise click.ClickException(
            "ANTHROPIC_API_KEY is not set. Add it to your .env or environment."
        )
    cutoff = date_before.date() if date_before is not None else None
    asyncio.run(_run_for_drug(drug, out_dir, write=not no_write, date_before=cutoff))


@cli.command()
@click.option(
    "-d",
    "--drug",
    required=True,
    help="Drug name to investigate.",
)
@click.option(
    "-i",
    "--indication",
    "disease",
    required=True,
    help="Disease/indication to investigate for the drug.",
)
@click.option(
    "--out-dir",
    type=click.Path(file_okay=False, path_type=Path),
    default=DEFAULT_OUT_DIR,
    show_default=True,
    help="Directory to write the report into.",
)
@click.option(
    "--no-write",
    is_flag=True,
    help="Print the markdown report to stdout instead of writing to disk.",
)
@click.option(
    "--date-before",
    "date_before",
    type=click.DateTime(formats=["%Y-%m-%d"]),
    default=None,
    help=(
        "Temporal cutoff (YYYY-MM-DD). PubMed and ClinicalTrials.gov queries are restricted to "
        "records dated strictly before this date; FDA approvals use the pre-cutoff table. "
        "Mechanism (OpenTargets) data has no date filter and is always current."
    ),
)
def investigate(
    drug: str,
    disease: str,
    out_dir: Path,
    no_write: bool,
    date_before: datetime | None,
) -> None:
    """Run the pipeline on a fixed DRUG + INDICATION pair (no candidate discovery).

    Skips competitor/mechanism-based disease surfacing and ranking: investigates the given pair
    directly (mechanism MoA + literature + clinical trials) and renders the same report as `find`.
    CLI-only.
    """
    if "ANTHROPIC_API_KEY" not in os.environ:
        raise click.ClickException(
            "ANTHROPIC_API_KEY is not set. Add it to your .env or environment."
        )
    cutoff = date_before.date() if date_before is not None else None
    asyncio.run(
        _run_for_pair(drug, disease, out_dir, write=not no_write, date_before=cutoff)
    )


@cli.command()
@click.option(
    "-i",
    "--input",
    "input_path",
    required=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Path to a SupervisorOutput JSON payload saved by `scout find`.",
)
@click.option(
    "--out-dir",
    type=click.Path(file_okay=False, path_type=Path),
    default=TEST_REPORTS_DIR,
    show_default=True,
    help="Directory to write the rendered markdown report into.",
)
@click.option(
    "--no-write",
    is_flag=True,
    help="Print the markdown report to stdout instead of writing to disk.",
)
def render(input_path: Path, out_dir: Path, no_write: bool) -> None:
    """Re-render a markdown report from a saved SupervisorOutput JSON payload."""
    from indication_scout.agents.supervisor.supervisor_output import SupervisorOutput
    from indication_scout.report.format_report import format_report

    output = SupervisorOutput.model_validate_json(
        input_path.read_text(encoding="utf-8")
    )
    report_md = format_report(output)

    if no_write:
        click.echo(report_md)
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    md_path = out_dir / f"{input_path.stem}.md"
    md_path.write_text(report_md, encoding="utf-8")
    logger.info("Rendered %s -> %s", input_path, md_path)
    click.echo(f"Report:    {md_path}")


@cli.command()
@click.option(
    "--run-id",
    default=None,
    help="ID of a saved run in the analysis_runs table.",
)
@click.option(
    "--from-file",
    "from_file",
    default=None,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Path to a SupervisorOutput JSON payload saved by `scout find`.",
)
@click.option(
    "--out-dir",
    type=click.Path(file_okay=False, path_type=Path),
    default=DEFAULT_OUT_DIR,
    show_default=True,
    help="Directory to write <drug>_graph.json, .md and .html into.",
)
def graph(run_id: str | None, from_file: Path | None, out_dir: Path) -> None:
    """Write the mechanism graph saved with a run as JSON, markdown, and an HTML drawing. Makes no network calls."""
    import json

    from indication_scout.agents.supervisor.supervisor_output import SupervisorOutput
    from indication_scout.graph.render import (
        graph_to_html,
        graph_to_json,
        graph_to_markdown,
    )

    if (run_id is None) == (from_file is None):
        raise click.UsageError("Pass exactly one of --run-id or --from-file.")

    if from_file is not None:
        output = SupervisorOutput.model_validate_json(
            from_file.read_text(encoding="utf-8")
        )
        source = str(from_file)
    else:
        assert run_id is not None
        from indication_scout.db.session import make_session_factory
        from indication_scout.services.run_repository import AnalysisRunRepository

        session_factory = make_session_factory()
        try:
            with session_factory() as db:
                run = AnalysisRunRepository(db).get_run(run_id)
                if run is None:
                    raise click.ClickException(f"No run with id {run_id}.")
                if run.result is None:
                    raise click.ClickException(f"Run {run_id} has no saved result.")
                output = SupervisorOutput.model_validate(run.result)
        finally:
            session_factory.kw["bind"].dispose()
        source = f"run {run_id}"

    if output.mechanism_graph is None:
        if output.date_before is not None:
            raise click.ClickException(
                f"{source} is a temporal holdout dated {output.date_before}. Mechanism graphs are unavailable because "
                "Open Targets does not provide historical snapshots."
            )
        raise click.ClickException(
            f"{source} has no mechanism graph. It was saved before graphs existed, had no mechanism block, or the "
            "graph build failed; rerun the drug to get one."
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    stem = output.drug_name.replace(" ", "_")
    json_path = out_dir / f"{stem}_graph.json"
    md_path = out_dir / f"{stem}_graph.md"
    html_path = out_dir / f"{stem}_graph.html"
    json_path.write_text(
        json.dumps(graph_to_json(output.mechanism_graph), indent=2), encoding="utf-8"
    )
    md_path.write_text(graph_to_markdown(output.mechanism_graph), encoding="utf-8")
    html_path.write_text(graph_to_html(output.mechanism_graph), encoding="utf-8")
    logger.info("Wrote mechanism graph for %s -> %s, %s", source, json_path, md_path)
    click.echo(f"Graph:     {json_path}")
    click.echo(f"Explainer: {md_path}")
    click.echo(f"Drawing:   {html_path}")


def _run_snapshots(directory: Path, drug: str) -> list[Path]:
    """Plain `<drug>_<YYYY-MM-DD_HH-MM-SS>.json` run payloads in `directory`, oldest first.

    Holdout and ALIASUNION payloads are excluded. The timestamp format sorts lexicographically in chronological order.
    """
    pattern = re.compile(
        rf"^{re.escape(drug)}_\d{{4}}-\d{{2}}-\d{{2}}_\d{{2}}-\d{{2}}-\d{{2}}\.json$"
    )
    return sorted(p for p in directory.glob(f"{drug}_*.json") if pattern.match(p.name))


@cli.command("diff-report")
@click.argument("drug")
@click.option(
    "--golden",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Golden snapshot. Defaults to the single tests/regression/gold_standard/<drug>_<timestamp>.json.",
)
@click.option(
    "--current",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Current run payload. Defaults to the latest test_reports/<drug>_<timestamp>.json.",
)
def diff_report(drug: str, golden: Path | None, current: Path | None) -> None:
    """Diff a drug's golden SupervisorOutput snapshot against a run payload and print the result.

    Both files must be JSON produced by serializing a SupervisorOutput (`model_dump_json`). The diff uses the same checks
    as the regression test. Error-level differences fail the comparison.
    """
    from indication_scout.agents.supervisor.supervisor_output import SupervisorOutput
    from indication_scout.helpers.drug_helpers import normalize_drug_name
    from indication_scout.regression.harness import (
        compare_reports,
        has_errors,
        render_diffs,
    )

    drug = normalize_drug_name(drug)

    if golden is None:
        gold_matches = _run_snapshots(GOLD_STANDARD_DIR, drug)
        if len(gold_matches) != 1:
            raise click.ClickException(
                f"expected exactly one {GOLD_STANDARD_DIR}/{drug}_<timestamp>.json, "
                f"found {[p.name for p in gold_matches]}; pass --golden"
            )
        golden = gold_matches[0]

    if current is None:
        run_matches = _run_snapshots(TEST_REPORTS_DIR, drug)
        if not run_matches:
            raise click.ClickException(
                f"no run payload {TEST_REPORTS_DIR}/{drug}_<timestamp>.json; pass --current"
            )
        current = run_matches[-1]

    click.echo(f"Golden:  {golden}")
    click.echo(f"Current: {current}")

    g = SupervisorOutput.model_validate_json(golden.read_text())
    c = SupervisorOutput.model_validate_json(current.read_text())
    diffs = compare_reports(g, c)
    failed = has_errors(diffs)
    click.echo(render_diffs(diffs))
    click.echo("FAILED" if failed else "PASSED")
    if failed:
        raise click.exceptions.Exit(code=1)


def main() -> None:
    """Console-script entry point referenced by `pyproject.toml`."""
    _load_env()
    cli()


if __name__ == "__main__":
    main()

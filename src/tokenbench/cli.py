"""TokenBench's local baseline command-line interface."""

import asyncio
import sqlite3
import sys
from contextlib import closing
from decimal import Decimal, InvalidOperation
from importlib.metadata import version
from importlib.resources import files
from pathlib import Path
from typing import Annotated

import typer
from pydantic import ValidationError

from tokenbench.budget import BudgetLimits, ExperimentBudget
from tokenbench.compare import compare_runs, load_report
from tokenbench.config import ConfigurationError, load_suite
from tokenbench.experiment import load_experiment, run_experiment, verify_replay_target
from tokenbench.runner import run_baseline
from tokenbench.targets.load import check_budget, load_target

app = typer.Typer(
    help="Initialize and run local TokenBench baselines and policy experiments.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_show_locals=False,
)


@app.command()
def init(
    path: Annotated[Path, typer.Option(help="Directory for the bundled toy RAG suite.")],
) -> None:
    """Copy the offline suites, fixtures, and example policy experiments."""
    assets = files("tokenbench.demo")
    filenames = (
        "suite.yaml",
        "cases.jsonl",
        "prices.json",
        "experiment.yaml",
        "screening.yaml",
        "screening-suite.yaml",
        "screening-cases.jsonl",
        "quality-screening.yaml",
        "search.yaml",
    )
    try:
        path.mkdir(parents=True, exist_ok=True)
        if any((path / name).exists() or (path / name).is_symlink() for name in filenames):
            raise FileExistsError(f"Demo files already exist in {path}")
        for name in filenames:
            content = assets.joinpath(name).read_bytes()
            with (path / name).open("xb") as destination:
                destination.write(content)
    except OSError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(1) from exc
    typer.echo(f"Initialized toy RAG suite at {path / 'suite.yaml'}")


@app.command()
def doctor() -> None:
    """Check the Python and SQLite environment without network access."""
    try:
        with closing(sqlite3.connect(":memory:")) as connection:
            connection.execute("CREATE TABLE healthcheck (id INTEGER PRIMARY KEY)")
            connection.execute("INSERT INTO healthcheck VALUES (1)")
    except sqlite3.Error as exc:
        typer.echo(f"Error: SQLite check failed ({exc})", err=True)
        raise typer.Exit(1) from exc
    typer.echo(f"TokenBench {version('tokenbench')}")
    typer.echo(f"Python {sys.version.split()[0]} and SQLite {sqlite3.sqlite_version} OK")


@app.command()
def baseline(
    suite: Annotated[Path, typer.Option(help="Path to a v1 YAML suite.")],
    out: Annotated[
        Path | None, typer.Option(help="New or empty directory for the ledger and reports.")
    ] = None,
    dry_run: Annotated[
        bool, typer.Option(help="Validate suite, fixtures, and target without running trials.")
    ] = False,
    budget_usd: Annotated[
        str | None, typer.Option(help="Maximum USD reserved or spent during the baseline.")
    ] = None,
    resume: Annotated[bool, typer.Option(help="Resume the existing output checkpoint.")] = False,
) -> None:
    """Run an unmodified target and write a SQLite ledger and JSON/HTML summaries."""
    if out is None and not dry_run:
        raise typer.BadParameter("--out is required unless --dry-run is set")
    if resume and dry_run:
        raise typer.BadParameter("--resume and --dry-run cannot be combined")
    try:
        loaded = load_suite(suite)
        check_budget(loaded.spec.target, capped=budget_usd is not None)
        target = load_target(loaded.spec.target, loaded.cases)
        budget = None
        if budget_usd is not None:
            try:
                limits = BudgetLimits.model_validate({"max_usd": budget_usd})
            except ValidationError as exc:
                raise typer.BadParameter(
                    "use a nonnegative decimal amount", param_hint="--budget-usd"
                ) from exc
            budget = ExperimentBudget(limits)
        if dry_run:
            typer.echo(f"Valid suite {loaded.spec.suite_id!r}: {len(loaded.cases)} cases")
            return
        assert out is not None
        summary = asyncio.run(run_baseline(loaded, target, out, budget, resume=resume))
    except (ConfigurationError, OSError, sqlite3.Error) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(1) from exc
    totals = summary.totals
    typer.echo(
        f"{totals.successful_trials}/{totals.trials} trials passed ({totals.attempts} attempts)"
    )
    if summary.stop_reason is not None:
        typer.echo(f"Partial baseline: {summary.stop_reason}")
    typer.echo(f"Results written to {out}")


@app.command()
def run(
    experiment: Annotated[Path, typer.Option(help="Path to a v1 experiment YAML file.")],
    out: Annotated[
        Path | None, typer.Option(help="Output directory. Defaults to runs/<experiment-id>.")
    ] = None,
    dry_run: Annotated[
        bool, typer.Option(help="Validate the suite, target, and policies without running trials.")
    ] = False,
    resume: Annotated[bool, typer.Option(help="Resume the existing output checkpoint.")] = False,
    budget_usd: Annotated[
        str | None, typer.Option(help="Raise the experiment USD cap when resuming.")
    ] = None,
) -> None:
    """Compare, screen, or search policy configurations against a baseline."""
    if resume and dry_run:
        raise typer.BadParameter("--resume and --dry-run cannot be combined")
    if budget_usd is not None and not resume:
        raise typer.BadParameter("--budget-usd on an experiment requires --resume")
    override = nonnegative(budget_usd, "--budget-usd") if budget_usd is not None else None
    try:
        loaded = load_experiment(experiment)
        validation_cases = (
            loaded.validation_suite.cases if loaded.validation_suite is not None else []
        )
        target = load_target(loaded.suite.spec.target, (*loaded.suite.cases, *validation_cases))
        if dry_run:
            verify_replay_target(loaded, target)
            count = (
                len(loaded.configurations)
                if loaded.spec.search is None
                else loaded.spec.search.space_size
            )
            typer.echo(f"Valid experiment {loaded.spec.experiment_id!r}: {count} candidates")
            if loaded.spec.screening is not None:
                skipped = sum(pair.incompatibility is not None for pair in loaded.pairs)
                typer.echo(
                    f"Screening on dev: {len(loaded.suite.cases)} cases, {skipped} incompatible pairs"
                )
            if loaded.validation_suite is not None:
                typer.echo(f"Independent validation: {len(loaded.validation_suite.cases)} cases")
            return
        output = out if out is not None else Path("runs") / loaded.spec.experiment_id
        summary = asyncio.run(
            run_experiment(loaded, target, output, resume=resume, budget_usd=override)
        )
    except (ConfigurationError, OSError, sqlite3.Error) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(1) from exc
    for candidate in summary.candidates:
        typer.echo(
            f"{candidate.name}: {candidate.totals.successful_trials}/{candidate.totals.trials} "
            f"trials passed, {len(candidate.regressed_trials)} regressions ({candidate.status})"
        )
    if summary.validation is not None:
        typer.echo(
            f"Validation: {len(summary.validation.confirmed)}/{len(summary.validation.selected)} finalists confirmed"
        )
        for name, path in summary.validation.replay_configs.items():
            typer.echo(f"Replay for {name}: {output / path}")
    if summary.stop_reason is not None:
        typer.echo(f"Partial experiment: {summary.stop_reason}")
    typer.echo(f"Comparison written to {output}")


def nonnegative(value: str, option: str) -> Decimal:
    try:
        number = Decimal(value)
        if number.is_finite() and number >= 0:
            return number
    except InvalidOperation:
        pass
    raise typer.BadParameter("use a finite nonnegative decimal", param_hint=option)


@app.command()
def compare(
    baseline: Annotated[Path, typer.Argument(help="Baseline suite summary.json.")],
    candidate: Annotated[Path, typer.Argument(help="Candidate suite summary.json.")],
    out: Annotated[
        Path | None, typer.Option(help="Write the JSON gate result to this file.")
    ] = None,
    max_success_drop: Annotated[
        str, typer.Option(help="Allowed success-rate drop as a fraction.")
    ] = "0",
    max_cost_per_success_increase_usd: Annotated[
        str | None, typer.Option(help="Allowed USD increase per successful task.")
    ] = None,
    critical_task: Annotated[
        list[str] | None, typer.Option(help="Fail on a regression for this task ID.")
    ] = None,
) -> None:
    """Gate a candidate revision using two saved reports."""
    drop = nonnegative(max_success_drop, "--max-success-drop")
    if drop > 1:
        raise typer.BadParameter("use a fraction between 0 and 1", param_hint="--max-success-drop")
    cost = (
        nonnegative(max_cost_per_success_increase_usd, "--max-cost-per-success-increase-usd")
        if max_cost_per_success_increase_usd is not None
        else None
    )
    try:
        result = compare_runs(
            load_report(baseline), load_report(candidate), drop, cost, set(critical_task or ())
        )
        if out is not None:
            if out.resolve() in {baseline.resolve(), candidate.resolve()}:
                raise ConfigurationError("Comparison output must differ from the input reports")
            out.write_text(result.model_dump_json(indent=2) + "\n", encoding="utf-8")
    except (ConfigurationError, OSError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(2) from exc
    typer.echo(
        f"{result.paired_trials} paired trials, {result.baseline_successes} -> "
        f"{result.candidate_successes} successes"
    )
    if result.cost_per_success_delta_usd is not None:
        typer.echo(f"Cost per success change (USD): {result.cost_per_success_delta_usd:+}")
    for regression in result.regressions:
        typer.echo(f"Regression: {regression.task_id} (repetition {regression.repetition})")
    if not result.passed:
        typer.echo(f"Comparison failed: {', '.join(result.reasons)}", err=True)
        raise typer.Exit(1)

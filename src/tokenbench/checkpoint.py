"""Own a run directory and recover spend from its suite ledgers."""

import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from decimal import Decimal
from pathlib import Path

from pydantic import BaseModel, ValidationError

from tokenbench.budget import BudgetLimits, ExperimentBudget
from tokenbench.config import ConfigurationError
from tokenbench.pricing import UsageRecord


class RunState(BaseModel):
    fingerprint: str
    limits: BudgetLimits | None


def create_output(output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError(f"Output directory must be empty: {output}")


@contextmanager
def run_directory(
    output: Path, fingerprint: str, budget: ExperimentBudget | None, *, resume: bool
) -> Iterator[None]:
    if not resume:
        create_output(output)
    state_path = output / "run-state.json"
    if resume and not state_path.is_file():
        raise ConfigurationError(f"No resumable checkpoint in {output}")
    state = RunState(fingerprint=fingerprint, limits=budget.limits if budget else None)
    with closing(sqlite3.connect(output / ".run-lock.sqlite3", timeout=0)) as lock:
        try:
            lock.execute("BEGIN IMMEDIATE")
        except sqlite3.OperationalError as exc:
            raise ConfigurationError(f"Run directory already in use: {output}") from exc
        if not resume and state_path.exists():
            raise FileExistsError(f"Output directory must be empty: {output}")
        if resume:
            try:
                saved = RunState.model_validate_json(state_path.read_bytes())
            except ValidationError as exc:
                raise ConfigurationError(f"Invalid checkpoint in {output}") from exc
            if saved.fingerprint != state.fingerprint:
                raise ConfigurationError("The saved run uses a different configuration or target")
            check_limits(saved.limits, state.limits)
            if budget is not None:
                restore_spend(output, budget)
                if budget.stop_reason == "cost_bound_exceeded":
                    raise ConfigurationError(
                        "A previous model call exceeded its declared cost bound"
                    )
        temporary = state_path.with_suffix(".json.tmp")
        temporary.write_text(state.model_dump_json() + "\n", encoding="utf-8")
        temporary.replace(state_path)
        yield


def check_limits(previous: BudgetLimits | None, current: BudgetLimits | None) -> None:
    if previous == current:
        return
    if (
        previous is None
        or current is None
        or previous.max_usd is None
        or current.max_usd is None
        or current.max_usd < previous.max_usd
        or current.model_copy(update={"max_usd": previous.max_usd}) != previous
    ):
        raise ConfigurationError("Resume requires the original budget limits or a higher USD cap")


def restore_spend(output: Path, budget: ExperimentBudget) -> None:
    ledgers = sorted((*output.rglob("baseline.sqlite3"), *output.rglob("candidate.sqlite3")))
    for path in ledgers:
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as connection:
            if (
                connection.execute(
                    "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'model_calls'"
                ).fetchone()
                is None
            ):
                continue
            for bound, cost, source in connection.execute(
                "SELECT cost_upper_bound_usd, cost_usd, cost_source FROM model_calls ORDER BY id"
            ):
                reservation = Decimal(bound) if bound is not None else None
                if budget.limits.max_usd is not None and reservation is None:
                    raise ConfigurationError("A previous model call has no saved cost bound")
                if reservation is not None:
                    budget.reserved_cost += reservation
                budget.settle(
                    reservation,
                    UsageRecord(cost_usd=cost, cost_source=source, usage_source="unknown"),
                )

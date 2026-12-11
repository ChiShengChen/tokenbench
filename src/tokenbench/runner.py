"""Run target trials with scoped policy hooks and exact grading."""

import asyncio
from contextlib import closing
from copy import deepcopy
from functools import partial
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from time import perf_counter_ns

from pydantic import JsonValue

from tokenbench.budget import BudgetStopped, ExperimentBudget, StopReason
from tokenbench.checkpoint import create_output, run_directory
from tokenbench.config import ConfigurationError, LoadedSuite
from tokenbench.policies.compiler import CompiledPolicies
from tokenbench.policies.deterministic import PolicyError
from tokenbench.policies.runtime import PolicySession
from tokenbench.pricing import ModelPrice
from tokenbench.report import BaselineSummary, PolicyManifest, RunManifest, summarize, write_reports
from tokenbench.storage import Ledger
from tokenbench.targets.base import PermanentTargetError, TargetAdapter
from tokenbench.tasks import TaskCase
from tokenbench.trace import TraceSink


async def run_baseline(
    suite: LoadedSuite,
    target: TargetAdapter,
    output: Path,
    budget: ExperimentBudget | None = None,
    *,
    resume: bool = False,
) -> BaselineSummary:
    compiled = CompiledPolicies()
    manifest = suite_manifest(suite, target, compiled)
    fingerprint = sha256(manifest.model_dump_json().encode()).hexdigest()
    with run_directory(output, fingerprint, budget, resume=resume):
        return await run_suite(
            suite, target, output, compiled, budget, resume=resume, prepared=True
        )


def suite_manifest(
    suite: LoadedSuite, target: TargetAdapter, compiled: CompiledPolicies
) -> RunManifest:
    spec = suite.spec
    fingerprints = dict(suite.fingerprints)
    source_hash = target.source_hash()
    if source_hash is not None:
        fingerprints["target_module"] = source_hash
    kinds = {task.grader_spec.kind for task in suite.cases}
    return RunManifest(
        tokenbench_version=version("tokenbench"),
        suite_id=spec.suite_id,
        execution=spec.execution,
        target=spec.target,
        split=spec.split,
        case_count=len(suite.cases),
        repetitions=spec.repetitions,
        max_retries=spec.max_retries,
        grader="mixed-v1"
        if len(kinds) > 1
        else "field-checks-v1"
        if "fields" in kinds
        else "exact-json-v1",
        price_snapshot_id=suite.prices.snapshot_id if suite.prices is not None else None,
        fingerprints=fingerprints,
        policies=tuple(
            PolicyManifest(
                id=policy.id,
                hook=policy.hook,
                config_sha256=sha256(policy.model_dump_json().encode()).hexdigest(),
            )
            for policy in compiled.policies
        ),
    )


async def run_suite(
    suite: LoadedSuite,
    target: TargetAdapter,
    output: Path,
    compiled: CompiledPolicies,
    budget: ExperimentBudget | None = None,
    *,
    resume: bool = False,
    prepared: bool = False,
) -> BaselineSummary:
    spec = suite.spec
    manifest = suite_manifest(suite, target, compiled)
    prices = (
        {(price.provider, price.model): price for price in suite.prices.prices}
        if suite.prices
        else {}
    )

    database = "candidate.sqlite3" if compiled.policies else "baseline.sqlite3"
    database_path = output / database
    if not prepared and not (resume and database_path.is_file()):
        create_output(output)
    try:
        ledger = Ledger(database_path, manifest.model_dump_json(), resume=resume)
    except ValueError as exc:
        raise ConfigurationError(f"{output}: {exc}") from exc
    with closing(ledger):
        stopped: StopReason | None = None
        history = {
            (row["task_id"], row["repetition"]): row
            for row in ledger.connection.execute(
                """SELECT task_id, repetition, MAX(attempt) AS last_attempt,
                          SUM(status = 'error') AS errors,
                          MAX(status IN ('passed', 'failed')) AS graded
                   FROM attempts GROUP BY task_id, repetition"""
            )
        }
        try:
            for task in suite.cases:
                for repetition in range(1, spec.repetitions + 1):
                    prior = history.get((task.task_id, repetition))
                    if prior is not None and (
                        prior["graded"] or prior["errors"] > spec.max_retries
                    ):
                        continue
                    await run_trial(
                        suite,
                        target,
                        compiled,
                        ledger,
                        task,
                        repetition,
                        prices,
                        budget,
                        next_attempt=prior["last_attempt"] + 1 if prior is not None else 1,
                        errors=prior["errors"] if prior is not None else 0,
                    )
        except BudgetStopped as exc:
            stopped = exc.reason
        ledger.finish_run(stopped)
        summary = summarize(ledger, manifest, stopped)
        write_reports(output, summary)
    return summary


async def run_trial(
    suite: LoadedSuite,
    target: TargetAdapter,
    compiled: CompiledPolicies,
    ledger: Ledger,
    task: TaskCase,
    repetition: int,
    prices: dict[tuple[str, str], ModelPrice],
    budget: ExperimentBudget | None,
    *,
    next_attempt: int,
    errors: int,
) -> None:
    for attempt in range(next_attempt, next_attempt + suite.spec.max_retries + 1 - errors):
        if budget is not None:
            budget.remaining_seconds()
        attempt_id = ledger.start_attempt(task.task_id, repetition, attempt)
        policies = (
            PolicySession(compiled, partial(ledger.record_policy, attempt_id))
            if compiled.policies
            else None
        )
        trace = TraceSink(ledger, attempt_id, suite.spec.target, prices, policies, budget)
        started = perf_counter_ns()
        try:
            answer = await evaluate(target, deepcopy(task.input), trace, budget)
            if policies is not None:
                policies.check()
            failures = task.grader_spec.failures(answer)
        except BudgetStopped as exc:
            ledger.finish_attempt(attempt_id, "interrupted", started, exc.reason)
            raise
        except (PolicyError, PermanentTargetError) as exc:
            ledger.finish_attempt(attempt_id, "failed", started, type(exc).__name__)
            return
        except Exception as exc:
            ledger.finish_attempt(attempt_id, "error", started, type(exc).__name__)
        except BaseException as exc:
            ledger.finish_attempt(attempt_id, "interrupted", started, type(exc).__name__)
            raise
        else:
            ledger.finish_attempt(
                attempt_id, "failed" if failures else "passed", started, grade_failures=failures
            )
            return


async def evaluate(
    target: TargetAdapter,
    task_input: dict[str, JsonValue],
    trace: TraceSink,
    budget: ExperimentBudget | None,
) -> JsonValue:
    if budget is None:
        return await target.run(task_input, trace)
    timer = asyncio.timeout(budget.remaining_seconds())
    try:
        async with timer:
            output = await target.run(task_input, trace, budget)
    except TimeoutError:
        if timer.expired():
            budget.stop("max_seconds")
        budget.remaining_seconds()
        raise
    except Exception:
        budget.remaining_seconds()
        raise
    budget.remaining_seconds()
    return output

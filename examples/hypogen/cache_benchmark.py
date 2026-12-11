"""Run paired cold and warm requests on a budgeted live Hypogen suite."""

import argparse
import asyncio
import json
import sqlite3
from collections import Counter
from contextlib import closing
from decimal import Decimal
from pathlib import Path
from secrets import token_hex
from statistics import median
from typing import Literal

import yaml
from pydantic import BaseModel

from tokenbench.budget import BudgetLimits, ExperimentBudget
from tokenbench.config import ConfigurationError, PythonTargetSpec, load_suite
from tokenbench.report import BaselineSummary, CallSummary, html_document, table, write_artifacts
from tokenbench.runner import run_baseline
from tokenbench.targets.load import check_budget, load_target
from tokenbench.tasks import TaskCase

from .prepare_live import positive_decimal

PairStatus = Literal[
    "confirmed_hit",
    "no_warm_hit",
    "cold_hit",
    "usage_unreported",
    "different_requests",
    "incomplete",
]


class Arm(BaseModel):
    passed: bool | None = None
    call: CallSummary | None = None
    latency_ms: float | None = None


class Pair(BaseModel):
    number: int
    status: PairStatus
    cold: Arm
    warm: Arm


class ArmTotals(BaseModel):
    completed: int
    successful: int
    cache_ratio: float | None
    usd_per_success: Decimal | None
    cost_sources: list[str]


class CacheReport(BaseModel):
    provider: str
    model: str
    stop_reason: str | None
    committed_usd: Decimal
    pair_statuses: dict[str, int]
    cold: ArmTotals
    warm: ArmTotals
    confirmed_paired_median_latency_delta_ms: float | None
    pairs: list[Pair]


def arm_totals(arms: list[Arm]) -> ArmTotals:
    successful = sum(arm.passed is True for arm in arms)
    calls = [arm.call for arm in arms if arm.call is not None]
    cached = [call.cached_input_tokens for call in calls if call.cached_input_tokens is not None]
    inputs = [call.input_tokens for call in calls if call.input_tokens is not None]
    costs = [call.cost_usd for call in calls if call.cost_usd is not None]
    cost_sources = sorted({call.cost_source for call in calls})
    return ArmTotals(
        completed=sum(arm.passed is not None for arm in arms),
        successful=successful,
        cache_ratio=(
            sum(cached) / sum(inputs)
            if len(cached) == len(inputs) == len(arms) and sum(inputs)
            else None
        ),
        usd_per_success=(
            sum(costs, Decimal(0)) / successful if len(costs) == len(arms) and successful else None
        ),
        cost_sources=cost_sources,
    )


def classify_pair(cold: Arm, warm: Arm) -> PairStatus:
    before, after = cold.call, warm.call
    if (
        before is None
        or after is None
        or before.status != "completed"
        or after.status != "completed"
    ):
        return "incomplete"
    if not before.request_sha256 or before.request_sha256 != after.request_sha256:
        return "different_requests"
    if before.cached_input_tokens is None or after.cached_input_tokens is None:
        return "usage_unreported"
    if before.cached_input_tokens:
        return "cold_hit"
    return "confirmed_hit" if after.cached_input_tokens else "no_warm_hit"


def make_report(
    run: BaselineSummary, database: Path, pair_count: int, committed_usd: Decimal
) -> CacheReport:
    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as ledger:
        timings = dict(ledger.execute("SELECT id, duration_ms FROM model_calls"))
    arms = {}
    for attempt in run.attempts:
        call = attempt.model_calls[0] if len(attempt.model_calls) == 1 else None
        arms[attempt.task_id] = Arm(
            passed=attempt.passed,
            call=call,
            latency_ms=timings.get(call.id) if call is not None else None,
        )
    pairs = []
    for number in range(1, pair_count + 1):
        cold = arms.get(f"pair-{number:03}-cold", Arm())
        warm = arms.get(f"pair-{number:03}-warm", Arm())
        pairs.append(Pair(number=number, status=classify_pair(cold, warm), cold=cold, warm=warm))
    latency_deltas = [
        pair.warm.latency_ms - pair.cold.latency_ms
        for pair in pairs
        if pair.status == "confirmed_hit"
        and pair.cold.latency_ms is not None
        and pair.warm.latency_ms is not None
    ]
    return CacheReport(
        provider=run.manifest.target.provider,
        model=run.manifest.target.model,
        stop_reason=run.stop_reason,
        committed_usd=committed_usd,
        pair_statuses=dict(Counter(pair.status for pair in pairs)),
        cold=arm_totals([pair.cold for pair in pairs]),
        warm=arm_totals([pair.warm for pair in pairs]),
        confirmed_paired_median_latency_delta_ms=median(latency_deltas) if latency_deltas else None,
        pairs=pairs,
    )


def cache_cases(pair_count: int) -> list[TaskCase]:
    cases = []
    for number in range(1, pair_count + 1):
        namespace = token_hex(16)
        for arm in ("cold", "warm"):
            cases.append(
                TaskCase.model_validate(
                    {
                        "task_id": f"pair-{number:03}-{arm}",
                        "task_type": "hypogen_prefix_cache",
                        "input": {
                            "operation": "evidence-state",
                            "fixture": "yield-window",
                            "appendix_rows": 32,
                            "inspect_refs": ["yield-release:metric"],
                            "cache_namespace": namespace,
                        },
                        "grader_spec": {
                            "kind": "fields",
                            "checks": [
                                {"path": ["present", "yield-release:metric"], "expected": True}
                            ],
                        },
                    }
                )
            )
    return cases


def run_cache_benchmark(
    suite_path: Path, output: Path, pair_count: int, usd: Decimal, *, dry_run: bool = False
) -> CacheReport | None:
    original = load_suite(suite_path).spec
    spec = original.target
    if not isinstance(spec, PythonTargetSpec) or (
        spec.entrypoint != "examples.hypogen.hypogen_target:run_live"
    ):
        raise ConfigurationError("Use the Hypogen live-suite.yaml from prepare_live")
    spec = spec.model_copy(update={"entrypoint": "examples.hypogen.hypogen_target:run_cache"})
    check_budget(spec, capped=True)
    budget = ExperimentBudget(BudgetLimits(max_usd=usd))
    cases = cache_cases(pair_count)
    target = load_target(spec, cases)
    if dry_run:
        return None
    suite = original.model_copy(
        update={
            "suite_id": "hypogen-prefix-cache",
            "target": spec,
            "cases": Path("cache-cases.jsonl"),
            "price_snapshot": (
                (suite_path.parent / original.price_snapshot).resolve()
                if original.price_snapshot is not None
                else None
            ),
            "split": None,
            "repetitions": 1,
            "max_retries": 0,
        }
    )
    output.mkdir(parents=True)
    (output / "cache-cases.jsonl").write_text(
        "".join(case.model_dump_json() + "\n" for case in cases), encoding="utf-8"
    )
    generated_suite = output / "cache-suite.yaml"
    generated_suite.write_text(yaml.safe_dump(suite.model_dump(mode="json")), encoding="utf-8")
    run_dir = output / "run"
    result = asyncio.run(run_baseline(load_suite(generated_suite), target, run_dir, budget))
    report = make_report(result, run_dir / "baseline.sqlite3", pair_count, budget.committed_cost)
    metrics = table(
        ("Arm", "Graded", "Successful", "Cached fraction", "USD per success", "Cost sources"),
        [
            (
                name,
                arm.completed,
                arm.successful,
                arm.cache_ratio,
                arm.usd_per_success,
                ", ".join(arm.cost_sources),
            )
            for name, arm in (("Cold", report.cold), ("Warm", report.warm))
        ],
    )
    pairs = table(
        ("Pair", "Status", "Cold latency (ms)", "Warm latency (ms)"),
        [
            (pair.number, pair.status, pair.cold.latency_ms, pair.warm.latency_ms)
            for pair in report.pairs
        ],
    )
    summary = table(
        ("Metric", "Value"),
        [
            ("Provider and model", f"{report.provider} / {report.model}"),
            ("Committed USD", report.committed_usd),
            ("Stop reason", report.stop_reason),
            ("Confirmed pairs", report.pair_statuses.get("confirmed_hit", 0)),
            ("Median paired latency change (ms)", report.confirmed_paired_median_latency_delta_ms),
        ],
    )
    write_artifacts(
        output,
        "cache-comparison",
        report,
        html_document("Hypogen prompt cache", summary + metrics + pairs),
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--budget-usd", required=True, type=positive_decimal)
    parser.add_argument("--pairs", type=int, default=3)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.pairs < 1:
        parser.error("--pairs must be positive")
    try:
        report = run_cache_benchmark(
            args.suite, args.out, args.pairs, args.budget_usd, dry_run=args.dry_run
        )
    except (ConfigurationError, OSError, sqlite3.Error) as exc:
        parser.error(str(exc))
    if report is not None:
        print(json.dumps(report.pair_statuses, sort_keys=True))
        print(f"Cache report written to {args.out / 'cache-comparison.json'}")
    else:
        print(f"Valid Hypogen cache configuration for {args.pairs} pairs")


if __name__ == "__main__":
    main()

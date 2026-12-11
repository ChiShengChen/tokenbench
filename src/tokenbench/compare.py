"""Compare two saved suite reports without running their targets."""

from decimal import Decimal
from pathlib import Path

from pydantic import BaseModel, ValidationError

from tokenbench.config import ConfigurationError
from tokenbench.report import BaselineSummary, final_outcomes
from tokenbench.tasks import GradeFailure


class Regression(BaseModel):
    task_id: str
    repetition: int
    grade_failures: list[GradeFailure]


class RunComparison(BaseModel):
    passed: bool
    reasons: list[str]
    paired_trials: int
    baseline_successes: int
    candidate_successes: int
    success_rate_delta: Decimal | None
    regressions: list[Regression]
    token_delta: int | None
    baseline_cost_per_success_usd: Decimal | None
    candidate_cost_per_success_usd: Decimal | None
    cost_per_success_delta_usd: Decimal | None


def load_report(path: Path) -> BaselineSummary:
    try:
        return BaselineSummary.model_validate_json(path.read_bytes())
    except ValidationError as exc:
        raise ConfigurationError(f"{path} must be a TokenBench suite summary.json") from exc


def cost_per_success(report: BaselineSummary) -> Decimal | None:
    cost = report.totals.total_cost_usd
    successes = report.totals.successful_trials
    return cost / successes if cost is not None and successes else None


def compare_runs(
    baseline: BaselineSummary,
    candidate: BaselineSummary,
    max_drop: Decimal,
    max_cost_increase: Decimal | None,
    critical_tasks: set[str],
) -> RunComparison:
    left, right = baseline.manifest, candidate.manifest
    if not left.fingerprints.get("cases") or (
        left.fingerprints["cases"],
        left.split,
        left.repetitions,
        left.case_count,
    ) != (right.fingerprints.get("cases"), right.split, right.repetitions, right.case_count):
        raise ConfigurationError("Reports must use the same task dataset, split, and repetitions")

    before = final_outcomes(baseline.attempts, left.max_retries)
    after = final_outcomes(candidate.attempts, right.max_retries)
    for report, outcomes in ((baseline, before), (candidate, after)):
        if (report.totals.trials, report.totals.successful_trials) != (
            len(outcomes),
            sum(outcomes.values()),
        ):
            raise ConfigurationError("A report's trial totals disagree with its attempt ledger")
    missing = critical_tasks - {task_id for task_id, _ in before.keys() | after.keys()}
    if missing and baseline.stop_reason is None and candidate.stop_reason is None:
        raise ConfigurationError(
            f"Critical tasks missing from the reports: {', '.join(sorted(missing))}"
        )
    pairs = before.keys() & after.keys()
    last_attempts = {(a.task_id, a.repetition): a for a in candidate.attempts}
    regressions = [
        Regression(
            task_id=key[0], repetition=key[1], grade_failures=last_attempts[key].grade_failures
        )
        for key in sorted(pairs)
        if before[key] and not after[key]
    ]
    reasons = []
    complete = (
        baseline.stop_reason is None
        and candidate.stop_reason is None
        and len(pairs) == len(before) == len(after) == left.case_count * left.repetitions
        and bool(pairs)
    )
    if not complete:
        reasons.append("incomplete_comparison")
    before_passed = sum(before[key] for key in pairs)
    after_passed = sum(after[key] for key in pairs)
    delta = Decimal(after_passed - before_passed) / len(pairs) if complete else None
    if delta is not None and delta < -max_drop:
        reasons.append("success_rate_drop")
    if any(regression.task_id in critical_tasks for regression in regressions):
        reasons.append("critical_regression")

    before_cost, after_cost = cost_per_success(baseline), cost_per_success(candidate)
    cost_delta = (
        after_cost - before_cost
        if complete and before_cost is not None and after_cost is not None
        else None
    )
    if max_cost_increase is not None:
        if cost_delta is None:
            reasons.append("cost_per_success_unavailable")
        elif cost_delta > max_cost_increase:
            reasons.append("cost_per_success_increase")
    before_tokens, after_tokens = baseline.totals.total_tokens, candidate.totals.total_tokens
    return RunComparison(
        passed=not reasons,
        reasons=reasons,
        paired_trials=len(pairs),
        baseline_successes=before_passed,
        candidate_successes=after_passed,
        success_rate_delta=delta,
        regressions=regressions,
        token_delta=(
            after_tokens - before_tokens
            if complete and before_tokens is not None and after_tokens is not None
            else None
        ),
        baseline_cost_per_success_usd=before_cost,
        candidate_cost_per_success_usd=after_cost,
        cost_per_success_delta_usd=cost_delta,
    )

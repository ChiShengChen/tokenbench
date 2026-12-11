"""Render deterministic baseline summaries from the committed ledger."""

import json
from collections import Counter, defaultdict
from collections.abc import Sequence
from decimal import Decimal
from html import escape
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from tokenbench.budget import StopReason
from tokenbench.config import ExecutionMode, TargetSpec
from tokenbench.policies.models import HookName, PolicyAudit
from tokenbench.pricing import UsageRecord
from tokenbench.storage import GRADE_FAILURES, AttemptStatus, CallStatus, Ledger
from tokenbench.tasks import GradeFailure, Split


class PolicyManifest(BaseModel):
    id: str
    hook: HookName
    version: Literal[1] = 1
    config_sha256: str


class RunManifest(BaseModel):
    schema_version: Literal[1] = 1
    tokenbench_version: str
    suite_id: str
    execution: ExecutionMode
    target: TargetSpec
    split: Split | None
    case_count: int
    repetitions: int
    max_retries: int
    grader: Literal["exact-json-v1", "field-checks-v1", "mixed-v1"] = "exact-json-v1"
    price_snapshot_id: str | None
    fingerprints: dict[str, str]
    policies: tuple[PolicyManifest, ...] = ()


class CallSummary(UsageRecord):
    id: int
    provider: str
    model: str
    status: CallStatus
    error_type: str | None
    cost_upper_bound_usd: Decimal | None = None
    request_sha256: str | None = None


class AttemptSummary(BaseModel):
    task_id: str
    repetition: int
    attempt: int
    status: AttemptStatus
    passed: bool | None
    error_type: str | None
    model_calls: list[CallSummary]
    policy_events: list[PolicyAudit]
    grade_failures: list[GradeFailure] = Field(default_factory=list)

    @property
    def untraced(self) -> bool:
        return not self.model_calls and not (
            self.status == "interrupted" and self.error_type in ("max_usd", "missing_cost_bound")
        )


class Totals(BaseModel):
    trials: int
    successful_trials: int
    success_rate: float | None
    attempts: int
    retries: int
    attempt_errors: int
    untraced_attempts: int
    model_calls: int
    usage_sources: dict[str, int]
    cost_sources: dict[str, int]
    calls_with_missing_token_counts: int
    known_input_tokens: int
    known_output_tokens: int
    known_cached_input_tokens: int | None = None
    calls_with_cache_counts: int = 0
    known_reasoning_tokens: int | None = None
    calls_with_reasoning_counts: int = 0
    total_tokens: int | None
    known_cost_usd: Decimal | None
    total_cost_usd: Decimal | None


class BaselineSummary(BaseModel):
    manifest: RunManifest
    totals: Totals
    attempts: list[AttemptSummary]
    stop_reason: StopReason | None = None
    p95_latency_ms: float | None = Field(default=None, exclude=True)


def final_outcomes(
    attempts: Sequence[AttemptSummary], max_retries: int
) -> dict[tuple[str, int], bool]:
    final = {(attempt.task_id, attempt.repetition): attempt for attempt in attempts}
    errors = Counter(
        (attempt.task_id, attempt.repetition) for attempt in attempts if attempt.status == "error"
    )
    return {
        key: attempt.passed is True
        for key, attempt in final.items()
        if attempt.status != "interrupted"
        and (attempt.status != "error" or errors[key] > max_retries)
    }


def summarize(
    ledger: Ledger,
    manifest: RunManifest,
    stop_reason: StopReason | None = None,
) -> BaselineSummary:
    calls_by_attempt: dict[int, list[CallSummary]] = defaultdict(list)
    calls: list[CallSummary] = []
    for row in ledger.connection.execute("SELECT * FROM model_calls ORDER BY id"):
        data = dict(row)
        attempt_id = data.pop("attempt_id")
        del data["started_at"], data["duration_ms"]
        call = CallSummary.model_validate(data)
        calls_by_attempt[attempt_id].append(call)
        calls.append(call)

    events_by_attempt: dict[int, list[PolicyAudit]] = defaultdict(list)
    for row in ledger.connection.execute(
        "SELECT attempt_id, audit_json FROM policy_events ORDER BY id"
    ):
        events_by_attempt[row["attempt_id"]].append(
            PolicyAudit.model_validate_json(row["audit_json"])
        )

    attempts = [
        AttemptSummary.model_validate(
            {
                **dict(row),
                "model_calls": calls_by_attempt[row["id"]],
                "policy_events": events_by_attempt[row["id"]],
                "grade_failures": GRADE_FAILURES.validate_json(row["grade_failures_json"]),
            }
        )
        for row in ledger.connection.execute("SELECT * FROM attempts ORDER BY id")
    ]
    outcomes = final_outcomes(attempts, manifest.max_retries)
    successful = sum(outcomes.values())
    missing_counts = sum(call.input_tokens is None or call.output_tokens is None for call in calls)
    input_tokens = sum(call.input_tokens or 0 for call in calls)
    output_tokens = sum(call.output_tokens or 0 for call in calls)
    cached_tokens = [
        call.cached_input_tokens for call in calls if call.cached_input_tokens is not None
    ]
    reasoning_tokens = [
        call.reasoning_tokens for call in calls if call.reasoning_tokens is not None
    ]
    untraced = sum(attempt.untraced for attempt in attempts)
    costs = [call.cost_usd for call in calls if call.cost_usd is not None]
    known_cost = sum(costs, Decimal(0)) if costs else None
    totals = Totals(
        trials=len(outcomes),
        successful_trials=successful,
        success_rate=successful / len(outcomes) if outcomes else None,
        attempts=len(attempts),
        retries=sum(attempt.attempt > 1 for attempt in attempts),
        attempt_errors=sum(attempt.status == "error" for attempt in attempts),
        untraced_attempts=untraced,
        model_calls=len(calls),
        usage_sources=dict(Counter(call.usage_source for call in calls)),
        cost_sources=dict(Counter(call.cost_source for call in calls)),
        calls_with_missing_token_counts=missing_counts,
        known_input_tokens=input_tokens,
        known_output_tokens=output_tokens,
        known_cached_input_tokens=sum(cached_tokens) if cached_tokens else None,
        calls_with_cache_counts=len(cached_tokens),
        known_reasoning_tokens=sum(reasoning_tokens) if reasoning_tokens else None,
        calls_with_reasoning_counts=len(reasoning_tokens),
        total_tokens=input_tokens + output_tokens
        if calls and not (missing_counts or untraced)
        else None,
        known_cost_usd=known_cost,
        total_cost_usd=known_cost if not untraced and len(costs) == len(calls) else None,
    )
    latencies = (
        sorted(
            float(row["elapsed_ms"])
            for row in ledger.connection.execute(
                "SELECT SUM(duration_ms) AS elapsed_ms FROM attempts GROUP BY task_id, repetition"
            )
            if row["elapsed_ms"] is not None
        )
        if stop_reason is None
        and ledger.connection.execute(
            "SELECT 1 FROM attempts WHERE duration_ms IS NULL LIMIT 1"
        ).fetchone()
        is None
        else []
    )
    p95 = latencies[(len(latencies) * 95 + 99) // 100 - 1] if latencies else None
    return BaselineSummary(
        manifest=manifest,
        totals=totals,
        attempts=attempts,
        stop_reason=stop_reason,
        p95_latency_ms=p95,
    )


def table(
    headers: tuple[str, ...],
    rows: Sequence[tuple[object, ...]],
    *,
    row_ids: Sequence[str] | None = None,
) -> str:
    head = "".join(f'<th scope="col">{escape(header)}</th>' for header in headers)
    body = "\n".join(
        (f'<tr id="{escape(row_ids[index], quote=True)}">' if row_ids is not None else "<tr>")
        + "".join(f"<td>{escape(str(cell))}</td>" for cell in row)
        + "</tr>"
        for index, row in enumerate(rows)
    )
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def render_html(summary: BaselineSummary) -> str:
    manifest = summary.manifest
    totals = summary.totals
    target = manifest.target
    metadata = table(
        ("Setting", "Value"),
        [
            ("Execution", manifest.execution),
            ("Target", target.entrypoint if target.adapter == "python" else target.base_url),
            ("Model", f"{manifest.target.provider}/{manifest.target.model}"),
            ("Grader", manifest.grader),
            ("Price snapshot", manifest.price_snapshot_id or "None"),
            ("Split", manifest.split or "All"),
            ("Cases", manifest.case_count),
            ("Repetitions", manifest.repetitions),
        ],
    )
    metrics = table(
        ("Metric", "Value"),
        [
            ("Successful trials", f"{totals.successful_trials}/{totals.trials}"),
            (
                "Success rate",
                f"{totals.success_rate:.1%}" if totals.success_rate is not None else "Unknown",
            ),
            (
                "Run status",
                f"Partial ({summary.stop_reason})" if summary.stop_reason else "Complete",
            ),
            ("Attempts", totals.attempts),
            ("Retries", totals.retries),
            ("Attempt errors", totals.attempt_errors),
            ("Attempts without model traces", totals.untraced_attempts),
            ("Instrumented model calls", totals.model_calls),
            (
                "Usage sources",
                ", ".join(f"{key} ({value})" for key, value in sorted(totals.usage_sources.items()))
                or "None",
            ),
            (
                "Cost sources",
                ", ".join(f"{key} ({value})" for key, value in sorted(totals.cost_sources.items()))
                or "None",
            ),
            ("Calls with missing token counts", totals.calls_with_missing_token_counts),
            ("Known input tokens", totals.known_input_tokens),
            ("Known output tokens", totals.known_output_tokens),
            (
                "Cached input tokens (included in input)",
                totals.known_cached_input_tokens
                if totals.known_cached_input_tokens is not None
                else "Unknown",
            ),
            (
                "Reasoning tokens (included in output)",
                totals.known_reasoning_tokens
                if totals.known_reasoning_tokens is not None
                else "Unknown",
            ),
            ("Total tokens", totals.total_tokens if totals.total_tokens is not None else "Unknown"),
            (
                "Known cost (USD)",
                totals.known_cost_usd if totals.known_cost_usd is not None else "Unknown",
            ),
            (
                "Total cost (USD)",
                totals.total_cost_usd if totals.total_cost_usd is not None else "Unknown",
            ),
        ],
    )
    attempts = table(
        ("Task", "Repetition", "Attempt", "Status", "Error type", "Model calls", "Grade failures"),
        [
            (
                a.task_id,
                a.repetition,
                a.attempt,
                a.status,
                a.error_type or "",
                len(a.model_calls),
                "; ".join(
                    f"{json.dumps(failure.path)} {failure.reason}" for failure in a.grade_failures
                ),
            )
            for a in summary.attempts
        ],
    )
    events = [
        (
            attempt.task_id,
            attempt.repetition,
            attempt.attempt,
            event.policy_id,
            event.status,
            event.before_tokens,
            event.after_tokens,
            ", ".join(event.segments_modified),
            event.reason or "",
        )
        for attempt in summary.attempts
        for event in attempt.policy_events
    ]
    audits = ""
    if events:
        audits = "<h2>Policy audit</h2>" + table(
            (
                "Task",
                "Repetition",
                "Attempt",
                "Policy",
                "Status",
                "Before (est.)",
                "After (est.)",
                "Updated or removed segments",
                "Reason",
            ),
            events,
        )
    label = "candidate" if manifest.policies else "baseline"
    return html_document(
        f"{manifest.suite_id} {label}",
        f"""{metadata}
<h2>Results</h2>
{metrics}
<h2>Attempts</h2>
{attempts}
{audits}""",
    )


def html_document(title: str, body: str, *, styles: str = "") -> str:
    return f"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(title)}</title>
<style>
body {{ font: 1rem system-ui, sans-serif; max-width: 68rem; padding: 1rem; margin: auto; }}
table {{ border-collapse: collapse; margin-bottom: 1rem; width: 100%; text-align: left; }}
th, td {{ padding: .5rem; border-bottom: 1px solid #bbb; overflow-wrap: anywhere; }}
tr:target {{ outline: 2px solid #2674a6; scroll-margin-block-start: 1rem; }}
{styles}
</style>
<main>
<h1>{escape(title)}</h1>
{body}
</main>
</html>
"""


def write_reports(output: Path, summary: BaselineSummary) -> None:
    write_artifacts(output, "summary", summary, render_html(summary))


def write_artifacts(output: Path, stem: str, data: BaseModel, html: str) -> None:
    files = {
        f"{stem}.json": json.dumps(data.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
        f"{stem}.html": html,
    }
    for name, content in files.items():
        temporary = output / f".{name}.tmp"
        temporary.write_text(content, encoding="utf-8", newline="\n")
        temporary.replace(output / name)

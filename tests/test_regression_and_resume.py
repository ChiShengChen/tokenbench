import asyncio
import json
import sqlite3
import sys
from contextlib import closing
from decimal import Decimal
from pathlib import Path
from types import ModuleType

import pytest
import yaml
from pydantic import JsonValue
from typer.testing import CliRunner

from tokenbench.cli import app
from tokenbench.pricing import ProviderUsage
from tokenbench.trace import TraceSink


def suite_with_target(tmp_path: Path, module: ModuleType, check: dict[str, object]) -> Path:
    cases = tmp_path / "cases.jsonl"
    cases.write_text(
        "".join(
            json.dumps(
                {
                    "task_id": name,
                    "task_type": "research",
                    "input": {"name": name},
                    "grader_spec": check,
                }
            )
            + "\n"
            for name in ("answer", "citations", "cutoff")
        )
    )
    suite = tmp_path / "suite.yaml"
    suite.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "suite_id": "research",
                "cases": cases.name,
                "target": {
                    "adapter": "python",
                    "entrypoint": f"{module.__name__}:run",
                    "provider": "local",
                    "model": "fixture",
                    "budgeted_model_calls": True,
                },
            }
        )
    )
    return suite


def test_compare_reports_gates_per_success_and_persists_field_reasons(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    breaking = False

    def run(data: dict[str, JsonValue], trace: TraceSink) -> JsonValue:
        with trace.model_call() as call:
            call.report_usage(
                ProviderUsage(input_tokens=20, output_tokens=2, cost_usd=Decimal("0.01"))
            )
        result: dict[str, JsonValue] = {
            "number": "0.048",
            "currency": "TWD",
            "refs": ["evidence:1"],
            "observed_at": "2025-01-21T01:00:00Z",
        }
        if breaking and data["name"] == "citations":
            result["refs"] = []
            result["observed_at"] = "2025-01-21T01:00:01Z"
            result.pop("currency")
        return result

    module = ModuleType("field_target")
    module.__dict__["run"] = run
    monkeypatch.setitem(sys.modules, module.__name__, module)
    suite = suite_with_target(
        tmp_path,
        module,
        {
            "kind": "fields",
            "checks": [
                {
                    "path": ["number"],
                    "kind": "decimal_close",
                    "expected": 0.05,
                    "tolerance": "0.003",
                },
                {"path": ["currency"], "expected": "TWD"},
                {"path": ["refs"], "kind": "contains", "expected": "evidence:1"},
                {
                    "path": ["observed_at"],
                    "kind": "timestamp_lte",
                    "expected": "2025-01-21T09:00:00+08:00",
                },
            ],
        },
    )
    cli = CliRunner()
    reports = []
    for name in ("base", "head"):
        work = tmp_path / name
        result = cli.invoke(app, ["baseline", "--suite", str(suite), "--out", str(work)])
        assert result.exit_code == 0, result.output
        reports.append(str(work / "summary.json"))
        breaking = True
    output = tmp_path / "gate.json"
    result = cli.invoke(
        app,
        [
            "compare",
            *reports,
            "--critical-task",
            "citations",
            "--max-cost-per-success-increase-usd",
            "0",
            "--out",
            str(output),
        ],
    )
    assert result.exit_code == 1
    check = json.loads(output.read_text())
    assert check["reasons"] == [
        "success_rate_drop",
        "critical_regression",
        "cost_per_success_increase",
    ]
    assert Decimal(check["cost_per_success_delta_usd"]) == Decimal("0.005")
    assert check["regressions"] == [
        {
            "task_id": "citations",
            "repetition": 1,
            "grade_failures": [
                {"path": ["currency"], "reason": "missing_field"},
                {"path": ["refs"], "reason": "missing_item"},
                {"path": ["observed_at"], "reason": "after_cutoff"},
            ],
        }
    ]


def test_resume_keeps_completed_trials_and_unknown_call_reservations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    called = []
    interrupt = True

    def run(data: dict[str, JsonValue], trace: TraceSink) -> JsonValue:
        with trace.model_call(max_cost_usd=Decimal("0.03")) as call:
            called.append(data["name"])
            if data["name"] == "citations" and interrupt:
                raise asyncio.CancelledError
            call.report_usage(
                ProviderUsage(input_tokens=1, output_tokens=1, cost_usd=Decimal("0.01"))
            )
        return True

    module = ModuleType("resume_target")
    module.__dict__["run"] = run
    monkeypatch.setitem(sys.modules, module.__name__, module)
    suite = suite_with_target(tmp_path, module, {"kind": "exact", "expected": True})
    output = tmp_path / "output"
    command = ["baseline", "--suite", str(suite), "--out", str(output), "--budget-usd"]
    cli = CliRunner()
    with pytest.raises(asyncio.CancelledError):
        cli.invoke(app, [*command, "0.06"])
    with closing(sqlite3.connect(output / "baseline.sqlite3")) as ledger:
        ledger.execute("UPDATE attempts SET status = 'running' WHERE task_id = 'citations'")
        ledger.execute("UPDATE model_calls SET status = 'running' WHERE attempt_id = 2")
        ledger.commit()
    interrupt = False
    same_cap = cli.invoke(app, [*command, "0.06", "--resume"])
    assert same_cap.exit_code == 0 and "Partial baseline: max_usd" in same_cap.output
    assert called == ["answer", "citations"]
    added_cap = cli.invoke(app, [*command, "0.08", "--resume"])
    assert added_cap.exit_code == 0 and "3/3 trials passed" in added_cap.output
    assert called == ["answer", "citations", "citations", "cutoff"]
    result = json.loads((output / "summary.json").read_text())
    assert result["totals"]["total_cost_usd"] is None
    assert Decimal(result["totals"]["known_cost_usd"]) == Decimal("0.03")
    with closing(sqlite3.connect(output / "baseline.sqlite3")) as ledger:
        assert ledger.execute(
            "SELECT attempt, status FROM attempts WHERE task_id = 'citations' ORDER BY attempt"
        ).fetchall() == [(1, "interrupted"), (2, "interrupted"), (3, "passed")]
    assert cli.invoke(app, [*command, "0.07", "--resume"]).exit_code == 1
    (tmp_path / "cases.jsonl").write_text((tmp_path / "cases.jsonl").read_text() + "\n")
    assert cli.invoke(app, [*command, "0.08", "--resume"]).exit_code == 1


def test_resume_experiment_reuses_baseline_and_completed_candidate_trials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = []

    def run(data: dict[str, JsonValue], trace: TraceSink) -> JsonValue:
        with trace.model_call(max_cost_usd=Decimal("0.03")) as call:
            calls.append(data["name"])
            call.report_usage(
                ProviderUsage(input_tokens=1, output_tokens=1, cost_usd=Decimal("0.01"))
            )
        return True

    module = ModuleType("experiment_resume_target")
    module.__dict__["run"] = run
    monkeypatch.setitem(sys.modules, module.__name__, module)
    suite = suite_with_target(tmp_path, module, {"kind": "exact", "expected": True})
    experiment = tmp_path / "experiment.yaml"
    experiment.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "experiment_id": "resume",
                "suite": suite.name,
                "budget": {"max_usd": "0.06"},
                "candidates": [{"name": "same", "policies": []}],
            }
        )
    )
    output = tmp_path / "experiment"
    args = ["run", "--experiment", str(experiment), "--out", str(output)]
    cli = CliRunner()
    partial = cli.invoke(app, args)
    assert partial.exit_code == 0 and "Partial experiment: max_usd" in partial.output
    assert calls == ["answer", "citations", "cutoff", "answer"]
    resumed = cli.invoke(app, [*args, "--resume", "--budget-usd", "0.08"])
    assert resumed.exit_code == 0 and "same: 3/3 trials passed" in resumed.output
    assert calls == ["answer", "citations", "cutoff", "answer", "citations", "cutoff"]
    result = json.loads((output / "comparison.json").read_text())
    assert result["status"] == "complete"
    assert Decimal(result["budget"]["known_cost_usd"]) == Decimal("0.06")
    assert Decimal(result["budget"]["committed_cost_upper_bound_usd"]) == Decimal("0.06")
    assert result["candidates"][0]["total_cost_delta_usd"] == "0.00"

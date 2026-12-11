"""Append attempts and instrumented model calls to a local SQLite ledger."""

import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter_ns
from typing import Literal, TypeAlias

from pydantic import TypeAdapter

from tokenbench.policies.models import PolicyAudit
from tokenbench.pricing import UsageRecord
from tokenbench.tasks import GradeFailure

AttemptStatus: TypeAlias = Literal["passed", "failed", "error", "interrupted"]
CallStatus: TypeAlias = Literal["completed", "error", "interrupted"]
GRADE_FAILURES = TypeAdapter(list[GradeFailure])

_SCHEMA = """
CREATE TABLE run_manifest (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    manifest_json TEXT NOT NULL,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    stop_reason TEXT
);
CREATE TABLE attempts (
    id INTEGER PRIMARY KEY,
    task_id TEXT NOT NULL,
    repetition INTEGER NOT NULL,
    attempt INTEGER NOT NULL,
    status TEXT NOT NULL DEFAULT 'running',
    passed INTEGER,
    error_type TEXT,
    grade_failures_json TEXT NOT NULL DEFAULT '[]',
    started_at TEXT NOT NULL,
    duration_ms REAL,
    UNIQUE(task_id, repetition, attempt)
);
CREATE TABLE model_calls (
    id INTEGER PRIMARY KEY,
    attempt_id INTEGER NOT NULL REFERENCES attempts(id),
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'running',
    error_type TEXT,
    request_sha256 TEXT,
    input_tokens INTEGER,
    output_tokens INTEGER,
    cached_input_tokens INTEGER,
    reasoning_tokens INTEGER,
    usage_source TEXT NOT NULL DEFAULT 'unknown',
    cost_usd TEXT,
    cost_upper_bound_usd TEXT,
    cost_source TEXT NOT NULL DEFAULT 'unknown',
    started_at TEXT NOT NULL,
    duration_ms REAL
);
CREATE INDEX model_calls_attempt_id ON model_calls(attempt_id);
CREATE TABLE policy_events (
    id INTEGER PRIMARY KEY,
    attempt_id INTEGER NOT NULL REFERENCES attempts(id),
    policy_id TEXT NOT NULL,
    hook TEXT NOT NULL,
    status TEXT NOT NULL,
    before_tokens INTEGER,
    after_tokens INTEGER,
    reason TEXT,
    runtime_ms REAL NOT NULL,
    audit_json TEXT NOT NULL
);
CREATE INDEX policy_events_attempt_id ON policy_events(attempt_id);
"""


def now() -> str:
    return datetime.now(UTC).isoformat()


def elapsed_ms(started: int) -> float:
    return (perf_counter_ns() - started) / 1_000_000


class Ledger:
    def __init__(self, path: Path, manifest_json: str, *, resume: bool = False) -> None:
        existing = resume and path.is_file()
        if not existing:
            path.touch(exist_ok=False)
        self.connection = sqlite3.connect(path, isolation_level=None)
        self.connection.row_factory = sqlite3.Row
        try:
            self.connection.execute("PRAGMA foreign_keys = ON")
            if (
                existing
                and self.connection.execute(
                    "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'run_manifest'"
                ).fetchone()
            ):
                self.reopen(manifest_json)
            else:
                self.connection.executescript("BEGIN IMMEDIATE;\n" + _SCHEMA)
                self.connection.execute(
                    "INSERT INTO run_manifest (id, manifest_json, started_at) VALUES (1, ?, ?)",
                    (manifest_json, now()),
                )
                self.connection.commit()
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        self.connection.close()

    def reopen(self, manifest_json: str) -> None:
        manifest = self.connection.execute(
            "SELECT manifest_json FROM run_manifest WHERE id = 1"
        ).fetchone()
        if manifest is None or manifest["manifest_json"] != manifest_json:
            raise ValueError("The saved run manifest does not match the current configuration")
        if "grade_failures_json" not in {
            row["name"] for row in self.connection.execute("PRAGMA table_info(attempts)")
        }:
            self.connection.execute(
                "ALTER TABLE attempts ADD COLUMN grade_failures_json TEXT NOT NULL DEFAULT '[]'"
            )
        if "request_sha256" not in {
            row["name"] for row in self.connection.execute("PRAGMA table_info(model_calls)")
        }:
            self.connection.execute("ALTER TABLE model_calls ADD COLUMN request_sha256 TEXT")
        for table in ("model_calls", "attempts"):
            self.connection.execute(
                f"UPDATE {table} SET status = 'interrupted', error_type = 'ProcessInterrupted' "
                "WHERE status = 'running'"
            )

    def start_attempt(self, task_id: str, repetition: int, attempt: int) -> int:
        cursor = self.connection.execute(
            "INSERT INTO attempts (task_id, repetition, attempt, started_at) VALUES (?, ?, ?, ?)",
            (task_id, repetition, attempt, now()),
        )
        assert cursor.lastrowid is not None
        return cursor.lastrowid

    def finish_attempt(
        self,
        attempt_id: int,
        status: AttemptStatus,
        started: int,
        error_type: str | None = None,
        grade_failures: list[GradeFailure] | None = None,
    ) -> None:
        passed = status == "passed" if status in ("passed", "failed") else None
        self.connection.execute(
            """UPDATE attempts SET status = ?, passed = ?, error_type = ?, duration_ms = ?,
               grade_failures_json = ? WHERE id = ?""",
            (
                status,
                passed,
                error_type,
                elapsed_ms(started),
                GRADE_FAILURES.dump_json(grade_failures or []).decode(),
                attempt_id,
            ),
        )

    def start_call(
        self,
        attempt_id: int,
        provider: str,
        model: str,
        bound: str | None = None,
        request_sha256: str | None = None,
    ) -> int:
        cursor = self.connection.execute(
            """INSERT INTO model_calls
               (attempt_id, provider, model, started_at, cost_upper_bound_usd, request_sha256)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (attempt_id, provider, model, now(), bound, request_sha256),
        )
        assert cursor.lastrowid is not None
        return cursor.lastrowid

    def finish_call(
        self,
        call_id: int,
        status: CallStatus,
        started: int,
        usage: UsageRecord,
        error_type: str | None,
    ) -> None:
        self.connection.execute(
            """UPDATE model_calls SET status = :status, error_type = :error_type,
               duration_ms = :duration_ms, usage_source = :usage_source, cost_source = :cost_source,
               input_tokens = :input_tokens, output_tokens = :output_tokens,
               cached_input_tokens = :cached_input_tokens, reasoning_tokens = :reasoning_tokens,
               cost_usd = :cost_usd WHERE id = :call_id""",
            {
                **usage.model_dump(mode="json"),
                "call_id": call_id,
                "status": status,
                "duration_ms": elapsed_ms(started),
                "error_type": error_type,
            },
        )

    def finish_run(self, stop_reason: str | None = None) -> None:
        if stop_reason is not None:
            for table in ("model_calls", "attempts"):
                self.connection.execute(
                    f"UPDATE {table} SET status = 'interrupted', error_type = ? WHERE status = 'running'",
                    (stop_reason,),
                )
        self.connection.execute(
            "UPDATE run_manifest SET finished_at = ?, stop_reason = ? WHERE id = 1",
            (now(), stop_reason),
        )

    def record_policy(self, attempt_id: int, audit: PolicyAudit, started: int) -> None:
        self.connection.execute(
            """INSERT INTO policy_events (attempt_id, policy_id, hook, status, before_tokens,
               after_tokens, reason, runtime_ms, audit_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                attempt_id,
                audit.policy_id,
                audit.hook,
                audit.status,
                audit.before_tokens,
                audit.after_tokens,
                audit.reason,
                elapsed_ms(started),
                audit.model_dump_json(),
            ),
        )

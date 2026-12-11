"""Benchmark Hypogen's ranked adapter with a fixture or a configured model."""

import json
import os
import re
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from unittest.mock import patch

import httpx
from pydantic import AnyHttpUrl, BaseModel, ConfigDict, JsonValue, PositiveInt, ValidationError

from tokenbench.config import ConfigurationError, PythonTargetSpec
from tokenbench.pricing import NonNegativeUSD
from tokenbench.targets.base import PermanentTargetError
from tokenbench.targets.openai_compatible import read_completion
from tokenbench.tasks import canonical_json
from tokenbench.trace import TraceSink

from .evidence import evidence_owner, evidence_rows, optimize_evidence, verify_cutoff

MODEL = "hypogen-metered-mock"
MOCK_BASE = "http://127.0.0.1/v1"
TOKEN_UNITS = re.compile(r"[A-Za-z0-9]+|[^\s]")
FIXTURES = ("fixtures/shutdown.json", "examples/asml-q3.json")


class LiveOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    base_url: AnyHttpUrl
    max_call_usd: NonNegativeUSD
    max_completion_tokens: PositiveInt


def live_options(spec: PythonTargetSpec) -> LiveOptions:
    try:
        options = LiveOptions.model_validate(spec.options)
    except ValidationError as exc:
        raise ConfigurationError("Set base_url, max_call_usd and max_completion_tokens") from exc
    url = options.base_url
    if url.scheme != "https" or any(
        part is not None for part in (url.username, url.password, url.query, url.fragment)
    ):
        raise ConfigurationError("Use an HTTPS base_url without credentials, query or fragment")
    if options.max_call_usd <= 0:
        raise ConfigurationError("Use a positive per-call USD bound")
    if not os.getenv("RESEARCH_LLM_API_KEY"):
        raise ConfigurationError("Set RESEARCH_LLM_API_KEY for the live Hypogen target")
    return options


def hypogen_fingerprint() -> str:
    import research_app

    root = Path(research_app.__file__).resolve().parent
    digest = sha256()
    for path in sorted((*root.rglob("*.py"), *(root / item for item in FIXTURES))):
        digest.update(path.relative_to(root).as_posix().encode() + b"\0")
        digest.update(sha256(path.read_bytes()).digest())
    source = Path(__file__).with_name("evidence.py")
    digest.update(sha256(source.read_bytes()).digest())
    return digest.hexdigest()


def live_preflight(spec: PythonTargetSpec) -> str:
    live_options(spec)
    return hypogen_fingerprint()


def fixture_preflight(_spec: PythonTargetSpec) -> str:
    return hypogen_fingerprint()


class MeteredHTTP:
    """Replace the Hypogen adapter's HTTPX binding for a single generation."""

    def __init__(self, client: httpx.Client, trace: TraceSink, options: LiveOptions | None = None):
        self.client = client
        self.trace = trace
        self.options = options

    def __getattr__(self, name: str) -> Any:
        return getattr(httpx, name)

    def post(self, url: str, **kwargs: Any) -> httpx.Response:
        options = self.options
        if options is not None:
            kwargs["json"]["max_completion_tokens"] = options.max_completion_tokens
        with self.trace.model_call(max_cost_usd=options.max_call_usd if options else 0) as call:
            response = self.client.post(url, **kwargs)
            if options is not None:
                read_completion(response, call)
                return response
            response.raise_for_status()
            completion = response.json()["choices"][0]["message"]["content"]
            call.estimate_usage(
                len(TOKEN_UNITS.findall(response.request.content.decode("utf-8"))),
                len(TOKEN_UNITS.findall(completion)),
            )
        return response


def mock_engine(trace: TraceSink) -> Any:
    from research_app import adapters

    fixture = adapters.LinkedFixture()

    class MeteredLive(adapters.RankedLive):
        def __init__(self) -> None:
            self.key = "local-fixture"
            self.identity = {
                "mode": "local_fixture",
                "prompt_version": self.prompt_version,
                "model": MODEL,
                "base_url": MOCK_BASE,
            }

        def _generate(self, schema: Any, instruction: str, data: dict[str, JsonValue]) -> Any:
            projected = optimize_evidence(data, trace.apply_context)

            def respond(request: httpx.Request) -> httpx.Response:
                if request.method != "POST" or str(request.url) != f"{MOCK_BASE}/chat/completions":
                    raise ValueError("Unexpected Hypogen model endpoint")
                body = json.loads(request.content)
                received = json.loads(body["messages"][1]["content"])
                if body["model"] != MODEL or canonical_json(received) != canonical_json(projected):
                    raise ValueError("Hypogen model request differs from the checked payload")
                verify_cutoff(evidence_owner(received))

                if schema is self.hypothesis_schema:
                    result = fixture.hypotheses(received).model_dump(mode="json")
                elif schema is self.answer_schema:
                    question = received["question"]
                    answer = fixture.answer(received["report"], question)
                    result = {
                        **answer.model_dump(mode="json"),
                        "coverage": [
                            {
                                "requirement": question,
                                "status": "answered" if answer.evidence_ids else "unavailable",
                            }
                        ],
                        "calculation_ids": [],
                        "business_linkages": [],
                        "business_linkage_gap": None,
                    }
                else:
                    raise ValueError("Unsupported Hypogen mock response schema")
                completion = json.dumps(result, ensure_ascii=False, separators=(",", ":"))
                return httpx.Response(200, json={"choices": [{"message": {"content": completion}}]})

            with httpx.Client(transport=httpx.MockTransport(respond), trust_env=False) as client:
                with patch.object(adapters, "httpx", MeteredHTTP(client, trace)):
                    return super()._generate(schema, instruction, projected)

    return MeteredLive()


def live_engine(trace: TraceSink) -> Any:
    from research_app import adapters

    spec = trace.target
    if not isinstance(spec, PythonTargetSpec) or not trace.has_usd_budget:
        raise PermanentTargetError("A live Hypogen run requires a USD budget")
    options = live_options(spec)

    class MeteredLive(adapters.RankedLive):
        def __init__(self) -> None:
            self.key = os.environ["RESEARCH_LLM_API_KEY"]
            self.identity = {
                "mode": "live",
                "prompt_version": self.prompt_version,
                "model": spec.model,
                "base_url": str(options.base_url).rstrip("/"),
            }

        def _generate(self, schema: Any, instruction: str, data: dict[str, JsonValue]) -> Any:
            projected = optimize_evidence(data, trace.apply_context)
            verify_cutoff(evidence_owner(projected))
            with httpx.Client(trust_env=False, follow_redirects=False) as client:
                with patch.object(adapters, "httpx", MeteredHTTP(client, trace, options)):
                    return super()._generate(schema, instruction, projected)

    return MeteredLive()


def verify_financial_inputs(report: dict[str, JsonValue], expected: dict[str, JsonValue]) -> None:
    inputs = report["model_inputs"]
    if not isinstance(inputs, dict) or any(
        inputs[field] != expected[field] for field in ("currency", "unit", "evidence_id")
    ):
        raise ValueError("Hypogen financial units or source citation changed")
    if inputs["evidence_id"] not in {row["id"] for row in evidence_rows(report)}:
        raise ValueError("Hypogen financial source citation is not visible")


def run(task_input: dict[str, JsonValue], trace: TraceSink) -> JsonValue:
    return run_case(task_input, mock_engine(trace))


def run_live(task_input: dict[str, JsonValue], trace: TraceSink) -> JsonValue:
    return run_case(task_input, live_engine(trace))


def run_case(task_input: dict[str, JsonValue], engine: Any) -> JsonValue:
    import research_app
    from research_app.schema import Event, Question
    from research_app.store import Store

    operation = task_input["operation"]
    app_files = Path(research_app.__file__).resolve().parent
    historical = operation in ("historical-cutoff", "historical-evidence")
    fixture = app_files / (FIXTURES[1] if historical else FIXTURES[0])
    event_data = json.loads(fixture.read_text(encoding="utf-8"))
    event_data["search_mode"] = "off"
    if "as_of" in task_input:
        event_data["as_of"] = task_input["as_of"]
    if operation == "uncited-supply":
        event_data["documents"] = [doc for doc in event_data["documents"] if doc["id"] != "supply"]
    event = Event.model_validate(event_data)

    with TemporaryDirectory(prefix="tokenbench-hypogen-case-") as scratch:
        store = Store(Path(scratch) / "research.sqlite3")
        report_id = store.create(event, engine)["report_id"]
        report = store.revision(report_id, 1)
        verify_cutoff(report)
        if event.financial_inputs:
            verify_financial_inputs(report, event.financial_inputs.model_dump(mode="json"))

        if operation == "original":
            return {
                key: report["model_outputs"][key] for key in ("incremental_eps", "break_even_lots")
            }
        if operation in ("evidence-state", "historical-evidence"):
            rows = evidence_rows(report)
            return {
                "evidence_ids": [row["id"] for row in rows],
                "latest_publication": max(
                    datetime.fromisoformat(str(row["published_at"])) for row in rows
                ).isoformat(),
                "latest_retrieval": max(
                    datetime.fromisoformat(str(row["obtained_at"])) for row in rows
                ).isoformat(),
                "financial_inputs": report.get("model_inputs"),
            }
        if operation == "recompute":
            lots = task_input.get("lots", 300)
            question = Question(
                parent_revision=1, question=f"{lots} 批還受益嗎？", overrides={"lots": lots}
            )
            answer = store.question(report_id, question, engine)
            child = store.revision(report_id, answer["child_revision"])
            verify_cutoff(child)
            verify_financial_inputs(child, report["model_inputs"])
            return {
                "eps": child["model_outputs"]["incremental_eps"],
                "delta": answer["incremental_eps_delta"],
                "parent_preserved": store.revision(report_id, 1) == report,
            }
        if operation == "qualification":
            question = Question(
                parent_revision=1, question="客戶已認證乙嗎？", evidence_search="off"
            )
            return store.question(report_id, question, engine)["evidence_ids"]
        if operation == "uncited-supply":
            return report["supply_edges"][0]["status"]
        if operation == "historical-cutoff":
            return {
                "future_q4_visible": any(
                    row["id"].startswith("asml-q4") for row in report["evidence"]
                )
            }
        raise ValueError("Unknown Hypogen fixture operation")

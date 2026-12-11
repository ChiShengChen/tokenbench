"""Benchmark Hypogen's ranked adapter with a fixture or a configured model."""

import json
import os
import re
from collections.abc import Sequence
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
SYNTHETIC_EVENTS = Path(__file__).with_name("synthetic-events.json")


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
    for source in (Path(__file__).with_name("evidence.py"), SYNTHETIC_EVENTS):
        digest.update(sha256(source.read_bytes()).digest())
    return digest.hexdigest()


def live_preflight(spec: PythonTargetSpec) -> str:
    live_options(spec)
    return hypogen_fingerprint()


def fixture_preflight(_spec: PythonTargetSpec) -> str:
    return hypogen_fingerprint()


class MeteredHTTP:
    """Replace the Hypogen adapter's HTTPX binding for a single generation."""

    def __init__(
        self,
        client: httpx.Client,
        trace: TraceSink,
        options: LiveOptions | None = None,
        cache_namespace: str | None = None,
    ):
        self.client = client
        self.trace = trace
        self.options = options
        self.cache_namespace = cache_namespace

    def __getattr__(self, name: str) -> Any:
        return getattr(httpx, name)

    def post(self, url: str, **kwargs: Any) -> httpx.Response:
        options = self.options
        if options is not None:
            body = kwargs["json"]
            body["max_completion_tokens"] = options.max_completion_tokens
            if self.cache_namespace is not None:
                system = body["messages"][0]
                system["content"] = f"Benchmark pair {self.cache_namespace}.\n{system['content']}"
            request = self.client.build_request("POST", url, **kwargs)
            digest = (
                sha256(request.content).hexdigest() if self.cache_namespace is not None else None
            )
            with self.trace.model_call(
                max_cost_usd=options.max_call_usd,
                request_sha256=digest,
            ) as call:
                response = self.client.send(request)
                read_completion(response, call)
            return response
        with self.trace.model_call(max_cost_usd=0) as call:
            response = self.client.post(url, **kwargs)
            response.raise_for_status()
            completion = response.json()["choices"][0]["message"]["content"]
            call.estimate_usage(
                len(TOKEN_UNITS.findall(response.request.content.decode("utf-8"))),
                len(TOKEN_UNITS.findall(completion)),
            )
        return response


def model_payload(
    data: dict[str, JsonValue], trace: TraceSink, duplicate_refs: tuple[str, ...]
) -> dict[str, JsonValue]:
    if duplicate_refs:
        owner = evidence_owner(data)
        rows = evidence_rows(owner)
        duplicate_rows = [row for row in rows if row["id"] in duplicate_refs]
        updated = {**owner, "evidence": [*rows, *duplicate_rows]}
        data = {**data, "report": updated} if "report" in data else updated
    return optimize_evidence(data, trace.apply_context)


def mock_engine(trace: TraceSink, duplicate_refs: tuple[str, ...] = ()) -> Any:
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
            projected = model_payload(data, trace, duplicate_refs)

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


def live_engine(
    trace: TraceSink, duplicate_refs: tuple[str, ...] = (), *, cache_namespace: str | None = None
) -> Any:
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
            projected = model_payload(data, trace, duplicate_refs)
            verify_cutoff(evidence_owner(projected))
            with httpx.Client(trust_env=False, follow_redirects=False) as client:
                with patch.object(
                    adapters, "httpx", MeteredHTTP(client, trace, options, cache_namespace)
                ):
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


def citation_refs(value: JsonValue) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise PermanentTargetError("Citation references must be a list of strings")
    return tuple(item for item in value if isinstance(item, str))


def run(task_input: dict[str, JsonValue], trace: TraceSink) -> JsonValue:
    refs = citation_refs(task_input.get("duplicate_refs", []))
    return run_case(task_input, mock_engine(trace, refs))


def run_live(task_input: dict[str, JsonValue], trace: TraceSink) -> JsonValue:
    refs = citation_refs(task_input.get("duplicate_refs", []))
    return run_case(task_input, live_engine(trace, refs))


def run_cache(task_input: dict[str, JsonValue], trace: TraceSink) -> JsonValue:
    namespace = task_input.get("cache_namespace")
    if not isinstance(namespace, str) or re.fullmatch(r"[a-f0-9]{32}", namespace) is None:
        raise PermanentTargetError("A cache case requires a generated pair namespace")
    return run_case(task_input, live_engine(trace, cache_namespace=namespace))


def load_synthetic_event(name: str, appendix_rows: int) -> dict[str, Any]:
    events = json.loads(SYNTHETIC_EVENTS.read_text(encoding="utf-8"))
    event = events.get(name)
    if event is None:
        raise PermanentTargetError("Unknown synthetic Hypogen event")
    if appendix_rows:
        paragraphs = event["documents"][0]["paragraphs"]
        rows = (
            f"第 {index:03d} 批抽查只記錄設備、批次與覆核時間。"
            "驗收狀態依對應的原始文件判定；本附表無法直接證明客戶訂單或最終出貨。"
            for index in range(1, appendix_rows + 1)
        )
        paragraphs["appendix"] += "\n" + "\n".join(rows)
    return event


def run_case(task_input: dict[str, JsonValue], engine: Any) -> JsonValue:
    import research_app
    from research_app.schema import Event, Question
    from research_app.store import Store

    operation = task_input["operation"]
    app_files = Path(research_app.__file__).resolve().parent
    historical = operation in ("historical-cutoff", "historical-evidence")
    synthetic = task_input.get("fixture")
    if isinstance(synthetic, str):
        length = task_input.get("appendix_rows", 0)
        if type(length) is not int or not 0 <= length <= 128:
            raise PermanentTargetError("Use between 0 and 128 synthetic appendix rows")
        event_data = load_synthetic_event(synthetic, length)
    else:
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
            ids = [row["id"] for row in rows]
            refs: Sequence[str] = citation_refs(task_input.get("inspect_refs", []))
            result = {
                "evidence_ids": ids,
                "latest_publication": max(
                    datetime.fromisoformat(str(row["published_at"])) for row in rows
                ).isoformat(),
                "latest_retrieval": max(
                    datetime.fromisoformat(str(row["obtained_at"])) for row in rows
                ).isoformat(),
                "financial_inputs": report.get("model_inputs"),
            }
            if refs:
                result["present"] = {ref: ref in ids for ref in refs}
            return result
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

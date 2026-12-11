# Hypogen evidence benchmark

This benchmark runs six fixed cases through Hypogen's research store and `RankedLive` adapter. `TraceSink` measures each serialized chat completion request and its mock response. HTTPX `MockTransport` handles requests in process, and Hypogen's `LinkedFixture` builds the responses from the received request. Each case has a temporary SQLite store. Evidence search is disabled, and the run requires no API key, network connection, or API spend.

## Run the comparison

Use a Hypogen checkout that contains `research_app` at the repository root and includes the ranked live adapter and its fixture files. The example was verified with Hypogen revision `20b1ed4`. Install TokenBench with `uv sync` and run the following from the TokenBench root. Set `HYPOGEN_ROOT` to your checkout path.

```bash
HYPOGEN_ROOT=/path/to/hypogen
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD:$HYPOGEN_ROOT" \
  uv run --offline --no-sync tokenbench run \
  --experiment examples/hypogen/experiment.yaml --out runs/hypogen-metered
```

The command runs the baseline and both candidates over the same six cases. Open `runs/hypogen-metered/comparison.html` for the paired comparison or `runs/hypogen-metered/pareto.html` for the trade-offs. Each arm has a SQLite ledger and a JSON and HTML summary. Use a new output path for another run.

| Arm | Evidence sent to the model |
| --- | --- |
| Baseline | All evidence fields prepared by Hypogen |
| `evidence-dedup` | One copy of each exact duplicate row. Identical text with distinct citations is retained. |
| `evidence-projection` | Drops `document_id` and `paragraph` when the citation ID encodes both unambiguously. |

The wrapper checks citation IDs, evidence text and provenance, publication and retrieval times, and all other model payload data on every call. It checks the point-in-time cutoff on the model request and stored report. The financial cases also check the model inputs' currency, unit and evidence citation before and after scenario recalculation. Grading covers EPS, break-even lots, scenario recalculation, citation availability at two times, missing supply evidence and the ASML historical cutoff.

The meter estimates tokens by counting ASCII alphanumeric runs and individual non-whitespace characters in the serialized request body and returned completion text. The request includes the system instructions, schema and user payload. Use the counts to compare these mock runs.

## Evaluate a real model on frozen evidence

The extended suite has 23 cases across development, validation, and test. Alongside the original shutdown and ASML material, each split has its own synthetic event covering manufacturing yield, supplier qualification, or shipments. The new cases include long appendices, duplicate rows injected at the model boundary, distinct citations with identical text, and publication and retrieval times across timezones and millisecond cutoffs. Evidence search stays off and each case uses a fresh temporary store.

The offline fixture can return duplicate evidence-limit references when exact duplicates reach the mock model. Hypogen rejects that response. This makes the duplicate cases a direct check of whether a policy removes exact copies while retaining distinct citations. The original shutdown and ASML scenarios still appear across splits. Treat the validation results as evidence about these scenarios.

```sh
export PYTHONPATH="$PWD:$HYPOGEN_ROOT"
uv run tokenbench baseline --suite examples/hypogen/evaluation-suite.yaml \
  --budget-usd 0 --out runs/hypogen-frozen-fixture
uv run tokenbench run --experiment examples/hypogen/evaluation-experiment.yaml \
  --out runs/hypogen-frozen-policies
uv run python examples/hypogen/prepare_live.py \
  --out runs/hypogen-live-config --provider "$BENCH_PROVIDER" --model "$BENCH_MODEL" \
  --base-url "$BENCH_BASE_URL" --max-call-usd "$BENCH_MAX_CALL_USD" \
  --budget-usd "$BENCH_BUDGET_USD" --max-completion-tokens "$BENCH_MAX_COMPLETION_TOKENS"
```

Set the model, provider, and HTTPS Chat Completions API prefix. Set the per-call USD bound from the maximum input and completion cost for that model. The total USD cap covers both screening and validation. To price responses that report tokens without a charge, pass `--price-snapshot FILE` using the chosen provider and model IDs. Set the credential in `RESEARCH_LLM_API_KEY`. The generated files contain the model and budget settings.

```sh
uv run tokenbench run --experiment runs/hypogen-live-config/live-experiment.yaml --dry-run
uv run tokenbench run --experiment runs/hypogen-live-config/live-experiment.yaml \
  --out runs/hypogen-live-results
```

The dry run checks configuration and the Hypogen dependency without making model calls. The second command sends the frozen evidence to the configured provider and measures its reported input, output, cache reads and cost when available. Keep the generated suite and case file to resume or replay. Use a fixed model ID and keep comparable provider settings when comparing releases.

## Measure cold and warm prompt requests

Use the live suite generated above with a provider and model that return cache-read usage in Chat Completions. Each pair sends the same request twice in succession, through a fresh Hypogen store on each pass. A fresh marker at the start of the system message separates each pair from others. See the [provider prompt caching guide](https://developers.openai.com/api/docs/guides/prompt-caching) for model eligibility and cache pricing.

```sh
uv run python -m examples.hypogen.cache_benchmark \
  --suite runs/hypogen-live-config/live-suite.yaml --out runs/hypogen-cache \
  --pairs 3 --budget-usd "$BENCH_BUDGET_USD" --dry-run
uv run python -m examples.hypogen.cache_benchmark \
  --suite runs/hypogen-live-config/live-suite.yaml --out runs/hypogen-cache \
  --pairs 3 --budget-usd "$BENCH_BUDGET_USD"
```

The report verifies equality using SHA-256 of the actual request body. A confirmed cold-to-warm hit requires zero reported cached tokens on the first request and positive cached tokens on the second. The report records missing usage, cold hits, misses, and partial pairs separately. Median paired latency change uses confirmed pairs and measures full HTTP request time, including response generation. Cost per successful request shows its source, so provider-reported charges and price snapshot estimates can be distinguished. Use a new directory for another session so previously sent requests and new pairs stay distinguishable.

## Run the integration test

```bash
TOKENBENCH_HYPOGEN_ROOT="$HYPOGEN_ROOT" PYTHONDONTWRITEBYTECODE=1 \
  uv run --offline --no-sync pytest tests/test_hypogen_example.py
```

The tests cover the meter and preservation checks locally. Setting `TOKENBENCH_HYPOGEN_ROOT` also enables the end-to-end comparison against that checkout.

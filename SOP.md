---
sop_version: "0.3"
id: tokenbench-offline-benchmark
kind: sub
title: TokenBench offline benchmark
summary: Run the offline baseline, compare policies, validate a finalist, and replay the confirmed configuration.
gate: auto
triggers:
  - "tokenbench offline benchmark"
  - "tokenbench quality screening"
  - "replay a TokenBench benchmark"
  - "重跑 TokenBench 基準測試"
inputs:
  - tokenbench-checkout
---

# TokenBench offline benchmark

Use this procedure to check the benchmark runner and measure policy changes on the bundled offline fixtures. Run the commands from the project root and keep the same `run_dir` through all stages. [Setup and CLI reference](README.md#install-and-run-the-offline-demo)

## 1. Prepare the fixtures

Run `uv sync --locked --no-dev` to install the locked runtime dependencies. Initial setup may fetch dependencies. See the README for the project environment setting on exFAT. After setup, run the remaining commands offline.

```sh
uv run --offline --no-sync tokenbench doctor
mkdir -p runs
run_dir=$(mktemp -d runs/tokenbench-sop.XXXXXX)
printf '%s\n' "$run_dir"
uv run --offline --no-sync tokenbench init --path "$run_dir/demo"
```

Record the printed run directory and keep `demo/` with the reports so replay can find and verify its inputs.

## 2. Verify the baseline

```sh
uv run --offline --no-sync tokenbench baseline --suite "$run_dir/demo/suite.yaml" --dry-run
uv run --offline --no-sync tokenbench baseline --suite "$run_dir/demo/suite.yaml" --out "$run_dir/baseline"
```

Check that `baseline/summary.json` reports 36 successful trials out of 36. The command can exit successfully even when trials fail. Stop before screening if configuration validation fails or the baseline misses the expected result.

## 3. Screen and validate policies

```sh
uv run --offline --no-sync tokenbench run --experiment "$run_dir/demo/quality-screening.yaml" --dry-run
uv run --offline --no-sync tokenbench run --experiment "$run_dir/demo/quality-screening.yaml" --out "$run_dir/screening"
```

Open `screening/comparison.html` and `screening/pareto.html`. This experiment uses a separate tool-response suite and builds its own baseline for each split. Compare success rate, tokens, USD, and latency against the baseline for the same split. For the bundled experiment, expect `boilerplate` in `validation.confirmed` in `screening/comparison.json`.

A candidate MUST pass both development and independent validation quality checks to be reported as confirmed. If the run is partial, record `stop_reason` alongside the completed results. [Quality gates and budgets](README.md#apply-budgets-and-validate-finalists)

## 4. Replay the confirmed configuration

Check that `screening/validation/boilerplate/replay.yaml` exists. If it is missing, inspect `validation.confirmed` and `validation.replay_configs` in the screening report before proceeding.

```sh
replay_file="$run_dir/screening/validation/boilerplate/replay.yaml"
uv run --offline --no-sync tokenbench run --experiment "$replay_file" --dry-run
uv run --offline --no-sync tokenbench run --experiment "$replay_file" --out "$run_dir/replay"
```

Compare the confirmed candidate's success counts and token totals between `screening/comparison.json` and `replay/comparison.json`. Record the run directory, confirmed policy, and paired deltas. Label the fixture token counts as estimates and its zero USD charge as fixture-specific. [Replay and provenance](README.md#interpret-confidence-intervals-and-replay-confirmed-configurations)

## Field Notes

- [verified: 2026-12] To resume in a new shell, set `run_dir` to the recorded path and start at the first stage without a verified result. TokenBench requires a new or empty output directory. If a stage left partial output, keep it for inspection and use a fresh output directory for the retry. Point later steps at that retry's artifacts.

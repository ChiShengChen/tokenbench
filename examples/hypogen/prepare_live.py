"""Prepare a budgeted real-model suite using the frozen Hypogen cases."""

import argparse
from decimal import Decimal, InvalidOperation
from pathlib import Path
from shutil import copyfile

import yaml


def positive_decimal(text: str) -> Decimal:
    try:
        number = Decimal(text)
    except InvalidOperation as exc:
        raise argparse.ArgumentTypeError("Use a positive finite USD amount") from exc
    if not number.is_finite() or number <= 0:
        raise argparse.ArgumentTypeError("Use a positive finite USD amount")
    return number


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--provider", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-url", required=True, help="HTTPS Chat Completions API prefix")
    parser.add_argument("--max-call-usd", required=True, type=positive_decimal)
    parser.add_argument("--budget-usd", required=True, type=positive_decimal)
    parser.add_argument("--max-completion-tokens", required=True, type=int)
    parser.add_argument("--repetitions", default=1, type=int)
    parser.add_argument("--price-snapshot", type=Path)
    args = parser.parse_args()
    if args.max_completion_tokens < 1 or args.repetitions < 1:
        parser.error("Token limit and repetitions must be positive")
    if args.max_call_usd > args.budget_usd:
        parser.error("The budget must cover at least one call bound")
    if args.price_snapshot is not None and not args.price_snapshot.is_file():
        parser.error("Price snapshot must be an existing file")

    output = args.out
    output.mkdir(parents=True)
    source = Path(__file__).resolve().parent
    copyfile(source / "evaluation-cases.jsonl", output / "cases.jsonl")
    suite = {
        "schema_version": 1,
        "suite_id": "hypogen-frozen-evaluation",
        "target": {
            "adapter": "python",
            "entrypoint": "examples.hypogen.hypogen_target:run_live",
            "preflight": "live_preflight",
            "provider": args.provider,
            "model": args.model,
            "hooks": ["tool_response"],
            "budgeted_model_calls": True,
            "requires_usd_budget": True,
            "options": {
                "base_url": args.base_url,
                "max_call_usd": str(args.max_call_usd),
                "max_completion_tokens": args.max_completion_tokens,
            },
        },
        "cases": "cases.jsonl",
        "repetitions": args.repetitions,
    }
    if args.price_snapshot is not None:
        copyfile(args.price_snapshot, output / "prices.json")
        suite["price_snapshot"] = "prices.json"
    experiment = {
        "schema_version": 1,
        "experiment_id": "hypogen-live",
        "suite": "live-suite.yaml",
        "budget": {"max_usd": str(args.budget_usd)},
        "quality": {
            "min_success_rate": "0.9",
            "max_absolute_drop": "0",
            "critical_task_ids": [
                "qualification-before-publication",
                "qualification-before-obtainment",
                "qualification-at-obtainment",
                "asml-source-provenance",
                "uncited-supply",
            ],
            "validation_candidates": 2,
        },
        "candidates": [
            {"name": "evidence-dedup", "policies": [{"id": "filter.deduplicate"}]},
            {
                "name": "evidence-projection",
                "policies": [
                    {
                        "id": "filter.schema_projection",
                        "parameters": {
                            "allow_keys": [
                                "id",
                                "source",
                                "quote",
                                "synthetic",
                                "kind",
                                "text_format",
                                "availability_basis",
                                "published_at",
                                "obtained_at",
                            ],
                        },
                    }
                ],
            },
        ],
    }
    for name, configuration in (("live-suite.yaml", suite), ("live-experiment.yaml", experiment)):
        (output / name).write_text(yaml.safe_dump(configuration, sort_keys=False), encoding="utf-8")


if __name__ == "__main__":
    main()

"""Aggregate recorded token usage by category for the initial diagnostic."""

from __future__ import annotations

import argparse
import json
import sqlite3
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean, median
from typing import Any

from evaluation.recording import Journal, digest


def report_usage(journal: Journal) -> dict[str, object]:
    """Audit raw response hashes and aggregate token usage for the initial diagnostic.

    Input tokens are split into reported cached and cache-write counts; output
    tokens include reasoning tokens, which are therefore counted once.
    """
    groups: dict[str, list[tuple[dict[str, Any], float]]] = defaultdict(list)
    with sqlite3.connect(journal.path) as db:
        for request, replicate, status, start, end, response, sha in db.execute(
            "SELECT request,replicate,status,created,finished,response,response_sha256 FROM calls"
        ):
            if status != "received" or digest(response) != sha:
                raise ValueError("unresolved or corrupt journal entry")
            if replicate.startswith("e003-initial-v1/"):
                latency = (
                    datetime.fromisoformat(end) - datetime.fromisoformat(start)
                ).total_seconds()
                groups[json.loads(request)["model"]].append((json.loads(response), latency))
    models = {}
    for model, records in sorted(groups.items()):
        usages = [payload["usage"] for payload, _ in records]
        times = [latency for _, latency in records]
        models[model] = {
            "requests": len(records),
            "input_tokens": sum(u["input_tokens"] for u in usages),
            "output_tokens": sum(u["output_tokens"] for u in usages),
            "cached_tokens": sum(
                u.get("input_tokens_details", {}).get("cached_tokens", 0) for u in usages
            ),
            "cache_write_tokens": sum(
                u.get("input_tokens_details", {}).get("cache_write_tokens", 0) for u in usages
            ),
            "reasoning_tokens": sum(
                u.get("output_tokens_details", {}).get("reasoning_tokens", 0) for u in usages
            ),
            "mean_latency_seconds": mean(times),
            "median_latency_seconds": median(times),
            "returned_models": sorted({p["model"] for p, _ in records}),
        }
    return {
        "models": models,
        "journal": {"calls": journal.summary()["calls"]},
        "note": "Reasoning is included once in output tokens.",
    }


def main() -> None:
    """Generate the usage report from the saved journal without API access."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--journal", type=Path, default=Path("artifacts/judge/calibration.sqlite"))
    parser.add_argument(
        "--output", type=Path, default=Path("experiments/e003-judge-calibration/results/usage.json")
    )
    args = parser.parse_args()
    report = report_usage(Journal(args.journal))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()

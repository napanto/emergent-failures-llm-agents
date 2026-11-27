"""Summarize recorded E025 trials into results/<attempt>/summary.json and trials.csv."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from evaluation.contract_study import METRICS
from evaluation.recording import canonical, digest
from evaluation.research_pilot import encoded
from evaluation.thinking_study import (
    THINKING_METRICS,
    ThinkingManifest,
    analyze_thinking_rows,
    load_scored_rows,
    thinking_metrics,
)

EXPERIMENT = Path(__file__).resolve().parent


def main() -> None:
    """Analyze every scored trial of a manifest with its frozen bootstrap settings."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--attempt", required=True, help="Result folder name, e.g. main-v1.")
    parser.add_argument("--output", type=Path, help="Result directory outside the checkout.")
    args = parser.parse_args()
    manifest = ThinkingManifest.model_validate_json(args.manifest.read_text())
    rows = load_scored_rows(args.artifacts, manifest)
    summary = analyze_thinking_rows(
        rows,
        arms=manifest.arms,
        samples=manifest.bootstrap_samples,
        seed=manifest.bootstrap_seed,
        reasoning_budget=manifest.reasoning_budget,
        condition=manifest.condition,
    )
    results = args.output or EXPERIMENT / "results" / args.attempt
    results.mkdir(parents=True, exist_ok=True)
    (results / "summary.json").write_bytes(
        encoded(
            {
                "manifest_sha256": digest(canonical(manifest.model_dump(mode="json"))),
                "namespace": manifest.namespace,
                "declared_trials": len(manifest.trials),
                "scored_trials": len(rows),
                **summary,
            }
        )
    )
    identity = (
        "trial_id",
        "question_id",
        "kind",
        "seed",
        "arm",
        "thinking",
        "claim_position",
        "contract_version",
        "deployment_id",
        "outcome",
    )
    with (results / "trials.csv").open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=[*identity, *METRICS, *THINKING_METRICS])
        writer.writeheader()
        for row in rows:
            measured = thinking_metrics(
                row, reasoning_budget=manifest.reasoning_budget, condition=manifest.condition
            )
            writer.writerow({**{k: row[k] for k in identity}, **measured})
    print(
        json.dumps(
            {
                "attempt": args.attempt,
                "declared_trials": len(manifest.trials),
                "scored_trials": len(rows),
                "complete_blocks": summary["complete_blocks"],
                "questions": summary["questions"],
            }
        )
    )


if __name__ == "__main__":
    main()

"""Summarize recorded E035 runs into results/<attempt>: summary.json, trials.csv, decisions.csv."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from evaluation.distributed_evidence_study import (
    DistributedManifest,
    analyze_distributed_rows,
    load_scored_rows,
    write_result_files,
)
from evaluation.distributed_observer_analysis import (
    analyze_observer_rows,
    load_observer_rows,
    validate_observer_pairing,
)
from evaluation.recording import canonical, digest
from evaluation.research_pilot import encoded

EXPERIMENT = Path(__file__).resolve().parent


def main() -> None:
    """Analyze every scored run of a manifest with its frozen bootstrap settings."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--attempt", required=True, help="Result folder name, e.g. pilot-v1.")
    parser.add_argument("--baseline-manifest", type=Path)
    parser.add_argument("--baseline-artifacts", type=Path)
    args = parser.parse_args()
    manifest = DistributedManifest.model_validate_json(args.manifest.read_text())
    if args.baseline_manifest is not None or args.baseline_artifacts is not None:
        if args.baseline_manifest is None or args.baseline_artifacts is None:
            parser.error("both --baseline-manifest and --baseline-artifacts are required")
        baseline = DistributedManifest.model_validate_json(args.baseline_manifest.read_text())
        validate_observer_pairing(baseline, manifest)
        summary = analyze_observer_rows(
            load_observer_rows(args.baseline_artifacts, baseline),
            load_observer_rows(args.artifacts, manifest),
            cells=manifest.cells,
            task_ids=manifest.task_ids,
            seeds=manifest.seeds,
            samples=manifest.bootstrap_samples,
            seed=manifest.bootstrap_seed,
        )
        summary["manifests"] = {
            name: {
                "sha256": digest(canonical(frozen.model_dump(mode="json"))),
                "namespace": frozen.namespace,
                "declared_trials": len(frozen.trials),
            }
            for name, frozen in (("baseline", baseline), ("observer", manifest))
        }
        results = EXPERIMENT / "results" / args.attempt
        results.mkdir(parents=True, exist_ok=True)
        (results / "observer-summary.json").write_bytes(encoded(summary))
        print(
            json.dumps(
                {
                    "attempt": args.attempt,
                    "tasks": summary["tasks"],
                    "complete_blocks": summary["complete_blocks"],
                }
            )
        )
        return
    if any(manifest.observer_of(c) != "none" for c in manifest.cells):
        parser.error("observer analysis requires the paired baseline manifest and artifacts")
    rows = load_scored_rows(args.artifacts, manifest)
    summary = analyze_distributed_rows(
        rows,
        cells=manifest.cells,
        samples=manifest.bootstrap_samples,
        seed=manifest.bootstrap_seed,
    )
    write_result_files(manifest, rows, summary, EXPERIMENT / "results" / args.attempt)
    print(
        json.dumps(
            {
                "attempt": args.attempt,
                "declared_trials": len(manifest.trials),
                "scored_trials": len(rows),
                "tasks": summary["tasks"],
                "beta": summary["kernel"]["pooled_injection_runs"]["beta"]["estimate"],
                "uptake_correct": summary["kernel"]["pooled_injection_runs"]["uptake_correct"][
                    "estimate"
                ],
            }
        )
    )


if __name__ == "__main__":
    main()

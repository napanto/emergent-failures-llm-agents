"""Descriptive native-rule comparison on completed development-pilot recordings."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from evaluation.research_pilot import CONDITIONS, EXPERIMENT, encoded, load_run
from evaluation.telemetry_baseline import FILES, REVISION, evaluate, load_detector


def main() -> None:
    """Apply the fixed comparator to original spans without exposing study labels."""
    detector = load_detector()
    for phase in ("pilot-v1", "pilot-v2", "pilot-v3"):
        root = Path("artifacts/e001") / phase
        manifest = json.loads((root / "manifest.json").read_text())
        rows = []
        for block in manifest["blocks"]:
            for condition in CONDITIONS:
                folder = root / "runs" / block["case"] / f"seed-{block['seed']}" / condition
                run, _ = load_run(folder)
                result = evaluate(run.spans, detector)
                rows.append(
                    {
                        "case": block["case"],
                        "seed": block["seed"],
                        "condition": condition,
                        "result": result,
                    }
                )
        totals = []
        for condition in CONDITIONS:
            selected = [r for r in rows if r["condition"] == condition]
            counts: Counter[str] = Counter()
            for row in selected:
                counts.update({f["category"] for f in row["result"]["findings"] if f["eligible"]})
            totals.append(
                {
                    "condition": condition,
                    "traces": len(selected),
                    "traces_flagged_by_category": dict(counts),
                }
            )
        output = {
            "phase": phase,
            "analysis": "descriptive_development_comparison",
            "native_revision": REVISION,
            "native_source_sha256": FILES,
            "primary_traces": len(rows),
            "totals": totals,
            "rows": rows,
            "interpretation": "Native flags are not fault references or semantic accuracy scores.",
        }
        (EXPERIMENT / "results" / phase / "native-baseline.json").write_bytes(encoded(output))
        print(json.dumps({"phase": phase, "traces": len(rows), "totals": totals}))


if __name__ == "__main__":
    main()

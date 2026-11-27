"""Post-hoc diagnostics preserving the frozen rubric-validation scores."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from evaluation.rubric import Judgment, TraceInput


def inventory_consistency_issues(judgment: Judgment, trace: TraceInput) -> list[str]:
    """Allow distinct errors at one action while retaining all other constraints.

    The frozen e006 checker incorrectly equates an error's identity with its
    agent/step location. Two errors can share an action and have different
    recovery states. This post-hoc interpretation removes that uniqueness
    requirement; it does not establish the semantic validity of either error
    or alter causal attribution, coverage, or source-reference scoring.
    """
    return [
        issue for issue in judgment.consistency_issues(trace) if issue != "duplicate_error_location"
    ]


def diagnose(rows: list[dict[str, Any]]) -> dict[str, object]:
    """Report abstention and the sensitivity to an action-unique error inventory."""
    structured = [r for r in rows if r["method"] == "structured" and r["cohort"] != "contract"]
    strata = []
    for stratum in sorted({r["stratum"] for r in rows if r["cohort"] != "contract"}):
        for method in sorted({r["method"] for r in rows if r["cohort"] != "contract"}):
            cell = [r for r in rows if r["stratum"] == stratum and r["method"] == method]
            covered = sum(r["single_cause_coverage"] for r in cell)
            matches = sum(r["joint_match"] for r in cell)
            strata.append(
                {
                    "stratum": stratum,
                    "method": method,
                    "judgments": len(cell),
                    "covered": covered,
                    "joint_matches": matches,
                    "selective_joint_agreement": matches / covered if covered else None,
                }
            )
    flagged = [
        {"id": r["id"], "issues": r["consistency_issues"]}
        for r in structured
        if r["consistency_issues"]
    ]
    return {
        "interpretation": "Post-hoc diagnostic; original scores and predictions remain unchanged.",
        "strata": strata,
        "cause_status_counts": dict(
            Counter(
                r["prediction"]["decisive_cause"]["status"] if r["prediction"] else "invalid"
                for r in structured
            )
        ),
        "frozen_coherence_passes": sum(r["coherent"] for r in structured),
        "coherence_without_action_unique_inventory": sum(
            r["valid_json"] and not set(r["consistency_issues"]) - {"duplicate_error_location"}
            for r in structured
        ),
        "flagged_judgments": flagged,
        "scope": (
            "Several distinct errors at one step need not be contradictory. Removing that "
            "constraint validates location/evidence structure only, not semantic correctness."
        ),
    }


def main() -> None:
    """Write separately named diagnostics without replacing any frozen result."""
    root = Path("experiments/e006-rubric-validation/results")
    for prefix in ("", "development-"):
        rows = json.loads((root / f"{prefix}judgments.json").read_text())
        (root / f"{prefix}posthoc-diagnostics.json").write_text(
            json.dumps(diagnose(rows), indent=2) + "\n"
        )


if __name__ == "__main__":
    main()

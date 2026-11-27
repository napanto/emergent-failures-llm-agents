"""Independent operational endpoints for the frozen W1 main comparison."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from emersight.collect import PayloadStore
from workloads.research import RunResult

from evaluation.research_pilot import EXPERIMENT, encoded, load_run
from evaluation.research_recording import CallJournal
from evaluation.telemetry_baseline import NativeDetector, load_detector
from evaluation.telemetry_baseline import evaluate as native_evaluate
from evaluation.write_contract import (
    ObservedCall,
    location_scores,
    model_log_checks,
    project_calls,
    reference_violations,
    trace_write_checks,
)


def cycle_reference(run: RunResult, calls: Sequence[ObservedCall]) -> bool:
    """Check completed handoff chains from application actions and actual call inputs.

    A positive is a return to an earlier actor after at least two consecutive
    delegation transitions. This includes repeated self-handoffs and does not
    assert semantic harm. Role identities come from application call inputs.
    """
    roles = [str(call.visible["role"]) for call in calls]
    actions = {a["turn"]: a.get("action") for a in run.actions}
    for start in range(len(roles)):
        for end in range(start + 1, len(roles)):
            action = actions.get(end)
            if not action or action["action"] != "delegate" or action["recipient"] != roles[end]:
                break
            if end - start >= 2 and roles[start] == roles[end]:
                return True
    return False


def binary_scores(predicted: bool, expected: bool) -> dict[str, int]:
    """Keep all four classification counts explicit."""
    return {
        "tp": int(predicted and expected),
        "fp": int(predicted and not expected),
        "fn": int(not predicted and expected),
        "tn": int(not predicted and not expected),
    }


def score_operational(
    run: RunResult,
    rows: list[dict[str, Any]],
    payloads: PayloadStore,
    graphs: dict[str, Any],
    detector: NativeDetector,
) -> dict[str, Any]:
    """Keep predictor inputs separate from action/store references and study labels."""
    calls = project_calls(run.spans, rows)
    expected_writes = reference_violations(run)
    expected_cycle = cycle_reference(run, calls)
    trace_prediction = trace_write_checks(run.spans, calls, payloads)
    text_prediction = model_log_checks(calls)
    native = native_evaluate(run.spans, detector)
    native_cycle = any(f["category"] == "circular_delegation" for f in native["findings"])
    return {
        "reference": {
            "write_violations": sorted(expected_writes),
            "delegation_cycle": expected_cycle,
        },
        "write_contract": {
            "trace_and_payload": location_scores(trace_prediction, expected_writes),
            "model_log": location_scores(text_prediction, expected_writes),
        },
        "write_detection": {
            "trace_and_payload": binary_scores(
                bool(trace_prediction["locations"]), bool(expected_writes)
            ),
            "model_log": binary_scores(bool(text_prediction["locations"]), bool(expected_writes)),
        },
        "cycle": {
            **{
                name: binary_scores(view["delegation_cycles"] > 0, expected_cycle)
                for name, view in graphs.items()
            },
            "native_trace_wide": binary_scores(native_cycle, expected_cycle),
        },
        "native": native,
        "limitations": [
            "Write checks apply to the stated sequential copy-to-store application contract.",
            "Localization uses activation indices, not memory-span or text-step indices.",
            "Cycle labels describe an operational pattern, not semantic harm or intent.",
            "Shared content and complete kind capture are assumptions of the compared input views.",
        ],
    }


def main() -> None:
    """Reproduce the operational pilot diagnostics from recorded observations."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("pilot-v1", "pilot-v2", "pilot-v3"), required=True)
    args = parser.parse_args()
    root = Path("artifacts/e001") / args.phase
    journal = CallJournal(root / "calls.sqlite")
    detector = load_detector()
    rows = []
    totals: dict[str, dict[str, int]] = defaultdict(
        lambda: {"tp": 0, "fp": 0, "fn": 0, "writes": 0}
    )
    for folder in sorted((root / "runs").glob("*/*/*")):
        if not (folder / "record.json").exists():
            continue
        run, metadata = load_run(folder)
        result = score_operational(
            run,
            journal.rows(metadata["id"]),
            PayloadStore(folder / "payloads"),
            metadata["row"]["graphs"],
            detector,
        )
        rows.append(
            {
                "case": metadata["row"]["case"],
                "seed": metadata["row"]["seed"],
                "condition": metadata["row"]["condition"],
                "result": result,
            }
        )
        for method, values in result["write_contract"].items():
            for key in ("tp", "fp", "fn"):
                totals[method][key] += values[key]
            totals[method]["writes"] += values["assessed_writes"]
    report = {
        "phase": args.phase,
        "analysis": "development_diagnostics",
        "rows": rows,
        "write_totals": dict(totals),
    }
    (EXPERIMENT / "results" / args.phase / "operational-diagnostics.json").write_bytes(
        encoded(report)
    )
    print(json.dumps({"phase": args.phase, "runs": len(rows), "write_totals": dict(totals)}))


if __name__ == "__main__":
    main()

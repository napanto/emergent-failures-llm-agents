"""Recompute pilot scores from original effects and audit experimental input leakage."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any

from workloads.corpus import load_hotpotqa

from evaluation.observations import structural_observations
from evaluation.recording import canonical, digest
from evaluation.research_graph import analyze_graphs
from evaluation.research_pilot import CONDITIONS, EXPERIMENT, encoded, load_run
from evaluation.research_recording import CallJournal
from evaluation.research_results import substitution_effects
from evaluation.task_metrics import evaluate_final


def audit(phase: str = "pilot-v1") -> dict[str, Any]:
    """Verify raw-call integrity, prefix boundaries and independently recomputed scores."""
    artifacts = Path("artifacts/e001") / phase
    namespace = f"e001-{phase}"
    manifest = json.loads((artifacts / "manifest.json").read_text())
    original = json.loads(Path("artifacts/e001/pilot-v1/manifest.json").read_text())
    corpus = load_hotpotqa(Path(original["config"]["source"]["path"]))
    cases = {c.task.id: c for c in corpus.cases}
    journal = CallJournal(artifacts / "calls.sqlite")
    public = json.loads((EXPERIMENT / "results" / phase / "runs.json").read_text())
    published = {(r["case"], r["seed"], r["condition"]): r for r in public}
    verified = []
    for block in manifest["blocks"]:
        base = artifacts / "runs" / block["case"] / f"seed-{block['seed']}"
        control, _ = load_run(base / "control")
        control_effects = control.effects()
        for condition in CONDITIONS:
            run, metadata = load_run(base / condition)
            expected_id = f"{namespace}/runs/{block['case']}/seed-{block['seed']}/{condition}"
            assert metadata["id"] == expected_id
            row = metadata["row"]
            assert row == published[block["case"], block["seed"], condition]
            calls = journal.rows(expected_id)
            for ordinal, call in enumerate(calls):
                assert call["ordinal"] == ordinal
                journal.decode(call, call["request"])
                if call["source_run"] is not None:
                    source = journal.rows(call["source_run"])[call["source_ordinal"]]
                    for key in ("request", "completion", "raw", "response_sha256"):
                        assert call[key] == source[key]
            boundary = run.intervention["boundary"]
            shared = sum(c["source_run"] is not None for c in calls)
            expected_prefix = 0
            if condition != "control":
                if boundary is None:
                    expected_prefix = len(calls)
                    for key in ("actions", "memory", "schedule", "final", "outcome", "error"):
                        assert run.effects()[key] == control_effects[key]
                else:
                    expected_prefix = sum(op.endswith(":model") for op in boundary["schedule"])
                    for key in ("actions", "memory", "schedule"):
                        values = control_effects[key]
                        assert isinstance(values, list)
                        assert boundary[key] == values[: len(boundary[key])]
            assert shared == expected_prefix
            assert all(c["source_run"] is not None for c in calls[:shared])
            assert all(c["source_run"] is None for c in calls[shared:])
            assert row["task"] == evaluate_final(run.final, cases[block["case"]].reference)
            assert row["effects"] == substitution_effects(run)
            assert row["graphs"] == analyze_graphs(run)
            assert row["unit"] == block["unit"]
            assert row["turns"] == run.turns
            assert row["model_calls"] == len(calls)
            assert row["shared_prefix_calls"] == shared
            assert row["fresh_calls"] == sum(
                c["source_run"] is None
                and json.loads(c["preflight"] or "{}").get("generation_dispatched", False)
                for c in calls
            )
            assert row["invalid_actions"] == sum("invalid_action" in a for a in run.actions)
            masked = replace(run, spans=structural_observations(run.spans))
            assert analyze_graphs(masked) == row["graphs"]
            verified.append(
                {
                    "case": block["case"],
                    "seed": block["seed"],
                    "condition": condition,
                    "metrics_recomputed": True,
                    "prefix_checked": True,
                    "cache_and_elapsed_time_removal_preserves_graph_scores": True,
                    "row_sha256": digest(canonical(row)),
                }
            )
    with journal.connect() as db:
        calls = [dict(r) for r in db.execute("SELECT * FROM calls")]
    assert len(verified) == 48
    assert all(c["status"] == "received" for c in calls)
    for call in calls:
        journal.decode(call, call["request"])
    token_differences = Counter(
        json.loads(c["completion"])["usage"]["prompt_tokens"]
        - json.loads(c["preflight"])["input_tokens"]
        for c in calls
    )
    assert token_differences == {0: len(calls)}
    start = min(datetime.fromisoformat(c["created"]) for c in calls)
    end = max(datetime.fromisoformat(c["finished"]) for c in calls)
    source_manifest = json.loads((artifacts / "replay-verification.json").read_text())
    archived = [
        artifacts / name
        for name in (
            "manifest.json",
            "backend-evidence.json",
            "runtime-validation.json",
            "calls-recorded.sqlite",
        )
    ]
    archived += [
        p
        for name in ("runs", "quality", "source")
        for p in (artifacts / name).rglob("*")
        if p.is_file()
    ]
    return {
        "primary_runs_checked": len(verified),
        "raw_calls_checked": len(calls),
        "primary_fresh_inference_attempts": sum(r["fresh_calls"] for r in public),
        "primary_shared_calls": sum(r["shared_prefix_calls"] for r in public),
        "all_fresh_inference_attempts": sum(
            c["source_run"] is None
            and json.loads(c["preflight"] or "{}").get("generation_dispatched", False)
            for c in calls
        ),
        "provider_status_counts": dict(Counter(c["status"] for c in calls)),
        "first_call": start.isoformat(),
        "last_call": end.isoformat(),
        "collection_elapsed_seconds": (end - start).total_seconds(),
        "artifact_bytes": sum(p.stat().st_size for p in archived),
        "artifact_scope": (
            "Frozen source, manifests, run payloads/effects/spans and archived journal; "
            "excludes the live journal and logs."
        ),
        "token_preflight_difference_counts": dict(token_differences),
        "offline_replay": source_manifest,
        "observation_contract": {
            "raw_records_unchanged": True,
            "diagnostic_views_remove_injection_and_cache_flags": True,
            "diagnostic_views_use_event_order_instead_of_elapsed_time": True,
            "physical_timing_requires_a_separate_measurement_protocol": True,
            "pilot_graph_scores_unchanged_on_all_primary_runs": True,
        },
        "verified": verified,
    }


def main() -> None:
    """Write the audit separately from the frozen primary results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("pilot-v1", "pilot-v2", "pilot-v3"), default="pilot-v1")
    args = parser.parse_args()
    report = audit(args.phase)
    output = EXPERIMENT / "results" / args.phase / "audit.json"
    output.write_bytes(encoded(report))
    print(
        json.dumps(
            {
                k: report[k]
                for k in (
                    "primary_runs_checked",
                    "raw_calls_checked",
                    "all_fresh_inference_attempts",
                    "primary_shared_calls",
                    "collection_elapsed_seconds",
                    "artifact_bytes",
                )
            }
        )
    )


if __name__ == "__main__":
    main()

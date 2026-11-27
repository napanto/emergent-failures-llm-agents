"""Frozen physical temporal-contract study with exact observation-analysis replay."""

from __future__ import annotations

import argparse
import fcntl
import json
import platform
import random
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean
from typing import Any, cast

import yaml
from emersight.collect import read_jsonl
from workloads.temporal import (
    DEADLINE_NS,
    HORIZON_NS,
    RATE_CONDITIONS,
    RATE_WINDOW_NS,
    RESPONSE_CONDITIONS,
    Delivery,
    Effect,
    Family,
    TemporalContext,
    TemporalRun,
    run_temporal,
)

from evaluation.pilot import percentile
from evaluation.research_pilot import encoded, file_hash, write_once
from evaluation.telemetry_baseline import FILES, load_detector
from evaluation.telemetry_baseline import ROOT as NATIVE_ROOT
from evaluation.telemetry_baseline import evaluate as native_evaluate
from evaluation.temporal_observations import OnlineAssessments, replay, semantic_history
from evaluation.temporal_reference import summarize_run, validate_source

ROOT = Path("artifacts/e011-temporal-contracts")
EXPERIMENT = Path("experiments/e011-temporal-contracts")


def cells() -> list[tuple[int, Family, str]]:
    """Shuffle all conditions within each seed block without using observed outcomes."""
    result = []
    for seed in range(12):
        block: list[tuple[int, Family, str]] = [
            *((seed, "response", c) for c in RESPONSE_CONDITIONS),
            *((seed, "rate", c) for c in RATE_CONDITIONS),
        ]
        random.Random(11011 + seed).shuffle(block)
        result.extend(block)
    return result


def prepare() -> dict[str, Any]:
    """Freeze code, physical timing parameters, input order and upstream comparator."""
    config = yaml.safe_load((EXPERIMENT / "config.yaml").read_text())
    if config != {
        "seeds": list(range(12)),
        "response_conditions": list(RESPONSE_CONDITIONS),
        "rate_conditions": list(RATE_CONDITIONS),
        "response_deadline_ns": DEADLINE_NS,
        "rate_window_ns": RATE_WINDOW_NS,
        "repetitions": 5,
        "horizon_ns": HORIZON_NS,
        "block_order_seed": 11011,
        "bootstrap_seed": 11012,
        "bootstrap_samples": 10000,
    }:
        raise ValueError("temporal study configuration differs from the implemented protocol")
    path = ROOT / "manifest.json"
    if path.exists():
        manifest = json.loads(path.read_text())
        if manifest["config"] != config or manifest["cells"] != [list(c) for c in cells()]:
            raise ValueError("temporal study allocation changed")
        if any(file_hash(Path(p)) != h for p, h in manifest["source_hashes"].items()):
            raise ValueError("temporal study source changed")
        return cast("dict[str, Any]", manifest)
    source = [
        *Path("evaluation").glob("*.py"),
        *Path("workloads").glob("*.py"),
        *Path("../emersight/src/emersight").rglob("*.py"),
        Path("pyproject.toml"),
        Path("uv.lock"),
        EXPERIMENT / "README.md",
        EXPERIMENT / "config.yaml",
        EXPERIMENT / "run.py",
    ]
    for name, expected in FILES.items():
        if file_hash(NATIVE_ROOT / name) != expected:
            raise ValueError("native comparator source changed")
    manifest = {
        "prepared": datetime.now(UTC).isoformat(),
        "python": platform.python_version(),
        "host": {"architecture": platform.machine(), "platform": platform.platform()},
        "clock": "monotonic elapsed nanoseconds mapped to a run-start Unix epoch",
        "config": config,
        "cells": cells(),
        "source_hashes": {str(p): file_hash(p) for p in source},
        "native_source_hashes": FILES,
        "compendium_revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "library_revision": subprocess.check_output(
            ["git", "-C", "../emersight", "rev-parse", "HEAD"], text=True
        ).strip(),
    }
    for p in source:
        relative = (
            Path("library") / p.relative_to("../emersight") if str(p).startswith("../") else p
        )
        write_once(ROOT / "source" / relative, p.read_bytes())
    write_once(path, encoded(manifest))
    return manifest


def load_run(folder: Path) -> tuple[TemporalRun, list[dict[str, Any]]]:
    """Verify immutable raw data before reconstructing a recorded timed execution."""
    manifest = json.loads((folder / "files.json").read_text())
    for name, expected in manifest.items():
        if file_hash(folder / name) != expected:
            raise ValueError("recorded temporal data changed")
    value = json.loads((folder / "execution.json").read_text())
    run = TemporalRun(
        value["seed"],
        value["family"],
        value["condition"],
        TemporalContext(**value["context"]),
        tuple(Effect(**e) for e in value["effects"]),
        tuple(read_jsonl(folder / "source.jsonl")),
        tuple(
            Delivery(d["at_ns"], d["complete_through_ns"], tuple(d["spans"]))
            for d in value["deliveries"]
        ),
    )
    snapshots = json.loads((folder / "assessments.json").read_text())
    return run, snapshots


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Resample complete physical seed blocks; do not count repeated polls as trials."""
    by_cell = {(r["seed"], r["family"], r["condition"]): r for r in rows}
    if set(by_cell) != set(cells()) or len(by_cell) != len(rows):
        raise ValueError("temporal summary requires the complete fixed grid")
    rng = random.Random(11012)
    draws = [rng.choices(range(12), k=12) for _ in range(10000)]
    summaries = []
    for family, conditions in (("response", RESPONSE_CONDITIONS), ("rate", RATE_CONDITIONS)):
        for condition in conditions:
            selected = [by_cell[seed, family, condition] for seed in range(12)]
            methods = {}
            for method in selected[0]["methods"]:
                values = [r["methods"][method] for r in selected]
                result = {k: sum(v[k] for v in values) for k in ("tp", "fp", "fn", "tn")}
                for key in ("assessed", "correct", "ever_false_violation", "query_processing_ns"):
                    series = [float(v[key]) for v in values]
                    samples = [mean(series[i] for i in draw) for draw in draws]
                    result[key] = {
                        "mean": mean(series),
                        "ci_low": percentile(samples, 0.025),
                        "ci_high": percentile(samples, 0.975),
                        "degenerate_interval": len(set(samples)) == 1,
                    }
                delays = [
                    v["violation_delay_ns"] for v in values if v["violation_delay_ns"] is not None
                ]
                result["violation_delay_ns"] = {
                    "defined_runs": len(delays),
                    "mean": mean(delays) if delays else None,
                    "min": min(delays) if delays else None,
                    "max": max(delays) if delays else None,
                }
                result["unassessed_runs"] = sum(v["verdict"] == "unassessed" for v in values)
                result["pending_runs"] = sum(v["verdict"] == "pending" for v in values)
                methods[method] = result
            comparisons = {}
            comparators = (
                ("arrival_clock", "unkeyed_response")
                if family == "response"
                else ("native_trace_count",)
            )
            for comparator in comparators:
                differences = [
                    float(row["methods"]["full"]["correct"])
                    - float(
                        row["methods"][comparator]["correct"]
                        if family == "response"
                        else row["native_positive"] == row["reference"]["violated"]
                    )
                    for row in selected
                ]
                samples = [mean(differences[i] for i in draw) for draw in draws]
                comparisons[comparator] = {
                    "difference": mean(differences),
                    "ci_low": percentile(samples, 0.025),
                    "ci_high": percentile(samples, 0.975),
                }
            native_counts = None
            if family == "rate":
                native_counts = {
                    "tp": sum(
                        r["native_positive"] and r["reference"]["violated"] for r in selected
                    ),
                    "fp": sum(
                        r["native_positive"] and not r["reference"]["violated"] for r in selected
                    ),
                    "fn": sum(
                        not r["native_positive"] and r["reference"]["violated"] for r in selected
                    ),
                    "tn": sum(
                        not r["native_positive"] and not r["reference"]["violated"]
                        for r in selected
                    ),
                }
            summaries.append(
                {
                    "family": family,
                    "condition": condition,
                    "runs": 12,
                    "reference_violations": sum(r["reference"]["violated"] for r in selected),
                    "methods": methods,
                    "native_positive_runs": sum(r.get("native_positive", False) for r in selected),
                    "native_counts": native_counts,
                    "paired_full_minus_comparator_agreement": comparisons,
                }
            )
    return {
        "physical_executions": len(rows),
        "seed_blocks": 12,
        "cells": summaries,
        "scope": (
            "Finite timed seam contracts on one host; no permanent-deadlock, "
            "infinite-retry or semantic-harm claim."
        ),
    }


def main() -> None:
    """Explicitly prepare or record timed operations, otherwise replay observations."""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--record", action="store_true")
    mode.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / "execution.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prepare()
        if args.prepare_only:
            print(json.dumps({"physical_executions": 120, "seed_blocks": 12}))
            return
        detector = load_detector()
        rows = []
        for seed, family, condition in cells():
            folder = ROOT / "runs" / family / condition / f"seed-{seed}"
            if (folder / "files.json").exists():
                run, observations = load_run(folder)
            elif args.record:
                if folder.exists():
                    raise RuntimeError("retain incomplete timed trial; no automatic repetition")
                folder.mkdir(parents=True)
                observer = OnlineAssessments()
                run = run_temporal(seed, family, condition, observer.receive, journal=folder)
                observations = observer.snapshots
                write_once(folder / "execution.json", encoded(run.metadata()))
                write_once(
                    folder / "source.jsonl",
                    "".join(r.model_dump_json() + "\n" for r in run.records).encode(),
                )
                write_once(folder / "assessments.json", encoded(observations))
                write_once(
                    folder / "files.json", encoded({p.name: file_hash(p) for p in folder.iterdir()})
                )
            else:
                raise RuntimeError("temporal replay requires completed original recordings")
            validate_source(run)
            repeated = replay(run)
            if encoded(semantic_history(repeated)) != encoded(semantic_history(observations)):
                raise ValueError("temporal verdict or evidence history changed during replay")
            row = summarize_run(run, observations)
            if family == "rate":
                observed = {ident for frame in run.deliveries for ident in frame.spans}
                spans = [
                    r
                    for r in run.records
                    if r.span_id in observed
                    and run.context.since_ns <= r.end_ns <= run.context.until_ns
                ]
                native = native_evaluate(spans, detector)
                row["native_positive"] = any(
                    f["category"] == "infinite_retry" for f in native["findings"]
                )
            rows.append(row)
            print(json.dumps({"completed": len(rows), "total": 120}), flush=True)
        prepare()
        for family, conditions in (("response", RESPONSE_CONDITIONS), ("rate", RATE_CONDITIONS)):
            for condition in conditions:
                selected = sorted(
                    (r for r in rows if r["family"] == family and r["condition"] == condition),
                    key=lambda r: r["seed"],
                )
                write_once(EXPERIMENT / "results" / f"{family}-{condition}.json", encoded(selected))
        write_once(EXPERIMENT / "results/summary.json", encoded(summarize(rows)))
        print(
            json.dumps({"temporal_study_complete": True, "physical_executions": len(rows)}),
            flush=True,
        )


if __name__ == "__main__":
    main()

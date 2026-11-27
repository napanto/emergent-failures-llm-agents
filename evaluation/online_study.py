"""Paired native online reconstruction and deferred analysis on recorded trajectories."""

from __future__ import annotations

import argparse
import fcntl
import gc
import json
import os
import platform
import random
import sqlite3
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean
from typing import Any

import yaml
from emersight.graph import CausalGraph
from workloads.corpus import load_hotpotqa
from workloads.research import run_task

from evaluation.online_graph import (
    LiveGraph,
    delayed_order,
    observations,
    relations,
    verify_prefixes,
)
from evaluation.overhead import TapeModel
from evaluation.pilot import percentile
from evaluation.portability import FRAMEWORKS, wilson
from evaluation.research_graph import graph_signature
from evaluation.research_pilot import CONDITIONS, encoded, file_hash, load_run, write_once
from evaluation.task_metrics import evaluate_final

ROOT = Path("artifacts/e012-online-reconstruction")
EXPERIMENT = Path("experiments/e012-online-reconstruction")


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Resample complete question groups while retaining conditions and timing repetitions."""
    groups = sorted({r["case"] for r in rows})
    identities = {
        (r["case"], r["condition"], r["framework"], r["mode"], r["repetition"]) for r in rows
    }
    if len(groups) != 12 or len(identities) != len(rows) or len(rows) != 576:
        raise ValueError("online analysis requires the complete paired grid")
    rng = random.Random(12014)
    draws = [rng.choices(groups, k=len(groups)) for _ in range(10000)]
    summaries = []
    for framework in FRAMEWORKS:
        for mode in ("deferred", "online"):
            selected = [r for r in rows if r["framework"] == framework and r["mode"] == mode]
            successful = sum(
                all(r["conformant"] for r in selected if r["case"] == case) for case in groups
            )
            timing = {}
            paired = {}
            for metric in ("application_ns", "graph_finalize_ns", "ready_ns"):
                values = {
                    case: mean(r[metric] for r in selected if r["case"] == case) for case in groups
                }
                samples = [mean(values[case] for case in draw) for draw in draws]
                timing[metric] = {
                    "mean": mean(values.values()),
                    "ci_low": percentile(samples, 0.025),
                    "ci_high": percentile(samples, 0.975),
                }
                if mode == "online":
                    base = {
                        case: mean(
                            r[metric]
                            for r in rows
                            if r["framework"] == framework
                            and r["mode"] == "deferred"
                            and r["case"] == case
                        )
                        for case in groups
                    }
                    differences = {case: values[case] - base[case] for case in groups}
                    samples = [mean(differences[case] for case in draw) for draw in draws]
                    paired[metric] = {
                        "difference": mean(differences.values()),
                        "ci_low": percentile(samples, 0.025),
                        "ci_high": percentile(samples, 0.975),
                    }
            summaries.append(
                {
                    "framework": framework,
                    "mode": mode,
                    "executions": len(selected),
                    "conformant_executions": sum(r["conformant"] for r in selected),
                    "complete_question_groups": successful,
                    "question_group_wilson_95": wilson(successful, len(groups)),
                    "timing": timing,
                    "online_minus_deferred": paired,
                }
            )
    return {
        "native_executions": len(rows),
        "question_groups": len(groups),
        "conditions": 4,
        "timing_repetitions": 3,
        "configurations": summaries,
        "scope": (
            "Recorded-response native execution and explicit online relations; "
            "no fresh accuracy, bounded-memory or general framework-equivalence claim."
        ),
    }


def main() -> None:
    """Freeze, measure or reproduce the online reconstruction study without inference."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    config = yaml.safe_load((EXPERIMENT / "config.yaml").read_text())
    if config != {
        "source_phase": "pilot-v3",
        "question_groups": 12,
        "frameworks": list(FRAMEWORKS),
        "conditions": list(CONDITIONS),
        "modes": ["deferred", "online"],
        "repetitions": 3,
        "cpu": 31,
        "order_seed": 12012,
        "bootstrap_seed": 12014,
        "bootstrap_samples": 10000,
    }:
        raise ValueError("online study configuration differs from its implementation")
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / "execution.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        source = args.source_root / "artifacts/e001/pilot-v3"
        pilot = json.loads((source / "manifest.json").read_text())
        if len(pilot["blocks"]) != 12 or len({b["case"] for b in pilot["blocks"]}) != 12:
            raise ValueError("the fixed twelve-question cohort is required")
        replay_proof = json.loads((source / "replay-verification.json").read_text())
        if not replay_proof["networking_disabled"] or not replay_proof["byte_identical"]:
            raise ValueError("source pilot lacks verified reproduction")
        if pilot["original_manifest_sha256"] != file_hash(
            args.source_root / "artifacts/e001/pilot-v1/manifest.json"
        ):
            raise ValueError("source corpus provenance changed")
        origin = json.loads(
            (args.source_root / "artifacts/e001/pilot-v1/manifest.json").read_text()
        )
        corpus_path = args.source_root / origin["config"]["source"]["path"]
        corpus = {c.task.id: c for c in load_hotpotqa(corpus_path).cases}
        code = [
            *Path("evaluation").glob("*.py"),
            *Path("workloads").glob("*.py"),
            *Path("../emersight/src/emersight").rglob("*.py"),
            Path("pyproject.toml"),
            Path("uv.lock"),
            EXPERIMENT / "README.md",
            EXPERIMENT / "config.yaml",
            EXPERIMENT / "run.py",
        ]
        identity = {
            "config": config,
            "source_hashes": {str(p): file_hash(p) for p in code},
            "input_manifest_sha256": file_hash(source / "manifest.json"),
            "corpus_sha256": file_hash(corpus_path),
        }
        manifest_path = ROOT / "manifest.json"
        if manifest_path.exists():
            saved = json.loads(manifest_path.read_text())
            if any(saved[k] != v for k, v in identity.items()):
                raise ValueError("online study source changed")
        else:
            saved = {
                **identity,
                "prepared": datetime.now(UTC).isoformat(),
                "python": platform.python_version(),
                "compendium_revision": subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], text=True
                ).strip(),
                "library_revision": subprocess.check_output(
                    ["git", "-C", "../emersight", "rev-parse", "HEAD"], text=True
                ).strip(),
            }
            for p in code:
                relative = (
                    Path("library") / p.relative_to("../emersight")
                    if str(p).startswith("../")
                    else p
                )
                write_once(ROOT / "source" / relative, p.read_bytes())
            write_once(manifest_path, encoded(saved))
        if args.prepare_only:
            print(json.dumps({"native_executions": 576, "question_groups": 12}))
            return
        if config["cpu"] not in os.sched_getaffinity(0):
            raise ValueError("the fixed measurement CPU is not available")
        os.sched_setaffinity(0, {config["cpu"]})
        rows = []
        prefix_rows = []
        rng = random.Random(config["order_seed"])
        with sqlite3.connect(f"file:{source.resolve()}/calls.sqlite?mode=ro", uri=True) as db:
            db.row_factory = sqlite3.Row
            if args.record:
                first = pilot["blocks"][0]
                expected, metadata = load_run(
                    source / "runs" / first["case"] / f"seed-{first['seed']}" / "control"
                )
                calls = [
                    dict(r)
                    for r in db.execute(
                        "SELECT * FROM calls WHERE run=? ORDER BY ordinal", (metadata["id"],)
                    )
                ]
                for framework in FRAMEWORKS:
                    for mode in ("deferred", "online"):
                        tape = TapeModel(calls)
                        consumer = LiveGraph()
                        warm = run_task(
                            corpus[first["case"]].task,
                            tape,
                            seed=first["seed"],
                            version=4,
                            exact_titles=True,
                            framework=framework,
                            replay_order=expected.schedule,
                            on_span=consumer.receive if mode == "online" else None,
                        )
                        if tape.used != len(calls) or encoded(warm.effects()) != encoded(
                            expected.effects()
                        ):
                            raise ValueError("warm-up changes recorded requests or effects")
                        if mode == "online":
                            consumer.builder.snapshot()
            for block in pilot["blocks"]:
                case = corpus[block["case"]]
                for condition in CONDITIONS:
                    original, metadata = load_run(
                        source / "runs" / block["case"] / f"seed-{block['seed']}" / condition
                    )
                    calls = [
                        dict(r)
                        for r in db.execute(
                            "SELECT * FROM calls WHERE run=? ORDER BY ordinal", (metadata["id"],)
                        )
                    ]
                    for framework in FRAMEWORKS:
                        for repetition in range(3):
                            modes = ["deferred", "online"]
                            rng.shuffle(modes)
                            for mode in modes:
                                folder = (
                                    ROOT
                                    / "runs"
                                    / block["case"]
                                    / condition
                                    / framework
                                    / mode
                                    / str(repetition)
                                )
                                if (folder / "record.json").exists():
                                    run, stored = load_run(folder)
                                    row = stored["row"]
                                elif args.record:
                                    if folder.exists():
                                        raise RuntimeError("incomplete measured execution retained")
                                    folder.mkdir(parents=True)
                                    model = TapeModel(calls)
                                    consumer = LiveGraph()
                                    gc.collect()
                                    start = time.perf_counter_ns()
                                    run = run_task(
                                        case.task,
                                        model,
                                        seed=block["seed"],
                                        condition=condition,
                                        version=4,
                                        exact_titles=True,
                                        framework=framework,
                                        replay_order=original.schedule,
                                        on_span=consumer.receive if mode == "online" else None,
                                    )
                                    application_ns = time.perf_counter_ns() - start
                                    start = time.perf_counter_ns()
                                    graph = (
                                        consumer.builder.snapshot()
                                        if mode == "online"
                                        else CausalGraph([observations(r) for r in run.spans])
                                    )
                                    finalize_ns = time.perf_counter_ns() - start
                                    row = {
                                        "case": block["case"],
                                        "seed": block["seed"],
                                        "condition": condition,
                                        "framework": framework,
                                        "mode": mode,
                                        "repetition": repetition,
                                        "application_ns": application_ns,
                                        "graph_finalize_ns": finalize_ns,
                                        "ready_ns": application_ns + finalize_ns,
                                        "requests_match": model.used == len(calls),
                                        "effects_match": encoded(run.effects())
                                        == encoded(original.effects()),
                                        "task_match": evaluate_final(run.final, case.reference)
                                        == evaluate_final(original.final, case.reference),
                                        "original_graph_match": encoded(graph_signature(run.spans))
                                        == encoded(graph_signature(original.spans)),
                                        "incremental_batch_match": relations(graph)
                                        == relations(
                                            CausalGraph([observations(r) for r in run.spans])
                                        ),
                                        "consumer_errors": consumer.errors,
                                        "spans": len(run.spans),
                                    }
                                    row["conformant"] = not consumer.errors and all(
                                        row[k]
                                        for k in (
                                            "requests_match",
                                            "effects_match",
                                            "task_match",
                                            "original_graph_match",
                                            "incremental_batch_match",
                                        )
                                    )
                                    write_once(folder / "effects.json", encoded(run.effects()))
                                    write_once(
                                        folder / "spans.jsonl",
                                        "".join(
                                            r.model_dump_json() + "\n" for r in run.spans
                                        ).encode(),
                                    )
                                    write_once(folder / "ingestion.json", encoded(consumer.steps))
                                    write_once(
                                        folder / "record.json",
                                        encoded(
                                            {
                                                "row": row,
                                                "files": {
                                                    p.name: file_hash(p) for p in folder.iterdir()
                                                },
                                            }
                                        ),
                                    )
                                else:
                                    raise RuntimeError(
                                        "online replay requires completed measurements"
                                    )
                                if mode == "online" and repetition == 0:
                                    observed = [observations(r) for r in run.spans]
                                    checked = {
                                        "direct": verify_prefixes(run, observed),
                                        "reordered": verify_prefixes(
                                            run, delayed_order(observed, block["seed"])
                                        ),
                                    }
                                    write_once(folder / "prefix-checks.json", encoded(checked))
                                    prefix_rows.append(
                                        {
                                            "case": block["case"],
                                            "condition": condition,
                                            "framework": framework,
                                            **checked,
                                        }
                                    )
                                rows.append(row)
                                print(
                                    json.dumps(
                                        {
                                            "completed": len(rows),
                                            "total": 576,
                                            "conformant": row["conformant"],
                                        }
                                    ),
                                    flush=True,
                                )
        if any(file_hash(Path(p)) != h for p, h in identity["source_hashes"].items()):
            raise ValueError("source changed during measurement")
        for framework in FRAMEWORKS:
            for mode in ("deferred", "online"):
                selected = [r for r in rows if r["framework"] == framework and r["mode"] == mode]
                write_once(EXPERIMENT / "results" / f"{framework}-{mode}.json", encoded(selected))
        summary = summarize(rows)
        summary["prefix_configurations"] = [
            {
                "framework": framework,
                "delivery": delivery,
                "executions": len(selected),
                **{
                    key: sum(row[delivery][key] for row in selected)
                    for key in (
                        "prefixes",
                        "batch_mismatched_prefixes",
                        "false_data_edge_prefix_occurrences",
                        "missed_available_data_edge_prefix_occurrences",
                        "reference_data_edges",
                        "data_edges_available_before_final_span",
                    )
                },
                "pending_peak": {
                    key: max(row[delivery]["pending_peak"][key] for row in selected)
                    for key in ("containment", "causes", "data")
                },
                "final_pending_max": {
                    key: max(row[delivery]["final_pending"][key] for row in selected)
                    for key in ("containment", "causes", "data")
                },
            }
            for framework in FRAMEWORKS
            for selected in [[r for r in prefix_rows if r["framework"] == framework]]
            for delivery in ("direct", "reordered")
        ]
        write_once(EXPERIMENT / "results/prefix-checks.json", encoded(prefix_rows))
        write_once(EXPERIMENT / "results/summary.json", encoded(summary))
        print(
            json.dumps({"online_study_complete": True, "native_executions": len(rows)}), flush=True
        )


if __name__ == "__main__":
    main()

"""Matched physical overhead measurements using strictly recorded W1 responses."""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import random
import resource
import sqlite3
import subprocess
import tempfile
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean
from typing import Any, cast

import yaml
from emersight.collect import PayloadStore
from emersight.detect import circular_delegation
from emersight.graph import CausalGraph
from emersight.replay import Completion, Message, Params
from workloads.corpus import CorpusCase, load_hotpotqa
from workloads.research import RunResult, run_task
from workloads.research_observation import Mode

from evaluation.pilot import percentile
from evaluation.recording import canonical
from evaluation.research_pilot import file_hash, load_run, write_once
from evaluation.research_recording import MODEL, CallJournal, PairingError, request_body

EXPERIMENT = Path("experiments/e007-overhead")
OUTPUT = Path("artifacts/e007-overhead")
METHODS = ("disabled", "uncollected", "full", "full_payload")


class TapeModel:
    """Replay validated completions with exact per-call request checking."""

    model_id = MODEL

    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.requests = [row["request"] for row in rows]
        self.completions = [CallJournal.decode(row, row["request"]) for row in rows]
        self.used = 0

    def complete(self, messages: Sequence[Message], params: Params | None = None) -> Completion:
        """Fail on changed prompts, changed parameters or extra model calls."""
        body = canonical(request_body(messages, params or Params()))
        if self.used >= len(self.requests) or self.requests[self.used] != body:
            raise PairingError("the measured workload changed a recorded request")
        result = self.completions[self.used]
        self.used += 1
        return result


def semantic_effects(run: RunResult) -> dict[str, object]:
    """Exclude only the scheduler log, which disabled observation does not produce."""
    effects = run.effects()
    del effects["schedule"]
    return effects


def measured_run(
    case: CorpusCase,
    seed: int,
    method: str,
    calls: list[dict[str, Any]],
    expected: RunResult,
    destination: Path,
) -> dict[str, Any]:
    """Time the same complete invocation, then independently verify its effects."""
    if method not in METHODS:
        raise ValueError("unknown overhead method")
    mode = cast(Mode, "full" if method == "full_payload" else method)
    model = TapeModel(calls)
    payloads = PayloadStore(destination / "payloads") if method == "full_payload" else None
    gc.collect()
    before = resource.getrusage(resource.RUSAGE_SELF)
    cpu_start = time.process_time_ns()
    wall_start = time.perf_counter_ns()
    run = run_task(
        case.task,
        model,
        seed=seed,
        version=4,
        exact_titles=True,
        observation=mode,
        payloads=payloads,
    )
    wall = time.perf_counter_ns() - wall_start
    cpu = time.process_time_ns() - cpu_start
    after = resource.getrusage(resource.RUSAGE_SELF)
    if model.used != len(calls) or semantic_effects(run) != semantic_effects(expected):
        raise PairingError("the measured invocation changed the recorded effects or call count")
    if mode != "disabled" and run.schedule != expected.schedule:
        raise PairingError("enabled wrappers changed the original seam schedule")
    serialization_start = time.perf_counter_ns()
    serialized = "".join(r.model_dump_json(exclude_defaults=True) + "\n" for r in run.spans)
    serialization_wall = time.perf_counter_ns() - serialization_start
    graph_wall = detection_wall = None
    edges = findings = None
    if run.spans:
        graph_start = time.perf_counter_ns()
        graph = CausalGraph(run.spans, infer_missing_causes=True)
        graph_wall = time.perf_counter_ns() - graph_start
        detection_start = time.perf_counter_ns()
        findings = len(circular_delegation(graph))
        detection_wall = time.perf_counter_ns() - detection_start
        edges = len(graph.edges())
    return {
        "method": method,
        "case": case.task.id,
        "kind": case.kind,
        "workload_seed": seed,
        "wall_ns": wall,
        "cpu_ns": cpu,
        "voluntary_switches": after.ru_nvcsw - before.ru_nvcsw,
        "involuntary_switches": after.ru_nivcsw - before.ru_nivcsw,
        "calls": model.used,
        "turns": run.turns,
        "spans": len(run.spans),
        "span_jsonl_bytes": len(serialized.encode()),
        "payload_bytes": sum(p.stat().st_size for p in destination.rglob("*.json")),
        "serialization_wall_ns": serialization_wall if run.spans else None,
        "graph_wall_ns": graph_wall,
        "detection_wall_ns": detection_wall,
        "graph_edges": edges,
        "cycle_findings": findings,
        "effects_match": True,
        "requests_match": True,
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Use paired measurement-seed blocks, keeping all recorded cases together."""
    seeds = sorted({r["measurement_seed"] for r in rows})
    cases = sorted({r["case"] for r in rows})
    repetitions = sorted({r["repetition"] for r in rows})
    unique = {(r["measurement_seed"], r["case"], r["method"], r["repetition"]) for r in rows}
    if len(rows) != len(unique) or len(rows) != len(seeds) * len(cases) * len(METHODS) * len(
        repetitions
    ):
        raise ValueError("overhead analysis requires its complete paired measurement grid")
    rng = random.Random(20260915)
    draws = [rng.choices(seeds, k=len(seeds)) for _ in range(10000)]

    def confidence(values: list[float]) -> dict[str, float]:
        return {"ci_low": percentile(values, 0.025), "ci_high": percentile(values, 0.975)}

    results = []
    for method in METHODS:
        selected = [r for r in rows if r["method"] == method]
        item: dict[str, Any] = {"method": method, "measurements": len(selected)}
        for metric in (
            "wall_ns",
            "cpu_ns",
            "spans",
            "span_jsonl_bytes",
            "payload_bytes",
            "serialization_wall_ns",
            "graph_wall_ns",
            "detection_wall_ns",
        ):
            available = [r for r in selected if r[metric] is not None]
            item[metric] = mean(r[metric] for r in available) if available else None
        for metric in ("wall_ns", "cpu_ns"):
            by_seed = {
                s: mean(r[metric] for r in selected if r["measurement_seed"] == s) for s in seeds
            }
            reference = {
                s: mean(
                    r[metric]
                    for r in rows
                    if r["method"] == "disabled" and r["measurement_seed"] == s
                )
                for s in seeds
            }
            differences = [mean(by_seed[s] - reference[s] for s in draw) for draw in draws]
            ratios = [
                mean(by_seed[s] for s in draw) / mean(reference[s] for s in draw) for draw in draws
            ]
            item[metric + "_difference"] = {
                "mean": mean(by_seed[s] - reference[s] for s in seeds),
                **confidence(differences),
            }
            item[metric + "_ratio"] = {
                "mean": mean(by_seed.values()) / mean(reference.values()),
                **confidence(ratios),
            }
        results.append(item)
    return {
        "recorded_cases": len(cases),
        "measurement_seeds": len(seeds),
        "repetitions_per_cell": len(repetitions),
        "measurements": len(rows),
        "methods": results,
        "bootstrap": "10000 paired measurement-seed blocks; all cases and repetitions retained",
        "limitations": [
            "Timing covers an offline invocation including provider setup and graph compilation.",
            "Inference is a strict in-memory response tape; ratios are not live API slowdowns.",
            "Disabled observation still includes the common independent effect ledger.",
            "Payload directories start empty; within-run content deduplication remains enabled.",
            "Intervals describe timing variation on these development trajectories and this host.",
            "Other host activity can affect wall time and filesystem performance.",
            "Span serialization, graph construction and cycle detection are measured separately.",
            "Durations are new physical measurements, not replayed historical timestamps.",
        ],
    }


def environment() -> dict[str, Any]:
    """Describe reproducibility-relevant host state without hostnames or user paths."""
    model = next(
        (
            line.split(":", 1)[1].strip()
            for line in Path("/proc/cpuinfo").read_text().splitlines()
            if line.startswith("model name")
        ),
        platform.machine(),
    )
    return {
        "machine": platform.machine(),
        "cpu_model": model,
        "kernel": platform.release(),
        "python": platform.python_version(),
        "affinity": sorted(os.sched_getaffinity(0)),
        "cpu_policy": {
            str(cpu): {
                name: path.read_text().strip() if path.exists() else None
                for name, path in {
                    "thread_siblings": Path(
                        f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list"
                    ),
                    "governor": Path(f"/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_governor"),
                }.items()
            }
            for cpu in os.sched_getaffinity(0)
        },
        "load_average": list(os.getloadavg()),
        "gc_enabled": gc.isenabled(),
        "gc_threshold": gc.get_threshold(),
        "wall_clock": vars(time.get_clock_info("perf_counter")),
        "cpu_clock": vars(time.get_clock_info("process_time")),
    }


def export_measurements(source: Path, destination: Path) -> None:
    """Write bounded per-configuration shards without changing any recorded line."""
    lines = source.read_bytes().splitlines(keepends=True)
    grouped: dict[str, list[bytes]] = {method: [] for method in METHODS}
    for line in lines:
        row = json.loads(line)
        grouped[row["method"]].append(line)
    if any(not values for values in grouped.values()):
        raise ValueError("every overhead configuration must have recorded measurements")
    for method, values in grouped.items():
        write_once(destination / f"{method}.jsonl", b"".join(values))
    combined = destination / "measurements.jsonl"
    if combined.exists():
        if combined.read_bytes() != source.read_bytes():
            raise PairingError("the combined export differs from the archived raw measurements")
        combined.unlink()


def main() -> None:
    """Freeze source/configuration, execute the randomized grid and retain every timing."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-root",
        type=Path,
        required=True,
        help="compendium containing the original completed pilot artifacts",
    )
    parser.add_argument("--cpu", type=int, required=True)
    args = parser.parse_args()
    config = yaml.safe_load((EXPERIMENT / "config.yaml").read_text())
    if config != {
        "source_phase": "pilot-v3",
        "measurement_seeds": list(range(12)),
        "methods": list(METHODS),
        "repetitions": 5,
        "warmup_passes": 1,
        "bootstrap_samples": 10000,
        "bootstrap_seed": 20260915,
    }:
        raise ValueError("overhead configuration differs from its implemented protocol")
    if args.cpu not in os.sched_getaffinity(0):
        raise ValueError("selected CPU is outside the process affinity")
    os.sched_setaffinity(0, {args.cpu})
    output_rows = OUTPUT / "measurements.jsonl"
    if (OUTPUT / "manifest.json").exists() or output_rows.exists():
        raise ValueError("a measurement collection already exists; raw timings are never replaced")
    phase = args.source_root / "artifacts/e001/pilot-v3"
    manifest = json.loads((phase / "manifest.json").read_text())
    proof = json.loads((phase / "replay-verification.json").read_text())
    if not proof["networking_disabled"] or not proof["byte_identical"]:
        raise ValueError("the source pilot is not replay-verified")
    original_manifest = args.source_root / "artifacts/e001/pilot-v1/manifest.json"
    if file_hash(original_manifest) != manifest["original_manifest_sha256"]:
        raise PairingError("the original corpus manifest differs from the verified pilot")
    original_config = json.loads(original_manifest.read_text())["config"]
    corpus_path = args.source_root / original_config["source"]["path"]
    corpus = {case.task.id: case for case in load_hotpotqa(corpus_path).cases}
    cases = []
    input_hashes = {
        "pilot_manifest": file_hash(phase / "manifest.json"),
        "corpus": file_hash(corpus_path),
        "original_manifest": file_hash(original_manifest),
        "pilot_replay_proof": file_hash(phase / "replay-verification.json"),
    }
    with sqlite3.connect(f"file:{phase.resolve()}/calls.sqlite?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        for block in manifest["blocks"]:
            folder = phase / "runs" / block["case"] / f"seed-{block['seed']}" / "control"
            original, metadata = load_run(folder)
            calls = [
                dict(r)
                for r in db.execute(
                    "SELECT * FROM calls WHERE run=? ORDER BY ordinal", (metadata["id"],)
                )
            ]
            cases.append((corpus[block["case"]], block["seed"], calls, original))
            input_hashes[block["case"] + "/record.json"] = file_hash(folder / "record.json")
    sources = [
        *Path("workloads").glob("*.py"),
        *Path("evaluation").glob("*.py"),
        *Path("../emersight/src/emersight").rglob("*.py"),
        Path("uv.lock"),
        Path("pyproject.toml"),
        EXPERIMENT / "config.yaml",
        EXPERIMENT / "README.md",
    ]
    source_hashes = {str(path): file_hash(path) for path in sources}
    snapshot = {
        "started": datetime.now(UTC).isoformat(),
        "config": config,
        "source_hashes": source_hashes,
        "input_hashes": input_hashes,
        "environment": environment(),
        "compendium_revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "library_revision": subprocess.check_output(
            ["git", "-C", "../emersight", "rev-parse", "HEAD"], text=True
        ).strip(),
    }
    for path in sources:
        relative = (
            Path("library") / path.relative_to("../emersight")
            if str(path).startswith("../")
            else path
        )
        write_once(OUTPUT / "source" / relative, path.read_bytes())
    write_once(
        OUTPUT / "manifest.json", (json.dumps(snapshot, indent=2, sort_keys=True) + "\n").encode()
    )
    rows = []
    with tempfile.TemporaryDirectory(prefix="payloads-", dir=OUTPUT) as temporary:
        temporary_root = Path(temporary)
        for index, (case, seed, calls, original) in enumerate(cases):
            for method in METHODS:
                measured_run(
                    case, seed, method, calls, original, temporary_root / f"warm-{index}-{method}"
                )
        for measurement_seed in config["measurement_seeds"]:
            cells = [(i, method) for i in range(len(cases)) for method in METHODS]
            random.Random(measurement_seed).shuffle(cells)
            for index, method in cells:
                case, seed, calls, original = cases[index]
                for repetition in range(config["repetitions"]):
                    destination = (
                        temporary_root / f"{measurement_seed}-{index}-{method}-{repetition}"
                    )
                    row = measured_run(case, seed, method, calls, original, destination)
                    row.update(measurement_seed=measurement_seed, repetition=repetition)
                    with output_rows.open("a") as stream:
                        stream.write(json.dumps(row, sort_keys=True) + "\n")
                    rows.append(row)
            print(
                json.dumps({"measurement_seed": measurement_seed, "measurements": len(rows)}),
                flush=True,
            )
    if any(file_hash(Path(name)) != expected for name, expected in source_hashes.items()):
        raise PairingError("measurement source changed during collection")
    result = summarize(rows)
    result["environment_after"] = environment()
    EXPERIMENT.joinpath("results").mkdir(exist_ok=True)
    export_measurements(output_rows, EXPERIMENT / "results")
    write_once(
        EXPERIMENT / "results/summary.json",
        (json.dumps(result, indent=2, sort_keys=True) + "\n").encode(),
    )
    print(json.dumps({"complete": True, "measurements": len(rows)}), flush=True)


if __name__ == "__main__":
    main()

"""Physical graph-analysis scaling with equal reconstruction targets and pinned inputs."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import random
import subprocess
import time
import tracemalloc
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean
from typing import Any

import yaml
from emersight.detect import circular_delegation
from emersight.graph import CausalGraph, EdgeKind
from emersight.model import Signal, without

from evaluation.graph_fixture import Fixture, generate
from evaluation.overhead import environment
from evaluation.pilot import percentile
from evaluation.research_graph import genai_memory_view, infer_ordered_memory
from evaluation.research_pilot import encoded, file_hash, write_once

ROOT = Path("artifacts/e008-graph-scaling")
EXPERIMENT = Path("experiments/e008-graph-scaling")
METHODS = ("full", "without_causal", "genai_memory_ordering")
SIZES = (20, 200, 2000, 20000)


def analyze(fixture: Fixture, method: str) -> tuple[dict[str, Any], CausalGraph]:
    """Time preparation, reconstruction and two queries independently of verification."""
    wall, cpu = time.perf_counter_ns(), time.process_time_ns()
    if method == "full":
        records = list(fixture.records)
    elif method == "without_causal":
        records = without(fixture.records, [Signal.CAUSAL])
    elif method == "genai_memory_ordering":
        records = genai_memory_view(list(fixture.records))
    else:
        raise ValueError("unknown graph scaling view")
    view_wall, view_cpu = time.perf_counter_ns() - wall, time.process_time_ns() - cpu
    wall, cpu = time.perf_counter_ns(), time.process_time_ns()
    graph = CausalGraph(records, infer_missing_causes=True)
    if method == "genai_memory_ordering":
        infer_ordered_memory(graph)
    graph_wall, graph_cpu = time.perf_counter_ns() - wall, time.process_time_ns() - cpu
    wall, cpu = time.perf_counter_ns(), time.process_time_ns()
    findings = circular_delegation(graph)
    cycle_wall, cycle_cpu = time.perf_counter_ns() - wall, time.process_time_ns() - cpu
    wall, cpu = time.perf_counter_ns(), time.process_time_ns()
    provenance = graph.provenance(fixture.query_target)
    provenance_wall, provenance_cpu = time.perf_counter_ns() - wall, time.process_time_ns() - cpu
    return {
        "source_spans": len(fixture.records),
        "retained_spans": len(records),
        "graph_edges": graph.graph.number_of_edges(),
        "cycle_findings": len(findings),
        "provenance_nodes": len(provenance),
        "view_wall_ns": view_wall,
        "view_cpu_ns": view_cpu,
        "graph_wall_ns": graph_wall,
        "graph_cpu_ns": graph_cpu,
        "cycle_wall_ns": cycle_wall,
        "cycle_cpu_ns": cycle_cpu,
        "provenance_wall_ns": provenance_wall,
        "provenance_cpu_ns": provenance_cpu,
        "preparation_and_graph_wall_ns": view_wall + graph_wall,
        "summed_analysis_wall_ns": view_wall + graph_wall + cycle_wall + provenance_wall,
    }, graph


def verify(fixture: Fixture, method: str, graph: CausalGraph, row: dict[str, Any]) -> None:
    """Check equal data reconstruction and the declared control-information difference."""
    if set(graph.edges(EdgeKind.DATA)) != fixture.data_edges:
        raise ValueError("scaling run changes the reference read-from relationships")
    expected_control = set() if method == "genai_memory_ordering" else fixture.control_edges
    if set(graph.edges(EdgeKind.CONTROL)) != expected_control:
        raise ValueError("scaling run changes the declared control relationships")
    if row["cycle_findings"] != int(method != "genai_memory_ordering"):
        raise ValueError("cycle query does not match the declared observation view")


def summarize(rows: list[dict[str, Any]], memory: list[dict[str, Any]]) -> dict[str, Any]:
    """Bootstrap whole generator-seed blocks, averaging repetitions within each seed."""
    seeds = sorted({row["seed"] for row in rows})
    sizes = sorted({row["turns"] for row in rows})
    repetitions = sorted({row["repetition"] for row in rows})
    unique = {(r["seed"], r["turns"], r["method"], r["repetition"]) for r in rows}
    if (
        not rows
        or len(unique) != len(rows)
        or len(rows) != len(seeds) * len(sizes) * len(METHODS) * len(repetitions)
    ):
        raise ValueError("graph scaling requires a complete timing grid")
    memory_keys = {(r["seed"], r["turns"], r["method"]) for r in memory}
    if len(memory_keys) != len(memory) or len(memory) != len(seeds) * len(sizes) * len(METHODS):
        raise ValueError("graph scaling requires a complete independent memory grid")
    rng = random.Random(20260915)
    draws = [rng.choices(seeds, k=len(seeds)) for _ in range(10000)]
    result = []
    comparisons = []
    for turns in sizes:
        for method in METHODS:
            selected = [r for r in rows if r["turns"] == turns and r["method"] == method]
            item: dict[str, Any] = {
                "turns": turns,
                "method": method,
                "source_spans": selected[0]["source_spans"],
                "retained_spans": selected[0]["retained_spans"],
            }
            for field in (
                "view_wall_ns",
                "graph_wall_ns",
                "cycle_wall_ns",
                "provenance_wall_ns",
                "view_cpu_ns",
                "graph_cpu_ns",
                "cycle_cpu_ns",
                "provenance_cpu_ns",
                "preparation_and_graph_wall_ns",
                "summed_analysis_wall_ns",
            ):
                by_seed = {
                    seed: mean(r[field] for r in selected if r["seed"] == seed) for seed in seeds
                }
                distribution = [mean(by_seed[seed] for seed in draw) for draw in draws]
                item[field] = {
                    "mean": mean(by_seed.values()),
                    "ci_low": percentile(distribution, 0.025),
                    "ci_high": percentile(distribution, 0.975),
                }
                if method != "full" and field in {
                    "graph_wall_ns",
                    "preparation_and_graph_wall_ns",
                    "summed_analysis_wall_ns",
                }:
                    reference = {
                        seed: mean(
                            r[field]
                            for r in rows
                            if r["seed"] == seed and r["turns"] == turns and r["method"] == "full"
                        )
                        for seed in seeds
                    }
                    differences = [mean(by_seed[s] - reference[s] for s in draw) for draw in draws]
                    ratios = [
                        mean(by_seed[s] for s in draw) / mean(reference[s] for s in draw)
                        for draw in draws
                    ]
                    comparisons.append(
                        {
                            "turns": turns,
                            "method": method,
                            "reference": "full",
                            "metric": field,
                            "difference": mean(by_seed[s] - reference[s] for s in seeds),
                            "difference_ci": [
                                percentile(differences, 0.025),
                                percentile(differences, 0.975),
                            ],
                            "ratio": mean(by_seed.values()) / mean(reference.values()),
                            "ratio_ci": [percentile(ratios, 0.025), percentile(ratios, 0.975)],
                        }
                    )
            for field in ("graph_edges", "cycle_findings", "provenance_nodes"):
                item[field] = mean(r[field] for r in selected)
            observed = {
                r["seed"]: r["peak_traced_bytes"]
                for r in memory
                if r["turns"] == turns and r["method"] == method
            }
            distribution = [mean(observed[seed] for seed in draw) for draw in draws]
            item["peak_traced_bytes"] = {
                "mean": mean(observed.values()),
                "ci_low": percentile(distribution, 0.025),
                "ci_high": percentile(distribution, 0.975),
            }
            result.append(item)
    return {
        "generator_seeds": len(seeds),
        "timed_invocations": len(rows),
        "memory_passes": len(memory),
        "cells": result,
        "paired_cost_comparisons": comparisons,
        "all_reference_checks_passed": True,
        "limitations": [
            "The generated family has serialized turns, four agents and eight shared keys.",
            "Synthetic timestamps are ordering positions, not inference latencies.",
            "Read-from targets match; control and provenance information differ between views.",
            "Timing covers in-memory analysis, not span ingestion, inference or disk export.",
            "Separate memory passes measure peak traced Python allocations, not total process RSS.",
            "Inputs and reference checks are outside measured analysis windows.",
            "Background host activity and Python allocation behavior affect physical measurements.",
        ],
    }


def main() -> None:
    """Freeze and run the declared scaling grid without using an inference endpoint."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", type=int, required=True)
    args = parser.parse_args()
    config = yaml.safe_load((EXPERIMENT / "config.yaml").read_text())
    if config != {
        "seeds": list(range(12)),
        "turns": list(SIZES),
        "methods": list(METHODS),
        "agents": 4,
        "keys": 8,
        "repetitions": 3,
        "memory_passes_per_cell": 1,
        "bootstrap_samples": 10000,
        "bootstrap_seed": 20260915,
        "arrival_order": "completion",
    }:
        raise ValueError("graph scaling configuration differs from the implemented design")
    if args.cpu not in os.sched_getaffinity(0):
        raise ValueError("requested CPU is not available")
    os.sched_setaffinity(0, {args.cpu})
    if (ROOT / "manifest.json").exists():
        raise ValueError("scaling measurements already exist; preserve their original namespace")
    paths = [
        *Path("evaluation").glob("*.py"),
        *Path("workloads").glob("*.py"),
        *Path("../emersight/src/emersight").rglob("*.py"),
        Path("uv.lock"),
        Path("pyproject.toml"),
        EXPERIMENT / "config.yaml",
        EXPERIMENT / "README.md",
        EXPERIMENT / "run.py",
    ]
    hashes = {str(path): file_hash(path) for path in paths}
    manifest = {
        "started": datetime.now(UTC).isoformat(),
        "config": config,
        "source_hashes": hashes,
        "environment": environment(),
        "compendium_revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "library_revision": subprocess.check_output(
            ["git", "-C", "../emersight", "rev-parse", "HEAD"], text=True
        ).strip(),
    }
    for path in paths:
        relative = (
            Path("library") / path.relative_to("../emersight")
            if str(path).startswith("../")
            else path
        )
        write_once(ROOT / "source" / relative, path.read_bytes())
    write_once(ROOT / "manifest.json", encoded(manifest))
    warmup = generate(SIZES[0], 0)
    for method in METHODS:
        row, graph = analyze(warmup, method)
        verify(warmup, method, graph, row)
        del graph
    rows = []
    memory = []
    inputs = []
    for seed in config["seeds"]:
        sizes = list(SIZES)
        random.Random(seed + 4781).shuffle(sizes)
        for turns in sizes:
            fixture = generate(turns, seed)
            fingerprint = hashlib.sha256()
            for record in fixture.records:
                fingerprint.update((record.model_dump_json(exclude_defaults=True) + "\n").encode())
            inputs.append({"seed": seed, "turns": turns, "sha256": fingerprint.hexdigest()})
            methods = list(METHODS)
            random.Random(seed * 1_000_003 + turns).shuffle(methods)
            for method in methods:
                for repetition in range(config["repetitions"]):
                    gc.collect()
                    row, graph = analyze(fixture, method)
                    verify(fixture, method, graph, row)
                    row.update(seed=seed, turns=turns, method=method, repetition=repetition)
                    rows.append(row)
                    with (ROOT / "timings.jsonl").open("a") as stream:
                        stream.write(json.dumps(row, sort_keys=True) + "\n")
                    del graph
                gc.collect()
                tracemalloc.start()
                checked, graph = analyze(fixture, method)
                _, peak = tracemalloc.get_traced_memory()
                tracemalloc.stop()
                verify(fixture, method, graph, checked)
                measured = {
                    "seed": seed,
                    "turns": turns,
                    "method": method,
                    "peak_traced_bytes": peak,
                }
                memory.append(measured)
                with (ROOT / "memory.jsonl").open("a") as stream:
                    stream.write(json.dumps(measured, sort_keys=True) + "\n")
                del graph
            print(
                json.dumps(
                    {
                        "seed": seed,
                        "turns": turns,
                        "timed_invocations": len(rows),
                        "memory_passes": len(memory),
                    }
                ),
                flush=True,
            )
    if any(file_hash(Path(name)) != expected for name, expected in hashes.items()):
        raise ValueError("scaling source changed during measurement")
    result = summarize(rows, memory)
    result["environment_after"] = environment()
    write_once(EXPERIMENT / "results/timings.jsonl", (ROOT / "timings.jsonl").read_bytes())
    write_once(EXPERIMENT / "results/memory.jsonl", (ROOT / "memory.jsonl").read_bytes())
    write_once(EXPERIMENT / "results/input-hashes.json", encoded(inputs))
    write_once(EXPERIMENT / "results/summary.json", encoded(result))
    print(json.dumps({"scaling_complete": True, "timed_invocations": len(rows)}), flush=True)


if __name__ == "__main__":
    main()

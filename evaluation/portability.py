"""Native cross-framework conformance on frozen recorded research trajectories."""

from __future__ import annotations

import argparse
import json
import math
import platform
import sqlite3
import subprocess
from collections import defaultdict
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import yaml
from emersight.collect import read_jsonl
from workloads.corpus import CorpusCase, load_hotpotqa
from workloads.research import Condition, RunResult, run_task

from evaluation.observations import structural_observations
from evaluation.overhead import TapeModel
from evaluation.research_graph import analyze_graphs, graph_signature
from evaluation.research_pilot import CONDITIONS, encoded, file_hash, load_run, write_once
from evaluation.task_metrics import evaluate_final

Framework = Literal["langgraph", "ag2"]
FRAMEWORKS: tuple[Framework, ...] = ("langgraph", "ag2")
EXPERIMENT = Path("experiments/e009-portability")
ROOT = Path("artifacts/e009-portability")


def evaluate(
    case: CorpusCase,
    seed: int,
    condition: Condition,
    framework: Framework,
    calls: list[dict[str, Any]],
    original: RunResult,
    *,
    destination: Path,
) -> dict[str, Any]:
    """Execute real framework control flow with strict, previously recorded responses."""
    model = TapeModel(calls)
    row: dict[str, Any] = {
        "case": case.task.id,
        "seed": seed,
        "condition": condition,
        "framework": framework,
        "expected_calls": len(calls),
        "requests_match": False,
        "effects_match": False,
        "graph_topology_match": False,
        "graph_scores_match": False,
        "task_scores_match": False,
    }
    try:
        result = run_task(
            case.task,
            model,
            seed=seed,
            condition=condition,
            version=4,
            exact_titles=True,
            framework=framework,
            replay_order=original.schedule,
        )
        row["requests_match"] = model.used == len(calls)
        row["effects_match"] = encoded(result.effects()) == encoded(original.effects())
        row["graph_topology_match"] = encoded(graph_signature(result.spans)) == encoded(
            graph_signature(original.spans)
        )
        observations = analyze_graphs(replace(result, spans=structural_observations(result.spans)))
        expected = analyze_graphs(replace(original, spans=structural_observations(original.spans)))
        row["graph_scores_match"] = encoded(observations) == encoded(expected)
        task = evaluate_final(result.final, case.reference)
        row["task_scores_match"] = task == evaluate_final(original.final, case.reference)
        row.update(outcome=result.outcome, spans=len(result.spans), graphs=observations, task=task)
        if (destination / "spans.jsonl").exists():
            if encoded(result.effects()) != (destination / "effects.json").read_bytes() or encoded(
                graph_signature(read_jsonl(destination / "spans.jsonl"))
            ) != encoded(graph_signature(result.spans)):
                raise ValueError("native portability reproduction changed its archived execution")
        else:
            write_once(destination / "effects.json", encoded(result.effects()))
            write_once(
                destination / "spans.jsonl",
                (
                    "".join(r.model_dump_json(exclude_defaults=True) + "\n" for r in result.spans)
                ).encode(),
            )
    except Exception as error:
        # Conformance failure is a retained outcome. It is never replaced by
        # a successful subset or converted into a fresh inference request.
        row["error"] = type(error).__name__ + ": " + str(error)
    row["consumed_calls"] = model.used
    row["conformant"] = "error" not in row and all(
        row[key]
        for key in (
            "requests_match",
            "effects_match",
            "graph_topology_match",
            "graph_scores_match",
            "task_scores_match",
        )
    )
    write_once(destination / "comparison.json", encoded(row))
    return row


def wilson(successes: int, total: int) -> list[float]:
    """Give a nondegenerate binomial reference interval at the question-group level."""
    z = 1.959963984540054
    p = successes / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return [max(0, center - half), min(1, center + half)]


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Require every framework/condition pairing and count complete question groups."""
    cases = {r["case"] for r in rows}
    cells = {(r["case"], r["condition"], r["framework"]) for r in rows}
    if (
        not rows
        or len(cells) != len(rows)
        or len(rows) != len(cases) * len(CONDITIONS) * len(FRAMEWORKS)
    ):
        raise ValueError("portability analysis requires its complete paired grid")
    results = []
    for framework in FRAMEWORKS:
        selected = [row for row in rows if row["framework"] == framework]
        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in selected:
            groups[row["case"]].append(row)
        successes = sum(all(r["conformant"] for r in group) for group in groups.values())
        results.append(
            {
                "framework": framework,
                "executions": len(selected),
                "question_groups": len(groups),
                "conformant_executions": sum(r["conformant"] for r in selected),
                "fully_conformant_question_groups": successes,
                "question_group_wilson_95": wilson(successes, len(groups)),
                "checks": {
                    key: sum(row[key] for row in selected)
                    for key in (
                        "requests_match",
                        "effects_match",
                        "graph_topology_match",
                        "graph_scores_match",
                        "task_scores_match",
                    )
                },
            }
        )
    return {
        "executions": len(rows),
        "question_groups": len(cases),
        "frameworks": results,
        "limitations": [
            "These are native executions with frozen response tapes, not fresh model generations.",
            "The twelve question groups are a development cohort, not a random deployment sample.",
            "Wilson intervals use question-level Bernoulli assumptions as a precision reference.",
            "Matching this finite contract does not establish general framework equivalence.",
            "The target is synchronous AG2 Classic 0.14.0, not the newer AG2 1.x API.",
            "Controller, prompts, corpus, search and shared-store implementation remain fixed.",
        ],
    }


def main() -> None:
    """Freeze source evidence and compare both native frameworks without an API client."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    args = parser.parse_args()
    config = yaml.safe_load((EXPERIMENT / "config.yaml").read_text())
    if config != {
        "source_phase": "pilot-v3",
        "frameworks": list(FRAMEWORKS),
        "conditions": list(CONDITIONS),
        "workload_version": 4,
        "exact_title_lookup": True,
        "ag2_version": "0.14.0",
        "response_policy": "strict_recorded_tape",
        "expected_question_groups": 12,
    }:
        raise ValueError("portability configuration differs from the implemented contract")
    original_path = args.source_root / "artifacts/e001/pilot-v1/manifest.json"
    phase = args.source_root / "artifacts/e001/pilot-v3"
    source = json.loads((phase / "manifest.json").read_text())
    if len(source["blocks"]) != 12 or len({b["case"] for b in source["blocks"]}) != 12:
        raise ValueError("the fixed twelve-question portability cohort is required")
    if source["original_manifest_sha256"] != file_hash(original_path):
        raise ValueError("portability corpus origin differs")
    proof = json.loads((phase / "replay-verification.json").read_text())
    if not proof["networking_disabled"] or not proof["byte_identical"]:
        raise ValueError("the input pilot lacks replay verification")
    corpus_path = (
        args.source_root / json.loads(original_path.read_text())["config"]["source"]["path"]
    )
    corpus = {case.task.id: case for case in load_hotpotqa(corpus_path).cases}
    sources = [
        *Path("evaluation").glob("*.py"),
        *Path("workloads").glob("*.py"),
        *Path("../emersight/src/emersight").rglob("*.py"),
        Path("pyproject.toml"),
        Path("uv.lock"),
        EXPERIMENT / "config.yaml",
        EXPERIMENT / "README.md",
        EXPERIMENT / "run.py",
    ]
    snapshot = {
        "config": config,
        "source_hashes": {str(path): file_hash(path) for path in sources},
        "input_manifest_sha256": file_hash(phase / "manifest.json"),
        "corpus_sha256": file_hash(corpus_path),
        "python": platform.python_version(),
        "compendium_revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "library_revision": subprocess.check_output(
            ["git", "-C", "../emersight", "rev-parse", "HEAD"], text=True
        ).strip(),
    }
    existing = ROOT / "manifest.json"
    if existing.exists():
        frozen = json.loads(existing.read_text())
        if any(
            frozen[k] != value
            for k, value in snapshot.items()
            if k not in {"compendium_revision", "library_revision"}
        ):
            raise ValueError("portability source or configuration differs from the frozen study")
    else:
        for path in sources:
            relative = (
                Path("library") / path.relative_to("../emersight")
                if str(path).startswith("../")
                else path
            )
            write_once(ROOT / "source" / relative, path.read_bytes())
        write_once(existing, encoded({**snapshot, "prepared": datetime.now(UTC).isoformat()}))
    rows = []
    with sqlite3.connect(f"file:{phase.resolve()}/calls.sqlite?mode=ro", uri=True) as connection:
        connection.row_factory = sqlite3.Row
        for block in source["blocks"]:
            for condition in CONDITIONS:
                folder = phase / "runs" / block["case"] / f"seed-{block['seed']}" / condition
                original, metadata = load_run(folder)
                calls = [
                    dict(row)
                    for row in connection.execute(
                        "SELECT * FROM calls WHERE run=? ORDER BY ordinal", (metadata["id"],)
                    )
                ]
                for framework in FRAMEWORKS:
                    destination = ROOT / "runs" / block["case"] / condition / framework
                    row = evaluate(
                        corpus[block["case"]],
                        block["seed"],
                        condition,
                        framework,
                        calls,
                        original,
                        destination=destination,
                    )
                    rows.append(row)
                    print(
                        json.dumps(
                            {
                                "completed": len(rows),
                                "total": 96,
                                "framework": framework,
                                "conformant": row["conformant"],
                            }
                        ),
                        flush=True,
                    )
    if any(
        file_hash(Path(name)) != expected for name, expected in snapshot["source_hashes"].items()
    ):
        raise ValueError("portability source changed during execution")
    for framework in FRAMEWORKS:
        write_once(
            EXPERIMENT / "results" / f"{framework}.json",
            encoded([r for r in rows if r["framework"] == framework]),
        )
    write_once(EXPERIMENT / "results/summary.json", encoded(summarize(rows)))
    print(json.dumps({"portability_complete": True, "executions": len(rows)}), flush=True)


if __name__ == "__main__":
    main()

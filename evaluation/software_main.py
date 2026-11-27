"""Prospective concurrent-workload evaluation on distinct unseen task boards."""

from __future__ import annotations

import argparse
import fcntl
import json
import platform
import subprocess
from contextlib import ExitStack
from dataclasses import asdict, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import yaml
from workloads.software import CONDITIONS
from workloads.software_tasks import make_case

from evaluation.research_pilot import encoded, endpoint_snapshot, file_hash, write_once
from evaluation.research_recording import CallJournal, LocalBackend, PairingError
from evaluation.software_analysis import summarize
from evaluation.software_pilot import Block, CollectionPlan, collect, execute, recording_lease
from evaluation.software_pilot import blocks as pilot_blocks

ROOT = Path("artifacts/e002/main-v1")
EXPERIMENT = Path("experiments/e002-software-team")
NAMESPACE = "e002-software-main-v1"


def board_identity(seed: int, workers: int) -> tuple[tuple[str, str], ...]:
    """Identify requirements independently of board ID and task display order."""
    case, _ = make_case(seed, workers)
    return tuple(sorted((task.id, task.requirement) for task in case.tasks))


def main_seeds() -> list[int]:
    """Choose the first fifty seeds with new requirements at both worker counts."""
    seen = {count: {board_identity(seed, count) for seed in range(12)} for count in (2, 4)}
    selected: list[int] = []
    candidate = 12
    while len(selected) < 50:
        identities = {count: board_identity(candidate, count) for count in (2, 4)}
        if all(identities[count] not in seen[count] for count in (2, 4)):
            selected.append(candidate)
            for count in (2, 4):
                seen[count].add(identities[count])
        candidate += 1
    return selected


def allocation() -> CollectionPlan:
    """Assign fifty blocks per unit, with all five conditions kept together."""
    seeds = main_seeds()
    return CollectionPlan(
        ROOT,
        NAMESPACE,
        tuple(
            Block(seed, count, f"unit-{1 + (index + count // 2) % 2}")
            for index, seed in enumerate(seeds)
            for count in (2, 4)
        ),
        seeds[0],
    )


def prepare(main_root: Path | None) -> dict[str, Any]:
    """Freeze the selected boards and all sources before main collection."""
    config = yaml.safe_load((EXPERIMENT / "main.yaml").read_text())
    expected = {
        "namespace": NAMESPACE,
        "board_selection": "first_50_distinct_boards_after_pilot",
        "pilot_seeds": list(range(12)),
        "worker_counts": [2, 4],
        "conditions": list(CONDITIONS),
        "primary_contrast": "overlap_minus_serial_at_four_workers",
        "primary_metric": "task_fraction",
        "condition_order": "seeded_per_block",
        "schedule_seed": "board_seed",
        "model_seed": 42,
        "max_output_tokens": 1024,
        "fresh_quality_runs": 4,
        "bootstrap_samples": 10000,
        "bootstrap_seed": 20260915,
    }
    if config != expected:
        raise ValueError("main software configuration differs from its implementation")
    plan = allocation()
    path = ROOT / "manifest.json"
    if path.exists():
        manifest = json.loads(path.read_text())
        if manifest["config"] != config or manifest["blocks"] != [asdict(b) for b in plan.blocks]:
            raise PairingError("main software allocation changed")
        if any(file_hash(Path(p)) != h for p, h in manifest["source_hashes"].items()):
            raise PairingError("main software source changed")
        return cast("dict[str, Any]", manifest)
    if main_root is None:
        raise ValueError("first preparation requires the W1 serving evidence")
    evidence_path = main_root / "artifacts/e001/main-v1/manifest.json"
    evidence = json.loads(evidence_path.read_text())["backend_evidence"]
    sources = [
        *Path("workloads").glob("*.py"),
        *Path("evaluation").glob("*.py"),
        *Path("../emersight/src/emersight").rglob("*.py"),
        Path("uv.lock"),
        Path("pyproject.toml"),
        EXPERIMENT / "main.yaml",
        EXPERIMENT / "main-study.md",
        Path("workloads/software.md"),
    ]
    manifest = {
        "prepared": datetime.now(UTC).isoformat(),
        "python": platform.python_version(),
        "host_architecture": platform.machine(),
        "config": config,
        "board_seeds": main_seeds(),
        "blocks": [asdict(b) for b in plan.blocks],
        "backend_evidence": evidence,
        "serving_evidence_source_sha256": file_hash(evidence_path),
        "source_hashes": {str(p): file_hash(p) for p in sources},
        "cases": {
            b.id: {
                "task": asdict(make_case(b.seed, b.workers)[0]),
                "reference": asdict(make_case(b.seed, b.workers)[1]),
            }
            for b in plan.blocks
        },
        "compendium_revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "library_revision": subprocess.check_output(
            ["git", "-C", "../emersight", "rev-parse", "HEAD"], text=True
        ).strip(),
    }
    for source in sources:
        relative = (
            Path("library") / source.relative_to("../emersight")
            if str(source).startswith("../")
            else source
        )
        write_once(ROOT / "source" / relative, source.read_bytes())
    write_once(path, encoded(manifest))
    return manifest


def pilot_evidence(pilot_root: Path | None) -> dict[str, Any]:
    """Require a complete, reproducible pilot before dispatching main calls."""
    if pilot_root is None:
        raise ValueError("main recording requires the completed software pilot root")
    path = pilot_root / EXPERIMENT / "results/pilot-v1"
    proof = json.loads((path / "validation.json").read_text())
    if not (
        proof["byte_identical"]
        and proof["networking_disabled"]
        and proof["fresh_quality_checks_passed"]
    ):
        raise PairingError("pilot reproduction or fresh quality checks failed")
    for name, expected in proof["result_sha256"].items():
        if file_hash(path / name) != expected:
            raise PairingError("pilot result differs from its validation proof")
    summary = json.loads((path / "summary.json").read_text())
    if summary["primary_runs"] != 120 or any(c["backend_errors"] for c in summary["conditions"]):
        raise PairingError("software pilot is incomplete or has backend errors")
    artifact_root = pilot_root / "artifacts/e002/pilot-v1"
    for name, expected in proof["artifact_sha256"].items():
        if file_hash(pilot_root / name) != expected:
            raise PairingError("pilot artifact differs from its validation proof")
    journal = CallJournal(artifact_root / "calls.sqlite")
    with journal.connect() as db:
        before = db.execute("SELECT count(*) FROM calls").fetchone()[0]
    checked = 0
    for block in pilot_blocks():
        for condition in CONDITIONS:
            execute(block, condition, journal, None, root=artifact_root)
            checked += 1
    for count in (2, 4):
        selected = next(b for b in pilot_blocks() if b.seed == 0 and b.workers == count)
        for unit in ("unit-1", "unit-2"):
            execute(
                replace(selected, unit=unit),
                "serial",
                journal,
                None,
                root=artifact_root,
                quality=f"workers-{count}/{unit}",
            )
            checked += 1
    with journal.connect() as db:
        after = db.execute("SELECT count(*) FROM calls").fetchone()[0]
    if before != after:
        raise PairingError("pilot compatibility replay changes recorded call count")
    return {
        "validation_sha256": file_hash(path / "validation.json"),
        "summary_sha256": file_hash(path / "summary.json"),
        "source_manifest_sha256": file_hash(artifact_root / "manifest.json"),
        "compatible_executions": checked,
        "call_count_unchanged": before,
    }


def main() -> None:
    """Prepare, record or replay the fixed main grid without changing pilot artifacts."""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--record", action="store_true")
    mode.add_argument("--prepare-only", action="store_true")
    mode.add_argument("--validate-pilot", action="store_true")
    parser.add_argument("--main-root", type=Path)
    parser.add_argument("--pilot-root", type=Path)
    args = parser.parse_args()
    if args.validate_pilot:
        print(json.dumps(pilot_evidence(args.pilot_root)), flush=True)
        return
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / "execution.lock").open("a") as lock, ExitStack() as leases:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.record:
            leases.enter_context(recording_lease(args.main_root))
            write_once(ROOT / "pilot-validation.json", encoded(pilot_evidence(args.pilot_root)))
        manifest = prepare(args.main_root)
        if args.prepare_only:
            print(json.dumps({"primary_runs": 500, "quality_runs": 4, "blocks": 100}))
            return
        backends: dict[str, LocalBackend | None] = {"unit-1": None, "unit-2": None}
        try:
            if args.record:
                for index in (1, 2):
                    unit = f"unit-{index}"
                    connected = LocalBackend(f"http://127.0.0.1:{18080 + index}")
                    backends[unit] = connected
                    if (
                        endpoint_snapshot(connected)
                        != manifest["backend_evidence"][unit]["endpoint"]
                    ):
                        raise PairingError("main software serving configuration differs")
                    if any(slot["is_processing"] for slot in connected.client.get("/slots").json()):
                        raise RuntimeError("a recording endpoint is already in use")
            journal = CallJournal(ROOT / "calls.sqlite")
            rows, checks = collect(journal, backends, allocation())
            prepare(None)
            for unit, backend in backends.items():
                if backend is not None and (
                    endpoint_snapshot(backend) != manifest["backend_evidence"][unit]["endpoint"]
                ):
                    raise PairingError("main software serving configuration changed")
            results = EXPERIMENT / "results/main-v1"
            for unit in ("unit-1", "unit-2"):
                public = [
                    {k: v for k, v in row.items() if k != "graph_signature"}
                    for row in rows
                    if row["unit"] == unit
                ]
                # Bound public file sizes without dropping any measurement rows.
                for index in range(0, len(public), 50):
                    write_once(
                        results / f"{unit}-{index // 50}.json", encoded(public[index : index + 50])
                    )
            write_once(results / "summary.json", encoded(summarize(rows, study="main")))
            write_once(results / "quality-checks.json", encoded(checks))
            print(
                json.dumps({"software_main_complete": True, "primary_runs": len(rows)}), flush=True
            )
        finally:
            for backend in backends.values():
                if backend is not None:
                    backend.close()


if __name__ == "__main__":
    main()

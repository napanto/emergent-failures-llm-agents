"""Durable paired recording and exact concurrent replay for the software pilot."""

from __future__ import annotations

import argparse
import fcntl
import json
import platform
import random
import subprocess
import threading
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import yaml
from emersight.collect import PayloadStore, read_jsonl
from workloads.research import MemoryEvent
from workloads.software import CONDITIONS, Commit, Condition, SoftwareRun, run_software
from workloads.software_tasks import make_case

from evaluation.research_pilot import encoded, endpoint_snapshot, file_hash, write_once
from evaluation.research_recording import CallJournal, LocalBackend, PairedModel, PairingError
from evaluation.software_analysis import summarize
from evaluation.software_observations import analyze_software
from evaluation.software_reference import task_scores
from evaluation.software_signature import graph_signature

ROOT = Path("artifacts/e002/pilot-v1")
EXPERIMENT = Path("experiments/e002-software-team")
NAMESPACE = "e002-software-pilot-v1"


@dataclass(frozen=True)
class Block:
    """One procedural board and schedule seed, kept on a single recording unit."""

    seed: int
    workers: int
    unit: str

    @property
    def id(self) -> str:
        """Return the immutable board/worker-count block identity."""
        return f"board-{self.seed}/workers-{self.workers}"


@dataclass(frozen=True)
class CollectionPlan:
    """Immutable collection allocation, namespace and fresh-repeat selection."""

    root: Path
    namespace: str
    blocks: tuple[Block, ...]
    quality_seed: int


def blocks() -> list[Block]:
    """Balance twelve board seeds and both worker counts across the two units."""
    return [
        Block(seed, workers, f"unit-{1 + (seed + workers // 2) % 2}")
        for seed in range(12)
        for workers in (2, 4)
    ]


def condition_order(block: Block) -> list[Condition]:
    """Randomize condition order reproducibly without using outcomes."""
    ordered = list(CONDITIONS)
    random.Random(20260915 + 1_000_003 * block.seed + 97 * block.workers).shuffle(ordered)
    return ordered


def prepare(main_root: Path | None) -> dict[str, Any]:
    """Freeze the case generator, protocol, recording dependencies and serving evidence."""
    config = yaml.safe_load((EXPERIMENT / "pilot.yaml").read_text())
    if config != {
        "namespace": NAMESPACE,
        "board_seeds": list(range(12)),
        "worker_counts": [2, 4],
        "conditions": list(CONDITIONS),
        "condition_order": "seeded_per_block",
        "schedule_seed": "board_seed",
        "model_seed": 42,
        "max_output_tokens": 1024,
        "fresh_quality_runs": 4,
        "bootstrap_samples": 10000,
        "bootstrap_seed": 20260915,
    }:
        raise ValueError("software pilot configuration differs from its implementation")
    path = ROOT / "manifest.json"
    if path.exists():
        manifest = json.loads(path.read_text())
        if manifest["config"] != config or manifest["blocks"] != [asdict(b) for b in blocks()]:
            raise PairingError("software pilot configuration changed")
        if any(
            file_hash(Path(name)) != expected
            for name, expected in manifest["source_hashes"].items()
        ):
            raise PairingError("software pilot source changed")
        return cast("dict[str, Any]", manifest)
    if main_root is None:
        raise ValueError("first preparation requires the completed serving-evidence source")
    main_manifest = main_root / "artifacts/e001/main-v1/manifest.json"
    evidence = json.loads(main_manifest.read_text())["backend_evidence"]
    sources = [
        *Path("workloads").glob("*.py"),
        *Path("evaluation").glob("*.py"),
        *Path("../emersight/src/emersight").rglob("*.py"),
        Path("uv.lock"),
        Path("pyproject.toml"),
        EXPERIMENT / "README.md",
        EXPERIMENT / "pilot.yaml",
        EXPERIMENT / "run.py",
    ]
    manifest = {
        "prepared": datetime.now(UTC).isoformat(),
        "python": platform.python_version(),
        "host_architecture": platform.machine(),
        "config": config,
        "blocks": [asdict(b) for b in blocks()],
        "backend_evidence": evidence,
        "serving_evidence_source_sha256": file_hash(main_manifest),
        "source_hashes": {str(p): file_hash(p) for p in sources},
        "cases": {
            b.id: {
                "task": asdict(make_case(b.seed, b.workers)[0]),
                "reference": asdict(make_case(b.seed, b.workers)[1]),
            }
            for b in blocks()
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


def load_run(folder: Path) -> tuple[SoftwareRun, dict[str, Any]]:
    """Read an immutable execution and validate its effect/observation file hashes."""
    metadata = json.loads((folder / "record.json").read_text())
    for name, expected in metadata["files"].items():
        if file_hash(folder / name) != expected:
            raise PairingError("software artifact checksum changed")
    value = json.loads((folder / "effects.json").read_text())
    run = SoftwareRun(
        value["case"],
        value["condition"],
        tuple(value["worker_order"]),
        value["proposals"],
        tuple(Commit(**c) for c in value["commits"]),
        tuple(MemoryEvent(**e) for e in value["memory"]),
        value["final"],
        tuple(value["schedule"]),
        tuple(read_jsonl(folder / "spans.jsonl")),
    )
    return run, cast("dict[str, Any]", metadata)


def execute(
    block: Block,
    condition: Condition,
    journal: CallJournal,
    backend: LocalBackend | None,
    *,
    root: Path | None = None,
    quality: str | None = None,
    namespace: str = NAMESPACE,
) -> tuple[SoftwareRun, dict[str, Any]]:
    """Record every worker separately or replay an existing complete concurrent run."""
    root = ROOT if root is None else root
    suffix = f"quality/{quality}" if quality else f"runs/{block.id}/{condition}"
    folder = root / suffix
    original = load_run(folder) if (folder / "record.json").exists() else None
    if original is not None and backend is not None:
        return original
    if original is None and backend is None:
        raise PairingError("software replay requires an existing completed recording")
    case, reference = make_case(block.seed, block.workers)
    models = {
        f"worker-{i}": PairedModel(journal, f"{namespace}/{suffix}/worker-{i}", backend)
        for i in range(block.workers)
    }
    # An incomplete prior attempt can have recorded calls but no application
    # schedule. Re-executing it could silently choose another interleaving.
    if original is None and any(journal.rows(model.run) for model in models.values()):
        raise PairingError(
            "incomplete concurrent recording retained; no automatic rerun is permitted"
        )
    start = time.perf_counter()
    run = run_software(
        case,
        models,
        seed=block.seed,
        condition=condition,
        replay_order=list(original[0].schedule) if original else None,
        payloads=PayloadStore(folder / "payloads") if backend is not None else None,
    )
    elapsed = time.perf_counter() - start
    calls = [row for model in models.values() for row in journal.rows(model.run)]
    if any(len(journal.rows(model.run)) != model.calls for model in models.values()):
        raise PairingError("a worker did not consume exactly its own recorded calls")
    recomputed = {
        "board_seed": block.seed,
        "workers": block.workers,
        "unit": block.unit,
        "condition": condition,
        "case": case.id,
        "task": task_scores(run, reference),
        "observations": analyze_software(run),
        "calls": len(calls),
        "backend_errors": sum(row["status"] == "error" for row in calls),
        "graph_signature": graph_signature(run.spans),
    }
    if original is not None:
        if encoded(run.effects()) != encoded(original[0].effects()) or encoded(
            recomputed
        ) != encoded({k: original[1]["row"][k] for k in recomputed}):
            raise PairingError("concurrent replay changes requests, effects, graph or scores")
        return original
    write_once(folder / "effects.json", encoded(run.effects()))
    write_once(
        folder / "spans.jsonl",
        ("".join(r.model_dump_json(exclude_defaults=True) + "\n" for r in run.spans)).encode(),
    )
    row = {**recomputed, "wall_time_seconds": elapsed}
    metadata = {
        "id": f"{namespace}/{suffix}",
        "row": row,
        "files": {name: file_hash(folder / name) for name in ("effects.json", "spans.jsonl")},
    }
    write_once(folder / "record.json", encoded(metadata))
    return run, metadata


def healthy(backend: LocalBackend | None) -> None:
    """Stop new collection on unhealthy serving, without repeating any call."""
    if backend is not None:
        response = backend.client.get("/health")
        response.raise_for_status()
        if response.json().get("status") != "ok":
            raise RuntimeError("software recording endpoint is not healthy")


def collect(
    journal: CallJournal,
    backends: dict[str, LocalBackend | None],
    plan: CollectionPlan | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Keep conditions on one unit and run independent blocks on both units."""
    selected_plan = plan or CollectionPlan(ROOT, NAMESPACE, tuple(blocks()), 0)
    abort = threading.Event()
    lock = threading.Lock()
    completed = 0

    def worker(unit: str) -> list[dict[str, Any]]:
        nonlocal completed
        rows = []
        try:
            for block in [b for b in selected_plan.blocks if b.unit == unit]:
                for condition in condition_order(block):
                    if abort.is_set():
                        raise RuntimeError("another software worker stopped collection")
                    healthy(backends[unit])
                    previously_recorded = (
                        selected_plan.root / "runs" / block.id / condition / "record.json"
                    ).exists()
                    _, metadata = execute(
                        block,
                        condition,
                        journal,
                        backends[unit],
                        root=selected_plan.root,
                        namespace=selected_plan.namespace,
                    )
                    row = metadata["row"]
                    rows.append(row)
                    with lock:
                        completed += 1
                        print(
                            json.dumps(
                                {
                                    "completed": completed,
                                    "total": len(selected_plan.blocks) * len(CONDITIONS),
                                    "unit": unit,
                                    "block": block.id,
                                    "condition": condition,
                                }
                            ),
                            flush=True,
                        )
                    if (
                        row["backend_errors"]
                        and backends[unit] is not None
                        and not previously_recorded
                    ):
                        raise RuntimeError(
                            "backend failure retained; stop further software collection"
                        )
        except BaseException:
            abort.set()
            raise
        return rows

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(worker, unit) for unit in ("unit-1", "unit-2")]
        rows = [row for future in futures for row in future.result()]
    checks: list[dict[str, Any]] = []
    for count in sorted({b.workers for b in selected_plan.blocks}):
        selected = next(
            b
            for b in selected_plan.blocks
            if b.seed == selected_plan.quality_seed and b.workers == count
        )
        expected, _ = load_run(selected_plan.root / "runs" / selected.id / "serial")

        def repeat(
            unit: str,
            *,
            selected: Block = selected,
            expected: SoftwareRun = expected,
            count: int = count,
        ) -> dict[str, Any]:
            healthy(backends[unit])
            run, metadata = execute(
                replace(selected, unit=unit),
                "serial",
                journal,
                backends[unit],
                root=selected_plan.root,
                namespace=selected_plan.namespace,
                quality=f"workers-{count}/{unit}",
            )
            return {
                "workers": count,
                "unit": unit,
                "same_unit": unit == selected.unit,
                "effects_identical": encoded(run.effects()) == encoded(expected.effects()),
                "graphs_identical": encoded(graph_signature(run.spans))
                == encoded(graph_signature(expected.spans)),
                "backend_completions_available": metadata["row"]["backend_errors"] == 0,
            }

        with ThreadPoolExecutor(max_workers=2) as pool:
            checks.extend(pool.map(repeat, ("unit-1", "unit-2")))
    return rows, checks


@contextmanager
def recording_lease(main_root: Path | None) -> Iterator[None]:
    """Hold the original collector lock and require its successful terminal publication."""
    if main_root is None:
        raise ValueError(
            "recording requires the original main compendium root for resource ownership"
        )
    original = main_root / "artifacts/e001/main-v1"
    with (original / "execution.lock").open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        complete = False
        for line in (original / "progress.log").read_text().splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            complete |= row.get("main_complete") is True
        if not complete:
            raise RuntimeError("the main recording has not published successful completion")
        yield


def main() -> None:
    """Explicitly prepare, record or replay the frozen software pilot."""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--record", action="store_true")
    mode.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--main-root", type=Path)
    args = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / "execution.lock").open("a") as lock, ExitStack() as leases:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.record:
            leases.enter_context(recording_lease(args.main_root))
        manifest = prepare(args.main_root)
        if args.prepare_only:
            print(json.dumps({"primary_runs": 120, "quality_runs": 4, "blocks": 24}))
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
                        raise PairingError(
                            "software serving configuration differs from the pinned reference"
                        )
                    if any(slot["is_processing"] for slot in connected.client.get("/slots").json()):
                        raise RuntimeError("a recording endpoint is already in use")
            journal = CallJournal(ROOT / "calls.sqlite")
            rows, checks = collect(journal, backends)
            prepare(None)
            for unit, backend in backends.items():
                if (
                    backend is not None
                    and endpoint_snapshot(backend) != manifest["backend_evidence"][unit]["endpoint"]
                ):
                    raise PairingError("software serving configuration changed during collection")
            for unit in ("unit-1", "unit-2"):
                public = [
                    {k: v for k, v in row.items() if k != "graph_signature"}
                    for row in rows
                    if row["unit"] == unit
                ]
                write_once(EXPERIMENT / "results/pilot-v1" / f"{unit}.json", encoded(public))
            write_once(EXPERIMENT / "results/pilot-v1/summary.json", encoded(summarize(rows)))
            write_once(EXPERIMENT / "results/pilot-v1/quality-checks.json", encoded(checks))
            print(
                json.dumps({"software_pilot_complete": True, "primary_runs": len(rows)}), flush=True
            )
        finally:
            for backend in backends.values():
                if backend is not None:
                    backend.close()


if __name__ == "__main__":
    main()

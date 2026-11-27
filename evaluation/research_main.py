"""Freeze, record and replay the disjoint paired W1 main study."""

from __future__ import annotations

import argparse
import fcntl
import json
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml
from emersight.collect import PayloadStore
from workloads.corpus import Corpus, CorpusCase, load_hotpotqa

from evaluation.main_analysis import export
from evaluation.recording import digest
from evaluation.research_pilot import (
    CONDITIONS,
    EXPERIMENT,
    Block,
    Study,
    encoded,
    endpoint_snapshot,
    execute,
    file_hash,
    write_once,
)
from evaluation.research_recording import CallJournal, LocalBackend, PairingError
from evaluation.research_scoring import score_operational
from evaluation.telemetry_baseline import FILES, NativeDetector, load_detector
from evaluation.telemetry_baseline import ROOT as BASELINE_ROOT

ROOT = Path("artifacts/e001/main-v1")
STUDY = Study(ROOT, EXPERIMENT / "results/main-v1", "e001-main-v1", 4, exact_titles=True)


def select_main(corpus: Corpus, excluded: set[str], *, per_type: int = 25) -> list[Block]:
    """Choose unseen question groups, balancing seeds and type across recording units."""

    def normalized(text: str) -> str:
        return " ".join(text.split()).casefold()

    used = {normalized(c.task.question) for c in corpus.cases if c.task.id in excluded}
    selected: list[CorpusCase] = []
    for kind in ("bridge", "comparison"):
        candidates = sorted(
            (c for c in corpus.cases if c.kind == kind),
            key=lambda c: (digest("e001-main-v1:" + normalized(c.task.question)), c.task.id),
        )
        count = 0
        for case in candidates:
            key = normalized(case.task.question)
            if key in used:
                continue
            selected.append(case)
            used.add(key)
            count += 1
            if count == per_type:
                break
        if count != per_type:
            raise ValueError("not enough disjoint main-study questions")
    return [
        Block(case, seed, f"unit-{1 + (index + seed) % 2}")
        for index, case in enumerate(selected)
        for seed in range(12)
    ]


def prepare() -> tuple[list[Block], dict[str, Any]]:
    """Freeze main inputs, analysis, sources and budget-independent case selection."""
    pilot_path = Path("artifacts/e001/pilot-v3/manifest.json")
    pilot = json.loads(pilot_path.read_text())
    original = json.loads(Path("artifacts/e001/pilot-v1/manifest.json").read_text())
    config = yaml.safe_load((EXPERIMENT / "main.yaml").read_text())
    expected = {
        "namespace": "e001-main-v1",
        "workload_version": 4,
        "exact_title_lookup": True,
        "questions_per_type": 25,
        "seeds": list(range(12)),
        "conditions": list(CONDITIONS),
        "workers": 2,
        "bootstrap_samples": 10000,
        "bootstrap_seed": 20260914,
        "quality_question_per_unit": True,
        "judge_questions_per_type": 6,
        "judge_seed": 0,
    }
    if config != expected:
        raise ValueError("main configuration differs from the implemented protocol")
    corpus = load_hotpotqa(Path(original["config"]["source"]["path"]))
    excluded = {b["case"] for b in original["blocks"]} | set(original["previous_development_ids"])
    blocks = select_main(corpus, excluded)
    description = [
        {"case": b.case.task.id, "seed": b.seed, "kind": b.case.kind, "unit": b.unit}
        for b in blocks
    ]
    path = ROOT / "manifest.json"
    if path.exists():
        manifest = json.loads(path.read_text())
        if manifest["config"] != config or manifest["blocks"] != description:
            raise PairingError("frozen main design differs")
        for name, expected_hash in manifest["source_hashes"].items():
            if file_hash(Path(name)) != expected_hash:
                raise PairingError(f"frozen main source differs: {name}")
        return blocks, manifest
    quality = json.loads((EXPERIMENT / "results/pilot-v3/quality-checks.json").read_text())
    replay = json.loads(Path("artifacts/e001/pilot-v3/replay-verification.json").read_text())
    if not all(q["passed"] for q in quality) or not replay["byte_identical"]:
        raise PairingError("the final development pilot has not passed reproduction checks")
    evidence = json.loads((ROOT / "backend-evidence.json").read_text())
    for unit in ("unit-1", "unit-2"):
        for key in ("image", "command", "model_sha256", "endpoint"):
            if evidence[unit][key] != pilot["backend_evidence"][unit][key]:
                raise PairingError("main collection changed the serving configuration")
    sources = [Path(name) for name in pilot["source_hashes"]]
    sources.append(Path("workloads/research_observation.py"))
    sources.extend(
        [Path("workloads/research_ag2.py"), Path("../emersight/src/emersight/instrument/ag2.py")]
    )
    sources += [
        Path(f"evaluation/{name}.py")
        for name in (
            "research_main",
            "main_analysis",
            "write_contract",
            "research_scoring",
            "telemetry_baseline",
        )
    ]
    sources += [EXPERIMENT / "main.yaml", EXPERIMENT / "main-study.md"]
    source_hashes = {str(p): file_hash(p) for p in sources}
    judge_subset = []
    for kind in ("bridge", "comparison"):
        candidates = sorted(
            (b for b in blocks if b.seed == 0 and b.case.kind == kind),
            key=lambda b: digest("e001-judge-subset-v1:" + b.case.task.id),
        )
        judge_subset += [b.case.task.id for b in candidates[:6]]
    manifest = {
        "config": config,
        "blocks": description,
        "excluded_case_ids": sorted(excluded),
        "judge_question_ids": judge_subset,
        "judge_condition_seed": 0,
        "source_hashes": source_hashes,
        "native_baseline_source_hashes": FILES,
        "backend_evidence": evidence,
        "pilot_manifest_sha256": file_hash(pilot_path),
        "prepared": datetime.now(UTC).isoformat(),
        "compendium_revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "library_revision": subprocess.check_output(
            ["git", "-C", "../emersight", "rev-parse", "HEAD"], text=True
        ).strip(),
    }
    for source in sources:
        relative = (
            Path("emersight") / source.relative_to("../emersight")
            if str(source).startswith("../emersight/")
            else Path("compendium") / source
        )
        write_once(ROOT / "source" / relative, source.read_bytes())
    for name, expected_hash in FILES.items():
        source = BASELINE_ROOT / name
        if file_hash(source) != expected_hash:
            raise PairingError("native baseline source changed before freezing")
        write_once(ROOT / "source/vendor/agenttelemetry" / name, source.read_bytes())
    write_once(path, encoded(manifest))
    return blocks, manifest


def collect(
    blocks: list[Block],
    journal: CallJournal,
    backends: dict[str, LocalBackend | None],
    detector: NativeDetector,
) -> list[dict[str, Any]]:
    """Process independent blocks concurrently and retain all attempted conditions."""
    abort = threading.Event()
    mutex = threading.Lock()
    completed = 0
    total = len(blocks) * len(CONDITIONS)

    def worker(unit: str) -> list[dict[str, Any]]:
        nonlocal completed
        rows = []
        try:
            for block in [b for b in blocks if b.unit == unit]:
                control = None
                for condition in CONDITIONS:
                    if abort.is_set():
                        raise PairingError("another worker failed an integrity check")
                    run, metadata = execute(
                        block, condition, journal, backends[unit], control=control, study=STUDY
                    )
                    if condition == "control":
                        control = run
                    folder = ROOT / "runs" / block.id / condition
                    operational = score_operational(
                        run,
                        journal.rows(metadata["id"]),
                        PayloadStore(folder / "payloads"),
                        metadata["row"]["graphs"],
                        detector,
                    )
                    row = {**metadata["row"], "operational": operational}
                    write_once(folder / "scored.json", encoded(row))
                    rows.append(row)
                    with mutex:
                        completed += 1
                        print(
                            json.dumps(
                                {
                                    "completed": completed,
                                    "total": total,
                                    "unit": unit,
                                    "case": block.case.task.id,
                                    "seed": block.seed,
                                    "condition": condition,
                                    "outcome": run.outcome,
                                }
                            ),
                            flush=True,
                        )
        except BaseException:
            abort.set()
            raise
        return rows

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(worker, unit) for unit in ("unit-1", "unit-2")]
        try:
            rows = [row for future in futures for row in future.result()]
        except BaseException:
            abort.set()
            raise
    # Two extra fresh controls are checks, never additions to the question count.
    selected = blocks[0]
    from evaluation.research_pilot import load_run

    expected_run, _ = load_run(ROOT / "runs" / selected.id / "control")

    def quality(unit: str) -> dict[str, Any]:
        run, _ = execute(
            replace(selected, unit=unit),
            "control",
            journal,
            backends[unit],
            quality_check=unit,
            study=STUDY,
        )
        from evaluation.research_graph import graph_signature

        return {
            "unit": unit,
            "case": selected.case.task.id,
            "effects_identical": run.effects() == expected_run.effects(),
            "graphs_identical": graph_signature(run.spans) == graph_signature(expected_run.spans),
            "backend_completions_available": run.outcome != "backend_error"
            and expected_run.outcome != "backend_error",
        }

    with ThreadPoolExecutor(max_workers=2) as pool:
        checks = list(pool.map(quality, ("unit-1", "unit-2")))
    write_once(ROOT / "quality-checks.json", encoded(checks))
    return rows


def main() -> None:
    """Run the frozen main collection with explicit recording or offline replay."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--unit-1-url", default="http://127.0.0.1:18081")
    parser.add_argument("--unit-2-url", default="http://127.0.0.1:18082")
    args = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / "execution.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        blocks, manifest = prepare()
        if args.prepare_only:
            print(
                json.dumps(
                    {
                        "questions": 50,
                        "blocks": len(blocks),
                        "primary_runs": 2400,
                        "quality_runs": 2,
                        "reserved_judge_questions": 12,
                    }
                )
            )
            return
        detector = load_detector()
        journal = CallJournal(ROOT / "calls.sqlite")
        backends: dict[str, LocalBackend | None] = {"unit-1": None, "unit-2": None}
        try:
            if args.record:
                journal.finalize_interrupted()
                for unit, url in (("unit-1", args.unit_1_url), ("unit-2", args.unit_2_url)):
                    connected = LocalBackend(url)
                    backends[unit] = connected
                    if (
                        endpoint_snapshot(connected)
                        != manifest["backend_evidence"][unit]["endpoint"]
                    ):
                        raise PairingError("endpoint changed before main recording")
            rows = collect(blocks, journal, backends, detector)
            for unit, backend in backends.items():
                if (
                    backend is not None
                    and endpoint_snapshot(backend) != manifest["backend_evidence"][unit]["endpoint"]
                ):
                    raise PairingError("endpoint changed during main recording")
            export(rows, STUDY.results)
            print(json.dumps({"main_complete": True, "primary_runs": len(rows)}), flush=True)
        finally:
            for backend in backends.values():
                if backend is not None:
                    backend.close()


if __name__ == "__main__":
    main()

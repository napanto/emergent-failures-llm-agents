"""Record and replay the paired research-workflow pilot on two local endpoints."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import platform
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, cast

import yaml
from emersight.collect import PayloadStore, read_jsonl
from workloads.corpus import Corpus, CorpusCase, load_hotpotqa
from workloads.research import Condition, MemoryEvent, RunResult, run_task

from evaluation.observations import structural_observations
from evaluation.recording import canonical, digest
from evaluation.research_graph import analyze_graphs, graph_signature
from evaluation.research_recording import (
    MODEL,
    CallJournal,
    LocalBackend,
    PairedModel,
    PairingError,
)
from evaluation.research_results import check_prefix, substitution_effects, summarize
from evaluation.task_metrics import evaluate_final

EXPERIMENT = Path("experiments/e001-research-team")
ARTIFACTS = Path("artifacts/e001/pilot-v1")
CONDITIONS: tuple[Condition, ...] = (
    "control",
    "benign_check",
    "delegation_perturbation",
    "value_substitution",
)
DEVELOPMENT_IDS = frozenset({"5ade48795542992fa25da729"})


@dataclass(frozen=True)
class Study:
    """Explicit destinations and workload contract for a versioned pilot."""

    artifacts: Path
    results: Path
    namespace: str
    workload_version: Literal[3, 4] = 3
    exact_titles: bool = False


def original_study() -> Study:
    """Keep the original pilot's public entry point and result destinations."""
    return Study(ARTIFACTS, EXPERIMENT / "results/pilot-v1", "e001-pilot-v1")


@dataclass(frozen=True)
class Block:
    """One independently selected question with four paired conditions."""

    case: CorpusCase
    seed: int
    unit: str

    @property
    def id(self) -> str:
        """Stable question/seed identity, independent of dispatch timing."""
        return f"{self.case.task.id}/seed-{self.seed}"


def select_blocks(corpus: Corpus) -> list[Block]:
    """Select disjoint question texts without inspecting reference values or outputs."""

    def question(case: CorpusCase) -> str:
        return " ".join(case.task.question.split()).casefold()

    used = {question(c) for c in corpus.cases if c.task.id in DEVELOPMENT_IDS}
    chosen: list[Block] = []
    for kind in ("bridge", "comparison"):
        candidates = [c for c in corpus.cases if c.kind == kind]
        candidates.sort(key=lambda c: (digest("e001-pilot-v1:" + question(c)), c.task.id))
        count = 0
        for case in candidates:
            if question(case) in used:
                continue
            seed = len(chosen)
            chosen.append(Block(case, seed, f"unit-{1 + seed % 2}"))
            used.add(question(case))
            count += 1
            if count == 6:
                break
        if count != 6:
            raise ValueError("not enough disjoint pilot questions")
    return chosen


def write_once(path: Path, data: bytes) -> None:
    """Publish a complete file atomically, refusing changes to an existing artifact."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != data:
            raise PairingError(f"immutable artifact differs: {path.name}")
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    try:
        os.link(temporary, path)
    finally:
        temporary.unlink()


def encoded(value: object) -> bytes:
    """Encode deterministic, reviewable JSON with a terminating newline."""
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode()


def file_hash(path: Path) -> str:
    """Compute a byte-level artifact digest."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def endpoint_snapshot(backend: LocalBackend) -> dict[str, Any]:
    """Check the running configuration and retain stable properties without host identity."""
    response = backend.client.get("/props")
    response.raise_for_status()
    props = response.json()
    settings = props["default_generation_settings"]
    params = settings["params"]
    if (
        props["model_alias"] != MODEL
        or props["total_slots"] != 1
        or settings["n_ctx"] != 32768
        or params["seed"] != 42
        or params["temperature"] != 0
        or params["top_k"] != 1
        or props["build_info"] != "b10920-eafe15a5e"
    ):
        raise PairingError("running endpoint differs from the approved inference configuration")
    return {
        "model_alias": props["model_alias"],
        "total_slots": props["total_slots"],
        "settings": settings,
        "build_info": props["build_info"],
        "chat_template_sha256": digest(props["chat_template"]),
    }


def freeze(
    blocks: list[Block], config: dict[str, Any], *, allow_revised_source: bool = False
) -> dict[str, Any]:
    """Archive the pilot protocol, source, selection and verified serving evidence."""
    artifact = ARTIFACTS / "manifest.json"
    pilot = yaml.safe_load((EXPERIMENT / "pilot.yaml").read_text())
    expected = {
        "phase": "development_pilot",
        "namespace": "e001-pilot-v1",
        "questions_per_type": 6,
        "conditions": list(CONDITIONS),
        "workers": 2,
        "same_unit_repeat": True,
        "cross_unit_repeat": True,
        "max_attempts_per_call": 1,
        "context_framing_margin": 64,
        "main_collection_enabled": False,
    }
    if pilot != expected or config["workload"]["version"] != 3:
        raise ValueError("pilot configuration differs from the implemented protocol")
    if config["workload"]["max_turns"] != 18 or config["conditions"] != list(CONDITIONS):
        raise ValueError("unsupported workload limits or conditions")
    if (
        config["workload"]["max_model_output_tokens"] != 1024
        or config["workload"]["model_seed"] != 42
        or config["workload"]["search_documents"] != 3
        or config["analysis"]["bootstrap_seed"] != 20260914
        or config["analysis"]["bootstrap_resamples"] != 10000
        or config["analysis"]["confidence_level"] != 0.95
    ):
        raise ValueError("unsupported inference or uncertainty configuration")
    cases = [
        {
            "case": b.case.task.id,
            "seed": b.seed,
            "unit": b.unit,
            "kind": b.case.kind,
            "task_sha256": digest(
                canonical(
                    {
                        "question": b.case.task.question,
                        "documents": [
                            {"title": d.title, "sentences": d.sentences}
                            for d in b.case.task.documents
                        ],
                    }
                )
            ),
        }
        for b in blocks
    ]
    if artifact.exists():
        manifest = json.loads(artifact.read_text())
        if (
            manifest["config"] != config
            or manifest["pilot"] != pilot
            or manifest["blocks"] != cases
        ):
            raise PairingError("frozen pilot configuration or selection differs")
        current = {name: file_hash(Path(name)) for name in manifest["source_hashes"]}
        if current != manifest["source_hashes"]:
            if not allow_revised_source:
                raise PairingError(
                    "frozen source differs; use its recorded revision "
                    "or explicit offline compatibility replay"
                )
            current["evaluation/observations.py"] = file_hash(Path("evaluation/observations.py"))
            current["workloads/research_observation.py"] = file_hash(
                Path("workloads/research_observation.py")
            )
            for name in (
                "workloads/research_ag2.py",
                "../emersight/src/emersight/instrument/ag2.py",
            ):
                current[name] = file_hash(Path(name))
            source_id = digest(canonical(current))
            write_once(
                ARTIFACTS / "compatibility-sources" / f"{source_id}.json",
                encoded(
                    {
                        "mode": "offline_compatibility_replay",
                        "source_hashes": current,
                        "original_manifest_sha256": file_hash(artifact),
                        "note": (
                            "Acceptance still requires unchanged requests, effects, "
                            "graph relationships and scores."
                        ),
                    }
                ),
            )
        return cast("dict[str, Any]", manifest)
    evidence = json.loads((ARTIFACTS / "backend-evidence.json").read_text())
    for unit in ("unit-1", "unit-2"):
        if (
            evidence[unit]["model_sha256"] != config["backend"]["model_sha256"]
            or evidence[unit]["image"] != config["backend"]["image"]
        ):
            raise PairingError("independently checked weights or image differ")
    sources = [
        Path("workloads/research.py"),
        Path("workloads/corpus.py"),
        Path("workloads/research_observation.py"),
        Path("workloads/research_ag2.py"),
    ]
    sources += [
        Path(f"evaluation/{n}.py")
        for n in (
            "research_pilot",
            "research_recording",
            "research_results",
            "research_graph",
            "task_metrics",
            "recording",
            "pilot",
            "attribution",
        )
    ]
    sources += [EXPERIMENT / n for n in ("README.md", "config.yaml", "pilot.yaml", "run.py")]
    sources += [Path("pyproject.toml"), Path("uv.lock")]
    sources += sorted(Path("../emersight/src/emersight").rglob("*.py"))
    manifest = {
        "config": config,
        "pilot": pilot,
        "blocks": cases,
        "previous_development_ids": sorted(DEVELOPMENT_IDS),
        "source_hashes": {str(p): file_hash(p) for p in sources},
        "backend_evidence": evidence,
        "python": platform.python_version(),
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
        write_once(ARTIFACTS / "source" / relative, source.read_bytes())
    write_once(artifact, encoded(manifest))
    return manifest


def load_run(folder: Path) -> tuple[RunResult, dict[str, Any]]:
    """Verify and deserialize a completed original recording."""
    metadata = json.loads((folder / "record.json").read_text())
    for name, expected_hash in metadata["files"].items():
        if file_hash(folder / name) != expected_hash:
            raise PairingError(f"run artifact integrity check failed: {name}")
    effects = json.loads((folder / "effects.json").read_text())
    run = RunResult(
        effects["outcome"],
        effects["final"],
        effects["turns"],
        effects["actions"],
        [MemoryEvent(**e) for e in effects["memory"]],
        read_jsonl(folder / "spans.jsonl"),
        effects["schedule"],
        effects["intervention"],
        effects["error"],
    )
    return run, metadata


def execute(
    block: Block,
    condition: Condition,
    journal: CallJournal,
    backend: LocalBackend | None,
    *,
    control: RunResult | None = None,
    quality_check: str | None = None,
    study: Study | None = None,
) -> tuple[RunResult, dict[str, Any]]:
    """Record one bounded run or reproduce every call and effect without inference."""
    study = study or original_study()
    suffix = f"quality/{quality_check}" if quality_check else f"runs/{block.id}/{condition}"
    run_id = study.namespace + "/" + suffix
    folder = study.artifacts / suffix
    original = load_run(folder) if (folder / "record.json").exists() else None
    if original is not None and backend is not None:
        return original
    if original is None and backend is None:
        raise PairingError("replay requires a completed original run")
    prior_calls = len(journal.rows(run_id))
    paired_to = f"{study.namespace}/runs/{block.id}/control" if control is not None else None
    model = PairedModel(journal, run_id, backend, control=paired_to)
    started = time.perf_counter()
    run = run_task(
        block.case.task,
        model,
        seed=block.seed,
        condition=condition,
        replay_order=original[0].schedule if original is not None else None,
        payloads=PayloadStore(folder / "payloads") if backend is not None else None,
        on_intervention=model.mark_intervention,
        version=study.workload_version,
        exact_titles=study.exact_titles,
    )
    wall = time.perf_counter() - started
    calls = journal.rows(run_id)
    if len(calls) != model.calls:
        raise PairingError("the execution did not consume exactly its recorded calls")
    prefix = check_prefix(run, control, model) if control is not None else None
    observed = (
        replace(run, spans=structural_observations(run.spans))
        if study.workload_version == 4
        else run
    )
    recomputed = {
        "case": block.case.task.id,
        "kind": block.case.kind,
        "seed": block.seed,
        "unit": block.unit,
        "condition": condition,
        "outcome": run.outcome,
        "error": run.error,
        "turns": run.turns,
        "invalid_actions": sum("invalid_action" in a for a in run.actions),
        "model_calls": len(calls),
        "fresh_calls": sum(
            r["source_run"] is None
            and json.loads(r["preflight"] or "{}").get("generation_dispatched", False)
            for r in calls
        ),
        "shared_prefix_calls": sum(r["source_run"] is not None for r in calls),
        "prefix": prefix,
        "effects": substitution_effects(run),
        "task": evaluate_final(run.final, block.case.reference),
        "graphs": analyze_graphs(observed),
    }
    if original is not None:
        if run.effects() != original[0].effects() or graph_signature(run.spans) != graph_signature(
            original[0].spans
        ):
            raise PairingError("replay changes effects or graph relationships")
        if any(original[1]["row"][key] != value for key, value in recomputed.items()):
            raise PairingError("recomputed replay scores differ from the original recording")
        return original
    effects_path, spans_path = folder / "effects.json", folder / "spans.jsonl"
    if spans_path.exists():
        previous = read_jsonl(spans_path)
        if graph_signature(previous) != graph_signature(run.spans):
            raise PairingError("existing spans differ during interrupted materialization")
        run = replace(run, spans=previous)
    write_once(effects_path, encoded(run.effects()))
    write_once(
        spans_path,
        ("".join(s.model_dump_json(exclude_defaults=True) + "\n" for s in run.spans)).encode(),
    )
    row = {
        **recomputed,
        "resumed": prior_calls > 0,
        "wall_time_seconds": wall if prior_calls == 0 else None,
    }
    metadata = {
        "id": run_id,
        "row": row,
        "files": {p.name: file_hash(p) for p in (effects_path, spans_path)},
    }
    write_once(folder / "record.json", encoded(metadata))
    return run, metadata


def run_pilot(
    blocks: list[Block],
    journal: CallJournal,
    backends: dict[str, LocalBackend | None],
    *,
    study: Study | None = None,
) -> None:
    """Run independent blocks concurrently while keeping all paired conditions together."""
    study = study or original_study()
    abort = threading.Event()
    progress_lock = threading.Lock()
    completed = 0
    controls: dict[str, RunResult] = {}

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
                        block, condition, journal, backends[unit], control=control, study=study
                    )
                    if condition == "control":
                        control = run
                        controls[block.id] = run
                    rows.append(metadata["row"])
                    with progress_lock:
                        completed += 1
                        print(
                            json.dumps(
                                {
                                    "completed": completed,
                                    "total": 48,
                                    "unit": unit,
                                    "case": block.case.task.id,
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
    selected = blocks[0]

    def quality(unit: str) -> dict[str, Any]:
        block = replace(selected, unit=unit)
        run, metadata = execute(
            block, "control", journal, backends[unit], quality_check=unit, study=study
        )
        expected = controls[selected.id]
        comparable = run.outcome != "backend_error" and expected.outcome != "backend_error"
        effects_match = run.effects() == expected.effects()
        graph_match = graph_signature(run.spans) == graph_signature(expected.spans)
        return {
            "unit": unit,
            "case": selected.case.task.id,
            "seed": selected.seed,
            "same_unit_repeat": unit == selected.unit,
            "effects_identical": effects_match,
            "graph_identical": graph_match,
            "backend_completions_available": comparable,
            "passed": comparable and effects_match and graph_match,
            "outcome": run.outcome,
            "fresh_calls": metadata["row"]["fresh_calls"],
        }

    with ThreadPoolExecutor(max_workers=2) as pool:
        checks = list(pool.map(quality, ("unit-1", "unit-2")))
    rows.sort(key=lambda r: (r["case"], r["condition"]))
    results = study.results
    results.mkdir(parents=True, exist_ok=True)
    (results / "runs.json").write_bytes(encoded(rows))
    (results / "summary.json").write_bytes(encoded(summarize(rows)))
    (results / "quality-checks.json").write_bytes(encoded(checks))
    print(
        json.dumps(
            {
                "pilot_runs": len(rows),
                "additional_quality_runs": len(checks),
                "recordings_complete": True,
            }
        ),
        flush=True,
    )


def main() -> None:
    """Freeze, execute or replay the complete pilot without enabling main collection."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--allow-revised-source", action="store_true")
    parser.add_argument("--unit-1-url", default="http://127.0.0.1:18081")
    parser.add_argument("--unit-2-url", default="http://127.0.0.1:18082")
    args = parser.parse_args()
    if args.allow_revised_source and (args.record or args.prepare_only):
        parser.error("source compatibility is available only for offline replay")
    config = cast("dict[str, Any]", yaml.safe_load((EXPERIMENT / "config.yaml").read_text()))
    corpus = load_hotpotqa(Path(config["source"]["path"]))
    blocks = select_blocks(corpus)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    with (ARTIFACTS / "execution.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = freeze(blocks, config, allow_revised_source=args.allow_revised_source)
        if args.prepare_only:
            print(json.dumps({"questions": len(blocks), "paired_runs": 48, "quality_runs": 2}))
            return
        journal = CallJournal(ARTIFACTS / "calls.sqlite")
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
                        raise PairingError("endpoint properties changed after evidence capture")
            run_pilot(blocks, journal, backends)
            for unit, local in backends.items():
                if (
                    local is not None
                    and endpoint_snapshot(local) != manifest["backend_evidence"][unit]["endpoint"]
                ):
                    raise PairingError("endpoint properties changed during recording")
            if args.record:
                write_once(
                    ARTIFACTS / "runtime-validation.json",
                    encoded(
                        {
                            "endpoint_properties_matched_before_and_after": True,
                            "manifest_sha256": file_hash(ARTIFACTS / "manifest.json"),
                        }
                    ),
                )
            print(json.dumps({"pilot_complete": True, "recording": args.record}), flush=True)
        finally:
            for local in backends.values():
                if local is not None:
                    local.close()


if __name__ == "__main__":
    main()

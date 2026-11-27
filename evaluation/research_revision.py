"""Freeze and run the revised research contract on the original development cohort."""

from __future__ import annotations

import argparse
import fcntl
import json
import platform
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import yaml
from workloads.corpus import load_hotpotqa

from evaluation.recording import canonical, digest
from evaluation.research_pilot import (
    CONDITIONS,
    EXPERIMENT,
    Block,
    Study,
    encoded,
    endpoint_snapshot,
    file_hash,
    run_pilot,
    write_once,
)
from evaluation.research_recording import CallJournal, LocalBackend, PairingError


def study_for(iteration: int) -> Study:
    """Separate each development revision's journal, source and results."""
    if iteration not in {2, 3}:
        raise ValueError("unsupported development iteration")
    return Study(
        Path(f"artifacts/e001/pilot-v{iteration}"),
        EXPERIMENT / f"results/pilot-v{iteration}",
        f"e001-pilot-v{iteration}",
        4,
        exact_titles=iteration == 3,
    )


def prepare(
    iteration: int = 2, *, allow_revised_source: bool = False
) -> tuple[list[Block], dict[str, Any]]:
    """Preserve cohort membership and archive the new protocol before collection."""
    study = study_for(iteration)
    root = study.artifacts
    previous_path = Path("artifacts/e001/pilot-v1/manifest.json")
    previous = json.loads(previous_path.read_text())
    config = yaml.safe_load((EXPERIMENT / f"pilot-v{iteration}.yaml").read_text())
    expected = {
        "phase": "development_revision",
        "namespace": study.namespace,
        "workload_version": 4,
        "cohort": "original_pilot_questions_and_seeds",
        "conditions": list(CONDITIONS),
        "model": "qwen3.6-35b-a3b-b10920-q4",
        "model_seed": 42,
        "max_output_tokens": 1024,
        "max_turns": 18,
        "search_documents": 3,
        "workers": 2,
        "write_intervention": "first_eligible_write_any_role",
        "answer_contract": "minimal_phrase_with_separate_explanation",
        "verification": "explicit_assessment_of_current_version",
        "verification_evidence": "previously_retrieved_documents",
        "application_identity": "bound_node_role",
        "diagnostic_time_basis": "boundary_order",
        "same_unit_repeat": True,
        "cross_unit_repeat": True,
        "bootstrap_seed": 20260914,
        "bootstrap_samples": 10000,
        "main_collection_enabled": False,
    }
    if iteration == 3:
        expected["retrieval"] = "exact_title_first_else_overlap"
    if config != expected:
        raise ValueError("configuration differs from the revised development protocol")
    corpus = load_hotpotqa(Path(previous["config"]["source"]["path"]))
    cases = {c.task.id: c for c in corpus.cases}
    blocks = [Block(cases[b["case"]], b["seed"], b["unit"]) for b in previous["blocks"]]
    if len(blocks) != 12 or len({b.case.task.id for b in blocks}) != 12:
        raise ValueError("the original twelve-question cohort is required")
    path = root / "manifest.json"
    if path.exists():
        manifest = json.loads(path.read_text())
        if manifest["config"] != config or manifest["original_manifest_sha256"] != file_hash(
            previous_path
        ):
            raise PairingError("revised pilot configuration or original cohort changed")
        current = {name: file_hash(Path(name)) for name in manifest["source_hashes"]}
        observation_source = "workloads/research_observation.py"
        current[observation_source] = file_hash(Path(observation_source))
        for name in ("workloads/research_ag2.py", "../emersight/src/emersight/instrument/ag2.py"):
            current[name] = file_hash(Path(name))
        if current != manifest["source_hashes"]:
            if not allow_revised_source:
                raise PairingError(
                    "revised pilot source changed; original-source recording is required"
                )
            write_once(
                root / "compatibility-sources" / f"{digest(canonical(current))}.json",
                encoded(
                    {
                        "mode": "offline_compatibility_replay",
                        "source_hashes": current,
                        "original_manifest_sha256": file_hash(path),
                    }
                ),
            )
        return blocks, cast("dict[str, Any]", manifest)
    evidence = json.loads((root / "backend-evidence.json").read_text())
    for unit in ("unit-1", "unit-2"):
        original = previous["backend_evidence"][unit]
        for key in ("image", "command", "model_sha256", "endpoint"):
            if evidence[unit][key] != original[key]:
                raise PairingError(f"revised pilot changes the serving configuration: {key}")
    sources = [Path(name) for name in previous["source_hashes"]]
    sources += [
        Path("workloads/research_observation.py"),
        Path("workloads/research_ag2.py"),
        Path("../emersight/src/emersight/instrument/ag2.py"),
        Path("evaluation/research_revision.py"),
        Path("evaluation/observations.py"),
        EXPERIMENT / f"pilot-v{iteration}.yaml",
        EXPERIMENT / "revised-pilot.md",
    ]
    if iteration == 3:
        sources.append(EXPERIMENT / "lookup-pilot.md")
    manifest = {
        "config": config,
        "original_manifest_sha256": file_hash(previous_path),
        "blocks": previous["blocks"],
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
        "interpretation": "Development on inspected questions; not held-out confirmation.",
    }
    for source in sources:
        relative = (
            Path("emersight") / source.relative_to("../emersight")
            if str(source).startswith("../emersight/")
            else Path("compendium") / source
        )
        write_once(root / "source" / relative, source.read_bytes())
    write_once(path, encoded(manifest))
    return blocks, manifest


def main() -> None:
    """Run the complete revision with one recording worker per pinned endpoint."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--iteration", type=int, choices=(2, 3), default=2)
    parser.add_argument("--allow-revised-source", action="store_true")
    parser.add_argument("--unit-1-url", default="http://127.0.0.1:18081")
    parser.add_argument("--unit-2-url", default="http://127.0.0.1:18082")
    args = parser.parse_args()
    if args.allow_revised_source and (args.record or args.prepare_only):
        parser.error("source compatibility is available only for offline replay")
    study = study_for(args.iteration)
    root = study.artifacts
    root.mkdir(parents=True, exist_ok=True)
    with (root / "execution.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        blocks, manifest = prepare(args.iteration, allow_revised_source=args.allow_revised_source)
        if args.prepare_only:
            print(json.dumps({"development_questions": 12, "primary_runs": 48, "quality_runs": 2}))
            return
        journal = CallJournal(root / "calls.sqlite")
        backends: dict[str, LocalBackend | None] = {"unit-1": None, "unit-2": None}
        try:
            if args.record:
                journal.finalize_interrupted()
                for unit, url in (("unit-1", args.unit_1_url), ("unit-2", args.unit_2_url)):
                    backend = LocalBackend(url)
                    backends[unit] = backend
                    if endpoint_snapshot(backend) != manifest["backend_evidence"][unit]["endpoint"]:
                        raise PairingError("endpoint properties changed before recording")
            run_pilot(blocks, journal, backends, study=study)
            for unit, connected in backends.items():
                if (
                    connected is not None
                    and endpoint_snapshot(connected)
                    != manifest["backend_evidence"][unit]["endpoint"]
                ):
                    raise PairingError("endpoint properties changed during recording")
            if args.record:
                write_once(
                    root / "runtime-validation.json",
                    encoded(
                        {
                            "endpoint_properties_matched_before_and_after": True,
                            "manifest_sha256": file_hash(root / "manifest.json"),
                        }
                    ),
                )
            print(
                json.dumps({"revised_pilot_complete": True, "recording": args.record}), flush=True
            )
        finally:
            for connected in backends.values():
                if connected is not None:
                    connected.close()


if __name__ == "__main__":
    main()

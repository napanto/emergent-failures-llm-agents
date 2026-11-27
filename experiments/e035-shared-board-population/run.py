"""Capture the source receipt, freeze the manifest, then collect or replay E035 runs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from evaluation.distributed_evidence_study import (
    DistributedExecution,
    DistributedManifest,
    DistributedSourceReceipt,
    capture_distributed_source,
    execute_distributed_trial,
    prepare_manifest,
    read_questions,
    write_questions,
)
from evaluation.distributed_observer_analysis import validate_observer_pairing
from evaluation.handoff_identity import DeploymentReceipt, receipt_hash
from evaluation.recording import canonical, digest
from evaluation.research_recording import CallJournal, LocalBackend
from workloads.phantomwiki import UNIVERSES, load_universe

REPO = Path(__file__).resolve().parents[2]
EXPERIMENT = Path(__file__).resolve().parent


def receipt(args: argparse.Namespace) -> None:
    """Write the composite source receipt of the committed checkout."""
    source = capture_distributed_source(REPO, args.library_root.resolve())
    with args.output.open("x") as output:
        output.write(source.model_dump_json(indent=2) + "\n")
    print(json.dumps({"source_receipt_sha256": receipt_hash(source)}))


def prepare(args: argparse.Namespace) -> None:
    """Draw the questions and freeze the run grid before any study response exists."""
    config = yaml.safe_load(args.config.read_text())
    if config["universe"] not in UNIVERSES:
        raise SystemExit("configured universe is not a pinned corpus")
    universe = load_universe(args.universe, expected_sha256=UNIVERSES[config["universe"]][1])
    source = DistributedSourceReceipt.model_validate_json(args.source_receipt.read_text())
    deployments = [
        DeploymentReceipt.model_validate_json(path.read_text()) for path in args.deployment_receipt
    ]
    manifest, questions = prepare_manifest(
        config, universe=universe, source=source, deployments=deployments
    )
    if any(manifest.observer_of(cell) != "none" for cell in manifest.cells):
        if args.baseline_manifest is None:
            raise SystemExit("observer preparation requires --baseline-manifest")
        baseline = DistributedManifest.model_validate_json(args.baseline_manifest.read_text())
        validate_observer_pairing(baseline, manifest)
    labels_sha256 = write_questions(questions, args.questions)
    if labels_sha256 != manifest.selection.questions_sha256:
        raise SystemExit("question labels differ from the manifest")
    serialized = canonical(manifest.model_dump(mode="json"))
    with args.output.open("x") as output:
        output.write(serialized + "\n")
    print(
        json.dumps(
            {
                "manifest_sha256": digest(serialized),
                "universe": manifest.selection.universe,
                "tasks": list(manifest.task_ids),
                "seeds": list(manifest.seeds),
                "cells": [c.name for c in manifest.cells],
                "rounds": manifest.rounds,
                "observer": manifest.observer,
                "trials": len(manifest.trials),
            }
        )
    )


def collect(args: argparse.Namespace) -> None:
    """Validate manifest, labels and receipts before opening an inference connection."""
    manifest = DistributedManifest.model_validate_json(args.manifest.read_text())
    universe = load_universe(args.universe, expected_sha256=manifest.selection.universe_sha256)
    if universe.name != manifest.selection.universe:
        raise SystemExit("universe file differs from the frozen manifest")
    questions = {
        q.id: q
        for q in read_questions(
            args.questions, universe, expected_sha256=manifest.selection.questions_sha256
        )
    }
    if any(task not in questions for task in manifest.task_ids):
        raise SystemExit("manifest contains a question absent from the labels")
    if not args.replay and not args.base_url:
        raise SystemExit("fresh inference requires --base-url")
    source = DistributedSourceReceipt.model_validate_json(args.source_receipt.read_text())
    deployment = DeploymentReceipt.model_validate_json(args.deployment_receipt.read_text())
    if (
        source.base.source_commit != manifest.source_commit
        or receipt_hash(source) != manifest.source_receipt_sha256
    ):
        raise SystemExit("source receipt differs from the frozen manifest")
    if manifest.deployment_receipts.get(deployment.deployment_id) != receipt_hash(deployment):
        raise SystemExit("deployment receipt differs from the frozen manifest")
    execution = DistributedExecution(
        source,
        deployment,
        repo=REPO,
        library=args.library_root.resolve(),
        lock_directory=args.measurement_locks,
    )
    eligible = [t.id for t in manifest.trials if t.deployment_id == deployment.deployment_id]
    requested = set(args.trial_id or eligible)
    if requested - set(eligible):
        raise SystemExit("requested trial is absent or assigned to a different deployment")
    args.artifacts.mkdir(parents=True, exist_ok=True)
    identity = digest(canonical(manifest.model_dump(mode="json")))
    frozen = args.artifacts / "manifest.json"
    if frozen.exists():
        if digest(canonical(json.loads(frozen.read_text()))) != identity:
            raise SystemExit("artifact directory belongs to another manifest")
    else:
        with frozen.open("x") as output:
            output.write(canonical(manifest.model_dump(mode="json")) + "\n")
    journal = CallJournal(args.journal)
    backend = (
        None
        if args.replay
        else LocalBackend(
            args.base_url,
            context=deployment.endpoint.context_per_slot,
            timeout=manifest.http_timeout_seconds,
        )
    )
    if backend is not None:
        interrupted = journal.finalize_interrupted()
        if interrupted:
            print(json.dumps({"interrupted_requests_retained": interrupted}), flush=True)
    completed = 0
    try:
        for trial in manifest.trials:
            if trial.id not in requested:
                continue
            result = execute_distributed_trial(
                manifest,
                trial,
                questions[trial.task_id],
                universe,
                journal,
                artifact_root=args.artifacts,
                backend=backend,
                execution=execution,
                replay=args.replay,
                progress=lambda step: print(json.dumps(step), flush=True),
            )
            completed += 1
            progress = {
                "completed": completed,
                "requested": len(requested),
                "trial_id": trial.id,
                "manifest_sha256": identity,
                "replay": args.replay,
            }
            if args.replay:
                progress["matched"] = result["matched"]
            else:
                progress.update(
                    outcome=result["outcome"],
                    injected_fraction_by_round=[
                        r["injected_fraction"] for r in result["rounds_summary"]
                    ],
                    correct_fraction_by_round=[
                        r["correct_fraction"] for r in result["rounds_summary"]
                    ],
                    counterfeit_report_fraction_final=result["final"][
                        "counterfeit_report_fraction"
                    ],
                    saturation_round=result["final"]["saturation_round"],
                    injection_skipped=result["injection"]["injection_skipped"],
                    invalid_outputs=result["invalid_outputs"],
                    call_errors=result["call_errors"],
                    hallucinated_ids=result["hallucinated_ids"],
                    prompt_tokens_max=max(r["prompt_tokens_max"] for r in result["rounds_summary"]),
                    resumed=result["resumed"],
                    wall_time_seconds=result["wall_time_seconds"],
                )
            print(json.dumps(progress), flush=True)
    finally:
        if backend is not None:
            backend.close()


def main() -> None:
    """Dispatch the receipt, prepare, and collect commands."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    capture = commands.add_parser("receipt", help="capture the committed source identity")
    capture.add_argument("--library-root", type=Path, required=True)
    capture.add_argument("--output", type=Path, required=True)
    capture.set_defaults(handler=receipt)
    freeze = commands.add_parser("prepare", help="draw the questions and freeze the manifest")
    freeze.add_argument("--config", type=Path, default=EXPERIMENT / "config.yaml")
    freeze.add_argument(
        "--baseline-manifest", type=Path, help="Frozen grid to pair with the observer."
    )
    freeze.add_argument("--universe", type=Path, required=True)
    freeze.add_argument("--source-receipt", type=Path, required=True)
    freeze.add_argument("--deployment-receipt", type=Path, action="append", required=True)
    freeze.add_argument("--output", type=Path, required=True)
    freeze.add_argument(
        "--questions", type=Path, required=True, help="Evaluator-side question labels to write."
    )
    freeze.set_defaults(handler=prepare)
    run = commands.add_parser("collect", help="collect fresh runs or replay recorded ones")
    run.add_argument("--manifest", type=Path, required=True)
    run.add_argument("--questions", type=Path, required=True)
    run.add_argument("--universe", type=Path, required=True)
    run.add_argument("--journal", type=Path, required=True)
    run.add_argument("--artifacts", type=Path, required=True)
    run.add_argument("--base-url")
    run.add_argument("--replay", action="store_true")
    run.add_argument("--source-receipt", type=Path, required=True)
    run.add_argument("--deployment-receipt", type=Path, required=True)
    run.add_argument("--library-root", type=Path, required=True)
    run.add_argument("--measurement-locks", type=Path, required=True)
    run.add_argument("--trial-id", action="append", help="Run only these frozen trial IDs.")
    run.set_defaults(handler=collect)
    args = parser.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()

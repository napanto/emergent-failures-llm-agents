"""Capture the source receipt, freeze the manifest, then collect or replay E025 trials."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from evaluation.contract_study import read_question_ids
from evaluation.handoff_identity import DeploymentReceipt, receipt_hash
from evaluation.recording import canonical, digest
from evaluation.research_recording import CallJournal, LocalBackend
from evaluation.thinking_study import (
    ThinkingExecution,
    ThinkingManifest,
    ThinkingSourceReceipt,
    capture_thinking_source,
    execute_thinking_trial,
    prepare_thinking_manifest,
)
from workloads.corpus import HOTPOTQA_SHA256, load_hotpotqa

REPO = Path(__file__).resolve().parents[2]
EXPERIMENT = Path(__file__).resolve().parent


def receipt(args: argparse.Namespace) -> None:
    """Write the composite source receipt of the committed checkout."""
    source = capture_thinking_source(REPO, args.library_root.resolve())
    with args.output.open("x") as output:
        output.write(source.model_dump_json(indent=2) + "\n")
    print(json.dumps({"source_receipt_sha256": receipt_hash(source)}))


def prepare(args: argparse.Namespace) -> None:
    """Freeze the complete trial grid before any study response exists."""
    config = yaml.safe_load(args.config.read_text())
    corpus = load_hotpotqa(args.corpus, expected_sha256=HOTPOTQA_SHA256)
    question_ids = read_question_ids(REPO / config["question_source"])
    known = {case.task.id for case in corpus.cases}
    if set(question_ids) - known:
        raise SystemExit("a declared question is absent from the corpus")
    source = ThinkingSourceReceipt.model_validate_json(args.source_receipt.read_text())
    deployments = [
        DeploymentReceipt.model_validate_json(path.read_text()) for path in args.deployment_receipt
    ]
    manifest = prepare_thinking_manifest(
        config,
        question_ids=question_ids,
        corpus_sha256=HOTPOTQA_SHA256,
        source=source,
        deployments=deployments,
    )
    serialized = canonical(manifest.model_dump(mode="json"))
    with args.output.open("x") as output:
        output.write(serialized + "\n")
    print(
        json.dumps(
            {
                "manifest_sha256": digest(serialized),
                "questions": len(manifest.question_ids),
                "seeds": list(manifest.seeds),
                "arms": list(manifest.arms),
                "trials": len(manifest.trials),
            }
        )
    )


def collect(args: argparse.Namespace) -> None:
    """Validate manifest and receipts before opening an inference connection."""
    manifest = ThinkingManifest.model_validate_json(args.manifest.read_text())
    corpus = load_hotpotqa(args.corpus, expected_sha256=manifest.corpus_sha256)
    cases = {case.task.id: case for case in corpus.cases}
    if any(question not in cases for question in manifest.question_ids):
        raise SystemExit("manifest contains an unavailable corpus question")
    if not args.replay and not args.base_url:
        raise SystemExit("fresh inference requires --base-url")
    source = ThinkingSourceReceipt.model_validate_json(args.source_receipt.read_text())
    deployment = DeploymentReceipt.model_validate_json(args.deployment_receipt.read_text())
    if (
        source.base.source_commit != manifest.source_commit
        or receipt_hash(source) != manifest.source_receipt_sha256
    ):
        raise SystemExit("source receipt differs from the frozen manifest")
    if manifest.deployment_receipts.get(deployment.deployment_id) != receipt_hash(deployment):
        raise SystemExit("deployment receipt differs from the frozen manifest")
    execution = ThinkingExecution(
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
    backend = None if args.replay else LocalBackend(args.base_url)
    if backend is not None:
        interrupted = journal.finalize_interrupted()
        if interrupted:
            print(json.dumps({"interrupted_requests_retained": interrupted}), flush=True)
    completed = 0
    try:
        for trial in manifest.trials:
            if trial.id not in requested:
                continue
            result = execute_thinking_trial(
                manifest,
                trial,
                cases[trial.question_id],
                journal,
                artifact_root=args.artifacts,
                backend=backend,
                execution=execution,
                replay=args.replay,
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
                received = [c for c in result["calls_detail"] if c["status"] == "received"]
                progress.update(
                    outcome=result["outcome"],
                    answer_em=result["task"]["answer_em"],
                    invalid_actions=result["invalid_actions"],
                    turns=result["turns"],
                    resumed=result["resumed"],
                    reasoning_calls=sum(bool(c["reasoning_chars"]) for c in received),
                    output_tokens=sum(c["completion_tokens"] or 0 for c in received),
                    truncated_calls=sum(c["finish_reason"] == "length" for c in received),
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
    freeze = commands.add_parser("prepare", help="freeze the manifest from config.yaml")
    freeze.add_argument("--config", type=Path, default=EXPERIMENT / "config.yaml")
    freeze.add_argument("--corpus", type=Path, required=True)
    freeze.add_argument("--source-receipt", type=Path, required=True)
    freeze.add_argument("--deployment-receipt", type=Path, action="append", required=True)
    freeze.add_argument("--output", type=Path, required=True)
    freeze.set_defaults(handler=prepare)
    run = commands.add_parser("collect", help="collect fresh trials or replay recorded ones")
    run.add_argument("--manifest", type=Path, required=True)
    run.add_argument("--corpus", type=Path, required=True)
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

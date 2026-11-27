"""Collect or replay a frozen handoff manifest without overwriting prior attempts."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from evaluation.handoff_identity import (
    DeploymentReceipt,
    ExecutionContext,
    SourceReceipt,
    receipt_hash,
)
from evaluation.handoff_study import Manifest, execute_trial
from evaluation.recording import canonical, digest
from evaluation.research_recording import CallJournal, LocalBackend
from workloads.corpus import load_hotpotqa


def main() -> None:
    """Validate the complete manifest before opening an inference connection."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--journal", type=Path, required=True)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--base-url")
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--source-receipt", type=Path, required=True)
    parser.add_argument("--deployment-receipt", type=Path, required=True)
    parser.add_argument("--library-root", type=Path, required=True)
    parser.add_argument("--measurement-locks", type=Path, required=True)
    parser.add_argument("--trial-id", action="append", help="Run only these frozen trial IDs.")
    args = parser.parse_args()
    manifest = Manifest.model_validate_json(args.manifest.read_text())
    corpus = load_hotpotqa(args.corpus, expected_sha256=manifest.corpus_sha256)
    cases = {case.task.id: case for case in corpus.cases}
    if any(trial.task_id not in cases for trial in manifest.trials):
        parser.error("manifest contains an unavailable corpus task")
    if not args.replay and not args.base_url:
        parser.error("fresh inference requires --base-url")
    source = SourceReceipt.model_validate_json(args.source_receipt.read_text())
    deployment = DeploymentReceipt.model_validate_json(args.deployment_receipt.read_text())
    if (
        source.source_commit != manifest.source_commit
        or receipt_hash(source) != manifest.source_receipt_sha256
    ):
        parser.error("source receipt differs from the frozen manifest")
    if manifest.deployment_receipts.get(deployment.deployment_id) != receipt_hash(deployment):
        parser.error("deployment receipt differs from the frozen manifest")
    execution = ExecutionContext(
        source,
        deployment,
        repo=Path(__file__).resolve().parents[2],
        library=args.library_root,
        lock_directory=args.measurement_locks,
    )
    eligible = [
        trial.id for trial in manifest.trials if trial.deployment_id == deployment.deployment_id
    ]
    requested = set(args.trial_id or eligible)
    if requested - set(eligible):
        parser.error("requested trial is assigned to a different deployment")
    if requested - {trial.id for trial in manifest.trials}:
        parser.error("requested trial is absent from the frozen manifest")
    args.artifacts.mkdir(parents=True, exist_ok=True)
    identity = digest(canonical(manifest.model_dump(mode="json")))
    frozen = args.artifacts / "manifest.json"
    if frozen.exists():
        if digest(canonical(json.loads(frozen.read_text()))) != identity:
            parser.error("artifact directory belongs to another manifest")
    else:
        with frozen.open("x") as output:
            output.write(canonical(manifest.model_dump(mode="json")) + "\n")
    journal = CallJournal(args.journal)
    backend = LocalBackend(args.base_url) if not args.replay else None
    try:
        for trial in manifest.trials:
            if trial.id not in requested:
                continue
            result = execute_trial(
                trial,
                cases[trial.task_id],
                journal,
                artifact_root=args.artifacts,
                backend=backend,
                execution=execution,
                max_output_tokens=manifest.max_output_tokens,
                replay=args.replay,
                sampling=manifest.sampling,
            )
            print(
                canonical(
                    {
                        "trial_id": trial.id,
                        "manifest_sha256": identity,
                        "replay": args.replay,
                        "summary": result.get("measurements", result),
                    }
                ),
                flush=True,
            )
    finally:
        if backend is not None:
            backend.close()


if __name__ == "__main__":
    main()

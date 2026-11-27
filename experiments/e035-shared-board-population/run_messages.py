"""Run the unchanged E035 runner with addressed private messages (exploratory variant).

The launcher checks the pinned workload, study and runner, installs the
decoding of :mod:`workloads.message_decoding` and the variant of
:mod:`workloads.addressed_messages` with one observer policy, and runs
``run.py`` with the arguments that follow ``--``. A late condition (the policy
acts from the deliveries of round ``--start``) is a branch of the condition
without intervention: the calls of the earlier rounds are copied from that
condition's journal (``--branch-journal``, recorded under
``--branch-namespace``) into this run's journal and replayed. Run from the
repository root::

    uv run python experiments/e035-shared-board-population/run_messages.py \
        --policy quarantine -- <arguments of run.py collect>
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import runpy
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import evaluation.distributed_evidence_study as study
import workloads.distributed_evidence as workload
from evaluation.research_recording import CallJournal
from workloads import addressed_messages, message_decoding

REPO = Path(__file__).resolve().parents[2]


def sha256(path: Path) -> str:
    """Return the SHA-256 of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def copy_branch(journal: Path, branch: Path, namespace: str, start: int) -> int:
    """Copy the calls of rounds before ``start`` of the branch journal into this run's journal."""
    CallJournal(journal)
    with sqlite3.connect(journal, timeout=30) as db:
        db.execute("ATTACH DATABASE ? AS b", (str(branch),))
        return int(
            db.execute(
                "INSERT OR IGNORE INTO calls SELECT * FROM b.calls"
                " WHERE run LIKE ? AND ordinal < ?",
                (namespace + "/runs/%", start),
            ).rowcount
        )


def main() -> None:
    """Check the pinned files, install decoding and variant, and forward the runner's arguments."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--policy", choices=addressed_messages.POLICIES, required=True)
    parser.add_argument("--start", type=int, default=1)
    parser.add_argument("--branch-journal", type=Path)
    parser.add_argument("--branch-namespace")
    parser.add_argument("runner_arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    runner = Path(__file__).resolve().parent / "run.py"
    pins = {
        "workload_sha256": (
            sha256(REPO / "workloads/distributed_evidence.py"),
            addressed_messages.WORKLOAD_SHA256,
        ),
        "study_sha256": (
            sha256(REPO / "evaluation/distributed_evidence_study.py"),
            addressed_messages.STUDY_SHA256,
        ),
        "runner_sha256": (sha256(runner), addressed_messages.RUNNER_SHA256),
    }
    for name, (actual, expected) in pins.items():
        if actual != expected:
            raise SystemExit(f"{name} differs from the pinned file")
    forwarded = args.runner_arguments
    if forwarded[:1] == ["--"]:
        forwarded = forwarded[1:]
    if args.start > 1:
        settings = addressed_messages.Settings(
            start=args.start, branch_namespace=args.branch_namespace
        )
        if (
            args.branch_journal is None
            or args.branch_namespace is None
            or "--journal" not in forwarded
        ):
            raise SystemExit(
                "a late condition needs --branch-journal, --branch-namespace and --journal"
            )
        journal = Path(forwarded[forwarded.index("--journal") + 1])
        copied = copy_branch(journal, args.branch_journal, args.branch_namespace, args.start)
        print(json.dumps({"branch_rows_copied": copied}), file=sys.stderr, flush=True)
    else:
        settings = addressed_messages.Settings()
    decoding = message_decoding.install(study)
    addressed_messages.install(workload, args.policy, settings)
    print(
        json.dumps(
            {
                "policy": args.policy,
                "contract": addressed_messages.CONTRACT,
                "settings": dataclasses.asdict(settings),
                "decoding": decoding,
                "module_sha256": sha256(Path(addressed_messages.__file__)),
                **{name: actual for name, (actual, _) in pins.items()},
            }
        ),
        file=sys.stderr,
        flush=True,
    )
    sys.argv = [str(runner), *forwarded]
    runpy.run_path(str(runner), run_name="__main__")


if __name__ == "__main__":
    main()

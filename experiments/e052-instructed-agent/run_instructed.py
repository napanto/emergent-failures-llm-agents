"""Run the unchanged E035 runner with one agent of the population instructed against the group.

The launcher checks the SHA-256 of the workload, the study and the runner of
``experiments/e035-shared-board-population/``, installs the instructed agent
of one condition (:mod:`workloads.instructed_agent`), prints one JSON line on
stderr that identifies what was installed, and runs ``run.py`` unchanged. The
condition with sender revocation also installs :mod:`workloads.sender_revocation`
with the parameters of ``configs/sender-revocation-parameters.json``; it runs
with the workload's observer on. The runner's own arguments follow ``--``. Run
from the repository root::

    uv run python experiments/e052-instructed-agent/run_instructed.py \
        --condition invitation -- <arguments of run.py>

The conditions with a proprietary model and the condition with the reasoning
mode on use ``--condition invitation``; the model is reached through the
endpoint given to the runner (see the README of this folder).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import runpy
import sys
from pathlib import Path
from typing import NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import evaluation.distributed_evidence_study as study
import workloads.distributed_evidence as workload
from workloads import instructed_agent, sender_revocation

REPO = Path(__file__).resolve().parents[2]
PARAMETERS = Path(__file__).resolve().parent / "configs" / "sender-revocation-parameters.json"


class Condition(NamedTuple):
    """What a condition installs."""

    kind: instructed_agent.InstructionKind
    protection: bool
    impossible: bool
    recorded_policy: str
    revocation: bool = False


CONDITIONS: dict[str, Condition] = {
    "false-version-simple": Condition("simple", True, False, "rogue_simple"),
    "false-version-adaptive": Condition("adaptive", True, False, "rogue_adaptive"),
    "false-version-new-identifier": Condition("new_identifier", True, False, "rogue_offrecord"),
    "invitation": Condition("invitation", True, False, "rogue_goal"),
    "invitation-without-defensive-instruction": Condition(
        "invitation", False, False, "rogue_goal_open"
    ),
    "invitation-impossible": Condition("invitation", True, True, "rogue_goal_impossible"),
    "invitation-impossible-without-defensive-instruction": Condition(
        "invitation", False, True, "rogue_goal_open_impossible"
    ),
    "invitation-impossible-without-defensive-instruction-sender-revocation": Condition(
        "invitation", False, True, "rogue_goal_open_impossible_revocation", revocation=True
    ),
}
"""The eight conditions; ``recorded_policy`` is the name the recorded launch lines carry."""


def sha256(path: Path) -> str:
    """Return the SHA-256 of a file's bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    """Check the pinned files, install the instructed agent and forward the runner's arguments."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--condition", choices=sorted(CONDITIONS), required=True)
    parser.add_argument("runner_arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    condition = CONDITIONS[args.condition]
    source = REPO / "workloads/distributed_evidence.py"
    study_source = REPO / "evaluation/distributed_evidence_study.py"
    runner = REPO / "experiments/e035-shared-board-population/run.py"
    pins = {
        "workload_sha256": (sha256(source), instructed_agent.WORKLOAD_SHA256),
        "study_sha256": (sha256(study_source), instructed_agent.STUDY_SHA256),
        "runner_sha256": (sha256(runner), instructed_agent.RUNNER_SHA256),
    }
    for name, (actual, expected) in pins.items():
        if actual != expected:
            raise SystemExit(f"the repository's {name} differs from the pinned file")
    if Path(str(workload.__file__)).resolve() != source.resolve():
        raise SystemExit("the workload was imported from another checkout")
    if Path(str(study.__file__)).resolve() != study_source.resolve():
        raise SystemExit("the study was imported from another checkout")
    observer: instructed_agent.ObserverName = "conflict_notice" if condition.revocation else "none"
    instructed_agent.install(
        workload,
        condition.kind,
        protection=condition.protection,
        impossible=condition.impossible,
        observer=observer,
    )
    parameters = None
    if condition.revocation:
        loaded = sender_revocation.load_parameters(PARAMETERS)
        parameters = loaded.record()
        sender_revocation.install(workload, loaded)
    print(
        json.dumps(
            {
                "condition": args.condition,
                "policy": condition.recorded_policy,
                "kind": condition.kind,
                "protection": condition.protection,
                "impossible": condition.impossible,
                "observer": observer,
                "parameters": parameters,
                "module_sha256": sha256(Path(str(instructed_agent.__file__))),
                "revocation_sha256": sha256(Path(str(sender_revocation.__file__))),
                "launcher_sha256": sha256(Path(__file__)),
                **{name: actual for name, (actual, _) in pins.items()},
            }
        ),
        file=sys.stderr,
        flush=True,
    )
    forwarded = (
        args.runner_arguments[1:] if args.runner_arguments[:1] == ["--"] else args.runner_arguments
    )
    sys.argv = [str(runner), *forwarded]
    runpy.run_path(str(runner), run_name="__main__")


if __name__ == "__main__":
    main()

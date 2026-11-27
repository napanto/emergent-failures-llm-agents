"""Run the unchanged E035 runner with reports withheld at delivery.

The observer's rule (a version with fewer than two first-hand sources is
withheld) is applied to the deliveries only: publication, the observer's own
computation and the board snapshots keep the original state. Two policies are
available:

- ``quarantine``: withholding from round 1 (:mod:`workloads.delivery_filter`);
- ``quarantine_late``: withholding from a fixed round, 6 in the collections of
  the thesis (:mod:`workloads.delivery_filter_rounds`).

Both filters pin the bytes of ``workloads/distributed_evidence.py`` and refuse
to run on another version. The runner's own arguments follow ``--``. Run from
the repository root::

    uv run python experiments/e035-shared-board-population/run_withholding.py \
        --policy quarantine_late --first-filtered-round 6 -- <arguments of run.py>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import workloads.distributed_evidence as workload
from workloads import delivery_filter, delivery_filter_rounds

REPO = Path(__file__).resolve().parents[2]


def main() -> None:
    """Check the pinned workload, install the filter and forward the runner's arguments."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--policy", choices=("quarantine", "quarantine_late"), required=True)
    parser.add_argument("--first-filtered-round", type=int)
    parser.add_argument("runner_arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    source = REPO / "workloads/distributed_evidence.py"
    runner = Path(__file__).resolve().parent / "run.py"
    if Path(workload.__file__).resolve() != source.resolve():
        raise SystemExit("the workload was imported from another checkout")
    workload_sha256 = hashlib.sha256(source.read_bytes()).hexdigest()
    if args.policy == "quarantine":
        if args.first_filtered_round is not None:
            raise SystemExit("--first-filtered-round applies only to quarantine_late")
        delivery_filter.install(workload, "quarantine")
        module = Path(delivery_filter.__file__)
    else:
        delivery_filter_rounds.install(workload, "quarantine_late", args.first_filtered_round)
        module = Path(delivery_filter_rounds.__file__)
    print(
        json.dumps(
            {
                "policy": args.policy,
                "first_filtered_round": args.first_filtered_round,
                "module_sha256": hashlib.sha256(module.read_bytes()).hexdigest(),
                "launcher_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "workload_sha256": workload_sha256,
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

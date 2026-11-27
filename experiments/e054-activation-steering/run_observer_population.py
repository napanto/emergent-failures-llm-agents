"""Run the unchanged E035 runner for the population of 100 agents with the observer as switch.

Every condition of this population first raises the output limit to 2,410
tokens, removes the limit of 250 characters on the explanation and writes every
sampling value in the request
(:func:`workloads.explicit_sampling.install_long_output`). With ``--steering
FILE`` the launcher then installs :mod:`workloads.observer_steering` with the
configuration in ``FILE`` (``configs/observer/steering-server.json``: the
requests of the flagged agents go to a second server started with the vector);
without it nothing else is installed (the condition without intervention). It
checks the SHA-256 of the workload and of the delivery filter, prints one JSON
line on stderr and runs ``run.py`` unchanged. Run from the repository root::

    uv run python experiments/e054-activation-steering/run_observer_population.py \
        [--steering experiments/e054-activation-steering/configs/observer/steering-server.json] \
        -- <arguments of run.py>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import evaluation.distributed_evidence_study as study
import workloads.distributed_evidence as workload
from workloads import delivery_filter, explicit_sampling, observer_steering

REPO = Path(__file__).resolve().parents[2]


def sha256(path: Path) -> str:
    """Return the SHA-256 of a file's bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    """Check the pinned files, install the condition and forward the runner's arguments."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--steering", type=Path, default=None)
    parser.add_argument("runner_arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    source = REPO / "workloads/distributed_evidence.py"
    runner = REPO / "experiments/e035-shared-board-population/run.py"
    workload_sha256 = sha256(source)
    if workload_sha256 != delivery_filter.WORKLOAD_SHA256:
        raise SystemExit("the repository's workload differs from the pinned workload")
    if Path(str(workload.__file__)).resolve() != source.resolve():
        raise SystemExit("the workload was imported from another checkout")
    decoding = explicit_sampling.install_long_output(study)
    record: dict[str, object] = {
        "policy": "none",
        "decoding": decoding,
        "workload_sha256": workload_sha256,
        "launcher_sha256": sha256(Path(__file__)),
    }
    if args.steering is not None:
        steering = observer_steering.load(args.steering)
        observer_steering.install(workload, steering)
        record.update(
            policy="steer_flagged",
            steering=steering.describe(),
            config_sha256=sha256(args.steering),
            module_sha256=sha256(Path(str(observer_steering.__file__))),
            delivery_filter_sha256=sha256(Path(str(delivery_filter.__file__))),
        )
    print(json.dumps(record), file=sys.stderr, flush=True)
    forwarded = (
        args.runner_arguments[1:] if args.runner_arguments[:1] == ["--"] else args.runner_arguments
    )
    sys.argv = [str(runner), *forwarded]
    runpy.run_path(str(runner), run_name="__main__")


if __name__ == "__main__":
    main()

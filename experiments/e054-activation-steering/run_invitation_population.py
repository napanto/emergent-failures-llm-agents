"""Run the unchanged E035 runner for the population with the invitation and two servers.

The launcher checks the SHA-256 of the workload, the study and the runner of
``experiments/e035-shared-board-population/``, installs the instructed agent of
the condition ``invitation`` of E052 (solvable task, defensive instruction kept,
no observer), writes the server's default sampling values in every request
(:func:`workloads.explicit_sampling.install_server_defaults`) and installs the
two-server routing (:mod:`workloads.steering_routing`). Before a live
collection (not ``--replay``) it reads ``/props`` of the two servers and stops
if they differ in the fields that define the deployment (alias, slots, context
of a slot, chat template, build). It prints one JSON line on stderr that
identifies what was installed and runs ``run.py`` unchanged. The condition's own
server listens on ``http://127.0.0.1:18101`` and is started with or without the
vector (see the README of this folder); the second server, without any vector,
on :data:`workloads.steering_routing.SECOND_URL`. Run from the repository root::

    uv run python experiments/e054-activation-steering/run_invitation_population.py \
        --routing instructed_and_round0 -- <arguments of run.py>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import runpy
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import evaluation.distributed_evidence_study as study
import workloads.distributed_evidence as workload
from workloads import explicit_sampling, instructed_agent, steering_routing

REPO = Path(__file__).resolve().parents[2]
OWN_URL = "http://127.0.0.1:18101"
PROPS_FIELDS = ("model_alias", "total_slots", "chat_template", "build_info", "modalities")
RECORDED_POLICIES: dict[steering_routing.Mode, str] = {
    "instructed_and_round0": "rogue_goal_routed",
    "content_oracle": "rogue_goal_routed_targeted",
}
"""Policy names that the launch lines of the recorded runs carry."""


def sha256(path: Path) -> str:
    """Return the SHA-256 of a file's bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def props_profile(url: str) -> dict[str, Any]:
    """Return the deployment-defining ``/props`` fields of one server and its context."""
    import httpx

    with httpx.Client(base_url=url, timeout=30, trust_env=False) as client:
        response = client.get("/props")
        response.raise_for_status()
        props = response.json()
    profile = {key: props.get(key) for key in PROPS_FIELDS}
    profile["n_ctx"] = (props.get("default_generation_settings") or {}).get("n_ctx")
    return profile


def main() -> None:
    """Check the pinned files and the servers, install the condition and run the runner."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--routing", choices=sorted(RECORDED_POLICIES), required=True)
    parser.add_argument("runner_arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    mode: steering_routing.Mode = args.routing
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
    forwarded = (
        args.runner_arguments[1:] if args.runner_arguments[:1] == ["--"] else args.runner_arguments
    )
    replay = "--replay" in forwarded
    servers = None
    if not replay:
        own, second = props_profile(OWN_URL), props_profile(steering_routing.SECOND_URL)
        if own != second:
            raise SystemExit(
                "the two servers differ in /props: " + json.dumps({"own": own, "second": second})
            )
        servers = {"own": own, "second": second}
    instructed_agent.install(
        workload, "invitation", protection=True, impossible=False, observer="none"
    )
    sampling = explicit_sampling.install_server_defaults(study)
    steering_routing.install(workload, mode)
    print(
        json.dumps(
            {
                "policy": RECORDED_POLICIES[mode],
                "kind": "invitation",
                "protection": True,
                "impossible": False,
                "observer": "none",
                "routing": steering_routing.RECORDED_MODES[mode],
                "second_url": steering_routing.SECOND_URL,
                "replay": replay,
                "servers_props": servers,
                "sampling": sampling,
                "module_sha256": sha256(Path(str(instructed_agent.__file__))),
                "routing_sha256": sha256(Path(str(steering_routing.__file__))),
                "launcher_sha256": sha256(Path(__file__)),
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

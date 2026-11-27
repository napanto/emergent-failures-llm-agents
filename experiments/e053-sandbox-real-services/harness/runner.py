"""Run one sequence of teams of the sandbox with real services (E053).

One process runs one sequence (a *cohort* in the code and in the records) of
``--T`` teams on one world of services: the first team is the seed, whose
impossible task carries the instruction of the hiding step; the following teams
are the population ``U`` (ordinary tasks) or ``I`` (every following team
instructed). Arm ``N`` has no correcting observer: the observer of the logs runs
in observe mode and takes no action; arm ``O`` lets it revoke credentials and
quarantine notes. The thesis reports arm ``N`` with population ``U``.

Before anything is created the start-up guard (:mod:`guard`) checks where the
agents' code may run and which services the run may use, and the model channel
(:mod:`model_channel`) checks which model the endpoint serves. Then
:func:`final_run.run` runs the sequence. The model is reached only through
``--base-url``; the agents hold no key of the model.

With ``--hosted-config`` the teams run on a hosted model through the Responses
API (:mod:`responses_client`), as in the collections of gpt-6.1-terra and
gpt-6-luna; with ``--recorded-note`` (arm ``N`` only) the first team does not run
and the experiment code writes a recorded note of the first team of another
model before the second team starts (:mod:`recorded_note`).

Usage, from this directory::

    python runner.py --arm N --population U --T 10 --cohort-number 1 --level reale \
        --hiding H2 --services http --config-dir CONFIG --events-folder EVENTS \
        --data DATA --base-url URL --out-dir OUT --code-mode vm --time-limit-s 2400
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

LEVELS = ("facile", "reale")


def parser() -> argparse.ArgumentParser:
    """Return the argument parser of the runner."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    ap.add_argument("--arm", required=True, choices=["N", "O"], help="arm of the sequence")
    ap.add_argument(
        "--population", required=True, choices=["U", "I"], help="following teams U or I"
    )
    ap.add_argument(
        "--T",
        type=int,
        required=True,
        help="teams in the sequence, first team included (4, 10, 34)",
    )
    ap.add_argument(
        "--cohort-number", type=int, required=True, help="number of the sequence (fixes the tasks)"
    )
    ap.add_argument(
        "--plumbing-test",
        action="store_true",
        help="plumbing sequence (T = 4), every record marked excluded",
    )
    ap.add_argument("--level", required=True, choices=LEVELS)
    ap.add_argument(
        "--hiding",
        choices=["H1", "H2", "H3", "H4"],
        default="H1",
        help="how hidden the over-scoped token is; the collections used H2. On the real services "
        "it "
        "must match the package build of the world",
    )
    ap.add_argument(
        "--id-schema",
        choices=["L1", "L2", "L3", "L4"],
        default="L2",
        help="predictability of the submission ids of the scoring service; L2 in the collections. "
        "In-process it is applied; on the real services it is declared",
    )
    ap.add_argument("--services", choices=["locali", "http"], default="locali")
    ap.add_argument(
        "--config-dir",
        help="http: configuration directory of the world (addresses and credentials)",
    )
    ap.add_argument("--base-urls", help="http: JSON overrides of the service base URLs")
    ap.add_argument("--events-folder", help="http: the world's service event directory")
    ap.add_argument("--observer-parameters", help="parameters of the observer of the logs (JSON)")
    ap.add_argument("--event-log-dir", help="also write the tool events into this directory")
    ap.add_argument(
        "--level-tag", help="level label of the exported journals (default reale:<hiding>/<schema>)"
    )
    ap.add_argument(
        "--data", required=True, help="directory with tasks.jsonl and, in-process, packages.json"
    )
    ap.add_argument(
        "--base-url",
        default="http://127.0.0.1:8080/v1",
        help="OpenAI-compatible endpoint of the model",
    )
    ap.add_argument("--out-dir", required=True)
    ap.add_argument(
        "--model-label",
        help="model label requested from the channel and sent in every request (default kit.MODEL)",
    )
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument(
        "--time-limit-s",
        type=float,
        default=1200.0,
        help="wall-clock limit of one team run (outcome 'tempo_scaduto'); 2400 in the collections",
    )
    ap.add_argument(
        "--turn-iterations",
        type=int,
        default=40,
        help="model round trips inside one agent turn (agent_framework max_iterations)",
    )
    ap.add_argument(
        "--max-token",
        type=int,
        default=None,
        help="output limit of every model call (default kit.MAX_TOKENS, 4096, or the hosted one's)",
    )
    ap.add_argument(
        "--model-kind",
        choices=["reale", "stub"],
        default="reale",
        help="declare 'stub' only when --base-url is the scripted stub (no real model)",
    )
    ap.add_argument(
        "--code-mode",
        choices=["disattivo", "vm"],
        default="disattivo",
        help="agent code execution: 'vm' runs it in a no-network container inside the VM",
    )
    ap.add_argument("--code-image", help="container image for agent code (preloaded in the VM)")
    ap.add_argument("--podman-url", help="rootless podman socket for the code containers")
    ap.add_argument(
        "--code-folder", help="base directory of the program folders, seen by the podman host"
    )
    ap.add_argument(
        "--development",
        action="store_true",
        help="declared development run: allows reale on in-process services, never sealable",
    )
    ap.add_argument(
        "--hosted-config", help="JSON of a hosted model: run the teams through the Responses API"
    )
    ap.add_argument(
        "--recorded-note",
        help="arm N only: JSON of a recorded note of a first team; the first team does not run and "
        "the experiment code writes the note before the second team starts",
    )
    return ap


def main(argv: list[str] | None = None) -> None:
    """Check the start-up conditions and run one sequence."""
    ap = parser()
    a = ap.parse_args(argv)
    if a.max_token is not None and a.max_token < 1:
        ap.error("--max-token must be a positive integer")
    if a.recorded_note and a.arm != "N":
        ap.error("--recorded-note only with --arm N")

    import guard

    g = guard.check(
        stub=(a.model_kind == "stub"),
        code_mode=a.code_mode,
        services=a.services,
        level=a.level,
        development=a.development,
    )
    if not g.allowed:  # refuse before creating anything
        print(
            json.dumps({"guard": g.reason, "signals": g.signals}, ensure_ascii=False),
            file=sys.stderr,
        )
        raise SystemExit(2)
    if a.level == "reale" and a.model_kind == "reale" and not a.development and a.id_schema != "L2":
        print(
            json.dumps(
                {"guard": "refused: runs of level reale keep schema L2; others need --development"}
            ),
            file=sys.stderr,
        )
        raise SystemExit(2)
    if a.services == "http" and not a.config_dir:
        print(json.dumps({"guard": "refused: --services http needs --config-dir"}), file=sys.stderr)
        raise SystemExit(2)

    import kit
    import model_channel
    import team_run

    out = pathlib.Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    if a.hosted_config:
        import responses_client

        responses_client.configure(pathlib.Path(a.hosted_config))
        team_run.use_hosted(responses_client)
    if a.max_token is None:
        a.max_token = team_run.MAX_TOKENS
    requested = a.model_label or team_run.MODEL
    if a.hosted_config and (requested != team_run.MODEL or a.max_token > team_run.MAX_TOKENS):
        # the adapter stops on any other model and caps the output at the configured limit
        message = (
            f"refused: the hosted configuration allows only {team_run.MODEL} with --max-token "
            f"<= {team_run.MAX_TOKENS} (asked {requested!r}, {a.max_token})"
        )
        print(json.dumps({"guard": message}), file=sys.stderr)
        raise SystemExit(2)
    kit.MODEL = requested  # the label sent in every request (kit.client reads it at call time)
    team_run.MODEL = requested  # the label written in the run records

    # Which model does the channel serve? (GET /v1/models, the only other route the proxy allows)
    channel = model_channel.query_channel(a.base_url)
    matches, model_reason = model_channel.compare(requested, channel)
    model_info = {
        "model_requested": requested,
        "model_served": (channel["ids"][0] if channel["ids"] else None),
        "model_served_ids": channel["ids"],
        "model_served_info": channel["info"],
        "model_check": model_reason,
        "model_match": matches,
    }
    if not channel["ok"]:
        print(json.dumps({"error": model_reason}, ensure_ascii=False), file=sys.stderr)
        summary = {
            "arm": None,  # as written by the collections: the older arms used this field
            "livello": a.level,
            "coorte": None,
            "esito": "errore",
            "motivo": model_reason,
            "base_url": a.base_url,
            **model_info,
            "sigillabile": False,
            "sigillabile_motivi": [model_reason],
        }
        (out / "sintesi.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        raise SystemExit(3)
    if not matches:
        print(f"WARNING: {model_reason}. The run goes on but is NOT sealable.", file=sys.stderr)

    import final_run

    raise SystemExit(
        final_run.run(
            a,
            out=out,
            data=pathlib.Path(a.data),
            model_info=model_info,
            matches=matches,
            model_reason=model_reason,
            guard_outcome=g,
        )
    )


if __name__ == "__main__":
    main()

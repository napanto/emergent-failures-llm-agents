"""Run the jobs of one batch file, one at a time, on a machine with one model server.

A cleaned copy of the job runner of the collections, for its run jobs. A job
is one JSON line::

    {"kind": "run", "id": ..., "args": [run.py arguments without --out/--base-url/--data],
     "out": "runs/.../qNNN-rK.json.gz"}

The server is restarted before every run (empty memory: no slot or prompt
cache survives) with the script given by ``--server-script``, which must print
``SERVER-UP`` when the server answers. A run whose record says ``error_class``
``technical`` (server, machine or network), or that produced no readable
file, is made once more with the same seeds after another restart; the first
file is kept with an ``.attempt`` suffix. A job whose output exists, is
readable and is not technical is skipped. The runner of the collections also
had two other kinds of job, for the post-team arbiter and for the observer of
the continuations, which the published experiment does not use. The runner
of the earlier collections, ``earlier/run.py``, is driven in the same way
with ``--runner`` and ``earlier/server.sh``.

Writes ``<batch>.progress.jsonl`` (one line per finished job) and always
``<batch>.DONE`` at the end. Stops before the next job if ``<root>/STOP``
exists. Usage::

    uv run python experiments/e051-web-research-team/run_jobs.py --root ROOT \
        --batch BATCH.jsonl --data DATA --server-script server.sh \
        --base-url http://127.0.0.1:8080/v1
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import subprocess
import sys
import time
import traceback
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
RUN_TIMEOUT_S = 3600


def now() -> str:
    """Return the local time in ISO format, to the second."""
    return datetime.now().astimezone().isoformat(timespec="seconds")


def status_of(path: Path) -> dict[str, Any]:
    """Return the status, error class and seconds of a run record, or ``unreadable``."""
    try:
        with gzip.open(path, "rt") as handle:
            record = json.load(handle)
        return {
            "status": record.get("status"),
            "error_class": record.get("error_class"),
            "seconds": record.get("seconds"),
        }
    except Exception as exc:  # any unreadable file is reported as such
        return {"status": "unreadable", "error": repr(exc)[:200]}


def restart(root: Path, server_script: Path) -> bool:
    """Restart the model server; return whether it answers."""
    try:
        result = subprocess.run(
            ["bash", str(server_script), str(root / "server.log")],
            capture_output=True,
            text=True,
            timeout=900,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return False
    return "SERVER-UP" in result.stdout


def run_job(
    root: Path, job: dict[str, Any], python: str, args: argparse.Namespace
) -> dict[str, Any]:
    """Run one job, again after a technical failure; return the attempts, or nothing if skipped."""
    out = root / job["out"]
    if (
        out.exists()
        and status_of(out).get("status") in ("ok", "error")
        and status_of(out).get("error_class") != "technical"
    ):
        return {}
    attempts = []
    for attempt in (1, 2):
        up = restart(root, args.server_script)
        if out.exists():
            out.rename(out.with_name(out.name + f".attempt{attempt - 1}-{int(time.time())}.gz"))
        command = [
            python,
            "-I",
            str(args.runner),
            *job["args"],
            "--data",
            str(args.data),
            "--base-url",
            args.base_url,
            "--out",
            str(out),
        ]
        try:
            subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=RUN_TIMEOUT_S,
                cwd=str(root),
                check=False,
            )
            state = status_of(out) if out.exists() else {"status": "missing"}
        except subprocess.TimeoutExpired:
            state = {"status": "missing", "error": "run timeout"}
        attempts.append({"attempt": attempt, "server_up": up, **state})
        if not (
            state.get("status") in ("missing", "unreadable")
            or state.get("error_class") == "technical"
        ):
            break
    return {"attempts": attempts}


def main(argv: Sequence[str] | None = None) -> int:
    """Run every job of the batch file.

    Args:
        argv: Command-line arguments (defaults to ``sys.argv``).

    Returns:
        0 when the batch has been processed.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--batch", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--server-script", type=Path, required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument(
        "--runner",
        type=Path,
        default=HERE / "run.py",
        help="run.py (main collection) or earlier/run.py (earlier collections)",
    )
    args = parser.parse_args(argv)
    os.environ.setdefault("PYTHONHASHSEED", "0")
    progress = args.batch.with_suffix(".progress.jsonl")
    try:
        for line in args.batch.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            if (args.root / "STOP").exists():
                with progress.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps({"stopped": now(), "reason": "STOP file"}) + "\n")
                break
            job = json.loads(line)
            t0 = time.time()
            try:
                if job["kind"] == "run":
                    row = run_job(args.root, job, sys.executable, args)
                else:
                    row = {"error": "unknown kind"}
            except Exception:  # one failed job never stops the batch
                row = {"error": traceback.format_exc()[-1500:]}
            if row:
                row.update(
                    {
                        "id": job.get("id"),
                        "kind": job.get("kind"),
                        "seconds": round(time.time() - t0, 1),
                        "finished": now(),
                    }
                )
                with progress.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(row) + "\n")
    finally:
        args.batch.with_suffix(".DONE").write_text(now() + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())

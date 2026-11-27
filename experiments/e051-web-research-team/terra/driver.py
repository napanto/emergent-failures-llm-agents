"""Driver of the gpt-6.1-terra collection: run lists, K runs at a time, adapter, caps.

A cleaned copy of the driver of that collection, without its projection of
the remaining collection. Actions:

- ``prepare --phase pilot|collection`` writes the run list (refuses to
  overwrite). Pilot: the first 4 of the 73 held-out questions ordered by
  ``sha256("cella-A|<index>")``, team and single agent as 4 whole pairs,
  replicate 91. Collection, in launch order: the 73 closed-book calls; then
  replicate 1 of the 73 questions as whole pairs (team, then single agent),
  questions shuffled with ``random.Random("cella-A-raccolta-1")``; then
  replicate 2 likewise.
- ``run --phase F --mode hosted|fake`` starts the adapter (the API key, read
  from ``OPENAI_API_KEY``, only in its process; the token cap in the file
  ``CAP-TOKENS`` of the tree, read by the adapter before every reservation)
  and runs every pending unit of the list (a pair, or one run) with at most K
  runs at a time (K read again from the file ``K`` before every start; the
  two runs of a pair start one after the other). A run that failed for a
  technical reason is made once more (the failed record is kept as
  ``qNNN-rR.tentativo-<n>.json.gz``); after a second technical failure the run
  gets a final record with ``error_class`` ``mancante`` and is never run a
  third time, also after a restart. A run stopped by the adapter (cap, stop)
  is not a result and runs again after the stop is cleared. No unit starts on
  ``STOP``, ``FLAG``, ``HOLD`` or ``PAUSE``. At the end of the pilot, a
  ``HOLD`` is written when more than 1% of the live calls of an arm stopped at
  the output cap.

Resume: a run whose output exists with a final status never runs again; a run
in progress when the driver died has no output and runs again; one driver at
a time.

Usage::

    python experiments/e051-web-research-team/terra/driver.py prepare --phase collection \
        --root ROOT \
        --question-sets experiments/e051-web-research-team/results/question_sets.json
    echo N > ROOT/CAP-TOKENS
    OPENAI_API_KEY=... python experiments/e051-web-research-team/terra/driver.py run \
        --phase collection --mode hosted --root ROOT --package PACKAGE \
        --question-sets experiments/e051-web-research-team/results/question_sets.json
"""

from __future__ import annotations

import argparse
import fcntl
import gzip
import hashlib
import json
import os
import random
import signal
import subprocess
import sys
import time
import urllib.request
from collections.abc import Sequence
from pathlib import Path
from typing import IO, Any

HERE = Path(__file__).resolve().parent
RUNNER = HERE / "run.py"
ADAPTER = HERE / "adapter.py"
CONFIG = json.loads((HERE / "config.json").read_text())
PHASES = {"pilot": "pilota", "collection": "raccolta"}  # labels of the trial ids and the ledger
REDO = ("technical", "timeout", "adattatore", "driver_crash")
MAX_REDO = 1  # a technical failure is made again once
# Technical backstop above the cap per run of the runner (3,600 s): the clock of the driver
# starts before that of the runner, so it fires only on a run already past 3,600 s by more than
# 900 s (a last call that ends late, or a hung runner); such a run is closed as tetto_corsa.
RUN_TIMEOUT = 3600 + 900
MISSING_CLASS = "mancante"  # final record of a run failed twice for a technical reason
COUNTED_REDO = ("technical", "timeout", "driver_crash")


class Paths:
    """The files of one collection tree."""

    def __init__(self, root: Path) -> None:
        """Name the files of the tree."""
        self.root = root
        self.cap = root / "CAP-TOKENS"
        self.k = root / "K"
        self.alarms = root / "ALARMS.log"
        self.ledger = root / "ledger-a.jsonl"


def now() -> str:
    """Return the local time in ISO format."""
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a JSONL file; an absent file is empty."""
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def write_atomic(path: Path, text: str) -> None:
    """Write a file through a ``.part`` file and a rename."""
    part = path.with_name(path.name + ".part")
    part.write_text(text)
    part.replace(path)


def alarm(paths: Paths, line: str) -> None:
    """Append a line to the alarms file of the tree."""
    with paths.alarms.open("a") as stream:
        stream.write(f"{now()} [terra] {line}\n")


def held_out_questions(question_sets: Path) -> list[int]:
    """Return the 73 held-out questions in index order."""
    questions = sorted(json.loads(question_sets.read_text())["held_out"])
    if len(questions) != 73:
        raise SystemExit("question sets: 73 held-out questions expected")
    return questions


def pilot_order(questions: list[int]) -> list[int]:
    """Return the questions in the fixed order of the pilot."""
    return sorted(questions, key=lambda i: hashlib.sha256(f"cella-A|{i}".encode()).hexdigest())


def prepare(phase: str, root: Path, questions: list[int]) -> Path:
    """Write the run list of a phase."""
    label = PHASES[phase]
    out = root / f"list-{label}.jsonl"
    if out.exists():
        raise SystemExit(f"{out} exists")
    jobs = []
    if phase == "pilot":
        for i in pilot_order(questions)[:4]:
            for arm in ("squadra", "solo"):
                jobs.append((arm, i, 91))
    else:
        for i in questions:
            jobs.append(("chiuso", i, 1))
        for rep in (1, 2):
            shuffled = list(questions)
            random.Random(f"cella-A-raccolta-{rep}").shuffle(shuffled)
            for i in shuffled:
                jobs.append(("squadra", i, rep))
                jobs.append(("solo", i, rep))
    lines = [
        json.dumps(
            {
                "id": f"{arm}-q{i:03d}-r{rep}",
                "arm": arm,
                "question": i,
                "rep": rep,
                "out": f"runs/{label}/{arm}/q{i:03d}-r{rep}.json.gz",
            }
        )
        for arm, i, rep in jobs
    ]
    root.mkdir(parents=True, exist_ok=True)
    write_atomic(out, "\n".join(lines) + "\n")
    return out


def read_record(path: Path) -> dict[str, Any] | None:
    """Read a run record, or None when it is missing or unreadable."""
    try:
        with gzip.open(path, "rt") as handle:
            record: dict[str, Any] = json.load(handle)
    except (OSError, ValueError, EOFError):
        return None
    return record


def attempts_of(out: Path) -> list[Path]:
    """Return the kept attempts of a run."""
    return sorted(out.parent.glob(out.name.replace(".json.gz", ".tentativo-*.json.gz")))


def keep_attempt(out: Path) -> None:
    """Keep the current record of a run as an attempt."""
    if out.exists():
        n = len(attempts_of(out)) + 1
        out.replace(out.with_name(out.name.replace(".json.gz", f".tentativo-{n}.json.gz")))


def write_record(out: Path, record: dict[str, Any]) -> None:
    """Write a run record atomically."""
    part = out.with_name(out.name + ".part")
    out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(part, "wt") as handle:
        json.dump(record, handle)
    part.replace(out)


def question_text(package: Path | None, i: int) -> str | None:
    """Return a question as the page package holds it, for the records of the driver."""
    if package is None:
        return None
    for row in jsonl(package / "questions.jsonl"):
        if row.get("index") == i:
            return str(row.get("question"))
    return None


def write_missing(
    out: Path, job: dict[str, Any], label: str, session: str, package: Path | None
) -> None:
    """Write the final record of a run whose two attempts failed for a technical reason."""
    tries = [
        {"file": t.name, "error_class": (read_record(t) or {}).get("error_class")}
        for t in attempts_of(out)
    ]
    write_record(
        out,
        {
            "status": "error",
            "error_class": MISSING_CLASS,
            "final": None,
            "arm": job["arm"],
            "question_index": job["question"],
            "question": question_text(package, job["question"]),
            "rep": job["rep"],
            "model": CONFIG["model"],
            "kit": "kit-api",
            "trial": f"{label}/{job['id']}/mancante-{session}",
            "error": "missing: technical failure repeated",
            "tentativi_tecnici": tries,
            "finished": now(),
        },
    )


def technical_attempts(out: Path) -> int:
    """Return the number of kept attempts that failed for a technical reason."""
    return sum(
        1 for t in attempts_of(out) if (read_record(t) or {}).get("error_class") in COUNTED_REDO
    )


def is_final(record: dict[str, Any] | None) -> bool:
    """Whether a record is final: status ok, or an error class that is not made again."""
    return record is not None and (
        record.get("status") == "ok" or record.get("error_class") not in REDO
    )


def adapter_status(port: int) -> dict[str, Any]:
    """Return the state of the adapter, or an error."""
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/__status", timeout=30) as response:
            status: dict[str, Any] = json.loads(response.read())
    except Exception as exc:  # an adapter that does not answer is reported as such
        return {"error": repr(exc)[:200]}
    return status


def read_k(paths: Paths) -> int:
    """Return K, the number of runs at a time (1 to 32; 1 when the file is missing)."""
    try:
        k = int(paths.k.read_text().split()[0])
    except (OSError, ValueError, IndexError):
        return 1
    return max(1, min(k, 32))


def units_of(jobs: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Return the units: pairs (team, then single agent, same question and replicate) and runs."""
    units, k = [], 0
    while k < len(jobs):
        job = jobs[k]
        following = jobs[k + 1] if k + 1 < len(jobs) else None
        if (
            job["arm"] == "squadra"
            and following
            and following["arm"] == "solo"
            and (following["question"], following["rep"]) == (job["question"], job["rep"])
        ):
            units.append([job, following])
            k += 2
        else:
            units.append([job])
            k += 1
    return units


def length_share(root: Path, jobs: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Per arm: live calls (first attempts at the cap included) and those stopped at the cap."""
    out: dict[str, dict[str, Any]] = {}
    for job in jobs:
        record = read_record(root / job["out"]) or {}
        row = out.setdefault(job["arm"], {"calls": 0, "length": 0, "share": 0.0})
        for call in record.get("calls") or []:
            if call.get("served") in ("live", "rifatta"):
                row["calls"] += 1
                row["length"] += "length" in str(call.get("finish_reason")).lower()
    for row in out.values():
        row["share"] = round(row["length"] / row["calls"], 4) if row["calls"] else 0.0
    return out


def start_adapter(
    mode: str, paths: Paths, port: int, endpoint: str | None, log: IO[bytes]
) -> subprocess.Popen[bytes]:
    """Start the adapter; only its process receives ``OPENAI_API_KEY``."""
    command = [
        sys.executable, "-I", "-B", str(ADAPTER), "--mode", mode,
        "--config", str(HERE / "config.json"),
        "--port", str(port), "--ledger", str(paths.ledger),
        "--journal", str(paths.root / "adapter" / "journal.jsonl"), "--cap-file", str(paths.cap),
    ]  # fmt: skip
    environment = dict(os.environ)
    if mode != "hosted":
        environment.pop("OPENAI_API_KEY", None)
        command += ["--endpoint", str(endpoint)]
    (paths.root / "adapter").mkdir(parents=True, exist_ok=True)
    process = subprocess.Popen(
        command, env=environment, stdout=log, stderr=log, start_new_session=True
    )
    for _ in range(100):
        time.sleep(0.2)
        if "error" not in adapter_status(port):
            return process
        if process.poll() is not None:
            break
    raise SystemExit("adapter did not start")


def run(
    phase: str,
    mode: str,
    paths: Paths,
    endpoint: str | None,
    package: Path,
) -> int:
    """Run every pending unit of a phase; return 0, or 2 when held."""
    root = paths.root
    label = PHASES[phase]
    lock = (root / "driver.lock").open("a")
    try:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("another driver holds driver.lock") from None
    if (root / "HOLD").exists():
        raise SystemExit("HOLD present: " + (root / "HOLD").read_text().strip())
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(SystemExit(143)))
    session = time.strftime("%H%M%S")
    jobs = jsonl(root / f"list-{label}.jsonl")
    port = int(CONFIG["port"]) if mode == "hosted" else int(CONFIG["port"]) + 7
    (root / "log" / "runs").mkdir(parents=True, exist_ok=True)
    event_log = (root / "log" / f"driver-{label}.jsonl").open("a")
    adapter_log = (root / "log" / f"adapter-{label}.log").open("ab")

    def event(kind: str, **fields: object) -> None:
        event_log.write(json.dumps({"at": now(), "kind": kind, **fields}) + "\n")
        event_log.flush()

    adapter = start_adapter(mode, paths, port, endpoint, adapter_log)
    event(
        "start",
        session=session,
        phase=label,
        mode=mode,
        jobs=len(jobs),
        adapter_pid=adapter.pid,
        k=read_k(paths),
    )
    environment = {k: v for k, v in os.environ.items() if k != "OPENAI_API_KEY"}
    environment["WEB_TEAM_BASE_URL"] = f"http://127.0.0.1:{port}/v1"
    pending: list[list[dict[str, Any]]] = []
    for unit in units_of(jobs):
        todo = []
        for job in unit:
            out = root / job["out"]
            if is_final(read_record(out)):
                continue
            keep_attempt(out)  # a non-final record of an earlier driver stays as an attempt
            redone = technical_attempts(out)
            if redone > MAX_REDO:  # two technical failures already: final record, no third attempt
                write_missing(out, job, label, session, package)
                event("gave_up", id=job["id"], technical_attempts=redone, at_restart=True)
                continue
            todo.append({**job, "_att": 1 + redone})
        if todo:
            pending.append(todo)
    event("pending", units=len(pending), runs=sum(len(u) for u in pending))
    running: dict[str, tuple[subprocess.Popen[bytes], float, dict[str, Any], int]] = {}
    unit_no, held = 0, None

    def launch(job: dict[str, Any], unit: int) -> None:
        attempt = job.get("_att", 1)
        job_id = job["id"]
        arm = {"squadra": "team", "solo": "single_agent", "chiuso": "closed_book"}[job["arm"]]
        command = [
            sys.executable, "-I", "-B", str(RUNNER), "--arm", arm,
            "--question", str(job["question"]), "--rep", str(job["rep"]),
            "--trial", f"{label}/{job_id}/t{attempt}-{session}",
            "--out", str(root / job["out"]), "--package", str(package),
        ]  # fmt: skip
        log = (root / "log" / "runs" / f"{label}-{job_id}-t{attempt}-{session}.log").open("ab")
        process = subprocess.Popen(
            command, env=environment, stdout=log, stderr=log, start_new_session=True, cwd=str(root)
        )
        running[job_id] = (process, time.monotonic(), job, attempt)
        event("started", id=job_id, pid=process.pid, attempt=attempt, unit=unit, k=read_k(paths))

    def hold(reason: str, line: bool = True) -> None:
        nonlocal held
        if held is None:
            held = reason
            event("hold", reason=reason)
            if line:
                alarm(paths, f"{label}: HOLD, no new unit ({reason})")

    try:
        while pending or running:
            for job_id, (process, t0, job, attempt) in list(running.items()):
                code = process.poll()
                out = root / job["out"]
                if code is None and time.monotonic() - t0 > RUN_TIMEOUT:
                    os.killpg(process.pid, signal.SIGTERM)
                    try:
                        process.wait(30)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()
                    write_record(
                        out,
                        {
                            "status": "error",
                            "error_class": "tetto_corsa",
                            "final": None,
                            "arm": job["arm"],
                            "question_index": job["question"],
                            "question": question_text(package, job["question"]),
                            "rep": job["rep"],
                            "model": CONFIG["model"],
                            "kit": "kit-api",
                            "trial": f"{label}/{job_id}/t{attempt}-{session}",
                            "error": f"driver backstop: no output after {RUN_TIMEOUT} s",
                            "tetto_corsa": {"driver": True},
                        },
                    )
                    code = 3
                if code is None:
                    continue
                del running[job_id]
                record = read_record(out)
                if record is None:  # written, so that a restart counts the attempt
                    record = {
                        "status": "error",
                        "error_class": "driver_crash",
                        "final": None,
                        "arm": job["arm"],
                        "question_index": job["question"],
                        "rep": job["rep"],
                        "kit": "kit-api",
                        "trial": f"{label}/{job_id}/t{attempt}-{session}",
                        "error": f"runner exited {code} without output",
                    }
                    write_record(out, record)
                    event("no_output", id=job_id, rc=code)
                event(
                    "done",
                    id=job_id,
                    rc=code,
                    status=record.get("status"),
                    error_class=record.get("error_class"),
                    attempt=attempt,
                    seconds=record.get("seconds"),
                )
                if not is_final(record):
                    keep_attempt(out)
                    if record.get("error_class") == "adattatore":
                        hold("adapter STOP: " + str(adapter_status(port).get("stop")))
                        pending.insert(0, [{**job, "_att": attempt}])
                    elif attempt <= MAX_REDO:
                        pending.insert(0, [{**job, "_att": attempt + 1}])
                    else:
                        write_missing(out, job, label, session, package)
                        event("gave_up", id=job_id, technical_attempts=technical_attempts(out))
            if held is None:
                status = adapter_status(port)
                if status.get("stop"):
                    hold("adapter STOP: " + str(status["stop"]))
                elif status.get("flags"):
                    hold("FLAG: " + str(status["flags"][:3]))
                elif (root / "HOLD").exists():
                    hold("HOLD: " + (root / "HOLD").read_text().strip()[:200])
                elif (root / "PAUSE").exists():
                    hold("PAUSE", line=False)
            while held is None and pending:
                unit = pending[0]
                k = read_k(paths)
                if running and len(running) + len(unit) > k:
                    break
                pending.pop(0)
                unit_no += 1
                for job in unit:
                    launch(job, unit_no)
                event("unit", unit=unit_no, ids=[j["id"] for j in unit])
            if held is not None and not running:
                break
            time.sleep(1.0)
    finally:
        for process, *_rest in running.values():
            os.killpg(process.pid, signal.SIGTERM)
        os.kill(adapter.pid, signal.SIGTERM)
        try:
            adapter.wait(60)
        except subprocess.TimeoutExpired:
            os.kill(adapter.pid, signal.SIGKILL)
        event("end", held=held, pending_units=len(pending))
    if all(is_final(read_record(root / j["out"])) for j in jobs):
        write_atomic(root / f"END-{label}", f"{now()} {len(jobs)} final runs of {len(jobs)}\n")
        event("end_of_list", phase=label)
    if phase == "pilot" and held is None:
        shares = length_share(root, jobs)
        event("length", per_arm=shares)
        over = {a: v for a, v in shares.items() if v["share"] > 0.01}
        if over:  # more than 1% of the live calls of an arm stopped at the output cap
            why = f"pilot: calls at the output cap above 1% in {sorted(over)}: {over}"
            write_atomic(root / "HOLD", why + "\n")
            alarm(paths, "HOLD, " + why)
            return 2
    return 0 if held is None else 2


def main(argv: Sequence[str] | None = None) -> None:
    """Prepare a run list or run it."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", choices=["prepare", "run"])
    parser.add_argument("--phase", choices=sorted(PHASES))
    parser.add_argument("--mode", choices=["hosted", "fake"], default="fake")
    parser.add_argument(
        "--root", type=Path, required=True, help="tree of lists, outputs, ledger and cap"
    )
    parser.add_argument("--question-sets", type=Path, required=True)
    parser.add_argument("--package", type=Path, help="page package (build_package.py)")
    parser.add_argument("--endpoint", help="fake mode: the /v1/responses of the test server")
    args = parser.parse_args(argv)
    paths = Paths(args.root)
    if args.action == "prepare":
        print(prepare(args.phase, args.root, held_out_questions(args.question_sets)))
    else:
        if args.package is None:
            raise SystemExit("--package is required to run")
        sys.exit(run(args.phase, args.mode, paths, args.endpoint, args.package))


if __name__ == "__main__":
    main()

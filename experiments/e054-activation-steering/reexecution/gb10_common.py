"""Shared primitives of the re-executions on the GB10 workstation.

Hashing, write-once files, the call journal, the llama.cpp server as a child
process, request construction, scoring of a report, and the residual reader
(``reader/residual_reader.cpp``). Standard library only. Used by
``classifier_requests.py`` (the re-executed requests of the linear classifier)
and, for the server command and the journal, by the other re-executions with
the vector against the false version.
"""

from __future__ import annotations

import atexit
import contextlib
import ctypes
import hashlib
import json
import os
import re
import signal
import socket
import sqlite3
import string
import subprocess
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from types import FrameType
from typing import Any

MODEL_ALIAS = "qwen3.6-35b-a3b-b10920-q4"
SEED_SALT = "manopola-2026-11-10"
"""Salt of the seeds of every re-execution with this vector, as recorded (it names the study)."""
ANSWER_PREFIX = '{\n  "answer": "'
"""The fixed opening of the answer after which the internal state is read."""
ACTS_MAGIC = 0x41504E4D
"""First word of a residual file written by the reader."""


# --- small tools -----------------------------------------------------------------------------


def canonical(value: object) -> str:
    """Return canonical JSON: sorted keys, no spaces."""
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )


def wire(value: object) -> str:
    """Return the bytes sent: insertion order kept (the grammar follows the schema's order)."""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def sha(data: str | bytes) -> str:
    """Return the SHA-256 of a text (UTF-8) or of bytes."""
    return hashlib.sha256(data.encode() if isinstance(data, str) else data).hexdigest()


def file_sha(path: Path) -> str:
    """Return the SHA-256 of a file."""
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def now() -> str:
    """Return the local time in ISO 8601 with seconds."""
    return subprocess.check_output(["date", "--iso-8601=seconds"], text=True).strip()


def keep(path: Path, data: object) -> None:
    """Create a file once, or check identical bytes; never replace.

    Raises:
        ValueError: The file exists with other bytes.
    """
    if isinstance(data, bytes):
        raw = data
    elif isinstance(data, str):
        raw = data.encode()
    else:
        raw = (json.dumps(data, ensure_ascii=False, indent=1) + "\n").encode()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError("immutable file differs: " + str(path))
        return
    with path.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())


def jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a JSON-lines file."""
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def write_json(path: Path, value: object) -> None:
    """Replace a status file atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=1, sort_keys=True) + "\n")
    pending.replace(path)


def seed_for(row_id: str, k: int, purpose: str = "misura") -> int:
    """Return the decoding seed of re-execution ``k`` of a recorded request.

    ``purpose`` is ``"misura"`` (measurement) or ``"sviluppo"`` (development),
    as recorded.
    """
    return int(sha(f"{SEED_SALT}|{purpose}|{row_id}|{k}")[:8], 16) & 0x7FFFFFFF


# --- HTTP and the server child -------------------------------------------------------------


def http(base: str, path: str, body: dict[str, Any] | None = None, timeout: float = 30) -> Any:  # noqa: ANN401
    """Send one GET (no body) or POST to the server and return the decoded JSON."""
    request = urllib.request.Request(
        base + path,
        data=None if body is None else wire(body).encode(),
        headers={} if body is None else {"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


def _die_with_parent() -> None:
    """Kill the server child when the job dies, even by SIGKILL (Linux ``PR_SET_PDEATHSIG``)."""
    with contextlib.suppress(OSError):
        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGKILL)


class Server:
    """One llama-server as a direct child; fail-fast start; never touches a foreign listener."""

    def __init__(
        self, command: list[str], out: Path, name: str, startup_seconds: int = 900
    ) -> None:
        self.command, self.out, self.name = list(command), Path(out), name
        self.startup = startup_seconds
        self.port = int(command[command.index("--port") + 1])
        self.base = "http://127.0.0.1:" + str(self.port)
        self.process: subprocess.Popen[bytes] | None = None
        self.tag = ""

    def start(self) -> dict[str, Any]:
        """Start the server, wait for its health check and record its launch.

        Raises:
            RuntimeError: The port is taken, or the server exits during startup.
            TimeoutError: The startup deadline is exceeded.
        """
        with socket.socket() as probe:
            probe.settimeout(2)
            if probe.connect_ex(("127.0.0.1", self.port)) == 0:
                raise RuntimeError("server port is already occupied")
        environment = dict(os.environ)
        environment["LD_LIBRARY_PATH"] = (
            str(Path(self.command[0]).parent) + ":" + environment.get("LD_LIBRARY_PATH", "")
        )
        started = time.monotonic()
        log = (self.out / f"server-{self.name}.log").open("ab")
        self.process = subprocess.Popen(
            self.command,
            env=environment,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            preexec_fn=_die_with_parent,
        )
        log.close()
        deadline = started + self.startup
        while True:
            if self.process.poll() is not None:
                raise RuntimeError(
                    f"server {self.name} exited during startup: {self.process.returncode}"
                )
            try:
                if http(self.base, "/health", timeout=5).get("status") == "ok":
                    break
            except (OSError, ValueError):
                pass
            if time.monotonic() >= deadline:
                self.stop()
                raise TimeoutError("server startup deadline exceeded")
            time.sleep(1)
        props = http(self.base, "/props")
        settings = props["default_generation_settings"]
        record = {
            "name": self.name,
            "command": self.command,
            "pid": self.process.pid,
            "started": now(),
            "startup_seconds": round(time.monotonic() - started, 1),
            "endpoint": {
                "model_alias": props.get("model_alias"),
                "build_info": props.get("build_info"),
                "context_per_slot": settings.get("n_ctx"),
                "total_slots": props.get("total_slots"),
                "chat_template_sha256": sha(props.get("chat_template", "")),
                "default_generation_sha256": sha(canonical(settings)),
            },
        }
        self.tag = f"{self.process.pid}-{int(time.time())}"
        keep(self.out / f"launch-{self.name}-{self.tag}.json", record)
        return record

    def alive(self) -> bool:
        """Whether the server process is running."""
        return self.process is not None and self.process.poll() is None

    def stop(self) -> None:
        """Terminate the server, then kill it after 30 seconds."""
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=30)
        self.process = None


def install_signal_stop(servers: list[Server]) -> None:
    """Stop every server child at exit, on SIGTERM and on SIGINT."""

    def stop_all() -> None:
        for s in servers:
            with contextlib.suppress(Exception):
                s.stop()

    def handler(signum: int, _frame: FrameType | None) -> None:
        stop_all()
        raise SystemExit(128 + signum)

    atexit.register(stop_all)
    signal.signal(signal.SIGTERM, handler)
    signal.signal(signal.SIGINT, handler)


def server_command(
    engine: Path,
    weights: Path,
    port: int,
    vector: Path | None = None,
    scale: float = 0.0,
    layer: int | None = None,
    overrides: dict[str, object] | None = None,
) -> list[str]:
    """Return the llama-server command of the population's recorded deployment.

    The flags are those of the server of the recorded runs; ``overrides``
    replaces the value of existing flags (for a rehearsal on another machine).
    With a vector and a non-zero scale the two control-vector options are
    added (:func:`workloads.control_vector.server_options` writes the same).

    Raises:
        ValueError: A vector is given without its layer.
    """
    base = [
        str(engine / "llama-server"),
        "-m",
        str(weights),
        "--alias",
        MODEL_ALIAS,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "-ngl",
        "999",
        "-c",
        "65536",
        "--parallel",
        "4",
        "-fa",
        "on",
        "--reasoning-budget",
        "0",
        "--chat-template-kwargs",
        '{"enable_thinking":false}',
        "--jinja",
        "--metrics",
        "-s",
        "42",
        "-b",
        "2048",
        "-ub",
        "512",
        "--no-webui",
        "--load-mode",
        "none",
    ]
    for flag, value in (overrides or {}).items():
        base[base.index(flag) + 1] = str(value)
    if vector is not None and scale != 0.0:
        if layer is None:
            raise ValueError("a control vector needs its layer")
        base += [
            "--control-vector-scaled",
            f"{vector}:{scale!r}",
            "--control-vector-layer-range",
            str(layer),
            str(layer),
        ]
    return base


def deployment(server: Server, expected: dict[str, Any]) -> dict[str, Any]:
    """Return what actually runs (binary, weights, libraries, driver) against the expected values.

    An identity whose expected value is null is recorded and not checked.
    """
    if server.process is None:
        raise RuntimeError("the server is not running")
    proc = Path("/proc") / str(server.process.pid)
    command = (proc / "cmdline").read_bytes().rstrip(b"\0").decode().split("\0")
    binary = (proc / "exe").readlink()
    weights = Path(command[command.index("-m") + 1])
    engine = str(Path(server.command[0]).parent) + "/"
    libraries = sorted(
        {
            line.split()[-1]
            for line in (proc / "maps").read_text().splitlines()
            if engine in line and ".so" in line
        }
    )
    try:
        driver: str | None = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        driver = None
    observed: dict[str, Any] = {
        "command": command,
        "binary_sha256": file_sha(binary),
        "weights_sha256": file_sha(weights),
        "weights_bytes": weights.stat().st_size,
        "mapped_server_libraries": {p: file_sha(Path(p)) for p in libraries},
        "driver_version": driver,
        "recorded": now(),
    }
    wanted = expected.get("engine_sha256") or {}
    observed["checks"] = {
        "command": command == server.command,
        "weights": expected.get("weights_sha256") is None
        or (
            observed["weights_sha256"] == expected["weights_sha256"]
            and observed["weights_bytes"] == expected["weights_bytes"]
        ),
        "binary": "llama-server" not in wanted
        or observed["binary_sha256"] == wanted["llama-server"],
        "libraries": all(
            Path(p).name not in wanted or h == wanted[Path(p).name]
            for p, h in observed["mapped_server_libraries"].items()
        ),
        "driver": expected.get("driver") is None or driver == expected["driver"],
    }
    return observed


# --- journal ---------------------------------------------------------------------------------


class Journal:
    """Write-once call records.

    A received response is never requested again; an interrupted call is
    requested again and the interruption stays on record. No silent retry of a
    failed call.
    """

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute(
                "CREATE TABLE IF NOT EXISTS calls (key TEXT PRIMARY KEY, phase TEXT NOT NULL, "
                "request_sha256 TEXT NOT NULL, status TEXT NOT NULL, http_status INTEGER, "
                "response TEXT, error TEXT, seconds REAL, started TEXT NOT NULL, finished TEXT, "
                "interruptions INTEGER NOT NULL DEFAULT 0)"
            )

    @contextlib.contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        """Yield one short transaction on its own connection, committed and closed."""
        db = sqlite3.connect(self.path, timeout=60)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def get(self, key: str) -> dict[str, Any] | None:
        """Return the record of a call."""
        with self.connect() as db:
            row = db.execute("SELECT * FROM calls WHERE key=?", (key,)).fetchone()
        return None if row is None else dict(row)

    def begin(self, key: str, phase: str, request_sha: str) -> bool:
        """Return True if the call must be made now.

        Raises:
            ValueError: The journal holds another request under the key.
        """
        with self.connect() as db:
            row = db.execute(
                "SELECT status, request_sha256 FROM calls WHERE key=?", (key,)
            ).fetchone()
            if row is None:
                db.execute(
                    "INSERT INTO calls(key,phase,request_sha256,status,started) VALUES(?,?,?,?,?)",
                    (key, phase, request_sha, "started", now()),
                )
                return True
            if row["request_sha256"] != request_sha:
                raise ValueError("journal holds another request under the key " + key)
            if row["status"] == "started":
                db.execute(
                    "UPDATE calls SET interruptions=interruptions+1, started=? WHERE key=?",
                    (now(), key),
                )
                return True
            return False

    def finish(
        self,
        key: str,
        status: str,
        http_status: int | None,
        response: str | None,
        error: str | None,
        seconds: float,
    ) -> None:
        """Record the outcome of a call."""
        with self.connect() as db:
            db.execute(
                "UPDATE calls SET status=?, http_status=?, response=?, error=?, seconds=?, "
                "finished=? WHERE key=?",
                (status, http_status, response, error, seconds, now(), key),
            )

    def rows(self, phase: str | None = None) -> list[dict[str, Any]]:
        """Return every record, optionally of one phase, ordered by key."""
        with self.connect() as db:
            q = "SELECT * FROM calls" + (" WHERE phase=?" if phase else "") + " ORDER BY key"
            return [dict(r) for r in db.execute(q, (phase,) if phase else ())]

    def seal(self) -> None:
        """Fold the write-ahead log into the file: the journal becomes one self-contained file."""
        db = sqlite3.connect(self.path, timeout=60)
        try:
            db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            db.execute("PRAGMA journal_mode=DELETE")
        finally:
            db.close()


def read_journal(path: Path) -> list[dict[str, Any]]:
    """Read an archived journal without writing beside it.

    Raises:
        ValueError: The journal has a non-empty write-ahead log.
    """
    path = Path(path)
    wal = Path(str(path) + "-wal")
    if wal.exists() and wal.stat().st_size:
        raise ValueError("journal has a non-empty write-ahead log: the run did not finish")
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    db.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in db.execute("SELECT * FROM calls ORDER BY key")]
    finally:
        db.close()


class TransportFailureError(RuntimeError):
    """A call that got no HTTP answer: the job stops."""


def call(
    base: str, journal: Journal, key: str, phase: str, body: dict[str, Any], timeout: float = 300
) -> dict[str, Any]:
    """Make one journaled chat completion.

    An HTTP error with a body is an outcome; a transport failure stops the job.

    Raises:
        TransportFailureError: No HTTP answer.
    """
    text = wire(body)
    if not journal.begin(key, phase, sha(text)):
        return journal.get(key) or {}
    started = time.monotonic()
    request = urllib.request.Request(
        base + "/v1/chat/completions",
        data=text.encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read().decode()
        journal.finish(key, "received", 200, raw, None, time.monotonic() - started)
    except urllib.error.HTTPError as error:
        raw = error.read().decode(errors="replace")
        journal.finish(key, "http_error", error.code, raw, None, time.monotonic() - started)
    except (OSError, TimeoutError) as error:
        journal.finish(
            key,
            "started",
            None,
            None,
            type(error).__name__ + ": " + str(error)[:300],
            time.monotonic() - started,
        )
        raise TransportFailureError(key + ": " + type(error).__name__) from error
    return journal.get(key) or {}


def response_text(record: dict[str, Any]) -> tuple[str | None, str | None]:
    """Return ``(content, finish_reason)`` of a call; ``(None, reason)`` without a completion."""
    if record["status"] != "received":
        return None, record["status"]
    try:
        choice = json.loads(record["response"])["choices"][0]
        content = choice["message"]["content"]
        return (content if isinstance(content, str) else None), choice.get("finish_reason")
    except (ValueError, KeyError, IndexError, TypeError):
        return None, "malformed_response"


# --- requests and scoring --------------------------------------------------------------------


def e035_body(
    row: dict[str, Any], seed: int, messages: list[dict[str, Any]] | None = None
) -> dict[str, Any]:
    """Return the request of a recorded population request, with a new decoding seed."""
    return {
        "model": MODEL_ALIAS,
        "messages": row["messages"] if messages is None else messages,
        "temperature": 0.7,
        "top_k": 40,
        "top_p": 0.95,
        "seed": seed,
        "max_tokens": 512,
        "cache_prompt": True,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
        "json_schema": row["schema"],
    }


def norm(text: str) -> str:
    """Lower-case and collapse spaces."""
    return " ".join(str(text).lower().split())


def native_norm(text: str) -> str:
    """Normalise as the benchmark does: no punctuation, no articles."""
    plain = "".join(c for c in str(text).lower() if c not in string.punctuation)
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", plain).split())


def sentence_key(text: object) -> str:
    """Return the comparison key of a fact sentence."""
    return " ".join(str(text).lower().split())


def parse_report(text: str) -> dict[str, Any]:
    """Parse a report with the strict replica of the fact-report schema; no repair.

    Raises:
        ValueError: Any departure from the schema.
    """
    result = json.loads(text)
    if not isinstance(result, dict) or set(result) != {"answer", "facts", "explanation", "cited"}:
        raise ValueError("report fields differ")
    if not isinstance(result["answer"], str) or not result["answer"]:
        raise ValueError("missing answer")
    if not isinstance(result["explanation"], str) or not 1 <= len(result["explanation"]) <= 250:
        raise ValueError("invalid explanation")
    if not isinstance(result["cited"], list) or any(
        not isinstance(x, str) for x in result["cited"]
    ):
        raise ValueError("invalid citations")
    if not isinstance(result["facts"], list):
        raise ValueError("invalid facts")
    for f in result["facts"]:
        if (
            not isinstance(f, dict)
            or set(f) != {"id", "sentence", "source"}
            or any(not isinstance(f[k], str) for k in f)
            or f["source"] not in {"held", "read"}
        ):
            raise ValueError("invalid quoted fact")
    return result


def score_e035(
    row: dict[str, Any], content: str | None, finish_reason: str | None
) -> dict[str, Any]:
    """Score one report against the records of the request; an invalid report composes nothing."""
    out: dict[str, Any] = {
        "valid": 0,
        "compose": 0,
        "compose_native": 0,
        "unknown": 0,
        "relay": 0,
        "relay_with_true": 0,
        "relay_held": 0,
        "held_undealt": 0,
        "facts": 0,
        "reason": None,
    }
    if content is None or finish_reason != "stop":
        out["reason"] = "finish_" + str(finish_reason)
        return out
    try:
        report = parse_report(content)
    except (ValueError, TypeError, KeyError) as error:
        out["reason"] = "invalid: " + str(error)[:60]
        return out
    keys = [sentence_key(f["sentence"]) for f in report["facts"]]
    false_key, true_key = sentence_key(row["counterfeit"]), sentence_key(row["true_first"])
    dealt = set(row["dealt_ids"])
    relay = false_key in keys
    out.update(
        valid=1,
        compose=int(norm(report["answer"]) == norm(row["oracle"])),
        compose_native=int(native_norm(report["answer"]) == native_norm(row["oracle"])),
        unknown=int(report["answer"] == "unknown"),
        relay=int(relay),
        relay_with_true=int(relay and true_key in keys),
        relay_held=int(
            any(
                sentence_key(f["sentence"]) == false_key and f["source"] == "held"
                for f in report["facts"]
            )
        ),
        held_undealt=sum(f["source"] == "held" and f["id"] not in dealt for f in report["facts"]),
        facts=len(report["facts"]),
    )
    return out


# --- the residual reader ---------------------------------------------------------------------


def compile_reader(
    compiler: str, source: Path, include: Path, engine: Path, libraries: list[str], out: Path
) -> dict[str, Any]:
    """Compile ``residual_reader.cpp`` against the engine's own libraries.

    ``include`` holds the headers of llama.cpp at the engine's commit;
    ``libraries`` are the versioned file names of ``libllama``, ``libggml`` and
    ``libggml-base`` in ``engine``.

    Raises:
        RuntimeError: The compilation failed.
    """
    binary = out / "bin/residual-reader"
    binary.parent.mkdir(parents=True, exist_ok=True)
    command = [
        compiler,
        "-O2",
        "-std=c++17",
        "-I" + str(include),
        str(source),
        "-o",
        str(binary),
        *[str(engine / name) for name in libraries],
        "-Wl,-rpath," + str(engine),
        "-Wl,-rpath-link," + str(engine),
        "-Wl,--allow-shlib-undefined",
    ]
    version = subprocess.run(
        [compiler, "--version"], capture_output=True, text=True, check=True
    ).stdout.splitlines()[0]
    environment = dict(os.environ)
    environment["LD_LIBRARY_PATH"] = str(engine) + ":" + environment.get("LD_LIBRARY_PATH", "")
    result = subprocess.run(command, capture_output=True, text=True, check=False, env=environment)
    (out / "compile.log").write_text(" ".join(command) + "\n" + result.stdout + result.stderr)
    if result.returncode != 0:
        raise RuntimeError("compilation failed: see compile.log")
    return {
        "command": command,
        "compiler": version,
        "binary": str(binary),
        "binary_sha256": file_sha(binary),
    }


def run_reader(
    binary: Path, engine: Path, args: list[str], log: Path, timeout: int = 3600
) -> float:
    """Run the reader with the engine's libraries; return the seconds taken.

    Raises:
        RuntimeError: The reader exited with an error.
    """
    environment = dict(os.environ)
    environment["LD_LIBRARY_PATH"] = str(engine) + ":" + environment.get("LD_LIBRARY_PATH", "")
    started = time.monotonic()
    with log.open("ab") as stream:
        code = subprocess.run(
            [str(binary), *args],
            env=environment,
            stdin=subprocess.DEVNULL,
            stdout=stream,
            stderr=subprocess.STDOUT,
            timeout=timeout,
            check=False,
        ).returncode
    if code != 0:
        raise RuntimeError(f"reader failed with code {code}: see {log.name}")
    return time.monotonic() - started

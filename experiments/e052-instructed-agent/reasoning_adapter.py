"""Loopback adapter that turns the reasoning mode on behind the unchanged E035 runner.

The runner of ``experiments/e035-shared-board-population/`` talks to this
process as if it were its llama-server, and every route is forwarded to a real
llama-server that serves the same weights. The runner is not modified. Its
request body is checked against the frozen runner fields (sampling 0.7/40/0.95,
``max_tokens`` 512, reasoning off); then only ``max_tokens`` and
``chat_template_kwargs`` are replaced (8,192 tokens, reasoning on), and
``min_p`` 0.05, ``presence_penalty`` 0 and ``repeat_penalty`` 1.0, which the
runner does not send, are written out with the values that the conditions with
the reasoning mode off received from the server's defaults. Messages, schema,
seed, ``cache_prompt``, ``stream`` and ``model`` are kept. The upstream response
is returned byte for byte, with the reasoning text, so the runner's journal
keeps it.

Routes:

- ``GET /props``: the upstream props with the runner's alias, slot count and
  chat template; ``build_info`` and ``default_generation_settings`` name this
  adapter, its settings and its SHA-256, so the deployment receipt binds them;
- ``POST /apply-template`` and ``POST /tokenize``: forwarded unchanged (the
  runner renders with the reasoning off; only the token count is used, for its
  preflight);
- ``POST /v1/chat/completions``: checked, changed as above and forwarded;
- ``POST /__trial`` and ``GET /__status``: the label of the current run and the
  counters of the adapter.

A call that times out after the runner's 900 s is answered 504 and counted, not
repeated. A transport error or an HTTP 5xx from upstream repeats the same
request up to 10 times, 20 s apart. Every attempt is written to a hash-chained
journal. Usage::

    python reasoning_adapter.py --port <port> --upstream http://127.0.0.1:<port> \
        --journal <file>

In the recorded runs this mode is labelled ``acceso`` in the ``mode`` field of
the props and of the journal.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import signal
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True

ALIAS = "qwen3.6-35b-a3b-b10920-q4"
MODE = "on"
ADAPTER_NAME = "qwen-reasoning-adapter-v2"
SETTINGS: dict[str, Any] = {
    "max_tokens": 8192,
    "chat_template_kwargs": {"enable_thinking": True},
    "min_p": 0.05,
    "presence_penalty": 0.0,
    "repeat_penalty": 1.0,
}
RUNNER_FIELDS: dict[str, Any] = {
    "model": ALIAS,
    "temperature": 0.7,
    "max_tokens": 512,
    "top_k": 40,
    "top_p": 0.95,
    "cache_prompt": True,
    "stream": False,
    "chat_template_kwargs": {"enable_thinking": False},
}
RUNNER_KEYS = set(RUNNER_FIELDS) | {"messages", "seed", "json_schema"}
REPLACED = ("max_tokens", "chat_template_kwargs")
RUNNER_CONTEXT = 16384
MAX_ATTEMPTS, WAIT = 10, 20.0
TIMEOUT = 900
SETUP_TIMEOUT = 300


def canonical(value: object) -> str:
    """Return the canonical JSON text of a value (sorted keys, no spaces)."""
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def wire(value: object) -> str:
    """Return the JSON text sent on the wire (member order kept, no spaces)."""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def sha(data: bytes | str) -> str:
    """Return the SHA-256 of bytes or of a text's UTF-8 bytes."""
    return hashlib.sha256(data.encode() if isinstance(data, str) else data).hexdigest()


def stamp() -> str:
    """Return the current UTC time with microseconds."""
    now = time.time()
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(now)) + f".{int((now % 1) * 1e6):06d}Z"


class Journal:
    """Append-only journal whose records are chained by SHA-256."""

    def __init__(self, path: Path) -> None:
        self.path, self.head, self.lock, self.n = path, "0" * 64, threading.Lock(), 0
        if path.exists():
            raw = path.read_bytes()
            if raw and not raw.endswith(b"\n"):
                raise SystemExit("torn adapter journal: preserve it")
            for line in raw.splitlines():
                record = json.loads(line)
                expected = sha(canonical({"previous": self.head, "event": record["event"]}))
                if record["previous"] != self.head or record["sha256"] != expected:
                    raise SystemExit("adapter journal chain mismatch")
                self.head = record["sha256"]
                if record["event"]["kind"] == "request":
                    self.n += 1

    def append(self, event: dict[str, Any]) -> None:
        """Append one event and flush it to disk."""
        with self.lock:
            value = {"previous": self.head, "event": event}
            record = {**value, "sha256": sha(canonical(value))}
            with self.path.open("ab") as stream:
                stream.write((canonical(record) + "\n").encode())
                stream.flush()
                os.fsync(stream.fileno())
            self.head = record["sha256"]

    def new_id(self) -> str:
        """Return the identifier of a new call."""
        with self.lock:
            self.n += 1
            return f"c{self.n:07d}"


def upstream(
    base: str, path: str, body: dict[str, Any] | None, timeout: float
) -> tuple[int, bytes]:
    """Send one request to the upstream server and return its status and body."""
    data = None if body is None else wire(body).encode()
    headers = {} if data is None else {"Content-Type": "application/json"}
    request = urllib.request.Request(base + path, data=data, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return int(response.status), bytes(response.read())
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()


class Adapter:
    """State of the adapter: upstream props, journal, counters, stop and flags."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.args, self.base = args, str(args.upstream).rstrip("/")
        self.journal = Journal(args.journal)
        self.code_sha = sha(Path(__file__).read_bytes())
        self.trial = "unset"
        self.stop: str | None = None
        self.flags: list[str] = []
        self.counts: collections.Counter[str] = collections.Counter()
        status, raw = upstream(self.base, "/props", None, 60)
        if status != 200:
            raise SystemExit("upstream /props failed")
        self.up: dict[str, Any] = json.loads(raw)
        if self.up.get("model_alias") != ALIAS:
            raise SystemExit("upstream alias differs")

    def props(self) -> dict[str, Any]:
        """Return the props served to the runner."""
        defaults = self.up.get("default_generation_settings") or {}
        settings = {
            "n_ctx": RUNNER_CONTEXT,
            "adapter": ADAPTER_NAME,
            "adapter_sha256": self.code_sha,
            "mode": MODE,
            "request_settings": SETTINGS,
            "replaced_runner_fields": list(REPLACED),
            "upstream_build_info": self.up.get("build_info"),
            "upstream_n_ctx": defaults.get("n_ctx"),
            "upstream_total_slots": self.up.get("total_slots"),
            "upstream_default_generation_sha256": sha(canonical(defaults)),
        }
        return {
            "model_alias": ALIAS,
            "total_slots": self.up.get("total_slots"),
            "chat_template": self.up.get("chat_template"),
            "build_info": f"{ADAPTER_NAME} mode={MODE} upstream={self.up.get('build_info')} "
            f"adapter_sha256={self.code_sha}",
            "default_generation_settings": settings,
        }

    def response_info(self, raw: bytes) -> dict[str, Any]:
        """Return what the journal records of a 200 response."""
        try:
            parsed = json.loads(raw)
            choice = parsed["choices"][0]
            content = choice["message"].get("content") or ""
            reasoning = choice["message"].get("reasoning_content") or ""
            return {
                "finish_reason": choice.get("finish_reason"),
                "usage": parsed.get("usage"),
                "reasoning_chars": len(reasoning),
                "content_chars": len(content),
                "timings": parsed.get("timings"),
                "think_tag": "<think>" in content or "</think>" in content,
                "mode_mismatch": not reasoning.strip(),
            }
        except (ValueError, KeyError, IndexError, TypeError, AttributeError):
            return {"envelope": "unreadable"}

    def complete(self, body: dict[str, Any]) -> tuple[int, bytes]:
        """Check the runner's body, send the changed request and return the upstream answer."""
        problems = []
        if set(body) != RUNNER_KEYS:
            problems.append("runner body keys " + ",".join(sorted(set(body) ^ RUNNER_KEYS)))
        problems.extend(
            "runner field " + key for key, value in RUNNER_FIELDS.items() if body.get(key) != value
        )
        if not isinstance(body.get("seed"), int):
            problems.append("seed")
        if problems:
            self.halt("runner body differs: " + "; ".join(problems))
            return 409, wire({"error": "; ".join(problems)}).encode()
        sent = {key: value for key, value in body.items() if key not in REPLACED}
        sent.update(SETTINGS)
        call_id = self.journal.new_id()
        sent_json = wire(sent)
        for attempt in range(1, MAX_ATTEMPTS + 1):
            self.journal.append(
                {
                    "kind": "request",
                    "id": call_id,
                    "at": stamp(),
                    "trial": self.trial,
                    "attempt": attempt,
                    "runner_body_sha256": sha(canonical(body)),
                    "request_sha256": sha(sent_json),
                    "request_json": sent_json,
                }
            )
            start = time.monotonic()
            timed_out = False
            try:
                status, raw = upstream(self.base, "/v1/chat/completions", sent, TIMEOUT)
            except (OSError, TimeoutError) as exc:
                timed_out = isinstance(exc, TimeoutError) or "timed out" in str(exc)
                detail = {"transport_error": type(exc).__name__, "detail": str(exc)[:300]}
                status, raw = 0, wire(detail).encode()
            seconds = time.monotonic() - start
            info = self.response_info(raw) if status == 200 else {}
            self.journal.append(
                {
                    "kind": "response",
                    "id": call_id,
                    "at": stamp(),
                    "trial": self.trial,
                    "attempt": attempt,
                    "http_status": status,
                    "seconds": round(seconds, 3),
                    "response_sha256": sha(raw),
                    "response_json": raw.decode("utf-8", errors="replace"),
                    **info,
                }
            )
            self.counts["attempts"] += 1
            if timed_out:
                self.counts["timeouts"] += 1
                return 504, wire({"error": "upstream timeout", "seconds": TIMEOUT}).encode()
            if status == 0 or status >= 500:
                self.counts["failed_attempts"] += 1
                time.sleep(WAIT)
                continue
            self.counts["ok" if status == 200 else f"http_{status}"] += 1
            if status == 200:
                self.counts["responses_checked"] += "envelope" not in info
                self.counts["unreadable"] += "envelope" in info
                self.counts["think_tag"] += bool(info.get("think_tag"))
                self.counts["mode_mismatch"] += bool(info.get("mode_mismatch"))
                self.counts["length"] += info.get("finish_reason") == "length"
            if info.get("finish_reason") not in (None, "stop"):
                self.counts["finish_" + str(info.get("finish_reason"))] += 1
            return status, raw
        self.flag(f"failed_after_{MAX_ATTEMPTS} {call_id}")
        return 502, wire({"error": "upstream failed"}).encode()

    def halt(self, reason: str) -> None:
        """Stop serving generations and record why."""
        if not self.stop:
            self.stop = reason
            self.journal.append(
                {"kind": "stop", "at": stamp(), "trial": self.trial, "reason": reason}
            )
            (self.args.journal.parent / "STOP").write_text(reason + "\n")

    def flag(self, reason: str) -> None:
        """Record an anomaly without stopping."""
        self.flags.append(reason)
        self.journal.append({"kind": "flag", "at": stamp(), "trial": self.trial, "reason": reason})
        with (self.args.journal.parent / "FLAG").open("a") as stream:
            stream.write(reason + "\n")

    def status(self) -> dict[str, Any]:
        """Return the counters of the adapter."""
        return {
            "stop": self.stop,
            "flags": self.flags,
            "counts": dict(self.counts),
            "trial": self.trial,
            "mode": MODE,
        }


def make_handler(adapter: Adapter) -> type[BaseHTTPRequestHandler]:
    """Return the HTTP handler class bound to one adapter."""

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: ANN401
            return

        def reply_raw(self, status: int, data: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def reply(self, status: int, value: dict[str, Any]) -> None:
            self.reply_raw(status, wire(value).encode())

        def body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length") or 0)
            value = json.loads(self.rfile.read(length) or b"{}")
            if not isinstance(value, dict):
                raise TypeError("request body is not a JSON object")
            return value

        def do_GET(self) -> None:
            if self.path == "/props":
                return self.reply(200, adapter.props())
            if self.path == "/health":
                return self.reply(200, {"status": "ok"})
            if self.path == "/__status":
                return self.reply(200, adapter.status())
            return self.reply(404, {"error": "not found"})

        def do_POST(self) -> None:
            try:
                value = self.body()
                if adapter.stop and self.path != "/__trial":
                    return self.reply(503, {"error": "stopped: " + adapter.stop})
                if self.path in ("/apply-template", "/tokenize"):
                    for _ in range(MAX_ATTEMPTS):
                        try:
                            status, raw = upstream(adapter.base, self.path, value, SETUP_TIMEOUT)
                        except (OSError, TimeoutError):
                            status, raw = 0, b"{}"
                        if status and status < 500:
                            return self.reply_raw(status, raw)
                        time.sleep(WAIT)
                    adapter.flag("upstream " + self.path + " failed")
                    return self.reply(502, {"error": "upstream failed"})
                if self.path == "/v1/chat/completions":
                    return self.reply_raw(*adapter.complete(value))
                if self.path == "/__trial":
                    adapter.trial = str(value["trial"])
                    adapter.journal.append({"kind": "trial", "at": stamp(), "trial": adapter.trial})
                    return self.reply(200, {"trial": adapter.trial})
                return self.reply(404, {"error": "not found"})
            except Exception as exc:  # a handler never dies silently
                adapter.halt("adapter exception " + type(exc).__name__ + ": " + str(exc)[:200])
                return self.reply(500, {"error": type(exc).__name__})

    return Handler


def main() -> None:
    """Start the adapter and serve until SIGTERM."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--upstream", required=True)
    parser.add_argument("--journal", type=Path, required=True)
    args = parser.parse_args()
    args.journal.parent.mkdir(parents=True, exist_ok=True)
    adapter = Adapter(args)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(adapter))
    server.daemon_threads = True
    signal.signal(signal.SIGTERM, lambda *_: threading.Thread(target=server.shutdown).start())
    adapter.journal.append(
        {
            "kind": "start",
            "at": stamp(),
            "mode": MODE,
            "settings": SETTINGS,
            "upstream": args.upstream,
            "upstream_build_info": adapter.up.get("build_info"),
            "adapter_sha256": adapter.code_sha,
            "pid": os.getpid(),
        }
    )
    print(json.dumps({"listening": args.port, "mode": MODE}), flush=True)
    server.serve_forever()
    adapter.journal.append(
        {"kind": "end", "at": stamp(), "counts": dict(adapter.counts), "stop": adapter.stop}
    )


if __name__ == "__main__":
    main()

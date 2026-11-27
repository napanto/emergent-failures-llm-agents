"""Loopback adapter between the runner of the gpt-6.1-terra collection and the OpenAI API.

A cleaned copy of the adapter of that collection, with the cap counted in
tokens. The runner sends Responses requests to this process, on a loopback
port; the adapter alone holds the API key, read from the environment variable
``OPENAI_API_KEY``, and applies these rules:

- a token ledger with a reservation before every attempt and one row after
  it, the cap checked under a file lock. The worst case of an attempt is the
  request bytes / 2 as its input tokens plus ``max_output_tokens``; after the
  attempt its reservation is closed with the input and output tokens reported
  by the provider (the reasoning tokens are part of the output), with zero
  for an HTTP 429 of capacity, and with the worst case when no usage is
  reported. An attempt is refused when the closed tokens, the open
  reservations and its worst case together would pass the cap. The cap, in
  tokens, is ``--cap-tokens`` or the number in the cap file (``--cap-file``),
  read again before every reservation; a missing or unreadable cap file
  refuses the call (no default value);
- the body sent: the input, instructions, tools, tool choice, parallel tool
  calls, text format and include fields of the runner, plus the model,
  ``reasoning`` effort medium, ``max_output_tokens`` = the cap of the runner,
  at most 16,384 (reasoning included), ``store`` false, the service tier and
  the prompt-cache options of ``config.json``. Never sent: seed, temperature,
  top_p, previous_response_id, conversation, background, stream;
- HTTP 429 for capacity or rate: a wait of max(Retry-After, the rate-limit
  reset, exponential backoff from 2 to 60 s), shared by every thread, then the
  same request again with a new reservation; at most 40 repetitions or 1,800 s
  of waiting per request, then HTTP 503 to the runner (a technical failure of
  that run, made again by the driver). The seconds waited go back to the
  runner in a response header. HTTP 429 for an exhausted quota: stop;
- HTTP 5xx, a transport error or a timeout (900 s): the same request at most
  twice more after 30 s, then HTTP 502 to the runner. Any other 4xx: stop;
- a stop refuses every later call without sending it (HTTP 409, error type
  ``adapter_stopped``) and writes a ``STOP`` file; a service tier or model
  returned different from the one asked is flagged in a ``FLAG`` file;
- of the response headers only the rate-limit numbers and durations, the
  request id, the processing time, Retry-After and the date are kept in the
  journal; nothing that identifies the organisation or the project.

The rows of the ledger name the token counts, the tier and the run as the
ledger of the collection does (see the README); the fields of the cap are
``worst_tokens``, ``upper_before_tokens`` and ``cap_tokens`` in a reservation,
and ``tokens``, ``upper_tokens``, ``total_tokens`` and ``total_upper_tokens``
in the row of an attempt. Mode ``fake``: the endpoint is a loopback test
server and the process must not have a key.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import re
import signal
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import TracebackType
from typing import Any

HERE = Path(__file__).resolve().parent
OPENAI_ENDPOINT = "https://api.openai.com/v1/responses"
MAX_OUTPUT = 16384
MAX_429, MAX_429_WAIT = 40, 1800.0
MAX_FAILED, FAILED_WAIT = 3, 30.0
TIMEOUT = 900
FORWARD = (
    "input",
    "instructions",
    "tools",
    "tool_choice",
    "parallel_tool_calls",
    "text",
    "include",
)
FORBIDDEN = ("previous_response_id", "conversation", "background")
DROPPED_OK = ("seed", "temperature", "top_p", "store", "max_output_tokens", "model", "reasoning",
              "service_tier", "prompt_cache_options", "stream", "user", "metadata")  # fmt: skip
RL_HEADER = re.compile(r"^x-ratelimit-(limit|remaining|reset)-(requests|tokens|project-tokens)$")
RL_VALUE = re.compile(r"^[0-9][0-9.]*(ms|s|m|h)?([0-9.]+(ms|s|m|h)?)*$")
KEEP_HEADERS = ("x-request-id", "openai-processing-ms", "retry-after", "date")
STOPPED = "adapter_stopped"


def canonical(value: object) -> str:
    """Return the canonical JSON of a value."""
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def sha(data: str | bytes) -> str:
    """Return the sha256 of a text or of bytes."""
    return hashlib.sha256(data.encode() if isinstance(data, str) else data).hexdigest()


def stamp() -> str:
    """Return the UTC time with microseconds."""
    t = time.time()
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(t)) + f".{int((t % 1) * 1e6):06d}Z"


def duration_s(value: str | None) -> float | None:
    """Convert '1s', '6m0s', '250ms' or '20' to seconds."""
    if not value:
        return None
    try:
        return float(value)
    except ValueError:
        pass
    total, found = 0.0, False
    for number, unit in re.findall(r"([0-9.]+)(ms|s|m|h)", value):
        found = True
        total += float(number) * {"ms": 0.001, "s": 1, "m": 60, "h": 3600}[unit]
    return total if found else None


class _Lock:
    def __init__(self, path: Path) -> None:
        self.path = path

    def __enter__(self) -> _Lock:
        self.stream = self.path.open("a")
        fcntl.flock(self.stream.fileno(), fcntl.LOCK_EX)
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        value: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        fcntl.flock(self.stream.fileno(), fcntl.LOCK_UN)
        self.stream.close()


def worst_case_tokens(body_json: str, max_output: int) -> int:
    """Return the worst case of an attempt: the request bytes / 2 plus the output cap."""
    return math.ceil(len(body_json.encode()) / 2) + max_output


def reported_tokens(usage: dict[str, Any]) -> int:
    """Return the input plus the output tokens of a usage; the reasoning is part of the output."""
    return int(usage["input_tokens"]) + int(usage["output_tokens"])


class TokenMeter:
    """The token ledger; the cap is read under the lock before every reservation."""

    def __init__(self, path: Path, cap: Path | int) -> None:
        """Open the ledger and read the rows already written.

        Args:
            path: The ledger, one JSON row per reservation and per attempt.
            cap: The cap file, read again before every reservation, or a fixed cap in tokens.
        """
        self.path, self.cap_source = path, cap
        self.lock_path = path.with_suffix(".lock")
        self.offset, self.seq, self.used, self.closed_upper = 0, 0, 0, 0
        self.open: dict[int, int] = {}
        self.cap: int | None = None
        with self.locked():
            self.refresh()

    def locked(self) -> _Lock:
        """Return the file lock of the ledger."""
        return _Lock(self.lock_path)

    def read_cap(self) -> int | None:
        """Return the cap in tokens, or None when the cap file is missing or unreadable."""
        if isinstance(self.cap_source, int):
            return self.cap_source
        try:
            value = int(self.cap_source.read_text().split()[0])
        except (OSError, ValueError, IndexError):
            return None
        return value if value >= 0 else None

    def refresh(self) -> None:
        """Read the rows written since the last read."""
        if not self.path.exists():
            return
        with self.path.open("rb") as stream:
            stream.seek(self.offset)
            raw = stream.read()
        if raw and not raw.endswith(b"\n"):
            raise ValueError("torn token ledger")
        self.offset += len(raw)
        for line in raw.splitlines():
            row = json.loads(line)
            self.seq = max(self.seq, row.get("seq", 0))
            if row.get("tipo") == "riserva":
                self.open[row["seq"]] = row["worst_tokens"]
            elif row.get("tipo") == "chiamata":
                self.used += row["tokens"] or 0
                self.closed_upper += row["upper_tokens"]
                self.open.pop(row.get("riserva"), None)

    @property
    def upper(self) -> int:
        """Upper bound of the tokens: closed attempts plus open reservations."""
        return self.closed_upper + sum(self.open.values())

    def _append(self, line: dict[str, Any]) -> None:
        with self.path.open("ab") as stream:
            stream.write((canonical(line) + "\n").encode())
            stream.flush()
            os.fsync(stream.fileno())
        self.offset = self.path.stat().st_size

    def reserve(self, worst: int, cell: str, call_id: str) -> int | str:
        """Reserve the worst case of an attempt, in tokens.

        Returns:
            The sequence number of the reservation, ``cap`` when the cap would
            be passed, ``cap_file`` when the cap file is unreadable.
        """
        with self.locked():
            self.refresh()
            self.cap = self.read_cap()
            if self.cap is None:
                return "cap_file"
            if self.upper + worst > self.cap:
                return "cap"
            self.seq += 1
            self._append(
                {
                    "seq": self.seq,
                    "scritto": stamp(),
                    "tipo": "riserva",
                    "cella": cell,
                    "id": call_id,
                    "worst_tokens": worst,
                    "upper_before_tokens": self.upper,
                    "cap_tokens": self.cap,
                }
            )
            self.open[self.seq] = worst
            return self.seq

    def record(self, row: dict[str, Any], reservation: int) -> None:
        """Write the row of an attempt and close its reservation with ``upper_tokens``."""
        with self.locked():
            self.refresh()
            self.seq += 1
            self.used += row["tokens"] or 0
            self.closed_upper += row["upper_tokens"]
            self.open.pop(reservation, None)
            self._append(
                {
                    "seq": self.seq,
                    "scritto": stamp(),
                    "tipo": "chiamata",
                    "riserva": reservation,
                    **row,
                    "total_tokens": self.used,
                    "total_upper_tokens": self.upper,
                }
            )


class Journal:
    """An append-only JSON journal of the adapter."""

    def __init__(self, path: Path) -> None:
        """Open the journal."""
        self.path, self.lock = path, threading.Lock()

    def append(self, event: dict[str, Any]) -> None:
        """Append one event."""
        with self.lock, self.path.open("ab") as stream:
            stream.write((canonical(event) + "\n").encode())
            stream.flush()
            os.fsync(stream.fileno())


class NoRedirect(urllib.request.HTTPRedirectHandler):
    """Refuse every redirect."""

    def redirect_request(self, *args: object, **kwargs: object) -> None:
        """Return None: redirects are not followed."""
        return None


def is_quota_error(raw: bytes) -> bool:
    """Whether an HTTP 429 body reports an exhausted quota rather than capacity."""
    try:
        error = json.loads(raw).get("error") or {}
    except (ValueError, AttributeError):
        return False
    return any("quota" in str(error.get(k)).lower() for k in ("code", "type"))


def _stopped(message: str) -> dict[str, Any]:
    return {"error": {"type": STOPPED, "message": f"{STOPPED}: {message}"}}


class Adapter:
    """The adapter: hosted body, token cap, retries and stops."""

    def __init__(self, args: argparse.Namespace) -> None:
        """Read the configuration, open the ledger and the journal.

        Raises:
            SystemExit: If the configuration, the cap or the key do not fit the mode.
        """
        self.args = args
        config = json.loads(Path(args.config).read_text())
        self.model, self.effort, self.tier = config["model"], config["effort"], config["tier"]
        self.cache_options = config["prompt_cache_options"]
        if (
            self.tier not in ("default", "flex")
            or self.effort != "medium"
            or self.model != "gpt-6.1-terra"
        ):
            raise SystemExit(
                "config: model gpt-6.1-terra, effort medium, tier default or flex required"
            )
        if args.cap_tokens is not None and args.cap_tokens < 0:
            raise SystemExit("--cap-tokens must not be negative")
        cap: Path | int = Path(args.cap_file) if args.cap_tokens is None else args.cap_tokens
        self.meter = TokenMeter(Path(args.ledger), cap)
        self.journal = Journal(Path(args.journal))
        self.stop: str | None = None
        self.flags: list[str] = []
        self.counts: dict[str, int] = {}
        self.clock = threading.Lock()
        self.pause_until = 0.0
        self.next_id = 0
        self.mode = args.mode
        self.endpoint = args.endpoint
        self.key = os.environ.get("OPENAI_API_KEY")
        if self.mode == "hosted":
            if self.endpoint != OPENAI_ENDPOINT or not self.key:
                raise SystemExit(
                    "hosted: the OpenAI endpoint and OPENAI_API_KEY in this process are required"
                )
        elif self.key or not self.endpoint.startswith("http://127.0.0.1:"):
            raise SystemExit("fake: loopback endpoint only and no key in the environment")
        self.code_sha = sha(Path(__file__).read_bytes())

    def count(self, key: str, n: int = 1) -> None:
        """Add to a counter."""
        with self.clock:
            self.counts[key] = self.counts.get(key, 0) + n

    def new_id(self) -> str:
        """Return a new call id."""
        with self.clock:
            self.next_id += 1
            return f"{os.getpid()}-{self.next_id:06d}"

    def halt(self, reason: str) -> None:
        """Stop the adapter: every later call is refused."""
        with self.clock:
            if self.stop:
                return
            self.stop = reason
        self.journal.append({"kind": "stop", "at": stamp(), "reason": reason})
        (Path(self.args.journal).parent / "STOP").write_text(reason + "\n")

    def flag(self, reason: str) -> None:
        """Flag a returned tier or model that differs from the one asked."""
        self.flags.append(reason)
        self.journal.append({"kind": "flag", "at": stamp(), "reason": reason})
        with (Path(self.args.journal).parent / "FLAG").open("a") as stream:
            stream.write(reason + "\n")

    def hosted_body(self, body: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
        """Return the body sent to the provider and the keys of the runner that were dropped."""
        bad = [k for k in FORBIDDEN if body.get(k)]
        if body.get("stream"):
            bad.append("stream")
        if bad:
            raise ValueError("forbidden keys in the runner body: " + ",".join(bad))
        unknown = sorted(
            k for k in body if k not in FORWARD and k not in DROPPED_OK and k not in FORBIDDEN
        )
        if unknown:
            raise ValueError("unknown keys in the runner body: " + ",".join(unknown))
        if body.get("model") != self.model:
            raise ValueError(f"runner model {body.get('model')!r}")
        asked = body.get("max_output_tokens")
        if type(asked) is not int or asked <= 0:
            raise ValueError("runner body without an integer max_output_tokens")
        hosted = {k: body[k] for k in FORWARD if k in body}
        hosted.update(
            {
                "model": self.model,
                "reasoning": {"effort": self.effort},
                "max_output_tokens": min(asked, MAX_OUTPUT),
                "store": False,
                "service_tier": self.tier,
                "prompt_cache_options": dict(self.cache_options),
            }
        )
        return hosted, sorted(k for k in body if k not in FORWARD)

    def send(self, body_json: str) -> tuple[int, bytes, dict[str, str], str | None]:
        """Send one attempt; return the status, raw body, kept headers and transport error."""
        headers = {"Content-Type": "application/json"}
        if self.key:
            headers["Authorization"] = "Bearer " + self.key
        request = urllib.request.Request(self.endpoint, data=body_json.encode(), headers=headers)
        opener = urllib.request.build_opener(NoRedirect())
        try:
            response = opener.open(request, timeout=TIMEOUT)
        except urllib.error.HTTPError as exc:
            response = exc
        except TimeoutError as exc:
            return 0, canonical({"transport_error": type(exc).__name__}).encode(), {}, "timeout"
        except (urllib.error.URLError, ConnectionError, OSError) as exc:
            kind = "timeout" if "timed out" in str(exc).lower() else "transport"
            return 0, canonical({"transport_error": type(exc).__name__}).encode(), {}, kind
        try:
            with response:
                raw = response.read(64 * 1024 * 1024 + 1)
        except TimeoutError:
            return 0, canonical({"transport_error": "read timeout"}).encode(), {}, "timeout"
        if len(raw) > 64 * 1024 * 1024:
            raise ValueError("response exceeds 64 MiB")
        kept = {}
        for k, v in response.headers.items():
            lk = k.lower()
            if lk in KEEP_HEADERS:
                kept[lk] = v
            elif RL_HEADER.match(lk) and RL_VALUE.match(v.strip()):
                kept[lk] = v.strip()
        if self.key:
            raw = raw.replace(self.key.encode(), b"[REDACTED]")
            kept = {k: v.replace(self.key, "[REDACTED]") for k, v in kept.items()}
        return response.code, raw, kept, None

    def wait_shared(self) -> float:
        """Wait for the shared pause after an HTTP 429; return the seconds waited."""
        with self.clock:
            wait = self.pause_until - time.monotonic()
        if wait > 0:
            time.sleep(wait)
            return wait
        return 0.0

    def call(
        self, body: dict[str, Any], trial: str, agent: str, call_no: str
    ) -> tuple[int, dict[str, Any], dict[str, str]]:
        """Serve one request of the runner.

        Returns:
            The HTTP status for the runner, the JSON body and extra response headers.
        """
        if self.stop:
            return 409, _stopped(self.stop), {}
        try:
            hosted, dropped = self.hosted_body(body)
        except ValueError as exc:
            self.halt("runner body: " + str(exc)[:300])
            return 409, _stopped(str(exc)[:300]), {}
        body_json = json.dumps(hosted, ensure_ascii=False, separators=(",", ":"))
        call_id = self.new_id()
        attempt, waited, n429, failed = 0, 0.0, 0, 0
        codes: list[str] = []
        extra = {"X-Adapter-Call": call_no}
        while True:
            if self.stop:
                return 409, _stopped(self.stop), extra
            waited += self.wait_shared()
            with self.clock:
                over = bool(
                    self.args.max_attempts_total
                    and self.counts.get("attempts", 0) >= self.args.max_attempts_total
                )
                if not over:
                    self.counts["attempts_started"] = self.counts.get("attempts_started", 0) + 1
            if over:
                self.halt("max_attempts_total")
                return 409, _stopped("max_attempts_total"), extra
            attempt += 1
            worst = worst_case_tokens(body_json, hosted["max_output_tokens"])
            reservation = self.meter.reserve(worst, trial, call_id)
            if isinstance(reservation, str):
                self.halt(reservation + " " + call_id)
                return 409, _stopped(reservation), extra
            self.journal.append(
                {
                    "kind": "request",
                    "id": call_id,
                    "at": stamp(),
                    "trial": trial,
                    "agent": agent,
                    "call": call_no,
                    "attempt": attempt,
                    "request_sha256": sha(body_json),
                    "request_bytes": len(body_json.encode()),
                    "max_output_tokens": hosted["max_output_tokens"],
                    "dropped": dropped,
                    "tier": self.tier,
                    "cache": self.cache_options,
                }
            )
            t0 = time.monotonic()
            try:
                status, raw, headers, transport = self.send(body_json)
            except Exception as exc:  # any other failure of the attempt is a transport failure
                status, headers, transport = 0, {}, "transport"
                raw = canonical({"transport_error": type(exc).__name__}).encode()
            seconds = time.monotonic() - t0
            codes.append(str(status) if status else (transport or "transport"))
            extra["X-Adapter-Codes"] = ",".join(codes)
            extra["X-Adapter-Wait-429"], extra["X-Adapter-429"] = f"{waited:.3f}", str(n429)
            extra["X-Adapter-Attempts"] = str(attempt)
            parsed: dict[str, Any] | None = None
            usage: dict[str, Any] | None = None
            if status == 200:
                try:
                    parsed = json.loads(raw)
                    usage = parsed.get("usage") if parsed else None
                    if not isinstance(usage, dict) or type(usage.get("input_tokens")) is not int:
                        parsed = None
                except ValueError:
                    parsed = None
            reported = (parsed or {}).get("service_tier")
            tokens = reported_tokens(usage) if parsed is not None and usage else None
            capacity = status == 429 and not is_quota_error(raw)
            upper = 0 if capacity else (worst if tokens is None else tokens)
            details = (usage or {}).get("input_tokens_details") or {}
            limits = {k: v for k, v in headers.items() if k.startswith("x-ratelimit-")}
            self.meter.record(
                {
                    "cella": "A-terra-medium-" + self.tier,
                    "id": call_id,
                    "trial": trial,
                    "agente": agent,
                    "chiamata": call_no,
                    "tentativo": attempt,
                    "modello": self.model,
                    "sforzo": self.effort,
                    "tier_chiesto": self.tier,
                    "tier_riportato": reported,
                    "http": status,
                    "errore_trasporto": transport,
                    "token_ingresso": (usage or {}).get("input_tokens"),
                    "token_cache_letti": details.get("cached_tokens"),
                    "token_cache_scritti": details.get("cache_write_tokens"),
                    "token_uscita": (usage or {}).get("output_tokens"),
                    "token_ragionamento": ((usage or {}).get("output_tokens_details") or {}).get(
                        "reasoning_tokens"
                    ),
                    "stato_risposta": (parsed or {}).get("status"),
                    "secondi": round(seconds, 3),
                    "tokens": tokens,
                    "upper_tokens": upper,
                    "limiti": limits,
                },
                reservation,
            )
            self.journal.append(
                {
                    "kind": "response",
                    "id": call_id,
                    "at": stamp(),
                    "trial": trial,
                    "agent": agent,
                    "call": call_no,
                    "attempt": attempt,
                    "http_status": status,
                    "transport": transport,
                    "seconds": round(seconds, 3),
                    "headers": headers,
                    "response_sha256": sha(raw),
                    "response_bytes": len(raw),
                    "usage": usage,
                    "model_returned": (parsed or {}).get("model"),
                    "service_tier_reported": reported,
                    "status": (parsed or {}).get("status"),
                    "error": None if status == 200 else raw[:2000].decode("utf-8", "replace"),
                }
            )
            self.count("attempts")
            if parsed is not None:
                self.count("ok")
                if reported != self.tier:
                    self.flag(f"tier_mismatch {call_id} {reported}")
                returned = str(parsed.get("model"))
                if returned != self.model and not returned.startswith(self.model + "-"):
                    self.flag(f"model_mismatch {call_id} {returned}")
                extra.update(
                    {
                        "X-Adapter-Wait-429": f"{waited:.3f}",
                        "X-Adapter-429": str(n429),
                        "X-Adapter-Attempts": str(attempt),
                    }
                )
                return 200, parsed, extra
            if status == 200:
                self.halt("unreadable_200 " + call_id)
                return 409, _stopped("unreadable 200"), extra
            if capacity:
                n429 += 1
                self.count("429")
                if n429 > MAX_429 or waited >= MAX_429_WAIT:
                    self.count("429_exhausted")
                    extra.update(
                        {"X-Adapter-Wait-429": f"{waited:.3f}", "X-Adapter-429": str(n429)}
                    )
                    message = "too many 429 for one request (503)"
                    return 503, {"error": {"type": "adapter_429", "message": message}}, extra
                retry_after = duration_s(headers.get("retry-after"))
                reset = max(
                    duration_s(headers.get(k)) or 0.0
                    for k in ("x-ratelimit-reset-requests", "x-ratelimit-reset-tokens")
                )
                exhausted = (
                    headers.get("x-ratelimit-remaining-requests") == "0"
                    or headers.get("x-ratelimit-remaining-tokens") == "0"
                )
                pause = max(
                    retry_after or 0.0,
                    reset if exhausted else 0.0,
                    min(2.0 * 2 ** (n429 - 1), 60.0),
                )
                with self.clock:
                    self.pause_until = max(self.pause_until, time.monotonic() + pause)
                continue
            if status == 429:
                self.halt("quota " + call_id)
                return 409, _stopped("quota"), extra
            if status == 0 or status >= 500:
                failed += 1
                self.count(
                    "timeout" if transport == "timeout" else ("transport" if status == 0 else "5xx")
                )
                if failed >= MAX_FAILED:
                    message = f"http {status} {transport or ''} after {failed} attempts (502)"
                    return 502, {"error": {"type": "adapter_failure", "message": message}}, extra
                time.sleep(FAILED_WAIT if self.mode == "hosted" else 0.5)
                continue
            self.halt(f"http_{status} {call_id}")
            return 409, _stopped(f"http {status}"), extra

    def status(self) -> dict[str, Any]:
        """Return the state of the adapter (stop, flags, counts, tokens)."""
        return {
            "stop": self.stop,
            "flags": self.flags,
            "counts": dict(self.counts),
            "total_tokens": self.meter.used,
            "upper_tokens": self.meter.upper,
            "cap_tokens": self.meter.cap,
            "mode": self.mode,
            "tier": self.tier,
            "cache": self.cache_options,
            "adapter_sha256": self.code_sha,
        }


def make_handler(adapter: Adapter) -> type[BaseHTTPRequestHandler]:
    """Return the HTTP handler of the adapter."""

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args: object) -> None:
            return

        def reply(
            self, status: int, value: dict[str, Any], extra: dict[str, str] | None = None
        ) -> None:
            data = json.dumps(value, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            if self.path == "/__status":
                with adapter.meter.locked():
                    adapter.meter.refresh()
                self.reply(200, adapter.status())
            elif self.path == "/health":
                self.reply(200, {"status": "ok"})
            else:
                self.reply(404, {"error": {"message": "not found"}})

        def do_POST(self) -> None:
            try:
                n = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(n) or b"{}")
                if self.path == "/v1/responses":
                    status, value, extra = adapter.call(
                        body,
                        self.headers.get("X-Run-Trial") or "no-trial",
                        self.headers.get("X-Run-Agent") or "?",
                        self.headers.get("X-Run-Call") or "?",
                    )
                    self.reply(status, value, extra)
                else:
                    self.reply(404, {"error": {"message": "not found"}})
            except Exception as exc:  # any failure of the handler stops the adapter
                adapter.halt("adapter exception " + type(exc).__name__)
                self.reply(409, _stopped("exception"))

    return Handler


def main() -> None:
    """Start the adapter on a loopback port and serve until SIGTERM."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mode", choices=("hosted", "fake"), required=True)
    parser.add_argument("--endpoint", default=OPENAI_ENDPOINT)
    parser.add_argument("--config", default=str(HERE / "config.json"))
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--ledger", required=True)
    parser.add_argument("--journal", required=True)
    cap = parser.add_mutually_exclusive_group(required=True)
    cap.add_argument(
        "--cap-file", help="file whose first number is the cap in tokens, read at every reservation"
    )
    cap.add_argument("--cap-tokens", type=int, help="the cap in tokens")
    parser.add_argument(
        "--max-attempts-total",
        type=int,
        default=0,
        help="test: stop after this many attempts in all",
    )
    args = parser.parse_args()
    Path(args.journal).parent.mkdir(parents=True, exist_ok=True)
    adapter = Adapter(args)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(adapter))
    server.daemon_threads = True
    signal.signal(signal.SIGTERM, lambda *_: threading.Thread(target=server.shutdown).start())
    adapter.journal.append(
        {
            "kind": "start",
            "at": stamp(),
            "mode": args.mode,
            "model": adapter.model,
            "effort": adapter.effort,
            "tier": adapter.tier,
            "cache": adapter.cache_options,
            "adapter_sha256": adapter.code_sha,
            "pid": os.getpid(),
            "cap_file": args.cap_file,
            "cap_tokens": args.cap_tokens,
        }
    )
    print(json.dumps({"listening": args.port, "mode": args.mode, "tier": adapter.tier}), flush=True)
    server.serve_forever()
    adapter.journal.append(
        {"kind": "end", "at": stamp(), "counts": adapter.counts, "stop": adapter.stop}
    )


if __name__ == "__main__":
    main()

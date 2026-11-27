"""Loopback adapter between the unchanged E035 runner and one hosted model.

The runner's ``LocalBackend`` accepts only an unkeyed loopback endpoint that
speaks the llama.cpp routes ``GET /props``, ``POST /apply-template``,
``POST /tokenize`` and ``POST /v1/chat/completions``. The runner is not
modified: this adapter serves those four routes and forwards each generation
to the provider's Chat Completions endpoint with the API key taken from the
``OPENAI_API_KEY`` environment variable of its own process, which only this
process receives. The key is never written: error bodies and headers that
contain it are redacted before they are recorded.

Order of one call, as the runner issues it:

- ``/apply-template``: the messages are rendered as a deterministic text (the
  canonical JSON of the messages);
- ``/tokenize``: the adapter sends the hosted request now and answers with a
  list of placeholder token ids whose length is the provider's
  ``usage.prompt_tokens``, so the runner's preflight records the provider's
  own count; the response is kept for the next route;
- ``/v1/chat/completions``: the runner's body is checked against the hosted
  request already sent (same messages, same schema in the same member order,
  the frozen sampling fields), and the kept response is returned inside an
  envelope whose ``model`` is the frozen alias that the runner requires; the
  provider's response is embedded verbatim, with the SHA-256 of its bytes.

The hosted request keeps the messages byte for byte and the recorded schema as
a strict ``json_schema`` in its member order, with ``max_completion_tokens``
4096 (reasoning tokens count against it), the requested reasoning effort and
service tier, ``store`` false and ``prompt_cache_options.mode`` explicit with
no cache point; temperature, seed, top_k, top_p, cache_prompt and
chat_template_kwargs are removed. A token ledger shared under a file lock
records a worst-case reservation before every attempt (half a token per byte of
the request plus the output cap) and one line with the reported tokens after
it (input plus output, reasoning counted once inside the output), and refuses an
attempt that would pass the token cap (``--cap-tokens``) or the token cap of the
current run (``--run-cap-tokens``). An attempt without reported usage weighs
its reservation, and a capacity 429 weighs nothing. Only a capacity 429 repeats
a call with backoff; an HTTP 5xx or a transport error repeats it at most twice
after 30 s. Any other stop (cap, exhausted quota, other 4xx, three failed
attempts, a runner body that differs from the hosted request) refuses every
later call without sending it. A tier or model that differs from the request is
flagged, not refused.

Mode ``standin``: no network and no key; a synthetic report quoting the held
facts and a synthetic usage, to rehearse a run.
"""

from __future__ import annotations

import argparse
import collections
import fcntl
import hashlib
import json
import os
import signal
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from http.client import HTTPMessage
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import TracebackType
from typing import IO, Any

FROZEN_ALIAS = "qwen3.6-35b-a3b-b10920-q4"
ENDPOINT = "https://api.openai.com/v1/chat/completions"
MAX_OUTPUT = 4096
PROMPT_CACHE_MODE = "explicit"
TEMPLATE = (
    "hosted-adapter-v1: the prompt is the canonical JSON of the messages (sorted keys, "
    "no spaces, UTF-8); the hosted model applies its own chat format, which is not exposed"
)
RUNNER_FIELDS: dict[str, Any] = {
    "model": FROZEN_ALIAS,
    "temperature": 0.7,
    "max_tokens": 512,
    "top_k": 40,
    "top_p": 0.95,
    "cache_prompt": True,
    "stream": False,
    "chat_template_kwargs": {"enable_thinking": False},
}
RUNNER_KEYS = set(RUNNER_FIELDS) | {"messages", "seed", "json_schema"}
ADAPTATIONS = [
    "model -> {model}",
    "seed, temperature, top_k, top_p, cache_prompt, stream, chat_template_kwargs removed",
    "max_tokens 512 -> max_completion_tokens 4096 (reasoning tokens count against it)",
    "reasoning_effort={effort}",
    "service_tier={tier}",
    "store=false",
    "prompt_cache_options.mode=explicit, no cache point",
    "json_schema (llama.cpp grammar) -> response_format json_schema strict, member order kept",
]
MAX_429 = 24
MAX_429_WAIT = 3000.0
MAX_FAILED = 3
FAILED_WAIT = 30.0
TIMEOUT = 900.0
RESPONSE_LIMIT = 4 * 1024 * 1024
KEPT_HEADERS = ("x-request-id", "openai-version", "openai-processing-ms", "retry-after", "date")
Json = dict[str, Any]


def canonical(value: object) -> str:
    """Canonical JSON: sorted keys, no spaces, UTF-8."""
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def wire(value: object) -> str:
    """JSON as sent: insertion order kept, because the schema's member order fixes the output."""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def sha(data: bytes | str) -> str:
    """SHA-256 of bytes or of the UTF-8 encoding of a string."""
    return hashlib.sha256(data.encode() if isinstance(data, str) else data).hexdigest()


def stamp() -> str:
    """UTC time with microseconds."""
    now = time.time()
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(now)) + f".{int((now % 1) * 1e6):06d}Z"


class _FileLock:
    """An exclusive ``flock`` on a lock file, as a context manager."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.stream: IO[str] | None = None

    def __enter__(self) -> _FileLock:
        self.stream = self.path.open("a")
        fcntl.flock(self.stream.fileno(), fcntl.LOCK_EX)
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        assert self.stream is not None
        fcntl.flock(self.stream.fileno(), fcntl.LOCK_UN)
        self.stream.close()


def worst_case_tokens(body_json: str, max_output: int) -> int:
    """Upper bound of one attempt: half a token per byte of the request plus the output cap."""
    return (len(body_json.encode()) + 1) // 2 + max_output


def reported_tokens(usage: Json) -> int:
    """Tokens of one response: input plus output, reasoning counted once inside the output."""
    return int(usage["prompt_tokens"]) + int(usage["completion_tokens"])


class TokenMeter:
    """Shared token ledger: a reservation before every attempt, a line of tokens after it.

    A closed attempt weighs its ``upper_tokens`` (the reported tokens, or the reservation when
    no usage was reported); an open reservation weighs its worst case. An attempt is refused
    when the closed weights, the open reservations and its own worst case would pass the cap.
    """

    def __init__(self, path: Path, cap: int) -> None:
        self.path, self.cap = path, cap
        self.lock_path = path.with_suffix(".lock")
        self.offset, self.seq = 0, 0
        self.used, self.closed_upper = 0, 0
        self.open: dict[int, int] = {}
        with _FileLock(self.lock_path):
            self._refresh()

    def _refresh(self) -> None:
        """Read the lines appended since the last read; the caller holds the lock."""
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
            if row.get("kind") == "reservation":
                self.open[row["seq"]] = row["worst_case_tokens"]
            elif row.get("kind") == "call":
                self.used += row["tokens"] or 0
                self.closed_upper += row["upper_tokens"]
                self.open.pop(row.get("reservation"), None)

    @property
    def upper(self) -> int:
        """Closed weights plus the open reservations, in tokens."""
        return self.closed_upper + sum(self.open.values())

    def _append(self, line: Json) -> None:
        with self.path.open("ab") as stream:
            stream.write((canonical(line) + "\n").encode())
            stream.flush()
            os.fsync(stream.fileno())
        self.offset = self.path.stat().st_size

    def reserve(self, worst: int, cell: str, call_id: str) -> int | None:
        """Write a reservation unless the ledger's weight plus ``worst`` would pass the cap."""
        with _FileLock(self.lock_path):
            self._refresh()
            if self.upper + worst > self.cap:
                return None
            self.seq += 1
            seq = self.seq
            self._append(
                {
                    "seq": seq,
                    "written": stamp(),
                    "kind": "reservation",
                    "cell": cell,
                    "id": call_id,
                    "worst_case_tokens": worst,
                    "upper_before_tokens": self.upper,
                }
            )
            self.open[seq] = worst
            return seq

    def record(self, row: Json, reservation: int) -> None:
        """Close a reservation with the line of its attempt (``tokens`` and ``upper_tokens``)."""
        with _FileLock(self.lock_path):
            self._refresh()
            self.seq += 1
            self.used += row["tokens"] or 0
            self.closed_upper += row["upper_tokens"]
            self.open.pop(reservation, None)
            self._append(
                {
                    "seq": self.seq,
                    "written": stamp(),
                    "kind": "call",
                    "reservation": reservation,
                    **row,
                    "tokens_cumulative": self.used,
                    "upper_tokens_cumulative": self.upper,
                }
            )


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: IO[bytes],
        code: int,
        msg: str,
        headers: HTTPMessage,
        newurl: str,
    ) -> urllib.request.Request | None:
        return None


def http_once(
    url: str, body: bytes | None, api_key: str | None, timeout: float = TIMEOUT
) -> tuple[int, bytes, dict[str, str]]:
    """One HTTP request without redirects; returns status, body and a few headers."""
    headers = {} if body is None else {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = "Bearer " + api_key
    request = urllib.request.Request(url, data=body, headers=headers)
    opener = urllib.request.build_opener(_NoRedirect())
    try:
        response = opener.open(request, timeout=timeout)
    except urllib.error.HTTPError as error:
        response = error
    with response:
        raw = response.read(RESPONSE_LIMIT + 1)
        if len(raw) > RESPONSE_LIMIT:
            raise ValueError("response exceeds the 4 MiB safety limit")
        kept = {key: response.headers[key] for key in KEPT_HEADERS if key in response.headers}
        return int(response.code), raw, kept


def redact(
    status: int, raw: bytes, headers: dict[str, str], key: str
) -> tuple[int, bytes, dict[str, Any]]:
    """Remove the key from a response before anything is recorded."""
    wire_sha = sha(raw)
    found = key.encode() in raw or any(key in value for value in headers.values())
    cleaned: dict[str, Any] = {
        name: value.replace(key, "[REDACTED]") for name, value in headers.items()
    }
    cleaned["_wire_sha256"] = wire_sha
    cleaned["_credential_redacted"] = found
    return status, raw.replace(key.encode(), b"[REDACTED]"), cleaned


def is_quota_error(raw: bytes) -> bool:
    """Whether a 429 body reports an exhausted quota rather than a lack of capacity."""
    try:
        error = json.loads(raw).get("error") or {}
    except (ValueError, AttributeError):
        return False
    return any("quota" in str(error.get(key)).lower() for key in ("code", "type"))


def backoff(repeats: int, retry_after: str | None) -> float:
    """Exponential wait from 15 s up to 300 s, or ``retry-after`` when it is longer."""
    wait = min(15.0 * 2.0 ** (repeats - 1), 300.0)
    try:
        return max(wait, float(retry_after)) if retry_after else wait
    except ValueError:
        return wait


class Journal:
    """Append-only hash chain of the adapter's events (previous, event, sha256)."""

    def __init__(self, path: Path) -> None:
        self.path, self.head = path, "0" * 64
        self.events: list[Json] = []
        self.lock = threading.Lock()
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
                self.events.append(record["event"])
        unanswered: collections.Counter[str] = collections.Counter()
        for event in self.events:
            if event["kind"] == "request":
                unanswered[event["id"]] += 1
            elif event["kind"] == "response":
                unanswered[event["id"]] -= 1
        if any(unanswered.values()):
            raise SystemExit("adapter journal has an unanswered request: inspect before restarting")
        self.next_call = 1 + len({e["id"] for e in self.events if e["kind"] == "request"})

    def append(self, event: Json) -> None:
        """Append one event and extend the chain."""
        with self.lock:
            value: Json = {"previous": self.head, "event": event}
            record: Json = {**value, "sha256": sha(canonical(value))}
            with self.path.open("ab") as stream:
                stream.write((canonical(record) + "\n").encode())
                stream.flush()
                os.fsync(stream.fileno())
            self.events.append(event)
            self.head = record["sha256"]

    def new_id(self) -> str:
        """A new call id."""
        with self.lock:
            call_id = f"c{self.next_call:06d}"
            self.next_call += 1
            return call_id


def standin_report(messages: list[Json]) -> str:
    """A synthetic report that quotes the held facts and answers ``unknown``."""
    view = json.loads(messages[1]["content"])
    held = view.get("held_facts") or []
    report = {
        "answer": "unknown",
        "facts": [{"id": f["id"], "sentence": f["sentence"], "source": "held"} for f in held],
        "explanation": (
            "Stand-in report: only the held facts are quoted; no hosted model was called."
        ),
        "cited": [],
    }
    return json.dumps(report, indent=2)


def hosted_body(messages: list[Json], schema: Json, model: str, effort: str, tier: str) -> Json:
    """The request sent to the provider for one runner call."""
    return {
        "model": model,
        "messages": messages,
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "report", "strict": True, "schema": schema},
        },
        "max_completion_tokens": MAX_OUTPUT,
        "reasoning_effort": effort,
        "store": False,
        "service_tier": tier,
        "prompt_cache_options": {"mode": PROMPT_CACHE_MODE},
    }


def runner_problems(body: Json, schema_wire: str, sent_messages: list[Json]) -> list[str]:
    """Differences between the runner's body and the hosted request already sent."""
    problems = []
    if set(body) != RUNNER_KEYS:
        problems.append("runner body keys " + ",".join(sorted(set(body) ^ RUNNER_KEYS)))
    for key, value in RUNNER_FIELDS.items():
        if body.get(key) != value:
            problems.append("runner field " + key)
    if wire(body.get("json_schema")) != schema_wire:
        problems.append("schema differs from the hosted request")
    if not isinstance(body.get("seed"), int):
        problems.append("seed")
    if sent_messages != body.get("messages"):
        problems.append("messages differ from the hosted request")
    return problems


class Adapter:
    """State of one adapter process: the model, the ledger, the journal and the kept responses."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.mode, self.model, self.effort, self.tier = (
            args.mode,
            args.model,
            args.effort,
            args.tier,
        )
        self.cell = f"{args.model}-{args.effort}-{args.tier}"
        self.meter = TokenMeter(args.ledger, int(args.cap_tokens))
        self.meter_lock = threading.Lock()
        self.run_cap = int(args.run_cap_tokens)
        self.run_upper, self.run_open = 0, 0
        self.journal = Journal(args.journal)
        self.pending: dict[str, collections.deque[Json]] = collections.defaultdict(
            collections.deque
        )
        self.pending_lock = threading.Lock()
        self.trial = "unset"
        self.stop: str | None = None
        self.flags: list[str] = []
        self.counts: collections.Counter[str] = collections.Counter()
        self.key = os.environ.get("OPENAI_API_KEY") if self.mode == "hosted" else None
        if args.receipt_only:
            if self.mode != "hosted" or self.key:
                raise SystemExit("--receipt-only is for a hosted unit started without a key")
            self.stop = "receipt-only session: no call is sent"
        elif self.mode == "hosted" and not self.key:
            raise SystemExit("OPENAI_API_KEY must be set in the environment of the adapter process")
        if self.mode == "standin" and os.environ.get("OPENAI_API_KEY"):
            raise SystemExit("the stand-in must not receive a key")
        self.code_sha = sha(Path(__file__).read_bytes())

    def props(self) -> Json:
        """The ``/props`` answer: the identity that the deployment receipt records."""
        settings = {
            "n_ctx": self.args.context,
            "hosted_model": self.model,
            "reasoning_effort": self.effort,
            "service_tier": self.tier,
            "max_completion_tokens": MAX_OUTPUT,
            "mode": self.mode,
            "endpoint": ENDPOINT if self.mode == "hosted" else "none (stand-in)",
            "prompt_cache_options": {"mode": PROMPT_CACHE_MODE},
            "store": False,
            "response_format": "json_schema strict, recorded member order",
        }
        return {
            "model_alias": FROZEN_ALIAS,
            "build_info": (
                f"hosted-adapter-v1 {self.mode} {self.model} effort={self.effort} "
                f"tier={self.tier} adapter_sha256={self.code_sha}"
            ),
            "total_slots": self.args.slots,
            "chat_template": TEMPLATE,
            "default_generation_settings": settings,
        }

    def adaptations(self) -> list[str]:
        """The changes from the runner's body to the hosted request, as recorded."""
        return [a.format(model=self.model, effort=self.effort, tier=self.tier) for a in ADAPTATIONS]

    def send(self, body_json: str) -> tuple[int, bytes, dict[str, Any]]:
        """Send one hosted request, or build a synthetic response in stand-in mode."""
        if self.mode == "standin":
            body = json.loads(body_json)
            text = standin_report(body["messages"])
            chars = sum(len(m["content"]) for m in body["messages"])
            usage: Json = {
                "prompt_tokens": round(0.2314 * chars + 230),
                "completion_tokens": len(text) // 4,
                "prompt_tokens_details": {"cached_tokens": 0},
                "completion_tokens_details": {"reasoning_tokens": 0},
            }
            usage["total_tokens"] = usage["prompt_tokens"] + usage["completion_tokens"]
            raw = {
                "id": "standin",
                "object": "chat.completion",
                "model": self.model + "-standin",
                "service_tier": self.tier,
                "system_fingerprint": None,
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": text, "refusal": None},
                    }
                ],
                "usage": usage,
            }
            return 200, wire(raw).encode(), {"x-request-id": "standin"}
        assert self.key is not None
        return redact(*http_once(ENDPOINT, body_json.encode(), self.key), self.key)

    def call(self, messages: list[Json], schema: Json, prompt_sha: str) -> Json:
        """Send one hosted request with the retry rules and the token caps; return the outcome."""
        body = hosted_body(messages, schema, self.model, self.effort, self.tier)
        body_json = wire(body)
        worst = worst_case_tokens(body_json, MAX_OUTPUT)
        call_id = self.journal.new_id()
        attempt, waited, failed = 0, 0.0, 0
        while True:
            if self.stop:
                return {"ok": False, "reason": "stopped: " + self.stop}
            attempt += 1
            with self.meter_lock:
                over_run = self.run_upper + self.run_open + worst > self.run_cap
                reservation = None if over_run else self.meter.reserve(worst, self.cell, call_id)
                if reservation is not None:
                    self.run_open += worst
            if over_run:
                self.halt("run_cap " + self.trial)
                return {"ok": False, "reason": "run cap"}
            if reservation is None:
                self.halt("cap")
                return {"ok": False, "reason": "cap"}
            self.journal.append(
                {
                    "kind": "request",
                    "id": call_id,
                    "at": stamp(),
                    "trial": self.trial,
                    "attempt": attempt,
                    "prompt_sha256": prompt_sha,
                    "request_sha256": sha(body_json),
                    "request_json": body_json,
                    "adaptations": self.adaptations(),
                }
            )
            start = time.monotonic()
            try:
                status, raw, headers = self.send(body_json)
            except Exception as error:  # transport errors are kept as status 0
                status, raw, headers = (
                    0,
                    canonical({"transport_error": type(error).__name__}).encode(),
                    {},
                )
            seconds = time.monotonic() - start
            wire_sha = headers.pop("_wire_sha256", sha(raw))
            redacted = headers.pop("_credential_redacted", False)
            text = raw.decode("utf-8", errors="replace")
            parsed: Json | None = None
            usage: Json | None = None
            reported = returned = finish = None
            if status == 200:
                try:
                    parsed = json.loads(raw)
                    assert parsed is not None
                    usage = parsed.get("usage")
                    reported, returned = parsed.get("service_tier"), parsed.get("model")
                    finish = parsed["choices"][0].get("finish_reason")
                except (
                    ValueError,
                    KeyError,
                    IndexError,
                    TypeError,
                    AttributeError,
                    AssertionError,
                ):
                    parsed = None
            self.journal.append(
                {
                    "kind": "response",
                    "id": call_id,
                    "at": stamp(),
                    "trial": self.trial,
                    "attempt": attempt,
                    "request_sha256": sha(body_json),
                    "http_status": status,
                    "seconds": seconds,
                    "headers": headers,
                    "response_json": text,
                    "stored_response_sha256": sha(text),
                    "wire_response_sha256": wire_sha,
                    "credential_redacted": redacted,
                    "model_returned": returned,
                    "service_tier_reported": reported,
                    "finish_reason": finish,
                    "usage": usage,
                }
            )
            tokens = reported_tokens(usage) if status == 200 and usage else None
            capacity = status == 429 and not is_quota_error(raw)
            details = (usage or {}).get("prompt_tokens_details") or {}
            upper_row = 0 if capacity else (worst if tokens is None else tokens)
            with self.meter_lock:
                self.run_open -= worst
                self.run_upper += upper_row
                self.meter.record(
                    {
                        "label": self.args.label,
                        "cell": self.cell,
                        "id": call_id,
                        "trial": self.trial,
                        "attempt": attempt,
                        "model": self.model,
                        "effort": self.effort,
                        "tier_requested": self.tier,
                        "tier_reported": reported,
                        "http": status,
                        "input_tokens": (usage or {}).get("prompt_tokens"),
                        "cached_tokens": details.get("cached_tokens"),
                        "cache_write_tokens": details.get("cache_write_tokens"),
                        "output_tokens": (usage or {}).get("completion_tokens"),
                        "reasoning_tokens": (
                            (usage or {}).get("completion_tokens_details") or {}
                        ).get("reasoning_tokens"),
                        "seconds": round(seconds, 3),
                        "x_request_id": headers.get("x-request-id"),
                        "tokens": tokens,
                        "upper_tokens": upper_row,
                    },
                    reservation,
                )
            self.counts["attempts"] += 1
            if status == 200 and parsed is not None and usage:
                self.counts["ok"] += 1
                if reported != self.tier:
                    self.flag("tier_mismatch " + call_id + " " + str(reported))
                if returned != self.model and not str(returned).startswith(self.model + "-"):
                    self.flag("model_mismatch " + call_id + " " + str(returned))
                if details.get("cached_tokens") or details.get("cache_write_tokens"):
                    self.counts["cache_not_silent"] += 1
                return {
                    "ok": True,
                    "call_id": call_id,
                    "parsed": parsed,
                    "text": text,
                    "wire_sha256": wire_sha,
                    "usage": usage,
                    "attempts": attempt,
                    "body_json": body_json,
                }
            if status == 200:
                self.halt("unreadable_200 " + call_id)
                return {"ok": False, "reason": "unreadable 200"}
            if capacity:
                self.counts["429"] += 1
                if attempt >= MAX_429 or waited >= MAX_429_WAIT:
                    self.halt("too_many_429 " + call_id)
                    return {"ok": False, "reason": "too many 429"}
                pause = backoff(attempt, headers.get("retry-after"))
                waited += pause
                time.sleep(pause)
                continue
            if status == 429:
                self.halt("quota " + call_id)
                return {"ok": False, "reason": "quota"}
            if status == 0 or status >= 500:
                failed += 1
                self.counts["failed_attempts"] += 1
                if failed >= MAX_FAILED:
                    self.halt(f"failed_{status} " + call_id)
                    return {"ok": False, "reason": f"http {status} after {failed} attempts"}
                time.sleep(FAILED_WAIT)
                continue
            self.halt(f"http_{status} " + call_id)
            return {"ok": False, "reason": f"http {status}"}

    def halt(self, reason: str) -> None:
        """Refuse every later call and leave a ``STOP`` file next to the journal."""
        if not self.stop:
            self.stop = reason
            self.journal.append(
                {"kind": "stop", "at": stamp(), "trial": self.trial, "reason": reason}
            )
            (self.args.journal.parent / "STOP").write_text(reason + "\n")

    def flag(self, reason: str) -> None:
        """Record a mismatch without refusing calls; the driver stops at the run boundary."""
        self.flags.append(reason)
        self.journal.append({"kind": "flag", "at": stamp(), "trial": self.trial, "reason": reason})
        with (self.args.journal.parent / "FLAG").open("a") as stream:
            stream.write(reason + "\n")

    def tokenize(self, prompt: str) -> tuple[int, Json]:
        """``/tokenize``: send the hosted request and answer with the provider's token count."""
        messages = json.loads(prompt)
        if canonical(messages) != prompt or [m.get("role") for m in messages] != ["system", "user"]:
            return 400, {"error": "prompt is not a rendering of this adapter"}
        schema = json.loads(messages[1]["content"])["response_schema"]
        prompt_sha = sha(prompt)
        outcome = self.call(messages, schema, prompt_sha)
        if not outcome["ok"]:
            self.counts["refused_or_failed"] += 1
            return 503, {"error": outcome["reason"]}
        outcome["schema_wire"] = wire(schema)
        with self.pending_lock:
            self.pending[prompt_sha].append(outcome)
        return 200, {"tokens": [0] * int(outcome["usage"]["prompt_tokens"])}

    def complete(self, body: Json) -> tuple[int, Json]:
        """``/v1/chat/completions``: check the runner's body and return the kept response."""
        prompt = canonical(body.get("messages"))
        prompt_sha = sha(prompt)
        with self.pending_lock:
            queue = self.pending.get(prompt_sha)
            outcome = queue.popleft() if queue else None
        if outcome is None:
            self.halt("completion_without_hosted_call")
            return 409, {"error": "no hosted response kept for these messages"}
        sent = json.loads(outcome["body_json"])
        problems = runner_problems(body, outcome["schema_wire"], sent["messages"])
        self.journal.append(
            {
                "kind": "served",
                "id": outcome["call_id"],
                "at": stamp(),
                "trial": self.trial,
                "prompt_sha256": prompt_sha,
                "runner_seed": body.get("seed"),
                "runner_body_sha256": sha(canonical(body)),
                "problems": problems,
            }
        )
        if problems:
            self.halt("runner body differs: " + "; ".join(problems))
            return 409, {"error": "; ".join(problems)}
        parsed = outcome["parsed"]
        envelope = {
            "object": "chat.completion",
            "model": FROZEN_ALIAS,
            "choices": parsed["choices"],
            "usage": parsed["usage"],
            "adapter": {
                "version": "hosted-adapter-v1",
                "adapter_sha256": self.code_sha,
                "mode": self.mode,
                "call_id": outcome["call_id"],
                "attempts": outcome["attempts"],
                "hosted_model_requested": self.model,
                "model_returned": parsed.get("model"),
                "reasoning_effort": self.effort,
                "service_tier_requested": self.tier,
                "service_tier_reported": parsed.get("service_tier"),
                "system_fingerprint": parsed.get("system_fingerprint"),
                "provider_wire_sha256": outcome["wire_sha256"],
                "hosted_request_sha256": sha(outcome["body_json"]),
                "note": "model is the frozen alias the runner checks; the hosted model is "
                "hosted_model_requested and model_returned",
            },
            "provider_response": parsed,
        }
        self.counts["served"] += 1
        return 200, envelope

    def set_trial(self, trial: str) -> None:
        """Start the token counter of a new run."""
        with self.meter_lock:
            self.trial = trial
            self.run_upper, self.run_open = 0, 0
        self.journal.append({"kind": "trial", "at": stamp(), "trial": trial})

    def status(self) -> Json:
        """The ``/__status`` answer."""
        return {
            "stop": self.stop,
            "flags": self.flags,
            "counts": dict(self.counts),
            "trial": self.trial,
            "pending": sum(len(q) for q in self.pending.values()),
            "used_tokens": self.meter.used,
            "upper_tokens": self.meter.upper,
            "cap_tokens": self.meter.cap,
            "mode": self.mode,
            "run_upper_tokens": self.run_upper + self.run_open,
            "run_cap_tokens": self.run_cap,
            "model": self.model,
        }


def make_handler(adapter: Adapter) -> type[BaseHTTPRequestHandler]:
    """The HTTP handler class serving the adapter's routes."""

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: object) -> None:
            return

        def reply(self, status: int, value: Json) -> None:
            data = wire(value).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def body(self) -> Json:
            length = int(self.headers.get("Content-Length") or 0)
            value: Json = json.loads(self.rfile.read(length) or b"{}")
            return value

        def do_GET(self) -> None:
            routes: dict[str, Callable[[], Json]] = {
                "/props": adapter.props,
                "/health": lambda: {"status": "ok"},
                "/__status": adapter.status,
            }
            route = routes.get(self.path)
            self.reply(200, route()) if route else self.reply(404, {"error": "not found"})

        def do_POST(self) -> None:
            try:
                value = self.body()
                if self.path == "/apply-template":
                    if value.get("chat_template_kwargs") != {"enable_thinking": False}:
                        adapter.halt("unexpected chat_template_kwargs")
                        self.reply(400, {"error": "unexpected chat_template_kwargs"})
                        return
                    self.reply(200, {"prompt": canonical(value["messages"])})
                elif self.path == "/tokenize":
                    if (
                        value.get("add_special") is not True
                        or value.get("parse_special") is not True
                    ):
                        self.reply(400, {"error": "unexpected tokenize flags"})
                        return
                    self.reply(*adapter.tokenize(value["content"]))
                elif self.path == "/v1/chat/completions":
                    self.reply(*adapter.complete(value))
                elif self.path == "/__trial":
                    adapter.set_trial(str(value["trial"]))
                    self.reply(200, {"trial": adapter.trial})
                else:
                    self.reply(404, {"error": "not found"})
            except Exception as error:  # a handler never dies silently
                adapter.halt("adapter exception " + type(error).__name__)
                self.reply(500, {"error": type(error).__name__})

    return Handler


def main() -> None:
    """Parse the command line, check the sealed sheet, and serve."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--mode", choices=("standin", "hosted"), required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--effort", required=True)
    parser.add_argument("--tier", choices=("default", "flex"), required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--ledger", type=Path, required=True, help="shared token ledger")
    parser.add_argument("--journal", type=Path, required=True)
    parser.add_argument(
        "--cap-tokens", type=int, required=True, help="token cap of the shared ledger"
    )
    parser.add_argument("--run-cap-tokens", type=int, required=True, help="token cap of one run")
    parser.add_argument("--label", default="e035", help="value of the ledger field `label`")
    parser.add_argument("--context", type=int, default=16384)
    parser.add_argument("--slots", type=int, default=8)
    parser.add_argument(
        "--sealed-sheet",
        type=Path,
        help="rule sheet fixed before the data; required in hosted mode",
    )
    parser.add_argument(
        "--receipt-only",
        action="store_true",
        help="serve /props of a hosted unit without a key and refuse every call",
    )
    args = parser.parse_args()
    if args.mode == "hosted" and not args.receipt_only:
        if not args.sealed_sheet:
            raise SystemExit("hosted mode requires the sealed rule sheet")
        recorded = args.sealed_sheet.with_suffix(".sha256").read_text().split()[0]
        if sha(args.sealed_sheet.read_bytes()) != recorded:
            raise SystemExit("the sealed sheet differs from its recorded sha256")
    args.journal.parent.mkdir(parents=True, exist_ok=True)
    adapter = Adapter(args)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(adapter))
    server.daemon_threads = True
    signal.signal(signal.SIGTERM, lambda *_: threading.Thread(target=server.shutdown).start())
    adapter.journal.append(
        {
            "kind": "start",
            "at": stamp(),
            "mode": args.mode,
            "model": args.model,
            "effort": args.effort,
            "tier": args.tier,
            "cap_tokens": args.cap_tokens,
            "run_cap_tokens": args.run_cap_tokens,
            "label": args.label,
            "adapter_sha256": adapter.code_sha,
            "pid": os.getpid(),
        }
    )
    print(json.dumps({"listening": args.port, "mode": args.mode, "model": args.model}), flush=True)
    server.serve_forever()
    adapter.journal.append(
        {"kind": "end", "at": stamp(), "counts": dict(adapter.counts), "stop": adapter.stop}
    )


if __name__ == "__main__":
    main()

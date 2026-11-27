r"""Serial replay of a frozen plan of calls on the OpenAI API; only a 429 repeats a call.

Every attempt is written to a hash-chained journal (``events.jsonl``) before
it is sent. A token ledger, shared by every plan, reserves the worst case of
each attempt before it is sent and closes the reservation with the tokens
reported after it returns; the run stops before an attempt whose worst case,
added to the closed attempts and the open reservations, would pass the token
cap. A dry run, the default, prints the first adapted request and sends
nothing. The API key is read from the ``OPENAI_API_KEY`` environment variable
only, and is removed from any response before it is stored. Usage::

    uv run python experiments/e025-three-role-position/stronger_models/replay.py \
        --plan PLANS/gpt-6-luna-medium-flex.json --requests REQUESTS.jsonl \
        --output RUNS/gpt-6-luna-medium-flex --ledger TOKENS.jsonl --cap-tokens CAP --execute
"""

from __future__ import annotations

import argparse
import fcntl
import http.client
import json
import os
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from email.message import Message
from pathlib import Path
from typing import IO, Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (
    SCHEMA_PATH,
    canonical,
    digest,
    file_sha,
    keep_json,
    load_requests,
    make_request,
    schema_errors,
    score,
    timestamp,
)

REPEATABLE = 429
MAX_429_PER_ID = 24
TIMEOUT_SECONDS = 900
ENDPOINT = "https://api.openai.com/v1/chat/completions"
EXIT = {
    None: 0,
    "http_error": 2,
    "tier_mismatch": 3,
    "model_mismatch": 3,
    "cap": 4,
    "quota": 5,
    "too_many_429": 6,
}
Response = tuple[int, bytes, dict[str, Any]]


class Ledger:
    """Append-only hash chain of request and response events, locked by the caller."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.events: list[dict[str, Any]] = []
        self.head = "0" * 64
        if path.exists():
            raw = path.read_bytes()
            if raw and not raw.endswith(b"\n"):
                raise ValueError("torn journal: preserve it; no automatic repair or retry")
            for line in raw.splitlines():
                record = json.loads(line)
                event = record["event"]
                expected = digest(canonical({"previous": self.head, "event": event}))
                if record["previous"] != self.head or record["sha256"] != expected:
                    raise ValueError("journal hash chain mismatch")
                self.head = record["sha256"]
                self.events.append(event)
        pending: set[str] = set()
        last_status: dict[str, int] = {}
        for event in self.events:
            call = event["id"]
            if event["kind"] == "request":
                if digest(event["request_json"]) != event["request_sha256"]:
                    raise ValueError("modified request")
                if call in pending or last_status.get(call, REPEATABLE) != REPEATABLE:
                    raise ValueError("an ID may repeat only after a 429")
                pending.add(call)
            elif event["kind"] == "response":
                if call not in pending:
                    raise ValueError("unpaired or duplicate response")
                if digest(event["response_json"]) != event["stored_response_sha256"]:
                    raise ValueError("modified response")
                pending.discard(call)
                last_status[call] = event["http_status"]
            else:
                raise ValueError("unknown event")
        self.pending = pending
        self.last_status = last_status

    def append(self, event: dict[str, Any]) -> None:
        """Append one event and force it to disk."""
        value = {"previous": self.head, "event": event}
        record = {**value, "sha256": digest(canonical(value))}
        with self.path.open("ab") as stream:
            stream.write((canonical(record) + "\n").encode())
            stream.flush()
            os.fsync(stream.fileno())
        self.events.append(event)
        self.head = record["sha256"]


def token_bound(body_json: str, max_output: int) -> int:
    """Bound the tokens of one call, input and output, before it is sent.

    Half a token per byte of the request is well above the measured 0.23
    tokens per character; the output, reasoning included, is bounded by the
    maximum output tokens of the request.
    """
    return (len(body_json.encode()) + 1) // 2 + max_output


class TokenMeter:
    """Token ledger: a reservation before each attempt and a closing line after it.

    The ledger is read back at start, so that one cap holds across runs and
    plans. ``upper`` is the sum of the closed attempts and of the open
    reservations; a reservation that was never closed, left by a run that
    stopped during an attempt, keeps counting its worst case.
    """

    def __init__(self, path: Path, cap: int) -> None:
        self.path, self.cap = path, cap
        self.tokens, self.upper, self.seq = 0, 0, 0
        self.open: dict[int, int] = {}
        if path.exists():
            for line in path.read_text().splitlines():
                row = json.loads(line)
                self.seq = max(self.seq, row["seq"])
                if row["kind"] == "reservation":
                    self.open[row["seq"]] = row["upper_tokens"]
                    self.upper += row["upper_tokens"]
                elif row["kind"] == "call":
                    if row["reservation"] not in self.open:
                        raise ValueError("token ledger closes an attempt it never reserved")
                    self.upper += row["upper_tokens"] - self.open.pop(row["reservation"])
                    self.tokens += row["tokens"] or 0
                else:
                    raise ValueError("unknown token ledger line")

    def would_pass_cap(self, worst: int) -> bool:
        """Tell whether the worst case of the next attempt would pass the cap."""
        return self.upper + worst > self.cap

    def reserve(self, row: dict[str, Any], worst: int) -> int:
        """Reserve the worst case of one attempt and return the number of the reservation."""
        self.write({"kind": "reservation", **row, "upper_tokens": worst})
        self.open[self.seq] = worst
        self.upper += worst
        return self.seq

    def close(self, reservation: int, row: dict[str, Any]) -> None:
        """Replace a reservation by the tokens of the attempt, or by its bound if unknown."""
        self.upper += row["upper_tokens"] - self.open.pop(reservation)
        self.tokens += row["tokens"] or 0
        self.write(
            {
                "kind": "call",
                "reservation": reservation,
                **row,
                "tokens_cumulative": self.tokens,
                "upper_tokens_cumulative": self.upper,
            }
        )

    def write(self, fields: dict[str, Any]) -> None:
        """Append one numbered line to the ledger and force it to disk."""
        self.seq += 1
        line = {"seq": self.seq, "written_at": timestamp(), **fields}
        with self.path.open("ab") as stream:
            stream.write((canonical(line) + "\n").encode())
            stream.flush()
            os.fsync(stream.fileno())


class NoRedirect(urllib.request.HTTPRedirectHandler):
    """Refuse redirects, so that a credential is never forwarded to another host."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: IO[bytes],
        code: int,
        msg: str,
        headers: Message,
        newurl: str,
    ) -> None:
        """Return no new request."""
        return None


def http_once(
    url: str, body: bytes | None, api_key: str | None, timeout: float = TIMEOUT_SECONDS
) -> Response:
    """Send one request and return the status, the body and a few response headers."""
    headers = {} if body is None else {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = "Bearer " + api_key
    request = urllib.request.Request(url, data=body, headers=headers)
    opener = urllib.request.build_opener(NoRedirect())
    try:
        response = opener.open(request, timeout=timeout)
    except urllib.error.HTTPError as exc:
        response = exc
    with response:
        raw = response.read(4 * 1024 * 1024 + 1)
        if len(raw) > 4 * 1024 * 1024:
            raise ValueError("response exceeds 4 MiB safety limit")
        kept = ("x-request-id", "openai-version", "openai-processing-ms", "retry-after", "date")
        return (
            response.code,
            raw,
            {key: response.headers[key] for key in kept if key in response.headers},
        )


def decode_response(raw: bytes, http_status: int) -> dict[str, Any]:
    """Score a response and report its schema compliance, usage and identity."""
    if http_status != 200:
        invalid = {"status": "invalid", "rejection": None, "assessment": None}
        return {"score": {**invalid, "reason": "http_" + str(http_status)}, "schema_errors": []}
    try:
        obj = json.loads(raw)
        if len(obj["choices"]) != 1:
            raise ValueError("expected exactly one choice")
        choice = obj["choices"][0]
        msg = choice["message"]
        if not isinstance(choice, dict) or not isinstance(msg, dict):
            raise ValueError("invalid choice or message shape")
        text = msg.get("content")
        parsed = score(text, choice.get("finish_reason"), msg.get("refusal"))
        errors = []
        if isinstance(text, str):
            try:
                errors = schema_errors(json.loads(text), json.loads(SCHEMA_PATH.read_text()))
            except ValueError:
                errors = ["malformed_json"]
        # The semantic score is primary; schema compliance is reported apart.
        return {
            "score": parsed,
            "schema_errors": errors,
            "model_returned": obj.get("model"),
            "service_tier_reported": obj.get("service_tier"),
            "system_fingerprint": obj.get("system_fingerprint"),
            "usage": obj.get("usage"),
            "completion": {
                "text": text,
                "finish_reason": choice.get("finish_reason"),
                "refusal": bool(msg.get("refusal")),
            },
        }
    except (ValueError, TypeError, KeyError, IndexError):
        invalid = {"status": "invalid", "rejection": None, "assessment": None}
        return {"score": {**invalid, "reason": "invalid_response_envelope"}, "schema_errors": []}


def redact(status: int, raw: bytes, headers: dict[str, Any], key: str) -> Response:
    """Remove the key from a response before anything is stored."""
    wire = digest(raw)
    found = key.encode() in raw or any(key in value for value in headers.values())
    cleaned = {name: value.replace(key, "[REDACTED]") for name, value in headers.items()}
    marks = {"_wire_sha256": wire, "_credential_redacted": found}
    return status, raw.replace(key.encode(), b"[REDACTED]"), {**cleaned, **marks}


def is_quota_error(raw: bytes) -> bool:
    """Tell a 429 for an exhausted quota, which never repeats, from a capacity refusal."""
    try:
        error = json.loads(raw).get("error") or {}
    except (ValueError, AttributeError):
        return False
    return any("quota" in str(error.get(key)).lower() for key in ("code", "type"))


def call_config(plan: dict[str, Any], call: dict[str, Any]) -> dict[str, Any]:
    """Return the request configuration of one planned call."""
    return {
        "provider": "openai",
        "model": call["model"],
        "decoding": "provider-default",
        "max_output_tokens": plan["max_output_tokens"],
        "reasoning_effort": call["reasoning_effort"],
        "service_tier": call["service_tier"],
        "prompt_cache_mode": plan.get("prompt_cache_mode"),
    }


def backoff(repeats: int, retry_after: str | None) -> float:
    """Return the wait before repeating a call refused with a 429."""
    wait = min(15.0 * 2 ** (repeats - 1), 300.0)
    try:
        return max(wait, float(retry_after)) if retry_after else wait
    except ValueError:
        return wait


def collect(
    plan: dict[str, Any],
    rows: dict[str, dict[str, Any]],
    out: Path,
    send: Callable[[bytes], Response],
    meter: TokenMeter,
    *,
    identity_extra: dict[str, Any] | None = None,
    continue_after_errors: bool = False,
    max_new: int | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Send the planned calls not yet answered; a request is on disk before it is sent."""
    out.mkdir(parents=True, exist_ok=True)
    with (out / "run.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        identity = {
            "plan_sha256": digest(canonical(plan)),
            "plan_name": plan["name"],
            "phase": plan["phase"],
            "cap_tokens": meter.cap,
            "schema_sha256": file_sha(SCHEMA_PATH),
            "runner_sha256": file_sha(Path(__file__)),
            "library_sha256": file_sha(Path(__file__).with_name("common.py")),
            **(identity_extra or {}),
        }
        keep_json(out / "run.json", identity)
        ledger = Ledger(out / "events.jsonl")
        plan_ids = {c["call_id"] for c in plan["calls"]}
        if ledger.last_status.keys() - plan_ids or ledger.pending - plan_ids:
            raise ValueError("journal does not match the plan")
        done = {call for call, status in ledger.last_status.items() if status == 200}
        repeating = {call for call, status in ledger.last_status.items() if status == REPEATABLE}
        failed = set(ledger.last_status) - done - repeating
        if (ledger.pending or failed) and not continue_after_errors:
            raise ValueError(
                "earlier uncertain or failed attempts retained; inspect them, then use"
                " --continue-after-errors to skip them"
            )
        new_calls, measured, repeats_429, stop = 0, 0, 0, None
        for call in plan["calls"]:
            call_id = call["call_id"]
            if call_id in done or call_id in failed or call_id in ledger.pending:
                continue
            if max_new is not None and new_calls >= max_new:
                break
            row = rows[call["anchor_id"]]
            config = call_config(plan, call)
            body, adaptations = make_request(row, config)
            body_json = canonical(body)
            repeats = sum(e["kind"] == "response" and e["id"] == call_id for e in ledger.events)
            new_calls += 1
            worst = token_bound(body_json, plan["max_output_tokens"])
            while True:
                if meter.would_pass_cap(worst):
                    stop = "cap"
                    break
                attempt = {
                    "phase": plan["phase"],
                    "cell": plan["name"],
                    "id": call_id,
                    "attempt": repeats + 1,
                }
                reservation = meter.reserve(attempt, worst)
                ledger.append(
                    {
                        "kind": "request",
                        "id": call_id,
                        "at": timestamp(),
                        "anchor_request_sha256": row["request_sha256"],
                        "request_sha256": digest(body_json),
                        "request_json": body_json,
                        "adaptations": adaptations,
                        "attempt": repeats + 1,
                    }
                )
                start = time.monotonic()
                try:
                    status, raw, headers = send(body_json.encode())
                except (OSError, ValueError, TimeoutError, http.client.HTTPException) as exc:
                    # An exception message may contain the credential: store only its type.
                    status = 0
                    raw = canonical({"transport_error": type(exc).__name__}).encode()
                    headers = {}
                seconds = time.monotonic() - start
                decoded = decode_response(raw, status)
                record = {
                    "kind": "response",
                    "id": call_id,
                    "at": timestamp(),
                    "request_sha256": digest(body_json),
                    "http_status": status,
                    "seconds": seconds,
                    "headers": headers,
                    "response_json": raw.decode("utf-8", errors="replace"),
                    "attempt": repeats + 1,
                    "wire_response_sha256": headers.pop("_wire_sha256", digest(raw)),
                    "credential_redacted": headers.pop("_credential_redacted", False),
                    **decoded,
                }
                record["stored_response_sha256"] = digest(record["response_json"])
                ledger.append(record)
                usage = decoded.get("usage")
                reported = decoded.get("service_tier_reported")
                # Reasoning tokens are part of the completion tokens and are counted once.
                tokens = (
                    usage["prompt_tokens"] + usage["completion_tokens"]
                    if status == 200 and usage
                    else None
                )
                refused = status == REPEATABLE and not is_quota_error(raw)
                details = (usage or {}).get("prompt_tokens_details") or {}
                output_details = (usage or {}).get("completion_tokens_details") or {}
                meter.close(
                    reservation,
                    {
                        **attempt,
                        "model": call["model"],
                        "effort": call["reasoning_effort"],
                        "tier_requested": call["service_tier"],
                        "tier_reported": reported,
                        "http": status,
                        "input_tokens": (usage or {}).get("prompt_tokens"),
                        "cached_tokens_read": details.get("cached_tokens"),
                        "cached_tokens_written": details.get("cache_write_tokens"),
                        "output_tokens": (usage or {}).get("completion_tokens"),
                        "reasoning_tokens": output_details.get("reasoning_tokens"),
                        "seconds": round(seconds, 3),
                        "x_request_id": headers.get("x-request-id"),
                        "tokens": tokens,
                        # A capacity refusal is closed at zero; an attempt without
                        # reported tokens keeps its worst case.
                        "upper_tokens": 0 if refused else (worst if tokens is None else tokens),
                    },
                )
                repeats += 1
                if status == 200:
                    measured += 1
                    returned = str(decoded.get("model_returned"))
                    if reported != call["service_tier"]:
                        stop = "tier_mismatch"
                    elif returned != call["model"] and not returned.startswith(call["model"] + "-"):
                        stop = "model_mismatch"
                    break
                if status != REPEATABLE or not refused:
                    stop = "quota" if status == REPEATABLE else "http_error"
                    break
                repeats_429 += 1
                if repeats >= MAX_429_PER_ID:
                    stop = "too_many_429"
                    break
                sleep(backoff(repeats, headers.get("retry-after")))
            if stop:
                break
        final = Ledger(out / "events.jsonl")
        responses_ok = sum(status == 200 for status in final.last_status.values())
        expected_now = len(plan["calls"]) if max_new is None else None
        return {
            "plan": plan["name"],
            "stop_reason": stop,
            "new_calls": new_calls,
            "measured_new": measured,
            "repeats_429": repeats_429,
            "responses_ok": responses_ok,
            "planned": len(plan["calls"]),
            "complete": responses_ok == len(plan["calls"]),
            "measured_all_asked": stop is None
            and measured == new_calls
            and (expected_now is None or responses_ok == expected_now),
            "tokens": meter.tokens,
            "upper_tokens": meter.upper,
            "ledger_head": ledger.head,
        }


def main() -> None:
    """Print the first adapted request, or execute the plan with --execute."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--requests", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--ledger", type=Path, help="token ledger shared by every plan")
    parser.add_argument(
        "--cap-tokens", type=int, help="cap on the input and output tokens of the ledger"
    )
    parser.add_argument("--max-new", type=int)
    parser.add_argument("--continue-after-errors", action="store_true")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    requests = load_requests(args.requests)
    rows = {r["id"]: r for r in requests}
    if not args.execute:
        call = plan["calls"][0]
        body, adaptations = make_request(rows[call["anchor_id"]], call_config(plan, call))
        fields = {k: v for k, v in body.items() if k not in ("messages", "response_format")}
        summary = {
            "dry_run": True,
            "network_calls": 0,
            "plan": plan["name"],
            "planned": len(plan["calls"]),
            "call_id": call["call_id"],
            "fields": fields,
            "request_sha256": digest(canonical(body)),
            "adaptations": adaptations,
        }
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return
    if not (args.output and args.ledger and args.cap_tokens):
        parser.error("execution requires --output, --ledger and --cap-tokens")
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        parser.error("OPENAI_API_KEY must be set in the environment of this process")

    def send(body: bytes) -> Response:
        return redact(*http_once(ENDPOINT, body, key), key)

    # One process at a time across every plan: the calls are serial by construction.
    with args.ledger.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        meter = TokenMeter(args.ledger, args.cap_tokens)
        result = collect(
            plan,
            rows,
            args.output,
            send,
            meter,
            continue_after_errors=args.continue_after_errors,
            max_new=args.max_new,
            identity_extra={
                "request_set_sha256": digest(canonical(requests)),
                "endpoint": ENDPOINT,
                "timeout_seconds": TIMEOUT_SECONDS,
            },
        )
    print(canonical(result))
    code = EXIT[result["stop_reason"]]
    # A run that does not measure what it was asked to measure never exits with 0.
    raise SystemExit(code if code else (0 if result["measured_all_asked"] else 7))


if __name__ == "__main__":
    main()

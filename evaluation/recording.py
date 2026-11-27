"""Token-capped, immutable recordings of independent Responses API judgments.

The token cap is shared by all processes using one SQLite journal. Every
network attempt reserves its worst-case token count before dispatch and is
refused when settled tokens, open reservations and that worst case would pass
the cap. Unknown outcomes retain their reservation, including interruptions
and transport errors. Replaying a completed recording makes no network request
and needs no cap. Fresh repeats use explicit, distinct replicate identifiers
and reserve their own tokens.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, TypedDict, get_args

import httpx

ENDPOINT = "https://api.openai.com/v1/responses"
Model = Literal["gpt-5.6-sol", "gpt-6-astra"]
SUPPORTED_MODELS: tuple[str, ...] = get_args(Model)
FRAMING_TOKENS = 8192


class RecordingError(RuntimeError):
    """A recording is unavailable, ambiguous, corrupt, or over the token cap."""


class CapAdmissionError(RecordingError):
    """The atomic token-cap check denied a request before insertion or dispatch."""


class JournalSummary(TypedDict):
    """Content-free token totals for a shared journal."""

    cap_tokens: int | None
    accounted_upper_tokens: int | None
    calls: dict[str, int]


def canonical(value: object) -> str:
    """Encode JSON with stable key order and no non-finite numbers."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value: str) -> str:
    """Hash the exact UTF-8 serialization of an artifact."""
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def token_bound(body: str) -> int:
    """Return the worst-case token count of one attempt with this exact body.

    The input bound is the body's UTF-8 byte count, which overestimates its
    text tokens, plus an allowance for message and schema framing. The output
    bound is the body's output cap, which includes reasoning tokens. The bound
    does not depend on the model.
    """
    output_cap = int(json.loads(body)["max_output_tokens"])
    return len(body.encode("utf-8")) + FRAMING_TOKENS + output_cap


def reported_tokens(payload: object) -> int | None:
    """Return the input plus output tokens a response reports, if well formed.

    Output tokens include reasoning tokens, which are therefore counted once.
    """
    usage = payload.get("usage") if isinstance(payload, dict) else None
    if not isinstance(usage, dict):
        return None
    inputs, outputs = usage.get("input_tokens"), usage.get("output_tokens")
    if type(inputs) is int and type(outputs) is int and inputs >= 0 and outputs >= 0:
        return inputs + outputs
    return None


@dataclass(frozen=True)
class JudgeRequest:
    """A complete text-only judgment request with explicit reasoning controls."""

    model: Model
    instructions: str
    trace: str
    schema: dict[str, object]
    reasoning: Literal["low", "medium", "high", "xhigh", "max"] = "medium"
    max_output_tokens: int = 8192

    def body(self) -> dict[str, object]:
        """Build the exact request; hosted tools and sampling seeds are absent."""
        if self.model not in SUPPORTED_MODELS or not 1 <= self.max_output_tokens <= 128_000:
            raise ValueError("unsupported model or output limit")
        return {
            "model": self.model,
            "instructions": self.instructions,
            "input": [{"role": "user", "content": self.trace}],
            "reasoning": {"effort": self.reasoning},
            "max_output_tokens": self.max_output_tokens,
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": "judgment",
                    "strict": True,
                    "schema": self.schema,
                }
            },
            "store": False,
            "truncation": "disabled",
            "service_tier": "default",
        }


@dataclass(frozen=True)
class RecordedResponse:
    """A provider response and the immutable identity of its recording."""

    recording_id: str
    payload: dict[str, Any]
    replayed: bool

    def output_text(self) -> str:
        """Extract text only from a completed response, rejecting refusals."""
        if self.payload.get("status") != "completed":
            raise RecordingError("provider response did not complete")
        chunks: list[str] = []
        for item in self.payload.get("output", []):
            if item.get("type") != "message":
                continue
            for part in item.get("content", []):
                if part.get("type") == "refusal":
                    raise RecordingError("provider refused the judgment")
                if part.get("type") == "output_text" and isinstance(part.get("text"), str):
                    chunks.append(part["text"])
        if not chunks:
            raise RecordingError("provider returned no judgment text")
        return "".join(chunks)


class Journal:
    """One shared token ledger and a write-once record of each API attempt.

    Args:
        path: SQLite file outside versioned results.
        cap_tokens: Token cap for live attempts, fixed when the journal is
            first opened with one; reopening with a different cap fails.
            Without a cap the journal only replays recorded responses.
    """

    def __init__(self, path: Path, *, cap_tokens: int | None = None) -> None:
        if cap_tokens is not None and cap_tokens <= 0:
            raise ValueError("token cap must be positive")
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.cap_tokens = cap_tokens
        with self._connect() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS calls (
                id TEXT PRIMARY KEY, request TEXT NOT NULL, replicate TEXT NOT NULL,
                status TEXT NOT NULL, reserved_tokens INTEGER NOT NULL,
                settled_tokens INTEGER, created TEXT NOT NULL, finished TEXT,
                http_status INTEGER, provider_request_id TEXT, response TEXT,
                response_sha256 TEXT, error TEXT)""")
            if cap_tokens is None:
                return
            if not _has_ledger(db):
                raise RecordingError("journal has no token ledger; record into a new journal")
            db.execute(
                "CREATE TABLE IF NOT EXISTS token_cap "
                "(id INTEGER PRIMARY KEY, cap_tokens INTEGER NOT NULL)"
            )
            db.execute("INSERT OR IGNORE INTO token_cap VALUES (1, ?)", (cap_tokens,))
            db.execute("CREATE TABLE IF NOT EXISTS halt (reason TEXT NOT NULL)")
            stored = db.execute("SELECT cap_tokens FROM token_cap WHERE id = 1").fetchone()[0]
            if stored != cap_tokens:
                raise RecordingError("journal token cap differs from the requested cap")

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.path, timeout=30)
        try:
            with db:
                yield db
        finally:
            db.close()

    def summary(self) -> JournalSummary:
        """Return the token cap, the ledger's upper total and status counts.

        The cap is None for a journal opened for replay only, and the upper
        total is None when the journal's calls carry no token reservations.
        Request content is never included.
        """
        with self._connect() as db:
            accounted = _accounted(db) if _has_ledger(db) else None
            counts = dict(db.execute("SELECT status, COUNT(*) FROM calls GROUP BY status"))
        return {
            "cap_tokens": self.cap_tokens,
            "accounted_upper_tokens": accounted,
            "calls": counts,
        }

    def projected_upper_tokens(self, requests: list[tuple[JudgeRequest, str]]) -> int:
        """Add the worst case of every unrecorded request to the ledger's upper total."""
        pending: dict[str, int] = {}
        for request, replicate in requests:
            body = canonical(request.body())
            pending[digest(canonical([ENDPOINT, body, replicate]))] = token_bound(body)
        with self._connect() as db:
            if not _has_ledger(db):
                raise RecordingError("journal has no token ledger")
            accounted = _accounted(db)
            existing = {row[0] for row in db.execute("SELECT id FROM calls")}
        return accounted + sum(v for k, v in pending.items() if k not in existing)

    def fits(self, requests: list[tuple[JudgeRequest, str]]) -> tuple[int, bool]:
        """Project the ledger over a request manifest and compare it with the cap.

        Returns:
            The projected upper total and whether it stays within the cap.

        Raises:
            RecordingError: The journal was opened without a token cap.
        """
        if self.cap_tokens is None:
            raise RecordingError("live calls require a token cap")
        projected = self.projected_upper_tokens(requests)
        return projected, projected <= self.cap_tokens

    def record(
        self,
        request: JudgeRequest,
        *,
        replicate: str = "primary",
        replay_only: bool = False,
        transport: httpx.BaseTransport | None = None,
        timeout_seconds: float = 180,
    ) -> RecordedResponse:
        """Replay an existing response or reserve tokens and perform one API attempt.

        Reopening an interrupted or failed attempt never silently retries it.
        Transport injection is intended for tests; live keys stay in the process
        environment and are never inserted in the journal. The positive,
        finite HTTP timeout is transport configuration, not request identity.
        """
        if (
            type(timeout_seconds) not in {int, float}
            or not math.isfinite(timeout_seconds)
            or timeout_seconds <= 0
        ):
            raise ValueError("HTTP timeout must be positive and finite")
        if not replicate:
            raise ValueError("replicate identifier must be nonempty")
        body = canonical(request.body())
        record_id = digest(canonical([ENDPOINT, body, replicate]))
        reservation = token_bound(body)
        key = os.environ.get("OPENAI_API_KEY", "")
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            existing = db.execute(
                "SELECT status, response, response_sha256 FROM calls WHERE id = ?", (record_id,)
            ).fetchone()
            if existing:
                status, response, expected = existing
                if status != "received":
                    raise RecordingError(f"recording {record_id} has unresolved status {status}")
                if digest(response) != expected:
                    raise RecordingError("response integrity check failed")
                return RecordedResponse(record_id, json.loads(response), True)
            if replay_only:
                raise RecordingError("replay miss; no request was dispatched")
            if self.cap_tokens is None:
                raise RecordingError("live calls require a token cap; no request was dispatched")
            if db.execute("SELECT COUNT(*) FROM halt").fetchone()[0]:
                raise RecordingError("journal is halted after an accounting anomaly")
            if not key:
                raise RecordingError("OPENAI_API_KEY is missing")
            stored = db.execute("SELECT cap_tokens FROM token_cap WHERE id = 1").fetchone()[0]
            if stored != self.cap_tokens:
                raise RecordingError("journal token cap changed after opening")
            if _accounted(db) + reservation > self.cap_tokens:
                raise CapAdmissionError("request reservation would exceed the journal token cap")
            db.execute(
                """INSERT INTO calls
                (id, request, replicate, status, reserved_tokens, created)
                VALUES (?, ?, ?, ?, ?, ?)""",
                (
                    record_id,
                    body,
                    replicate,
                    "reserved",
                    reservation,
                    datetime.now(UTC).isoformat(),
                ),
            )
        try:
            with httpx.Client(timeout=timeout_seconds, transport=transport) as client:
                response = client.post(
                    ENDPOINT,
                    content=body,
                    headers={
                        "Authorization": "Bearer " + key,
                        "Content-Type": "application/json",
                    },
                )
        except httpx.HTTPError as error:
            self._fail(record_id, type(error).__name__)
            raise RecordingError("network outcome unknown; reservation retained") from None
        raw = response.text
        try:
            payload = response.json()
        except ValueError:
            payload = None
        if response.status_code != 200 or not isinstance(payload, dict):
            self._fail(record_id, f"HTTP {response.status_code}", response=response)
            raise RecordingError("unusable provider response; reservation retained")
        reported = reported_tokens(payload)
        settled = reservation if reported is None else reported
        with self._connect() as db:
            if settled > reservation:
                db.execute("INSERT INTO halt VALUES (?)", ("provider usage exceeded reservation",))
            db.execute(
                """UPDATE calls SET status = 'received', response = ?, response_sha256 = ?,
                settled_tokens = ?, finished = ?, http_status = ?, provider_request_id = ?
                WHERE id = ? AND status = 'reserved'""",
                (
                    raw,
                    digest(raw),
                    settled,
                    datetime.now(UTC).isoformat(),
                    response.status_code,
                    response.headers.get("x-request-id"),
                    record_id,
                ),
            )
        if settled > reservation:
            raise RecordingError("provider usage exceeded reservation; inspect before continuing")
        return RecordedResponse(record_id, payload, False)

    def _fail(self, record_id: str, error: str, *, response: httpx.Response | None = None) -> None:
        with self._connect() as db:
            raw = response.text if response is not None else None
            db.execute(
                """UPDATE calls SET status = 'failed', error = ?, finished = ?,
                http_status = ?, provider_request_id = ?, response = ?, response_sha256 = ?
                WHERE id = ? AND status = 'reserved'""",
                (
                    error,
                    datetime.now(UTC).isoformat(),
                    response.status_code if response is not None else None,
                    response.headers.get("x-request-id") if response is not None else None,
                    raw,
                    digest(raw) if raw is not None else None,
                    record_id,
                ),
            )


def _has_ledger(db: sqlite3.Connection) -> bool:
    """Report whether the journal's calls carry token reservations."""
    return any(row[1] == "reserved_tokens" for row in db.execute("PRAGMA table_info(calls)"))


def _accounted(db: sqlite3.Connection) -> int:
    """Sum settled tokens and the reservations of attempts still open or unknown."""
    return int(
        db.execute(
            "SELECT COALESCE(SUM(COALESCE(settled_tokens, reserved_tokens)), 0) FROM calls"
        ).fetchone()[0]
    )

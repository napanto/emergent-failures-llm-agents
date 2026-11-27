"""Durable local inference with explicit control-prefix sharing and no retries."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
from emersight.replay import Completion, Message, ModelCallError, Params, Usage

from evaluation.recording import canonical, digest

MODEL = "qwen3.6-35b-a3b-b10920-q4"
CONTEXT = 32768


class PairingError(RuntimeError):
    """Control and treatment diverged before the declared intervention."""


@dataclass(frozen=True)
class BackendResponse:
    """The complete raw response and a separately parsed completion or failure."""

    raw: str | None
    completion: Completion | None
    error: str | None
    preflight: dict[str, Any]


class LocalBackend:
    """One pinned, unkeyed local inference endpoint reached directly or by tunnel.

    The context allowance of a slot and the read timeout default to the values
    of the original two-slot deployments; a deployment with more slots declares
    its own allowance, and a client that queues many requests behind a few
    slots declares the longer timeout. Both are transport settings, not part
    of any request identity.
    """

    def __init__(
        self,
        base_url: str,
        *,
        transport: httpx.BaseTransport | None = None,
        context: int = CONTEXT,
        timeout: float = 180,
    ) -> None:
        if context < 1 or timeout <= 0:
            raise ValueError("context allowance and timeout must be positive")
        self.context = context
        parsed = urlparse(base_url)
        if (
            parsed.scheme != "http"
            or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}
            or parsed.username is not None
            or parsed.password is not None
            or parsed.query
            or parsed.fragment
            or parsed.path not in {"", "/"}
        ):
            raise ValueError("the research recorder accepts only unkeyed loopback endpoints")
        self.client = httpx.Client(
            base_url=base_url.rstrip("/"), timeout=timeout, transport=transport, trust_env=False
        )

    def close(self) -> None:
        """Close the endpoint connection pool."""
        self.client.close()

    def generate(self, body: dict[str, Any]) -> BackendResponse:
        """Record raw output after checking actual template tokenization and context."""
        preflight: dict[str, Any] = {}
        raw = None
        try:
            rendered = self.client.post(
                "/apply-template",
                json={
                    "messages": body["messages"],
                    "chat_template_kwargs": body.get(
                        "chat_template_kwargs", {"enable_thinking": False}
                    ),
                },
            )
            rendered.raise_for_status()
            prompt = rendered.json()["prompt"]
            if not isinstance(prompt, str):
                raise ValueError("template output is not text")
            tokenized = self.client.post(
                "/tokenize", json={"content": prompt, "add_special": True, "parse_special": True}
            )
            tokenized.raise_for_status()
            tokens = tokenized.json()["tokens"]
            if not isinstance(tokens, list) or not all(type(t) is int for t in tokens):
                raise ValueError("tokenization output is not an integer array")
            preflight = {
                "prompt_sha256": digest(prompt),
                "token_ids_sha256": digest(canonical(tokens)),
                "input_tokens": len(tokens),
                "output_allowance": body["max_tokens"],
                "framing_margin": 64,
                "context": self.context,
            }
            if len(tokens) + body["max_tokens"] + 64 > self.context:
                return BackendResponse(None, None, "context_limit", preflight)
            preflight["generation_dispatched"] = True
            response = self.client.post("/v1/chat/completions", json=body)
            raw = response.text
            response.raise_for_status()
            value = response.json()
            choice = value["choices"][0]
            text = choice["message"]["content"]
            usage = value["usage"]
            if not isinstance(text, str) or value.get("model") != MODEL:
                raise ValueError("invalid completion content or model identity")
            observed = int(usage["prompt_tokens"])
            if abs(observed - len(tokens)) > 64 or observed + body["max_tokens"] > self.context:
                raise ValueError("reported context exceeds the preflight allowance")
            completion = Completion(
                text=text,
                model=MODEL,
                finish_reason=choice.get("finish_reason"),
                usage=Usage(
                    prompt_tokens=observed, completion_tokens=int(usage["completion_tokens"])
                ),
            )
            return BackendResponse(raw, completion, None, preflight)
        except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError) as error:
            return BackendResponse(raw, None, type(error).__name__ + ": " + str(error), preflight)


def request_body(messages: Sequence[Message], params: Params) -> dict[str, Any]:
    """Keep all per-request inference settings in the immutable journal identity."""
    if params.temperature != 0 or params.seed != 42 or params.max_tokens != 1024:
        raise ValueError("research inference parameters differ from the frozen protocol")
    return {
        "model": MODEL,
        "messages": [m.model_dump() for m in messages],
        "temperature": params.temperature,
        "seed": params.seed,
        "max_tokens": params.max_tokens,
        "top_k": 1,
        "cache_prompt": False,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }


class CallJournal:
    """Write-once call identities, including failed calls and shared prefix sources."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        with self.connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("""CREATE TABLE IF NOT EXISTS calls (
                run TEXT NOT NULL, ordinal INTEGER NOT NULL, request TEXT NOT NULL,
                status TEXT NOT NULL, completion TEXT, raw TEXT, response_sha256 TEXT,
                error TEXT, preflight TEXT, source_run TEXT, source_ordinal INTEGER,
                created TEXT NOT NULL, finished TEXT, PRIMARY KEY(run,ordinal))""")

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        """Open a short independent transaction, safe for the two worker threads."""
        db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def rows(self, run: str) -> list[dict[str, Any]]:
        """Return one run's calls in their actual issue order."""
        with self.connect() as db:
            return [
                dict(r)
                for r in db.execute("SELECT * FROM calls WHERE run=? ORDER BY ordinal", (run,))
            ]

    def finalize_interrupted(self) -> int:
        """Retain interrupted requests as failures after obtaining the exclusive run lock."""
        with self.connect() as db:
            cursor = db.execute(
                "UPDATE calls SET status='error', error='interrupted_request', finished=? "
                "WHERE status='started'",
                (datetime.now(UTC).isoformat(),),
            )
            return cursor.rowcount

    def call(
        self,
        run: str,
        ordinal: int,
        body: dict[str, Any],
        *,
        backend: LocalBackend | None,
        source: tuple[str, int] | None,
    ) -> Completion:
        """Replay an existing identity or record exactly one new local request."""
        serialized = canonical(body)
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            existing = db.execute(
                "SELECT * FROM calls WHERE run=? AND ordinal=?", (run, ordinal)
            ).fetchone()
            if existing is not None:
                actual_source = (
                    (existing["source_run"], existing["source_ordinal"])
                    if existing["source_run"] is not None
                    else None
                )
                if actual_source != source:
                    raise PairingError("prefix-sharing origin changed at an existing identity")
                return self.decode(dict(existing), serialized)
            if backend is None:
                raise PairingError("replay miss; no request was dispatched")
            prior = None
            if source is not None:
                prior = db.execute(
                    "SELECT * FROM calls WHERE run=? AND ordinal=?", source
                ).fetchone()
                if prior is None or prior["request"] != serialized or prior["status"] == "started":
                    raise PairingError(
                        "control request is absent or differs before the intervention"
                    )
                with suppress(ModelCallError):
                    self.decode(dict(prior), serialized)
            created = datetime.now(UTC).isoformat()
            db.execute(
                "INSERT INTO calls (run,ordinal,request,status,created,source_run,source_ordinal) "
                "VALUES (?,?,?,'started',?,?,?)",
                (
                    run,
                    ordinal,
                    serialized,
                    created,
                    source[0] if source else None,
                    source[1] if source else None,
                ),
            )
            if prior is not None:
                result = BackendResponse(
                    prior["raw"],
                    Completion.model_validate_json(prior["completion"])
                    if prior["completion"]
                    else None,
                    prior["error"],
                    json.loads(prior["preflight"]) if prior["preflight"] else {},
                )
            else:
                result = None
        if result is None:
            result = backend.generate(body)
        response = result.completion.model_dump_json() if result.completion else None
        fingerprint = digest(canonical([response, result.raw, result.error, result.preflight]))
        with self.connect() as db:
            db.execute(
                """UPDATE calls SET status=?,completion=?,raw=?,response_sha256=?,error=?,
                    preflight=?,finished=? WHERE run=? AND ordinal=? AND status='started'""",
                (
                    "received" if result.completion else "error",
                    response,
                    result.raw,
                    fingerprint,
                    result.error,
                    canonical(result.preflight),
                    datetime.now(UTC).isoformat(),
                    run,
                    ordinal,
                ),
            )
        if result.error is not None:
            raise ModelCallError(result.error)
        if result.completion is None:
            raise PairingError("a successful recording lacks a completion")
        return result.completion.model_copy(update={"cached": source is not None})

    @staticmethod
    def decode(row: dict[str, Any], expected_request: str) -> Completion:
        """Validate request and response integrity before reproducing an outcome."""
        if row["request"] != expected_request:
            raise PairingError("request changed at an existing call identity")
        if row["status"] == "started":
            raise PairingError("a request remains in flight or unresolved")
        if row["response_sha256"] is not None:
            actual = digest(
                canonical(
                    [
                        row["completion"],
                        row["raw"],
                        row["error"],
                        json.loads(row["preflight"]) if row["preflight"] else {},
                    ]
                )
            )
            if actual != row["response_sha256"]:
                raise PairingError("recorded response integrity check failed")
        if row["status"] == "error":
            raise ModelCallError(row["error"])
        return Completion.model_validate_json(row["completion"]).model_copy(update={"cached": True})


class PairedModel:
    """Share only a verified control prefix and record fresh post-intervention calls."""

    model_id = MODEL

    def __init__(
        self,
        journal: CallJournal,
        run: str,
        backend: LocalBackend | None,
        *,
        control: str | None = None,
    ) -> None:
        self.journal = journal
        self.run = run
        self.backend = backend
        self.control = control
        self.intervened = False
        self.calls = 0
        self.prefix_calls = 0

    def mark_intervention(self) -> None:
        """Close prefix sharing at the actual intervention boundary."""
        self.intervened = True

    def complete(self, messages: Sequence[Message], params: Params | None = None) -> Completion:
        """Replay the matched prefix or dispatch a separately recorded continuation."""
        body = request_body(messages, params or Params())
        ordinal = self.calls
        self.calls += 1
        source = (
            (self.control, ordinal) if self.control is not None and not self.intervened else None
        )
        if source is not None:
            self.prefix_calls += 1
        return self.journal.call(self.run, ordinal, body, backend=self.backend, source=source)

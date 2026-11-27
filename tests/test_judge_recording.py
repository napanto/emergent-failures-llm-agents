"""Token-cap accounting, immutable replay and explicit replicate isolation."""

import json
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from dataclasses import replace
from pathlib import Path
from typing import Any, Never

import httpx
import pytest
from evaluation.recording import (
    ENDPOINT,
    CapAdmissionError,
    Journal,
    JudgeRequest,
    RecordingError,
    canonical,
    digest,
    token_bound,
)

CAP = 1_000_000


@pytest.fixture
def judgment_request() -> JudgeRequest:
    return JudgeRequest(
        model="gpt-6-astra",
        instructions="Return a judgment.",
        trace="An ordinary trace.",
        schema={
            "type": "object",
            "properties": {"label": {"type": "string"}},
            "required": ["label"],
            "additionalProperties": False,
        },
        max_output_tokens=2048,
    )


@pytest.fixture(autouse=True)
def key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-secret-do-not-record")


def response() -> dict[str, Any]:
    return {
        "id": "resp_test",
        "model": "gpt-6-astra",
        "status": "completed",
        "output": [
            {
                "type": "message",
                "content": [
                    {
                        "type": "output_text",
                        "text": '{"label":"valid"}',
                    }
                ],
            }
        ],
        "usage": {
            "input_tokens": 30,
            "output_tokens": 20,
            "output_tokens_details": {"reasoning_tokens": 10},
        },
    }


def test_records_exact_response_and_replays_without_key_or_network(
    tmp_path: Path, judgment_request: JudgeRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[dict[str, Any]] = []

    def handle(incoming: httpx.Request) -> httpx.Response:
        body = json.loads(incoming.content)
        assert "temperature" not in body
        assert "seed" not in body
        assert body["reasoning"]["effort"] == "medium"
        calls.append(body)
        return httpx.Response(200, json=response(), headers={"x-request-id": "provider-id"})

    journal = Journal(tmp_path / "calls.sqlite", cap_tokens=CAP)
    first = journal.record(judgment_request, transport=httpx.MockTransport(handle))
    assert not first.replayed
    assert first.output_text() == '{"label":"valid"}'
    monkeypatch.delenv("OPENAI_API_KEY")
    again = journal.record(judgment_request, replay_only=True)
    assert again.replayed
    assert again.payload == first.payload
    assert len(calls) == 1
    assert journal.summary()["accounted_upper_tokens"] == 50
    with sqlite3.connect(journal.path) as db:
        serialized = str(db.execute("SELECT * FROM calls").fetchall())
    assert "provider-id" in serialized
    assert "test-secret" not in serialized


def test_repeated_live_judgments_require_distinct_replicates(
    tmp_path: Path, judgment_request: JudgeRequest
) -> None:
    journal = Journal(tmp_path / "calls.sqlite", cap_tokens=CAP)
    transport = httpx.MockTransport(lambda _: httpx.Response(200, json=response()))
    a = journal.record(judgment_request, transport=transport)
    b = journal.record(judgment_request, replicate="repeat-1", transport=transport)
    c = journal.record(replace(judgment_request, reasoning="high"), transport=transport)
    assert len({a.recording_id, b.recording_id, c.recording_id}) == 3
    assert journal.summary()["calls"] == {"received": 3}


def test_replay_miss_and_changed_cap_fail_without_dispatch(
    tmp_path: Path, judgment_request: JudgeRequest
) -> None:
    journal = Journal(tmp_path / "calls.sqlite", cap_tokens=100_000)
    with pytest.raises(RecordingError, match="replay miss"):
        journal.record(judgment_request, replay_only=True)
    with pytest.raises(RecordingError, match="cap differs"):
        Journal(journal.path, cap_tokens=200_000)
    assert journal.summary()["calls"] == {}


def test_cap_rejects_worst_case_before_network(
    tmp_path: Path, judgment_request: JudgeRequest
) -> None:
    journal = Journal(tmp_path / "calls.sqlite", cap_tokens=100_000)
    with pytest.raises(CapAdmissionError, match="exceed"):
        journal.record(replace(judgment_request, trace="x" * 100_000, max_output_tokens=128_000))
    assert journal.summary()["calls"] == {}
    assert journal.summary()["accounted_upper_tokens"] == 0


def test_reservation_is_the_byte_bound_plus_the_output_cap(
    judgment_request: JudgeRequest,
) -> None:
    body = canonical(judgment_request.body())
    assert token_bound(body) == len(body.encode("utf-8")) + 8192 + 2048
    longer = canonical(replace(judgment_request, max_output_tokens=4096).body())
    assert token_bound(longer) - token_bound(body) == 2048


def test_cap_counts_settled_tokens_and_open_reservations_across_reopening(
    tmp_path: Path, judgment_request: JudgeRequest
) -> None:
    bound = token_bound(canonical(judgment_request.body()))
    cap = 50 + 2 * bound - 1
    journal = Journal(tmp_path / "calls.sqlite", cap_tokens=cap)
    received = httpx.MockTransport(lambda _: httpx.Response(200, json=response()))

    def timeout(_: httpx.Request) -> Never:
        raise httpx.ReadTimeout("unknown outcome")

    journal.record(judgment_request, replicate="settled", transport=received)
    assert journal.summary()["accounted_upper_tokens"] == 50
    with pytest.raises(RecordingError, match="unknown"):
        journal.record(judgment_request, replicate="open", transport=httpx.MockTransport(timeout))
    assert journal.summary()["accounted_upper_tokens"] == 50 + bound
    assert journal.fits([(judgment_request, "next")]) == (50 + 2 * bound, False)
    assert journal.fits([(judgment_request, "settled")]) == (50 + bound, True)
    with pytest.raises(CapAdmissionError, match="exceed"):
        journal.record(judgment_request, replicate="next", transport=received)
    reopened = Journal(journal.path, cap_tokens=cap)
    assert reopened.summary() == {
        "cap_tokens": cap,
        "accounted_upper_tokens": 50 + bound,
        "calls": {"failed": 1, "received": 1},
    }
    with pytest.raises(CapAdmissionError, match="exceed"):
        reopened.record(judgment_request, replicate="next", transport=received)


def test_journal_without_cap_replays_but_refuses_live_calls(
    tmp_path: Path, judgment_request: JudgeRequest
) -> None:
    path = tmp_path / "calls.sqlite"
    Journal(path, cap_tokens=CAP).record(
        judgment_request,
        transport=httpx.MockTransport(lambda _: httpx.Response(200, json=response())),
    )
    replay = Journal(path)
    assert replay.record(judgment_request).replayed
    with pytest.raises(RecordingError, match="token cap"):
        replay.record(judgment_request, replicate="new")
    with pytest.raises(RecordingError, match="token cap"):
        replay.fits([(judgment_request, "new")])
    assert replay.summary() == {
        "cap_tokens": None,
        "accounted_upper_tokens": 50,
        "calls": {"received": 1},
    }


def test_journal_without_token_ledger_is_replay_only(
    tmp_path: Path, judgment_request: JudgeRequest
) -> None:
    path = tmp_path / "calls.sqlite"
    body = canonical(judgment_request.body())
    raw = json.dumps(response())
    with sqlite3.connect(path) as db:
        db.execute("""CREATE TABLE calls (
            id TEXT PRIMARY KEY, request TEXT NOT NULL, replicate TEXT NOT NULL,
            status TEXT NOT NULL, created TEXT NOT NULL, finished TEXT,
            response TEXT, response_sha256 TEXT)""")
        db.execute(
            "INSERT INTO calls VALUES (?, ?, ?, 'received', '', '', ?, ?)",
            (
                digest(canonical([ENDPOINT, body, "primary"])),
                body,
                "primary",
                raw,
                digest(raw),
            ),
        )
    journal = Journal(path)
    assert journal.record(judgment_request, replay_only=True).payload == response()
    assert journal.summary()["accounted_upper_tokens"] is None
    with pytest.raises(RecordingError, match="no token ledger"):
        journal.projected_upper_tokens([(judgment_request, "new")])
    with pytest.raises(RecordingError, match="no token ledger"):
        Journal(path, cap_tokens=CAP)


def test_unknown_transport_outcome_keeps_reservation_and_never_retries(
    tmp_path: Path, judgment_request: JudgeRequest
) -> None:
    def timeout(_: httpx.Request) -> Never:
        raise httpx.ReadTimeout("server might have processed this")

    journal = Journal(tmp_path / "calls.sqlite", cap_tokens=CAP)
    with pytest.raises(RecordingError, match="unknown"):
        journal.record(judgment_request, transport=httpx.MockTransport(timeout))
    before = journal.summary()
    assert before["accounted_upper_tokens"] == token_bound(canonical(judgment_request.body()))
    with pytest.raises(RecordingError, match="unresolved"):
        journal.record(judgment_request)
    assert journal.summary() == before


def test_incomplete_response_is_preserved_but_cannot_be_scored(
    tmp_path: Path, judgment_request: JudgeRequest
) -> None:
    payload = response() | {"status": "incomplete"}
    journal = Journal(tmp_path / "calls.sqlite", cap_tokens=CAP)
    result = journal.record(
        judgment_request, transport=httpx.MockTransport(lambda _: httpx.Response(200, json=payload))
    )
    with pytest.raises(RecordingError, match="did not complete"):
        result.output_text()
    assert journal.record(judgment_request, replay_only=True).payload == payload


def test_tampered_response_cannot_be_replayed(
    tmp_path: Path, judgment_request: JudgeRequest
) -> None:
    journal = Journal(tmp_path / "calls.sqlite", cap_tokens=CAP)
    journal.record(
        judgment_request,
        transport=httpx.MockTransport(lambda _: httpx.Response(200, json=response())),
    )
    with sqlite3.connect(journal.path) as db:
        db.execute("UPDATE calls SET response = '{}' ")
    with pytest.raises(RecordingError, match="integrity"):
        journal.record(judgment_request, replay_only=True)


def test_concurrent_workers_share_one_cap(tmp_path: Path, judgment_request: JudgeRequest) -> None:
    large = replace(judgment_request, trace="x" * 20_000, max_output_tokens=8192)
    cap = 3 * token_bound(canonical(large.body())) // 2
    journal = Journal(tmp_path / "calls.sqlite", cap_tokens=cap)

    def timeout(_: httpx.Request) -> Never:
        raise httpx.ReadTimeout("unknown outcome")

    def attempt(index: int) -> None:
        with suppress(RecordingError):
            journal.record(large, replicate=str(index), transport=httpx.MockTransport(timeout))

    with ThreadPoolExecutor(max_workers=4) as executor:
        list(executor.map(attempt, range(4)))
    accounted = journal.summary()["accounted_upper_tokens"]
    assert accounted is not None
    assert accounted <= cap
    assert journal.summary()["calls"] == {"failed": 1}


def test_unexpected_usage_halts_future_live_calls(
    tmp_path: Path, judgment_request: JudgeRequest
) -> None:
    payload = response() | {"usage": {"input_tokens": 900_000, "output_tokens": 20}}
    journal = Journal(tmp_path / "calls.sqlite", cap_tokens=CAP)
    with pytest.raises(RecordingError, match="exceeded reservation"):
        journal.record(
            judgment_request,
            transport=httpx.MockTransport(lambda _: httpx.Response(200, json=payload)),
        )
    with pytest.raises(RecordingError, match="halted"):
        journal.record(judgment_request, replicate="new")
    assert journal.record(judgment_request, replay_only=True).payload == payload


def test_concurrent_claims_dispatch_an_identical_request_only_once(
    tmp_path: Path,
    judgment_request: JudgeRequest,
) -> None:
    journal = Journal(tmp_path / "calls.sqlite", cap_tokens=CAP)
    calls = 0
    lock = threading.Lock()

    def handle(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        with lock:
            calls += 1
        time.sleep(0.05)
        return httpx.Response(200, json=response())

    def attempt(_: int) -> None:
        with suppress(RecordingError):
            journal.record(judgment_request, transport=httpx.MockTransport(handle))

    with ThreadPoolExecutor(max_workers=16) as executor:
        list(executor.map(attempt, range(16)))
    assert calls == 1
    assert journal.summary()["calls"] == {"received": 1}

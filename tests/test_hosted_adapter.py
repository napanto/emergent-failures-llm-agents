"""Hosted adapter: request translation, token caps, redaction and stand-in calls, no network."""

import argparse
import json
import time
from pathlib import Path
from typing import Any

import pytest
from workloads import hosted_adapter as adapter

SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "string"}, "facts": {"type": "array"}},
    "required": ["answer", "facts"],
}


def messages() -> list[dict[str, Any]]:
    view = {
        "role": "planner",
        "response_schema": SCHEMA,
        "held_facts": [{"id": "f00001", "sentence": "The mother of Ada Rowe is Bea Rowe."}],
    }
    return [
        {"role": "system", "content": "Answer the question."},
        {"role": "user", "content": json.dumps(view)},
    ]


def arguments(tmp_path: Path, **changes: Any) -> argparse.Namespace:
    values = {
        "mode": "standin",
        "model": "gpt-6-luna",
        "effort": "medium",
        "tier": "default",
        "ledger": tmp_path / "ledger.jsonl",
        "journal": tmp_path / "journal.jsonl",
        "cap_tokens": 1_000_000,
        "run_cap_tokens": 500_000,
        "label": "test",
        "context": 16384,
        "slots": 2,
        "receipt_only": False,
    }
    values.update(changes)
    return argparse.Namespace(**values)


def test_hosted_body_keeps_messages_and_schema_order() -> None:
    body = adapter.hosted_body(messages(), SCHEMA, "gpt-6-luna", "medium", "flex")
    assert body["messages"] == messages()
    assert list(body["response_format"]["json_schema"]["schema"]) == list(SCHEMA)
    assert body["response_format"]["json_schema"]["strict"] is True
    assert body["max_completion_tokens"] == adapter.MAX_OUTPUT
    assert body["store"] is False
    assert not {"temperature", "seed", "top_k", "top_p"} & set(body)


def test_token_worst_case_and_reported_tokens() -> None:
    assert adapter.worst_case_tokens("x" * 2001, 4096) == 1001 + 4096
    assert adapter.worst_case_tokens("x" * 2000, 4096) == 1000 + 4096
    usage = {
        "prompt_tokens": 1000,
        "completion_tokens": 200,
        "prompt_tokens_details": {"cached_tokens": 400},
        "completion_tokens_details": {"reasoning_tokens": 150},
    }
    assert adapter.reported_tokens(usage) == 1200


def test_token_meter_reserves_refuses_and_reopens(tmp_path: Path) -> None:
    path = tmp_path / "ledger.jsonl"
    meter = adapter.TokenMeter(path, 10_000)
    first = meter.reserve(6000, "cell", "c000001")
    assert first == 1
    assert meter.reserve(6000, "cell", "c000002") is None
    meter.record({"tokens": 1200, "upper_tokens": 1200}, first)
    assert meter.used == 1200
    assert meter.upper == 1200
    second = meter.reserve(6000, "cell", "c000002")
    assert second == 3
    reopened = adapter.TokenMeter(path, 10_000)
    assert reopened.used == 1200
    assert reopened.upper == 1200 + 6000
    assert reopened.reserve(2801, "cell", "c000003") is None
    third = reopened.reserve(2800, "cell", "c000003")
    assert third == 4
    assert reopened.upper == 10_000
    reopened.record({"tokens": None, "upper_tokens": 6000}, second)
    meter.record({"tokens": 900, "upper_tokens": 900}, third)
    final = adapter.TokenMeter(path, 10_000)
    assert final.open == {}
    assert final.used == 1200 + 900
    assert final.upper == 1200 + 6000 + 900
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert [row["kind"] for row in rows] == [
        "reservation",
        "call",
        "reservation",
        "reservation",
        "call",
        "call",
    ]
    assert rows[-1]["tokens_cumulative"] == 2100
    assert rows[-1]["upper_tokens_cumulative"] == 8100


def test_redaction_quota_and_backoff() -> None:
    status, raw, headers = adapter.redact(
        401, b'{"error": "bad key sk-test"}', {"x": "sk-test"}, "sk-test"
    )
    assert status == 401
    assert b"sk-test" not in raw
    assert headers["x"] == "[REDACTED]"
    assert headers["_credential_redacted"] is True
    assert adapter.is_quota_error(b'{"error": {"code": "insufficient_quota"}}')
    assert not adapter.is_quota_error(b'{"error": {"code": "rate_limit_exceeded"}}')
    assert not adapter.is_quota_error(b"not json")
    assert adapter.backoff(1, None) == 15.0
    assert adapter.backoff(10, None) == 300.0
    assert adapter.backoff(1, "40") == 40.0


def test_journal_detects_a_changed_line(tmp_path: Path) -> None:
    path = tmp_path / "journal.jsonl"
    journal = adapter.Journal(path)
    journal.append({"kind": "start"})
    journal.append({"kind": "trial", "trial": "t1"})
    assert adapter.Journal(path).head == journal.head
    path.write_text(path.read_text().replace('"t1"', '"t2"'))
    with pytest.raises(SystemExit, match="chain mismatch"):
        adapter.Journal(path)


def test_standin_call_is_served_to_the_runner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    unit = adapter.Adapter(arguments(tmp_path))
    assert unit.props()["model_alias"] == adapter.FROZEN_ALIAS
    unit.set_trial("trial-1")
    prompt = adapter.canonical(messages())
    status, tokens = unit.tokenize(prompt)
    assert status == 200
    assert len(tokens["tokens"]) > 0
    body = {
        **adapter.RUNNER_FIELDS,
        "messages": messages(),
        "seed": 7,
        "json_schema": json.loads(adapter.wire(SCHEMA)),
    }
    status, envelope = unit.complete(body)
    assert status == 200
    assert envelope["model"] == adapter.FROZEN_ALIAS
    report = json.loads(envelope["choices"][0]["message"]["content"])
    assert report["answer"] == "unknown"
    assert unit.counts["served"] == 1
    lines = [json.loads(line) for line in (tmp_path / "ledger.jsonl").read_text().splitlines()]
    assert [line["kind"] for line in lines] == ["reservation", "call"]
    usage = envelope["usage"]
    assert lines[0]["worst_case_tokens"] == adapter.worst_case_tokens(
        adapter.wire(adapter.hosted_body(messages(), SCHEMA, "gpt-6-luna", "medium", "default")),
        adapter.MAX_OUTPUT,
    )
    assert lines[1]["tokens"] == usage["prompt_tokens"] + usage["completion_tokens"]
    assert lines[1]["upper_tokens"] == lines[1]["tokens"]
    state = unit.status()
    assert state["used_tokens"] == lines[1]["tokens"]
    assert state["upper_tokens"] == lines[1]["tokens"]
    assert state["run_upper_tokens"] == lines[1]["tokens"]
    assert state["cap_tokens"] == 1_000_000
    assert state["run_cap_tokens"] == 500_000


@pytest.mark.parametrize(
    ("changes", "reason"),
    [({"cap_tokens": 4000}, "cap"), ({"run_cap_tokens": 4000}, "run cap")],
)
def test_a_call_past_a_token_cap_is_refused_unsent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, changes: dict[str, int], reason: str
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    unit = adapter.Adapter(arguments(tmp_path, **changes))
    status, error = unit.tokenize(adapter.canonical(messages()))
    assert status == 503
    assert error["error"] == reason
    assert unit.counts["attempts"] == 0
    assert not (tmp_path / "ledger.jsonl").exists()
    assert (tmp_path / "STOP").exists()
    assert unit.tokenize(adapter.canonical(messages()))[0] == 503


def test_capacity_429_weighs_nothing_and_the_retry_reserves_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(time, "sleep", lambda seconds: None)
    unit = adapter.Adapter(arguments(tmp_path))
    standin = unit.send
    replies: list[tuple[int, bytes, dict[str, Any]]] = [
        (429, b'{"error": {"code": "rate_limit_exceeded"}}', {})
    ]

    def send(body_json: str) -> tuple[int, bytes, dict[str, Any]]:
        return replies.pop() if replies else standin(body_json)

    monkeypatch.setattr(unit, "send", send)
    status, _ = unit.tokenize(adapter.canonical(messages()))
    assert status == 200
    lines = [json.loads(line) for line in (tmp_path / "ledger.jsonl").read_text().splitlines()]
    assert [line["kind"] for line in lines] == ["reservation", "call", "reservation", "call"]
    assert (lines[1]["http"], lines[1]["tokens"], lines[1]["upper_tokens"]) == (429, None, 0)
    assert lines[3]["http"] == 200
    assert unit.meter.upper == lines[3]["tokens"]
    assert unit.status()["run_upper_tokens"] == lines[3]["tokens"]


def test_quota_429_weighs_its_reservation_and_stops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    unit = adapter.Adapter(arguments(tmp_path))

    def send(body_json: str) -> tuple[int, bytes, dict[str, Any]]:
        return 429, b'{"error": {"code": "insufficient_quota"}}', {}

    monkeypatch.setattr(unit, "send", send)
    status, error = unit.tokenize(adapter.canonical(messages()))
    assert (status, error["error"]) == (503, "quota")
    lines = [json.loads(line) for line in (tmp_path / "ledger.jsonl").read_text().splitlines()]
    assert lines[1]["upper_tokens"] == lines[0]["worst_case_tokens"]
    assert adapter.TokenMeter(tmp_path / "ledger.jsonl", 1).upper == lines[0]["worst_case_tokens"]


def test_runner_body_that_differs_stops_the_adapter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    unit = adapter.Adapter(arguments(tmp_path))
    unit.tokenize(adapter.canonical(messages()))
    body = {**adapter.RUNNER_FIELDS, "messages": messages(), "seed": 7, "json_schema": {}}
    status, error = unit.complete(body)
    assert status == 409
    assert "schema differs" in error["error"]
    assert unit.stop is not None
    assert (tmp_path / "STOP").exists()


def test_key_rules(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(SystemExit, match="OPENAI_API_KEY"):
        adapter.Adapter(arguments(tmp_path, mode="hosted"))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    with pytest.raises(SystemExit, match="must not receive a key"):
        adapter.Adapter(arguments(tmp_path))

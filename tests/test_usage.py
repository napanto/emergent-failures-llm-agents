"""Check token categories, reasoning-token accounting and journal integrity."""

import sqlite3
from pathlib import Path
from typing import Any

import httpx
import pytest
from evaluation.recording import Journal, JudgeRequest, Model
from evaluation.usage import report_usage

MODELS: tuple[Model, ...] = ("gpt-5.6-sol", "gpt-6-astra")


def request(model: Model) -> JudgeRequest:
    return JudgeRequest(
        model=model,
        instructions="Return a judgment.",
        trace="An ordinary trace.",
        schema={"type": "object", "properties": {}, "additionalProperties": False},
        max_output_tokens=1024,
    )


def answer(model: str) -> httpx.MockTransport:
    payload: dict[str, Any] = {
        "model": model,
        "status": "completed",
        "output": [],
        "usage": {
            "input_tokens": 100,
            "output_tokens": 20,
            "input_tokens_details": {"cached_tokens": 40, "cache_write_tokens": 10},
            "output_tokens_details": {"reasoning_tokens": 15},
        },
    }
    return httpx.MockTransport(lambda _: httpx.Response(200, json=payload))


def recorded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Journal:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    journal = Journal(tmp_path / "calls.sqlite", cap_tokens=1_000_000)
    for model in MODELS:
        for replicate in ("e003-initial-v1/a/0", "e003-initial-v1/a/1"):
            journal.record(request(model), replicate=replicate, transport=answer(model))
    journal.record(request(MODELS[1]), replicate="smoke", transport=answer(MODELS[1]))
    return journal


def test_cache_categories_and_reasoning_are_not_double_counted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    report = report_usage(recorded(tmp_path, monkeypatch))
    models = report["models"]
    assert isinstance(models, dict)
    assert sorted(models) == ["gpt-5.6-sol", "gpt-6-astra"]
    for name, totals in models.items():
        assert totals["requests"] == 2
        assert totals["input_tokens"] == 200
        assert totals["cached_tokens"] == 80
        assert totals["cache_write_tokens"] == 20
        assert totals["output_tokens"] == 40
        assert totals["reasoning_tokens"] == 30
        assert totals["returned_models"] == [name]
    assert report["journal"] == {"calls": {"received": 5}}


def test_unresolved_journal_entry_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    journal = recorded(tmp_path, monkeypatch)
    with sqlite3.connect(journal.path) as db:
        db.execute("UPDATE calls SET status = 'failed' WHERE replicate = 'smoke'")
    with pytest.raises(ValueError, match="unresolved"):
        report_usage(journal)

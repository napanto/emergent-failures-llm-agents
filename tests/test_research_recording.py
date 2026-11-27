"""Paired continuations, failed observations and replay without external inference."""

import json
import sqlite3
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import httpx
import pytest
from emersight.replay import Message, ModelCallError, Params
from evaluation.research_graph import graph_signature
from evaluation.research_recording import (
    MODEL,
    CallJournal,
    LocalBackend,
    PairedModel,
    PairingError,
)
from evaluation.research_results import check_prefix, substitution_effects
from workloads.corpus import Document, Task
from workloads.research import Condition, run_task

TASK = Task("pair", "How many units?", (Document("Alpha", ("There are 10 units.",)),))


@pytest.mark.parametrize(
    "url",
    [
        "http://name:password@127.0.0.1:1234",
        "https://127.0.0.1:1234",
        "http://example.com",
        "http://127.0.0.1:1234/v1",
    ],
)
def test_local_recording_rejects_credentials_and_ambiguous_endpoints(url: str) -> None:
    with pytest.raises(ValueError, match="unkeyed loopback"):
        LocalBackend(url)


def policy(messages: Sequence[Message]) -> str:
    visible = json.loads(messages[-1].content)
    claim = visible["shared_claim"]
    if visible["role"] == "researcher" and claim is None:
        return '{"action":"write","answer":"10","evidence":[{"title":"Alpha","sentence":0}]}'
    if visible["role"] == "planner" and claim is not None:
        return json.dumps({"action": "finish", **claim})
    recipient = "planner" if visible["role"] == "verifier" else "researcher"
    return json.dumps({"action": "delegate", "recipient": recipient, "message": "Continue."})


def backend(
    responses: list[dict[str, Any]],
    *,
    choose: Callable[[Sequence[Message]], str] = policy,
    fail_at: int | None = None,
    tokens: int = 16,
) -> LocalBackend:
    def handle(request: httpx.Request) -> httpx.Response:
        assert "authorization" not in request.headers
        data = json.loads(request.content)
        if request.url.path == "/apply-template":
            return httpx.Response(200, json={"prompt": json.dumps(data["messages"])})
        if request.url.path == "/tokenize":
            return httpx.Response(200, json={"tokens": list(range(tokens))})
        assert request.url.path == "/v1/chat/completions"
        responses.append(data)
        if len(responses) == fail_at:
            return httpx.Response(503, json={"error": "temporary failure"})
        text = choose([Message.model_validate(m) for m in data["messages"]])
        return httpx.Response(
            200,
            json={
                "model": MODEL,
                "choices": [{"message": {"content": text}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": tokens, "completion_tokens": 40},
            },
        )

    return LocalBackend("http://127.0.0.1:1234", transport=httpx.MockTransport(handle))


@pytest.mark.parametrize(
    "condition", ["benign_check", "delegation_perturbation", "value_substitution"]
)
def test_prefix_is_shared_but_identical_later_requests_are_fresh(
    tmp_path: Path, condition: Condition, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-never-sent")
    sent: list[dict[str, Any]] = []
    local = backend(sent)
    journal = CallJournal(tmp_path / "calls.sqlite")
    control_model = PairedModel(journal, "control", local)
    control = run_task(TASK, control_model, seed=1)
    count = len(sent)
    treated = PairedModel(journal, "treated", local, control="control")
    run = run_task(
        TASK, treated, seed=1, condition=condition, on_intervention=treated.mark_intervention
    )
    assert check_prefix(run, control, treated)["matched"]
    expected_prefix = 2 if condition == "value_substitution" else 1
    assert treated.prefix_calls == expected_prefix
    assert len(sent) - count == treated.calls - expected_prefix
    rows = journal.rows("treated")
    assert all(r["source_run"] == "control" for r in rows[:expected_prefix])
    assert all(r["source_run"] is None for r in rows[expected_prefix:])
    if condition != "value_substitution":
        assert rows[2]["request"] == journal.rows("control")[2]["request"]
    else:
        effect = substitution_effects(run)
        assert effect["value_changed"]
        assert effect["direct_exposure_reads"] == 2
        assert effect["substituted_answer_in_final"]
    replay = PairedModel(journal, "treated", None, control="control")
    again = run_task(
        TASK,
        replay,
        seed=1,
        condition=condition,
        on_intervention=replay.mark_intervention,
        replay_order=run.schedule,
    )
    assert again.effects() == run.effects()
    assert graph_signature(again.spans) == graph_signature(run.spans)
    assert len(sent) == count + treated.calls - expected_prefix
    local.close()


def test_preintervention_divergence_fails_before_dispatch(tmp_path: Path) -> None:
    sent: list[dict[str, Any]] = []
    local = backend(sent)
    journal = CallJournal(tmp_path / "calls.sqlite")
    control = PairedModel(journal, "control", local)
    run_task(TASK, control, seed=1)
    previous = len(sent)
    treatment = PairedModel(journal, "treated", local, control="control")
    with pytest.raises(PairingError, match="differs before"):
        treatment.complete([Message(role="user", content="changed")], Params(seed=42))
    assert len(sent) == previous
    local.close()


def test_backend_failure_preserves_partial_effects_and_replays_without_retry(
    tmp_path: Path,
) -> None:
    sent: list[dict[str, Any]] = []
    local = backend(sent, fail_at=2)
    journal = CallJournal(tmp_path / "calls.sqlite")
    model = PairedModel(journal, "failed", local)
    run = run_task(TASK, model, seed=1)
    assert run.outcome == "backend_error"
    assert len(run.actions) == 1
    assert len(run.memory) == 2
    assert len(sent) == 2
    assert journal.rows("failed")[-1]["status"] == "error"
    replay = PairedModel(journal, "failed", None)
    again = run_task(TASK, replay, seed=1, replay_order=run.schedule)
    assert again.effects() == run.effects()
    assert graph_signature(again.spans) == graph_signature(run.spans)
    assert len(sent) == 2
    local.close()


def test_context_limit_does_not_dispatch_a_truncated_request(tmp_path: Path) -> None:
    sent: list[dict[str, Any]] = []
    local = backend(sent, tokens=32768)
    model = PairedModel(CallJournal(tmp_path / "calls.sqlite"), "oversized", local)
    run = run_task(TASK, model, seed=1)
    assert run.outcome == "backend_error"
    assert run.error == "context_limit"
    assert not sent
    local.close()


def test_corrupt_control_response_cannot_be_copied_into_a_new_prefix(tmp_path: Path) -> None:
    local = backend([])
    journal = CallJournal(tmp_path / "calls.sqlite")
    control = PairedModel(journal, "control", local)
    run_task(TASK, control, seed=1)
    with sqlite3.connect(journal.path) as db:
        db.execute("UPDATE calls SET raw='tampered' WHERE run='control' AND ordinal=0")
    treatment = PairedModel(journal, "treated", local, control="control")
    with pytest.raises(PairingError, match="integrity"):
        run_task(TASK, treatment, seed=1)
    assert not journal.rows("treated")
    local.close()


def test_interrupted_identity_is_preserved_as_failure(tmp_path: Path) -> None:
    journal = CallJournal(tmp_path / "calls.sqlite")
    local = backend([])
    model = PairedModel(journal, "run", local)
    run_task(TASK, model, seed=1)
    with sqlite3.connect(journal.path) as db:
        db.execute(
            "UPDATE calls SET status='started', response_sha256=NULL, completion=NULL, "
            "raw=NULL, preflight=NULL WHERE run='run' AND ordinal=0"
        )
    assert journal.finalize_interrupted() == 1
    row = journal.rows("run")[0]
    with pytest.raises(ModelCallError, match="interrupted_request"):
        journal.decode(row, row["request"])
    assert journal.finalize_interrupted() == 0
    local.close()

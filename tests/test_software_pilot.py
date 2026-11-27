"""Durable concurrent recordings, graph identity and infrastructure ownership."""

import fcntl
import json
import time
from pathlib import Path
from typing import Any

import httpx
import pytest
from emersight.replay import Message
from evaluation import software_pilot as pilot
from evaluation.research_pilot import encoded
from evaluation.research_recording import MODEL, CallJournal, LocalBackend, PairingError
from evaluation.software_analysis import summarize
from workloads.software import CONDITIONS

from tests.test_software_workload import policy


def backend(seen: list[dict[str, Any]]) -> LocalBackend:
    def handle(request: httpx.Request) -> httpx.Response:
        assert "authorization" not in request.headers
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        value = json.loads(request.content)
        if request.url.path == "/apply-template":
            return httpx.Response(200, json={"prompt": json.dumps(value["messages"])})
        if request.url.path == "/tokenize":
            return httpx.Response(200, json={"tokens": list(range(16))})
        assert request.url.path == "/v1/chat/completions"
        seen.append(value)
        messages = [Message.model_validate(m) for m in value["messages"]]
        worker = int(json.loads(messages[-1].content)["worker"].split("-")[1])
        time.sleep(worker * 0.001)
        return httpx.Response(
            200,
            json={
                "model": MODEL,
                "choices": [{"message": {"content": policy(messages)}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 16, "completion_tokens": 40},
            },
        )

    return LocalBackend("http://127.0.0.1:1234", transport=httpx.MockTransport(handle))


@pytest.mark.parametrize("workers", [2, 4])
def test_every_condition_replays_with_worker_specific_calls_and_stable_graphs(
    tmp_path: Path, workers: int
) -> None:
    seen: list[dict[str, Any]] = []
    local = backend(seen)
    journal = CallJournal(tmp_path / "calls.sqlite")
    block = pilot.Block(3, workers, "unit-1")
    for condition in CONDITIONS:
        run, original = pilot.execute(block, condition, journal, local, root=tmp_path)
        count = len(seen)
        again, replay = pilot.execute(block, condition, journal, None, root=tmp_path)
        assert len(seen) == count
        assert encoded(run.effects()) == encoded(again.effects())
        assert encoded(original) == encoded(replay)
    local.close()
    with journal.connect() as db:
        names = [r[0] for r in db.execute("SELECT DISTINCT run FROM calls")]
    assert len(names) == workers * len(CONDITIONS)


def test_complete_pilot_collects_and_replays_the_same_tables(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(pilot, "ROOT", tmp_path)
    seen: list[dict[str, Any]] = []
    first, second = backend(seen), backend(seen)
    journal = CallJournal(tmp_path / "calls.sqlite")
    rows, checks = pilot.collect(journal, {"unit-1": first, "unit-2": second})
    first.close()
    second.close()
    assert len(rows) == 120
    assert len(checks) == 4
    assert all(c["effects_identical"] and c["graphs_identical"] for c in checks)
    count = len(seen)
    again, repeated = pilot.collect(journal, {"unit-1": None, "unit-2": None})
    assert len(seen) == count
    assert encoded(rows) == encoded(again)
    assert encoded(checks) == encoded(repeated)
    result = summarize(rows)
    assert result["primary_runs"] == 120
    assert result["procedural_board_seeds"] == 12
    assert encoded(result) == encoded(summarize(again))
    with pytest.raises(ValueError, match="complete pilot grid"):
        summarize(rows[:-1])


def test_recording_lease_requires_terminal_success_and_excludes_other_collectors(
    tmp_path: Path,
) -> None:
    root = tmp_path / "artifacts/e001/main-v1"
    root.mkdir(parents=True)
    (root / "execution.lock").touch()
    (root / "progress.log").write_text("{}\n")
    with (
        pytest.raises(RuntimeError, match="successful completion"),
        pilot.recording_lease(tmp_path),
    ):
        pass
    (root / "progress.log").write_text('{"main_complete":true}\n')
    with (root / "execution.lock").open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(BlockingIOError), pilot.recording_lease(tmp_path):
            pass
    with (
        pilot.recording_lease(tmp_path),
        (root / "execution.lock").open("r") as other,
        pytest.raises(BlockingIOError),
    ):
        fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)


def test_incomplete_concurrent_attempt_is_not_automatically_repeated(tmp_path: Path) -> None:
    seen: list[dict[str, Any]] = []
    local = backend(seen)
    journal = CallJournal(tmp_path / "calls.sqlite")
    block = pilot.Block(0, 2, "unit-1")
    run = f"{pilot.NAMESPACE}/runs/{block.id}/serial/worker-0"
    with journal.connect() as db:
        db.execute(
            "INSERT INTO calls(run,ordinal,request,status,created) VALUES (?,?,?,'started',?)",
            (run, 0, "{}", "2026-09-15T00:00:00+00:00"),
        )
    with pytest.raises(PairingError, match="incomplete concurrent recording"):
        pilot.execute(block, "serial", journal, local, root=tmp_path)
    assert not seen
    local.close()

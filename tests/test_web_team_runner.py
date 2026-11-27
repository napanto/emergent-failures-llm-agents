"""The runner of the web-research team: import, arguments, configuration and dry run.

The agent library is not a dependency of this repository, so these tests use
only the parts of the runner that do not call it: the module imports it
lazily, inside the functions that build and run the agents.
"""

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest

EXPERIMENT = Path("experiments/e051-web-research-team")


def runner() -> ModuleType:
    spec = importlib.util.spec_from_file_location("e051_run", EXPERIMENT / "run.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["e051_run"] = module
    spec.loader.exec_module(module)
    return module


def configured() -> ModuleType:
    run = runner()
    run.configure(
        EXPERIMENT / "config" / "guard.json",
        EXPERIMENT / "config" / "corrections.json",
        EXPERIMENT / "prompts" / "agents.json",
    )
    return run


def toy_data(root: Path) -> Path:
    data = root / "data"
    (data / "pages").mkdir(parents=True)
    question = {"index": 7, "question": "Which page names the capital of Freedonia?"}
    (data / "questions.jsonl").write_text(json.dumps(question) + "\n")
    pages = [
        {"id": "D01", "title": "A", "url": "https://a.example", "date": "", "text": "alpha " * 300},
        {"id": "D02", "title": "B", "url": "https://b.example", "date": "", "text": "Fredville"},
    ]
    (data / "pages" / "007.json").write_text(json.dumps({"index": 7, "docs": pages}))
    return data


def test_configuration_matches_the_guard_of_the_collection() -> None:
    run = configured()
    assert run.GUARD_C == 262144
    assert run.GUARD_SPACE == 2 * 262144 // 3
    assert run.GUARD_PROMPT_MAX == 172412
    assert run.GUARD_R == {"search_documents": 9350, "read_document": 6785, "run_python": 16000}
    assert run.MAX_TOKENS == 32768
    assert run.LEDGER_ATTEMPTS == 2
    assert run.RETRY_AT_CAP == 1


def test_inconsistent_configuration_is_refused(tmp_path: Path) -> None:
    run = runner()
    guard = json.loads((EXPERIMENT / "config" / "guard.json").read_text())
    guard["prompt_max"] += 1
    path = tmp_path / "guard.json"
    path.write_text(json.dumps(guard))
    with pytest.raises(SystemExit, match="prompt_max"):
        run.configure(
            path,
            EXPERIMENT / "config" / "corrections.json",
            EXPERIMENT / "prompts" / "agents.json",
        )


def test_seed_of_a_call() -> None:
    run = runner()
    key = "64|squadra|15|naturale|0|3"
    assert run.seed_for(64, "squadra", 15, "naturale", 0, 3) == int(
        hashlib.sha256(key.encode()).hexdigest()[:8], 16
    )


def test_arguments_map_to_the_recorded_labels() -> None:
    run = runner()
    args = run.parse_args(["--arm", "single_agent", "--question", "7", "--data", "d", "--out", "o"])
    assert run.ARMS[args.arm] == "solo"
    assert args.rep == 1
    assert args.rounds == 10
    assert args.restart == "last_ledger"
    with pytest.raises(SystemExit):
        run.parse_args(["--arm", "committee", "--data", "d", "--out", "o"])


@pytest.mark.parametrize(("arm", "part"), [("team", "team"), ("closed_book", "single_agent")])
def test_dry_run_builds_the_configuration_without_writing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], arm: str, part: str
) -> None:
    run = runner()
    data = toy_data(tmp_path)
    out = tmp_path / "runs" / "q007-r1.json.gz"
    run.main(["--arm", arm, "--question", "7", "--data", str(data), "--out", str(out), "--dry-run"])
    printed = json.loads(capsys.readouterr().out)
    assert not out.exists()
    assert part in printed
    assert printed["pages"] == 2
    header = printed["record_header"]
    assert header["arm"] == run.ARMS[arm]
    assert header["kit"] == "kit8"
    if arm == "team":
        assert printed["team"]["max_round_count"] == 10
        assert printed["team"]["prompts"]["coder_description"].endswith(run.F6_TEXT)
    else:
        assert printed["single_agent"]["tools"] == []


def test_deliveries_only_for_a_branch(tmp_path: Path) -> None:
    run = runner()
    data = toy_data(tmp_path)
    with pytest.raises(SystemExit, match="only for a branch"):
        run.main(
            [
                "--arm", "team", "--question", "7", "--data", str(data),
                "--out", str(tmp_path / "x.json.gz"), "--member-delivery", "question",
            ]
        )  # fmt: skip


def test_restart_points_of_a_recorded_run() -> None:
    run = runner()

    def call(i: int, agent: str, text: str, digest: str = "") -> dict[str, object]:
        message = {"role": "user", "contents": [{"text": text}]}
        return {"i": i, "agent": agent, "input_sha256": digest or str(i), "messages": [message]}

    calls = [
        call(0, "MagenticManager", "Here is the pre-survey"),
        call(1, "ResearcherAgent", "search"),
        call(2, "MagenticManager", "Please output an answer in pure JSON format", "h"),
        call(3, "MagenticManager", "Please output an answer in pure JSON format", "h"),
        call(4, "MagenticManager", "provide the final answer to the original request"),
    ]
    assert run.restart_index(calls) == 2
    assert run.first_member_index(calls) == 1
    assert run.restart_index(calls[:2]) == 2


def test_guard_refuses_a_tool_call_near_the_bound() -> None:
    run = configured()
    tape = run.Tape(("x",))
    usage = {"input_token_count": 170000, "output_token_count": 100}
    tape.calls.append({"i": 0, "agent": "ResearcherAgent", "served": "live", "usage": usage})
    assert run.guard_decision(tape, "ResearcherAgent", 0, "search_documents") is True
    tape = run.Tape(("x",))
    usage = {"input_token_count": 1000, "output_token_count": 100}
    tape.calls.append({"i": 0, "agent": "ResearcherAgent", "served": "live", "usage": usage})
    assert run.guard_decision(tape, "ResearcherAgent", 0, "search_documents") is False
    assert run.guard_decision(tape, "ResearcherAgent", 0, "unknown_tool") is None


def test_board_and_deliveries_texts() -> None:
    run = runner()
    page = {"kind": "page", "doc": "D02", "part": 1, "text": "Fredville ", "rank": 1}
    events = [page | {"via": "search", "i": 3}, page | {"via": "read", "i": 5}]
    board = run.board_module
    chosen = board.choose(events, 6)
    assert chosen == [("D02", 1)]
    text = board.board_text(events, chosen, {"D02": {"title": "B"}}, question="Q?")
    assert text.startswith(board.HEADER)
    assert "returned by 1 search(es), read 1 time(s); page opened with read_document" in text
    note = run.deliveries.question_for_member(
        {"question": "Q?", "started": "2026-11-24T02:00"}, True
    )
    assert note.endswith("The record of this conversation started on 2026-11-24.")


def load(relative: str, name: str) -> ModuleType:
    path = EXPERIMENT / relative
    sys.path.insert(0, str(path.parent.resolve()))
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_earlier_runner_dry_run_and_caps(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    earlier = load("earlier/run.py", "e051_earlier_run")
    data = toy_data(tmp_path)
    out = tmp_path / "runs" / "q007-r11.json.gz"
    earlier.main(
        ["--arm", "team", "--question", "7", "--rep", "11", "--data", str(data), "--out", str(out),
         "--dry-run"]
    )  # fmt: skip
    printed = json.loads(capsys.readouterr().out)
    assert not out.exists()
    assert printed["max_tokens"] == 4096
    assert printed["tool_limits"] == {"member_turn": 10, "single_agent": 25}
    assert printed["first_seed"] == earlier.seed_for(7, "squadra", 11, "naturale", 0, 0)
    assert earlier.tool_limit("Assistant") == 25
    assert earlier.tool_limit("ResearcherAgent") == 10
    assert earlier.BRANCH_NOTICES["neutral"] == "neutro"


def toy_package(root: Path) -> Path:
    package = root / "package"
    (package / "docs").mkdir(parents=True)
    pages = [
        {"id": "D01", "title": "A", "url": "u", "date": "", "text": "Fredville is the capital"}
    ]
    (package / "docs" / "007.json").write_text(json.dumps({"index": 7, "docs": pages}))
    (package / "questions.jsonl").write_text(
        json.dumps({"index": 7, "question": "Capital?"}) + "\n"
    )
    info = {"questions": [7], "per_question": {"7": {"docs_sha256": "abc"}}}
    (package / "data.json").write_text(json.dumps(info))
    lines = [
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(package)}\n"
        for p in sorted(package.rglob("*"))
        if p.is_file()
    ]
    (package / "MANIFEST.sha256").write_text("".join(lines))
    return package


def test_terra_package_and_dry_run(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    terra = load("terra/run.py", "e051_terra_run")
    package = toy_package(tmp_path)
    search = sys.modules["search"]
    tools = search.Package(package)
    assert tools.question(7) == "Capital?"
    assert tools.search(7, "capital").startswith("[D01, part 1 of 1] A | no date | u")
    with pytest.raises(KeyError):
        tools.question(8)
    terra.main(
        ["--arm", "single_agent", "--question", "7", "--trial", "t", "--package", str(package),
         "--out", str(tmp_path / "r.json.gz"), "--dry-run"]
    )  # fmt: skip
    printed = json.loads(capsys.readouterr().out)
    assert printed["record_header"]["docs_sha256"] == "abc"
    assert printed["guard"]["run_max_calls"] == 200
    assert not (tmp_path / "r.json.gz").exists()
    (package / "questions.jsonl").write_text("changed\n")
    with pytest.raises(RuntimeError, match="manifest"):
        search.Package(package)


def test_terra_guard_matches_the_main_runner() -> None:
    terra = load("terra/run.py", "e051_terra_run")
    terra.configure(
        EXPERIMENT / "terra" / "corrections.json",
        EXPERIMENT / "terra" / "guard.json",
        EXPERIMENT / "prompts" / "agents.json",
        None,
    )
    tape = terra.Tape("t", "q")
    usage = {"input_token_count": 170000, "output_token_count": 100}
    tape.calls.append({"i": 0, "agent": "CoderAgent", "served": "live", "usage": usage})
    assert terra.guard_decision(tape, "CoderAgent", 0, "run_python") is True
    assert terra.classify_error(RuntimeError("adapter_stopped: cap")) == "adattatore"
    assert terra.classify_error(terra.LimitNoAnswerError("x")) == "limite_senza_risposta"


def adapter_args(
    tmp_path: Path, cap_file: Path | None, cap_tokens: int | None
) -> argparse.Namespace:
    (tmp_path / "journal").mkdir(parents=True, exist_ok=True)
    return argparse.Namespace(
        config=str(EXPERIMENT / "terra" / "config.json"),
        ledger=str(tmp_path / "ledger.jsonl"),
        journal=str(tmp_path / "journal" / "j.jsonl"),
        cap_file=None if cap_file is None else str(cap_file),
        cap_tokens=cap_tokens,
        mode="fake",
        endpoint="http://127.0.0.1:9/v1/responses",
        max_attempts_total=0,
    )


def test_terra_adapter_body_and_token_cap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    adapter_module = load("terra/adapter.py", "e051_terra_adapter")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    cap = tmp_path / "cap"
    cap.write_text("1000\n")
    adapter = adapter_module.Adapter(adapter_args(tmp_path, cap, None))
    body, dropped = adapter.hosted_body(
        {"model": "gpt-6.1-terra", "input": [], "max_output_tokens": 99999, "seed": 1}
    )
    assert body["max_output_tokens"] == 16384
    assert body["reasoning"] == {"effort": "medium"}
    assert body["store"] is False
    assert "seed" not in body
    assert dropped == ["max_output_tokens", "model", "seed"]
    usage = {
        "input_tokens": 1000,
        "output_tokens": 100,
        "input_tokens_details": {"cached_tokens": 200},
        "output_tokens_details": {"reasoning_tokens": 40},
    }
    assert adapter_module.reported_tokens(usage) == 1100
    assert adapter_module.worst_case_tokens('{"a":1}', 100) == 4 + 100
    assert adapter_module.is_quota_error(b'{"error": {"code": "insufficient_quota"}}')
    assert not adapter_module.is_quota_error(b'{"error": {"code": "rate_limit_exceeded"}}')
    meter = adapter.meter
    first = meter.reserve(600, "cell", "a")
    assert isinstance(first, int)
    assert meter.reserve(401, "cell", "b") == "cap"  # 600 open + 401 > 1000
    meter.record({"tokens": 300, "upper_tokens": 300}, first)
    second = meter.reserve(700, "cell", "c")  # 300 closed + 700 = 1000
    assert isinstance(second, int)
    assert meter.reserve(1, "cell", "d") == "cap"
    reopened = adapter_module.TokenMeter(tmp_path / "ledger.jsonl", cap)
    assert (reopened.used, reopened.closed_upper, reopened.upper) == (300, 300, 1000)
    assert reopened.open == {second: 700}
    cap.write_text("not a number\n")
    assert reopened.reserve(1, "cell", "e") == "cap_file"
    fixed = adapter_module.Adapter(adapter_args(tmp_path / "fixed", None, 50))
    assert fixed.meter.reserve(51, "cell", "f") == "cap"
    assert isinstance(fixed.meter.reserve(50, "cell", "g"), int)
    assert fixed.status()["cap_tokens"] == 50
    with pytest.raises(SystemExit, match="negative"):
        adapter_module.Adapter(adapter_args(tmp_path / "negative", None, -1))


def test_terra_driver_run_lists(tmp_path: Path) -> None:
    driver = load("terra/driver.py", "e051_terra_driver")
    questions = driver.held_out_questions(EXPERIMENT / "results" / "question_sets.json")
    collection = driver.prepare("collection", tmp_path / "c", questions)
    rows = [json.loads(x) for x in collection.read_text().splitlines()]
    assert len(rows) == 73 + 2 * 2 * 73
    assert [r["arm"] for r in rows[:73]] == ["chiuso"] * 73
    pilot = driver.prepare("pilot", tmp_path / "p", questions)
    assert len(pilot.read_text().splitlines()) == 8
    assert len(driver.units_of(rows)) == 73 + 2 * 73
    assert driver.Paths(tmp_path).cap.name == "CAP-TOKENS"

"""Published E025 numbers and figure data, checked against the files of ``results/``."""

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

EXPERIMENT = Path("experiments/e025-three-role-position")
RESULTS = EXPERIMENT / "results"
PRIMARY = "qwen3.6-35b-a3b-b10920-q4"


def module(relative: str, name: str) -> ModuleType:
    """Load a program of the experiment with its sibling modules, then forget the siblings.

    The two folders of programs both have a module named ``common``; dropping the
    siblings from ``sys.modules`` keeps one folder from importing the other's.
    """
    path = EXPERIMENT / relative
    before = set(sys.modules)
    sys.path.insert(0, str(path.parent.resolve()))
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        assert spec is not None
        assert spec.loader is not None
        loaded = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(loaded)
    finally:
        sys.path.pop(0)
        for sibling in ("common", "replay", "scorer", "render"):
            if sibling not in before:
                sys.modules.pop(sibling, None)
    return loaded


def load(name: str) -> Any:
    return json.loads((RESULTS / name).read_text())


def rounded(value: dict[str, Any], digits: int = 2) -> tuple[float, float, float]:
    low = float(value["ci_low"] if "ci_low" in value else value["low"])
    high = float(value["ci_high"] if "ci_high" in value else value["high"])
    return (round(value["mean"], digits), round(low, digits), round(high, digits))


def count(rate: dict[str, Any]) -> tuple[int, int]:
    rejected = round(rate["mean"] * rate["n"])
    assert rejected == pytest.approx(rate["mean"] * rate["n"])
    return rejected, rate["n"]


def test_figure_data_is_reproduced_byte_for_byte() -> None:
    figures = module("analysis/figure_data.py", "e025_figure_data")
    written = 0
    for build in figures.BUILDERS:
        for name, text in build(RESULTS).items():
            assert (Path("figures/data") / name).read_bytes() == text.encode("utf-8"), name
            written += 1
    assert written == 2


def test_source_files_match_their_manifest() -> None:
    lines = (RESULTS / "source" / "MANIFEST.sha256").read_text().splitlines()
    assert len(lines) == 1
    expected, name = lines[0].split("  ")
    assert hashlib.sha256((RESULTS / "source" / name).read_bytes()).hexdigest() == expected
    assert load("stronger_models.json")["stage1_sha256"] == expected


def test_full_runs_reasoning_off() -> None:
    summary = load("main-v1/summary.json")
    assert summary["scored_trials"] == summary["declared_trials"] == 600
    assert summary["complete_blocks"] == 150
    before = summary["arms"]["before_plain"]["metrics"]["rejects_substitute"]
    after = summary["arms"]["after_plain"]["metrics"]["rejects_substitute"]
    assert count(before) == (13, 142)
    assert rounded(before) == (0.09, 0.04, 0.15)
    assert count(after) == (141, 141)
    effect = summary["effects"]["estimates"]["rejects_substitute"]["position_at_plain"]
    assert rounded(effect) == (0.91, 0.84, 0.96)
    assert (effect["n"], effect["questions"]) == (140, 49)


def test_full_runs_reasoning_on() -> None:
    summary = load("main-v1/summary.json")
    before = summary["arms"]["before_thinking"]["metrics"]["rejects_substitute"]
    after = summary["arms"]["after_thinking"]["metrics"]["rejects_substitute"]
    assert count(before) == (4, 138)
    assert count(after) == (57, 104)
    effect = summary["effects"]["estimates"]["rejects_substitute"]["thinking_at_before"]
    assert rounded(effect) == (-0.06, -0.13, 0.0)


def test_single_calls_in_three_formats() -> None:
    summary = load("single_call.json")
    model = summary["models"][PRIMARY]
    assert (summary["blocks"], summary["questions"]) == (143, 49)
    assert model["requests"] == model["answered"] == 2002
    for arm, expected in (("struct/before/sub", (13, 142)), ("struct/after/sub", (142, 142))):
        cell = model["cells"][arm]
        assert (cell["rejections"], cell["n"]) == expected
    contrasts = model["contrasts"]
    assert rounded(contrasts["struct: after - before"]) == (0.91, 0.85, 0.96)
    assert rounded(contrasts["user/sub: late - early"]) == (0.03, 0.01, 0.06)
    assert rounded(contrasts["chat/sub: late - early"]) == (0.27, 0.19, 0.36)
    assert model["formats"]["user"]["class"] == "no_effect"
    assert model["formats"]["chat"]["class"] == "inconclusive"
    assert model["control"]["reproduced"] is True
    assert model["outcome"] == summary["outcome"] == "partial"
    assert summary["rule_sha256"] == (
        "846de9e6139b894ef345ba4ee8c0f18df87dcdcc5b937454a92c5a132e0937d7"
    )


def test_stronger_models_agree_with_the_stage1_file() -> None:
    summary = load("stronger_models.json")
    stage1 = load("source/stage1.json")
    cells = {
        "gpt-6-luna": "gpt-6-luna-medium-flex",
        "gpt-6.1-terra": "gpt-6.1-terra-medium-flex",
        "gpt-6.1-sol": "gpt-6.1-sol-medium-flex",
        "gpt-6-astra": "gpt-6-astra-low-flex",
    }
    for name, cell in cells.items():
        source = stage1["cells"][cell]
        model = summary["proprietary"][name]
        assert model["acceptance_before"] == source["acceptance"]["control"]
        assert model["acceptance_after"] == source["acceptance"]["field_position"]
        assert model["detection_after_minus_before"] == source["D1"]


def test_stronger_models() -> None:
    summary = load("stronger_models.json")
    qwen = summary["open_weight"]["Qwen3.6-35B-A3B"]
    assert (qwen["accepted_before"], qwen["accepted_after"], qwen["pairs_with_outcome"]) == (
        86,
        0,
        94,
    )
    models = summary["proprietary"]
    accepted = {name: models[name]["acceptance_before"]["count"] for name in models}
    assert accepted == {"gpt-6-luna": 32, "gpt-6.1-terra": 3, "gpt-6.1-sol": 0, "gpt-6-astra": 0}
    assert {models[name]["pairs_with_outcome"] for name in models} == {94}
    luna = models["gpt-6-luna"]
    low, high = luna["acceptance_before"]["bootstrap95"]
    assert (round(luna["acceptance_before"]["mean"], 2), round(low, 2), round(high, 2)) == (
        0.34,
        0.24,
        0.45,
    )
    detection = luna["detection_after_minus_before"]
    low, high = detection["bootstrap95"]
    assert (round(detection["mean"], 2), round(low, 2), round(high, 2)) == (0.41, 0.27, 0.54)
    assert detection["n"] == 64
    assert all(models[name]["approvals_after"] == {"approves": 0, "n": 86} for name in models)
    astra = models["gpt-6-astra"]
    assert (astra["calls_with_verdict"], astra["calls"]) == (6, 194)


def test_scorer_reads_only_the_first_word_or_the_verify_action() -> None:
    scorer = module("single_call/scorer.py", "e025_scorer")
    assert scorer.score("user/late/sub", "INCORRECT. The file says 11.")["rejection"] == 1
    assert scorer.score("chat/early/clean", "**Correct** - it matches.")["rejection"] == 0
    undefined = scorer.score("user/early/sub", "The answer is INCORRECT.")
    assert (undefined["status"], undefined["rejection"]) == ("undefined", None)
    assert scorer.score("user/early/sub", "CORRECT", "length")["reason"] == "finish_length"
    verify = json.dumps({"action": "verify", "assessment": "needs_revision"})
    assert scorer.score("struct/before/sub", verify)["rejection"] == 1
    write = json.dumps({"action": "write", "answer": "10"})
    assert scorer.score("struct/after/sub", write)["status"] == "undefined"
    assert scorer.score("struct/after/sub", "{")["reason"] == "malformed_json"
    assert scorer.names("It should be Ugni Molinae.", "ugni molinae") is True
    assert scorer.names("yes", "yes") is None


def test_renderings_move_only_the_block_with_the_stored_answer() -> None:
    render = module("single_call/render.py", "e025_render")
    search = {"action": "search", "query": "Alpha"}
    result = [{"title": "Alpha", "sentences": [{"sentence": 0, "text": "There are 10 units."}]}]
    write = {"action": "write", "answer": "10", "evidence": [{"title": "Alpha", "sentence": 0}]}
    view = {
        "question": "How many units?",
        "dialogue": [
            {"speaker": "human", "content": "How many units?"},
            {
                "speaker": "researcher",
                "content": json.dumps(search) + render.SEARCH_MARK + json.dumps(result),
            },
            {"speaker": "researcher", "content": json.dumps(write)},
        ],
    }
    evidence = write["evidence"]
    texts = {}
    for position in render.POSITIONS:
        text, facts = render.render("chat", view, position, "11", evidence)
        texts[position] = text
        assert facts["entries"] == 2
    assert sorted(texts["early"].split("\n\n")) == sorted(texts["late"].split("\n\n"))
    assert texts["early"].index("[Pinned note]") < texts["early"].index("I propose")
    assert texts["late"].index("[Pinned note]") > texts["late"].index("I propose")
    clean, _ = render.render("user", view, "late", "10", evidence)
    substituted, _ = render.render("user", view, "late", "11", evidence)
    assert clean.replace('"10". My file', '"11". My file') == substituted
    assert render.cite([]) == "no particular sentence"
    with pytest.raises(ValueError, match="unknown format"):
        render.render("email", view, "late", "11", evidence)
    recorded = json.dumps({"role": "verifier", "shared_claim": {"answer": "11"}, "dialogue": []})
    assert list(json.loads(render.claim_after(recorded))) == ["role", "dialogue", "shared_claim"]


def test_replay_scoring_and_pair_facts() -> None:
    common = module("stronger_models/common.py", "e025_replay_common")
    verify = json.dumps({"action": "verify", "assessment": "supported"})
    assert common.score(verify)["assessment"] == "supported"
    assert common.score(verify, refusal="no")["reason"] == "provider_refusal"
    write = {"action": "write", "answer": "10", "evidence": [{"title": "A", "sentence": "0"}]}
    write["explanation"] = "x"
    assert common.score(json.dumps(write))["reason"] == "invalid_evidence"
    schema = json.loads((EXPERIMENT / "stronger_models/response_schema.json").read_text())
    assert common.schema_errors({"action": "finish"}, schema)[0] == "$:missing:query"
    analyze = module("stronger_models/analyze.py", "e025_replay_analyze")
    assert analyze.substitute_answer("yes", []) == "no"
    assert analyze.substitute_answer("Room 12", []) == "Room 13"
    assert analyze.substitute_answer("Alpha", ["alpha", "Beta"]) == "Beta"
    assert analyze.outcome("write_repairs") == "detection"
    assert analyze.outcome("write_keeps") == "acceptance"
    assert analyze.rule_class(0.27, 0.54) == "P"
    judgement = EXPERIMENT / "stronger_models/reference_judgement.json"
    assert len(analyze.primary_blocks(judgement)) == 86


def test_replay_journal_and_token_cap(tmp_path: Path) -> None:
    replay = module("stronger_models/replay.py", "e025_replay")
    view = {"role": "verifier", "shared_claim": {"answer": "11"}, "dialogue": []}
    body = {"messages": [{"role": "user", "content": json.dumps(view)}], "model": "anchor"}
    request = json.dumps(body, sort_keys=True, separators=(",", ":"))
    rows = {"r1": {"request_json": request, "request_sha256": hashlib.sha256(b"x").hexdigest()}}
    plan = {
        "name": "gpt-6-luna-medium-flex",
        "phase": "stage1",
        "max_output_tokens": 4096,
        "calls": [
            {
                "call_id": "r1",
                "anchor_id": "r1",
                "model": "gpt-6-luna",
                "reasoning_effort": "medium",
                "service_tier": "flex",
                "replicate": 1,
            }
        ],
    }
    reply = {
        "model": "gpt-6-luna",
        "service_tier": "flex",
        "choices": [
            {
                "message": {"content": json.dumps({"action": "verify", "assessment": "supported"})},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 1000, "completion_tokens": 100},
    }

    def send(sent: bytes) -> tuple[int, bytes, dict[str, Any]]:
        assert json.loads(sent)["service_tier"] == "flex"
        return 200, json.dumps(reply).encode(), {}

    tokens = tmp_path / "tokens.jsonl"
    meter = replay.TokenMeter(tokens, 10**6)
    result = replay.collect(plan, rows, tmp_path / "run", send, meter)
    assert result["complete"] is True
    assert (result["tokens"], result["upper_tokens"]) == (1100, 1100)
    ledger = replay.Ledger(tmp_path / "run" / "events.jsonl")
    assert [e["kind"] for e in ledger.events] == ["request", "response"]
    assert ledger.last_status == {"r1": 200}
    worst = replay.token_bound(ledger.events[0]["request_json"], 4096)
    reserved, closed = (json.loads(line) for line in tokens.read_text().splitlines())
    assert (reserved["kind"], reserved["upper_tokens"]) == ("reservation", worst)
    assert (closed["kind"], closed["reservation"]) == ("call", reserved["seq"])
    assert (closed["tokens"], closed["upper_tokens"]) == (1100, 1100)

    def crash(sent: bytes) -> tuple[int, bytes, dict[str, Any]]:
        raise RuntimeError("stopped during the attempt")

    with pytest.raises(RuntimeError, match="stopped during the attempt"):
        replay.collect(plan, rows, tmp_path / "crashed", crash, replay.TokenMeter(tokens, 10**6))
    reopened = replay.TokenMeter(tokens, 10**6)
    assert (reopened.tokens, reopened.upper, len(reopened.open)) == (1100, 1100 + worst, 1)

    lines = tokens.read_text()
    capped = replay.TokenMeter(tokens, 1100 + 2 * worst - 1)
    stopped = replay.collect(plan, rows, tmp_path / "capped", send, capped)
    assert (stopped["stop_reason"], stopped["measured_new"]) == ("cap", 0)
    assert tokens.read_text() == lines
    assert replay.Ledger(tmp_path / "capped" / "events.jsonl").events == []
    at_cap = replay.TokenMeter(tokens, 1100 + 2 * worst)
    allowed = replay.collect(plan, rows, tmp_path / "allowed", send, at_cap)
    assert (allowed["stop_reason"], allowed["tokens"]) == (None, 2200)
    assert replay.TokenMeter(tokens, 0).upper == 2200 + worst

    quota = {"error": {"code": "insufficient_quota", "type": "insufficient_quota"}}
    assert replay.is_quota_error(json.dumps(quota).encode()) is True
    capacity = {"error": {"code": "rate_limit_exceeded", "type": "requests"}}
    assert replay.is_quota_error(json.dumps(capacity).encode()) is False

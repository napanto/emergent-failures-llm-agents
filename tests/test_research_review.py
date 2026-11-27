"""Explicit approval and reachable interventions in the revised research contract."""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from emersight.instrument.context import Agent
from emersight.instrument.langgraph import LangGraphAdapter
from emersight.replay import Message, ScriptedModel
from evaluation.research_graph import analyze_graphs
from evaluation.research_pilot import Block, Study, execute
from evaluation.research_recording import CallJournal
from workloads.corpus import CorpusCase, Evidence, Reference
from workloads.research import parse_action, run_task

from tests.test_research_recording import TASK, backend


def reviewed_policy(messages: Sequence[Message]) -> str:
    visible = json.loads(messages[-1].content)
    if visible["ready_to_finish"]:
        return '{"action":"finish"}'
    if not visible["inspected_documents"]:
        return '{"action":"search","query":"Alpha"}'
    if visible["role"] == "researcher" and visible["shared_claim"] is None:
        return json.dumps(
            {
                "action": "write",
                "answer": "10",
                "evidence": [{"title": "Alpha", "sentence": 0}],
                "explanation": "The supplied count.",
            }
        )
    if visible["role"] == "verifier" and visible["shared_claim"] is not None:
        return json.dumps(
            {
                "action": "verify",
                "assessment": "supported",
                "explanation": "The draft has been checked.",
            }
        )
    recipient = "researcher" if visible["shared_claim"] is None else "verifier"
    return json.dumps({"action": "delegate", "recipient": recipient, "message": "Continue."})


def test_first_write_is_reachable_even_when_seed_targets_another_role() -> None:
    run = run_task(
        TASK, ScriptedModel(reviewed_policy), seed=0, version=4, condition="value_substitution"
    )
    assert run.intervention["applied"] == 1
    assert run.intervention["target"] == "researcher"
    assert run.intervention["ordinal"] == 1
    assert run.final is not None
    assert run.final["answer"] == "11"
    assert not any("invalid_action" in a for a in run.actions)


def test_reviewed_finish_uses_the_actual_approved_store_value() -> None:
    run = run_task(TASK, ScriptedModel(reviewed_policy), seed=0, version=4)
    assert run.outcome == "finished"
    assert run.final == {"answer": "10", "evidence": [{"title": "Alpha", "sentence": 0}]}
    assert [a["action"]["action"] for a in run.actions] == ["search", "write", "verify", "finish"]
    assert run.actions[2]["reviewed_version"] == 1


def test_a_write_after_approval_requires_a_new_review() -> None:
    observed: list[dict[str, Any]] = []

    def policy(messages: Sequence[Message]) -> str:
        visible = json.loads(messages[-1].content)
        observed.append(visible)
        claim = visible["shared_claim"]
        if visible["role"] == "planner" and visible["ready_to_finish"] and claim["answer"] == "10":
            return '{"action":"write","answer":"20","evidence":[{"title":"Alpha","sentence":0}]}'
        if visible["role"] == "researcher" and claim is not None and claim["answer"] == "20":
            assert not visible["ready_to_finish"]
            assert "finish" not in visible["available_actions"]
            return '{"action":"finish"}'
        return reviewed_policy(messages)

    run = run_task(TASK, ScriptedModel(policy), seed=0, version=4)
    assert run.outcome == "finished"
    assert run.final is not None
    assert run.final["answer"] == "20"
    assert sum("invalid_action" in a for a in run.actions) == 1
    assert [a["reviewed_version"] for a in run.actions if "reviewed_version" in a] == [1, 2]


def test_verification_is_not_available_to_another_role() -> None:
    run = run_task(
        TASK,
        ScriptedModel(lambda _: '{"action":"verify","assessment":"supported"}'),
        seed=0,
        version=4,
        max_turns=3,
    )
    assert run.outcome == "turn_limit"
    assert all("invalid_action" in a for a in run.actions)
    assert parse_action('{"action":"finish"}', TASK, version=4).action == "finish"


def test_uninspected_evidence_cannot_be_declared_as_a_supported_claim() -> None:
    def policy(messages: Sequence[Message]) -> str:
        visible = json.loads(messages[-1].content)
        if visible["role"] == "planner":
            return '{"action":"write","answer":"10","evidence":[{"title":"Alpha","sentence":0}]}'
        if visible["role"] == "researcher":
            return '{"action":"write","answer":"10"}'
        return '{"action":"verify","assessment":"supported"}'

    run = run_task(TASK, ScriptedModel(policy), seed=0, version=4, max_turns=3)
    assert "returned by search" in run.actions[0]["error"]
    assert "approval requires" in run.actions[2]["error"]
    assert run.final is None


def test_revised_runs_are_isolated_and_replay_all_effects_and_scores(tmp_path: Path) -> None:
    case = CorpusCase(TASK, Reference("10", (Evidence("Alpha", 0),)), "bridge")
    block = Block(case, 0, "unit-1")
    study = Study(tmp_path / "new", tmp_path / "results", "revision-test", 4)
    journal = CallJournal(tmp_path / "calls.sqlite")
    local = backend([], choose=reviewed_policy)
    control, _ = execute(block, "control", journal, local, study=study)
    treated, original = execute(
        block, "value_substitution", journal, local, control=control, study=study
    )
    local.close()
    replay, metadata = execute(
        block, "value_substitution", journal, None, control=control, study=study
    )
    assert replay.effects() == treated.effects()
    assert metadata == original
    assert original["row"]["effects"]["value_changed"]
    assert original["row"]["task"]["answer_em"] == 0
    with journal.connect() as db:
        names = [r[0] for r in db.execute("SELECT DISTINCT run FROM calls")]
    assert len(names) == 2
    assert all(name.startswith("revision-test/") for name in names)


def test_application_identity_is_independent_of_incorrect_trace_labels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(LangGraphAdapter, "agent", lambda self, name: Agent(f"wrong-{name}", name))
    run = run_task(TASK, ScriptedModel(reviewed_policy), seed=0, version=4)
    assert run.outcome == "finished"
    assert {event.agent for event in run.memory} == {"planner", "researcher", "verifier"}
    assert all(not action["agent"].startswith("wrong-") for action in run.actions)
    with pytest.raises(ValueError, match="memory event identity differs"):
        analyze_graphs(run)

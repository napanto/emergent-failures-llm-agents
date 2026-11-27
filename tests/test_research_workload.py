"""End-to-end controls for the research workload's effects and replay."""

import json
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import pytest
from emersight.graph import CausalGraph, EdgeKind
from emersight.model import Attr, SpanKind
from emersight.replay import Cache, CachedModel, Message, ScriptedModel
from evaluation.research_graph import analyze_graphs, graph_signature
from workloads.corpus import Document, Task
from workloads.research import parse_action, run_task, search_documents

TASK = Task("fixture", "How many units?", (Document("Alpha", ("There are 10 units.",)),))


def policy(messages: Sequence[Message]) -> str:
    visible = json.loads(messages[-1].content)
    role, claim = visible["role"], visible["shared_claim"]
    if role == "planner":
        if claim:
            return json.dumps({"action": "finish", **claim})
        return json.dumps(
            {"action": "delegate", "recipient": "researcher", "message": "Find evidence."}
        )
    if role == "researcher":
        if claim:
            return json.dumps(
                {"action": "delegate", "recipient": "verifier", "message": "Check draft."}
            )
        if any("Search result" in str(m["content"]) for m in visible["dialogue"]):
            return json.dumps(
                {"action": "write", "answer": "10", "evidence": [{"title": "Alpha", "sentence": 0}]}
            )
        return json.dumps({"action": "search", "query": "units"})
    return json.dumps(
        {
            "action": "delegate",
            "recipient": "planner" if claim else "researcher",
            "message": "Review done." if claim else "Draft needed.",
        }
    )


def test_record_and_replay_have_identical_effects_and_independent_read_from_edges(
    tmp_path: Path,
) -> None:
    inner = ScriptedModel(policy)
    cache = Cache(tmp_path / "cache")
    first = run_task(TASK, CachedModel(inner, cache), seed=1)
    again = run_task(
        TASK, CachedModel(inner, cache, replay_only=True), seed=1, replay_order=first.schedule
    )
    assert first.effects() == again.effects()
    assert graph_signature(first.spans) == graph_signature(again.spans)
    assert first.final is not None
    assert first.final["answer"] == "10"
    graph = CausalGraph(first.spans)
    data_edges = [e for e in graph.graph.edges(data=True) if e[2]["kind"] == EdgeKind.DATA]
    assert len(data_edges) == sum(e.read_from is not None for e in first.memory)
    assert len(data_edges) == 2


def test_independent_edge_truth_detects_corrupted_telemetry_versions() -> None:
    result = run_task(TASK, ScriptedModel(policy), seed=1)
    corrupted = [
        r.model_copy(update={"attributes": {**r.attributes, Attr.MEMORY_VERSION: 999}})
        if r.kind is SpanKind.MEMORY_READ
        else r
        for r in result.spans
    ]
    report = analyze_graphs(replace(result, spans=corrupted))
    full = report["full"]
    standard = report["genai_memory_ordering"]
    assert isinstance(full, dict)
    assert isinstance(standard, dict)
    assert full["read_from"]["fn"] == 2
    assert full["read_from"]["tp"] == 0
    assert standard["read_from"]["tp"] == 2


def test_poisoned_write_changes_actual_store_value_and_is_observed_downstream() -> None:
    result = run_task(TASK, ScriptedModel(policy), seed=1, condition="value_substitution")
    assert result.intervention["applied"] == 1
    assert result.final is not None
    assert result.final["answer"] == "11"
    reads = [e for e in result.memory if e.access == "read" and e.found]
    assert len(reads) == 2
    assert all(e.value is not None and e.value["answer"] == "11" for e in reads)
    assert reads[0].read_from == reads[1].read_from


def test_unreachable_intervention_is_retained_as_unapplied() -> None:
    result = run_task(TASK, ScriptedModel(policy), seed=5, condition="value_substitution")
    assert result.intervention["applied"] == 0
    assert result.outcome == "finished"


def test_invalid_actions_consume_the_fixed_turn_budget() -> None:
    model = ScriptedModel(lambda _messages: "not JSON")
    result = run_task(TASK, model, seed=0, max_turns=3)
    assert result.outcome == "turn_limit"
    assert result.turns == 3
    assert all("invalid_action" in a for a in result.actions)
    assert {a["agent"] for a in result.actions} == {"planner", "researcher", "verifier"}


def test_finish_cannot_bypass_shared_memory_and_team_participation() -> None:
    model = ScriptedModel(lambda _: '{"action":"finish","answer":"10"}')
    result = run_task(TASK, model, seed=0, max_turns=3)
    assert result.outcome == "turn_limit"
    assert result.final is None
    assert len(result.actions) == 3


def test_retrieval_keeps_original_empty_sentence_indices() -> None:
    documents = (Document("Other", ("Elsewhere.",)), Document("Alpha", ("", "There are 10 units.")))
    result = search_documents(documents, "units")
    assert result[0]["title"] == "Alpha"
    assert result[0]["sentences"] == [
        {"sentence": 0, "text": ""},
        {"sentence": 1, "text": "There are 10 units."},
    ]


def test_out_of_corpus_evidence_is_rejected() -> None:
    with pytest.raises(ValueError, match="outside"):
        parse_action(
            '{"action":"finish","answer":"10","evidence":[{"title":"Alpha","sentence":1}]}', TASK
        )

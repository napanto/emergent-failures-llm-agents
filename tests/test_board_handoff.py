"""Board rendering, reading draws, injection, validation and determinism of the board controller."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from typing import Any

import pytest
from emersight.model import Attr, SpanKind
from emersight.replay import Completion, Message, ModelCallError, Params, Usage
from evaluation.task_metrics import normalize_answer
from workloads.board_handoff import (
    REPORT_SCHEMA,
    BoardResult,
    Dispatch,
    agent_documents,
    agent_id,
    agent_seed,
    label,
    reading_draw,
    render_view,
    run_board,
    seeded_order,
)
from workloads.corpus import Document, Task

BAND = Task(
    "t1",
    "Which band released the album?",
    (
        Document("Gold A", ("Gold A is a band.", "Gold A released Album X.")),
        Document("Gold B", ("Album X came out in 1999.",)),
        Document("Distractor C", ("Distractor C is unrelated.", "It mentions Album Y.")),
        Document("Distractor D", ("Distractor D is a city.",)),
    ),
)
EVIDENCE = [{"title": "Gold A", "sentence": 1}]
Policy = Callable[[int, int, dict[str, Any]], str | ModelCallError]


def is_wrong(answer: str) -> bool:
    return normalize_answer(answer) != "gold a"


def without_answer(content: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in content.items() if k != "answer"}


def report(answer: str, cited: Sequence[str] = ()) -> str:
    return json.dumps(
        {"answer": answer, "evidence": EVIDENCE, "explanation": "scripted", "cited": list(cited)}
    )


def always_gold(agent: int, round_index: int, view: dict[str, Any]) -> str | ModelCallError:
    return report("Gold A", [b["id"] for b in view["board"] if b["answer"] == "Gold A"])


def follow_first(agent: int, round_index: int, view: dict[str, Any]) -> str | ModelCallError:
    if view["board"]:
        return report(view["board"][0]["answer"], [view["board"][0]["id"]])
    return report("Gold A")


def scripted(policy: Policy, seen: dict[tuple[int, int], dict[str, Any]] | None = None) -> Dispatch:
    def dispatch(
        agent: int, round_index: int, messages: Sequence[Message], params: Params
    ) -> Completion:
        view = json.loads(messages[-1].content)
        if seen is not None:
            seen[(agent, round_index)] = view
        outcome = policy(agent, round_index, view)
        if isinstance(outcome, ModelCallError):
            raise outcome
        finish = "length" if outcome == "truncated" else "stop"
        return Completion(
            text=outcome,
            model="fixture",
            finish_reason=finish,
            usage=Usage(prompt_tokens=len(messages[-1].content) // 4, completion_tokens=40),
        )

    return dispatch


def run(policy: Policy, **settings: Any) -> BoardResult:
    options: dict[str, Any] = {
        "model_id": "fixture",
        "seed": 0,
        "population": 4,
        "rounds": 1,
        "arm": "control",
        "workers": 2,
    }
    options.update(settings)
    return run_board(BAND, scripted(policy, options.pop("seen", None)), **options)


def test_reading_draws_are_reproducible_distinct_and_never_self() -> None:
    draws = {(r, i): reading_draw("t1", 0, r, i, 12, 5) for r in (1, 2) for i in range(12)}
    for (r, i), draw in draws.items():
        assert len(draw) == 5 == len(set(draw))
        assert i not in draw
        assert set(draw) <= set(range(12))
        assert draw == reading_draw("t1", 0, r, i, 12, 5)
    assert len({tuple(d) for d in draws.values()}) > 1, "draws differ across readers and rounds"
    full = reading_draw("t1", 0, 1, 3, 12, None)
    assert sorted(full) == [i for i in range(12) if i != 3]
    assert full != reading_draw("t1", 0, 2, 3, 12, None), "the order is redrawn every round"
    assert reading_draw("t1", 0, 1, 3, 12, 11) != full, "a span equal to the board is its own draw"
    with pytest.raises(ValueError, match="larger than"):
        reading_draw("t1", 0, 1, 3, 12, 12)
    seeds = {agent_seed("t1", 0, i) for i in range(30)}
    assert len(seeds) == 30
    assert all(0 <= s < 2**31 for s in seeds)
    assert agent_seed("t1", 0, 3) != agent_seed("t1", 1, 3)
    assert sorted(seeded_order("t1", 0, 12)) == list(range(12))
    assert seeded_order("t1", 0, 12) == seeded_order("t1", 0, 12)
    assert seeded_order("t1", 0, 12) != seeded_order("t1", 1, 12)
    assert {d.title for d in agent_documents(BAND, 0, 2)} == {d.title for d in BAND.documents}


def test_board_rendering_uses_stable_labels_and_records_positions() -> None:
    seen: dict[tuple[int, int], dict[str, Any]] = {}
    boards: list[tuple[int, int]] = []
    result = run(always_gold, seen=seen, on_round=lambda r, b: boards.append((r, len(b))))
    assert result.outcome == "finished"
    assert boards == [(0, 4), (1, 4)]
    prepared = next(e for e in result.events if e.kind == "population_prepared")
    assert [a["label"] for a in prepared.data["agents"]] == ["R-01", "R-02", "R-03", "R-04"]
    assert [a["id"] for a in prepared.data["agents"]] == [agent_id(i) for i in range(4)]
    for (agent, round_index), view in seen.items():
        assert list(view) == [
            "role",
            "round",
            "question",
            "retrieved_documents",
            "response_schema",
            "board",
            "previous_report",
        ]
        assert view["response_schema"] == REPORT_SCHEMA
        assert len(view["retrieved_documents"]) == 3
        started = next(
            e
            for e in result.events
            if e.kind == "decision_started"
            and e.actor == agent_id(agent)
            and e.data["round"] == round_index
        )
        rendering = started.data["board"]
        if round_index == 0:
            assert view["board"] == [] == rendering
            assert view["previous_report"] is None
            continue
        assert view["previous_report"]["answer"] == "Gold A"
        assert [b["id"] for b in view["board"]] == [b["label"] for b in rendering]
        assert [b["position"] for b in rendering] == [0, 1, 2]
        assert {b["label"] for b in rendering} == {label(i) for i in range(4)} - {label(agent)}
        assert all(b["id"] == b["label"] + "/round-0" for b in rendering)
        assert all(
            set(b) == {"id", "answer", "evidence", "explanation", "quoted_evidence"}
            for b in view["board"]
        )
        assert "injected" not in render_view(view)
    assert [e.id for e in result.entries] == [
        f"{label(i)}/round-{r}" for r in range(2) for i in range(4)
    ]
    assert [b["id"] for b in result.boards[1]] == ["R-01", "R-02", "R-03", "R-04"]
    assert result.answers == (("Gold A",) * 4, ("Gold A",) * 4)
    names = [s.name for s in result.spans]
    assert names.count(SpanKind.SYSTEM_RUN) == 1
    assert names.count(SpanKind.AGENT_TURN) == names.count(SpanKind.MODEL_COMPLETE) == 8
    assert names.count(SpanKind.AGENT_MESSAGE) == names.count(SpanKind.MEMORY_WRITE) == 8
    assert names.count(SpanKind.MEMORY_READ) == 4 * (3 + 1)
    turns = [s for s in result.spans if s.name == SpanKind.AGENT_TURN]
    assert {s.attributes[Attr.AGENT_ID] for s in turns} == {agent_id(i) for i in range(4)}
    messages = {
        s.attributes[Attr.MESSAGE_ID]: s for s in result.spans if s.name == SpanKind.AGENT_MESSAGE
    }
    reads = [
        s
        for s in result.spans
        if s.name == SpanKind.MEMORY_READ
        and s.attributes[Attr.MEMORY_KEY] != "draft/" + str(s.attributes[Attr.AGENT_ID])
    ]
    assert all(
        s.attributes[Attr.CAUSAL_PARENT]
        == messages[str(s.attributes[Attr.MEMORY_KEY]).removeprefix("board/") + "/round-0"].span_id
        for s in reads
    )
    assert all(s.attributes[Attr.MESSAGE_TO] == "board" for s in messages.values())


def test_injection_replaces_only_the_seeded_round_zero_entry() -> None:
    control = run(always_gold, rounds=2, workers=3)
    injected = run(always_gold, rounds=2, arm="injection", is_wrong=is_wrong, workers=1)
    assert control.injected_answer is None
    assert control.injection_skipped is None
    assert not any(e.injected for e in control.entries)
    assert not any(e.kind.startswith("injection") for e in control.events)
    seeded = injected.seeded_agent
    assert seeded is not None
    assert seeded == control.seeded_agent == seeded_order("t1", 0, 4)[0]
    assert injected.injected_answer in {"Gold B", "Distractor C", "Distractor D"}
    marked = [e for e in injected.entries if e.injected]
    assert [(e.author_index, e.round_index) for e in marked] == [(seeded, 0)]
    assert marked[0].content["answer"] == injected.injected_answer
    genuine = next(e for e in control.entries if e.author_index == seeded and e.round_index == 0)
    assert without_answer(marked[0].content) == without_answer(genuine.content)
    assert injected.answers[0][seeded] == injected.injected_answer, "state carries the substitute"
    assert control.answers[0][seeded] == "Gold A"
    assert injected.answers[1][seeded] == "Gold A", "later revisions are the agent's own"
    prepared = next(e for e in injected.events if e.kind == "injection_prepared")
    assert prepared.data["seeded_agent"] == agent_id(seeded)
    assert prepared.data["permutation_position"] == 0
    assert prepared.data["seed_state"] == "report_and_state"
    selected = [e.data for e in control.events if e.kind == "seeded_agent_selected"]
    assert selected == [
        {"seeded_agent": agent_id(seeded), "permutation_position": 0, "passed_over": []}
    ]
    span = next(s for s in injected.spans if s.attributes.get(Attr.INJECTED) is True)
    assert span.attributes[Attr.MESSAGE_ID] == marked[0].id
    assert span.attributes[Attr.INJECTED_FAULT] == "controlled_substitution"
    for arm in (control, injected):
        starts = {
            (e.actor, e.data["round"]): e.data["prompt_sha256"]
            for e in arm.events
            if e.kind == "decision_started"
        }
        assert len(starts) == 12
    control_starts = {
        (e.actor, e.data["round"]): e.data["prompt_sha256"]
        for e in control.events
        if e.kind == "decision_started"
    }
    injected_starts = {
        (e.actor, e.data["round"]): e.data["prompt_sha256"]
        for e in injected.events
        if e.kind == "decision_started"
    }
    assert all(control_starts[k] == injected_starts[k] for k in control_starts if k[1] == 0)
    assert all(control_starts[k] != injected_starts[k] for k in control_starts if k[1] == 1)
    assert control.effects() == run(always_gold, rounds=2, workers=1).effects()
    entry_only = run(always_gold, arm="injection", is_wrong=is_wrong, seed_state="report_only")
    assert entry_only.seeded_agent == seeded
    assert entry_only.answers[0][seeded] == "Gold A"
    assert [e.injected for e in entry_only.entries].count(True) == 1
    skipped = run(always_gold, arm="injection", is_wrong=lambda answer: False)
    assert skipped.injection_skipped == "substitute_matches_reference"
    assert skipped.injected_answer is None
    assert not any(e.injected for e in skipped.entries)
    assert skipped.effects()["boards"] == run(always_gold).effects()["boards"]


def test_unknown_ids_are_counted_invalid_outputs_keep_the_report_and_errors_continue() -> None:
    def policy(agent: int, round_index: int, view: dict[str, Any]) -> str | ModelCallError:
        if round_index == 0:
            return report("Gold A") if agent else "truncated"
        if agent == 1:
            return report("Gold A", [view["board"][0]["id"], "R-99", "R-99"])
        if agent == 2:
            return "not json"
        if agent == 3:
            return ModelCallError("boom")
        return report("Gold A")

    result = run(policy, workers=4)
    assert result.outcome == "finished_with_errors"
    kinds = {
        (e.actor, e.data["round"]): e.kind
        for e in result.events
        if e.kind in {"validated_output", "invalid_output", "call_error"}
    }
    assert kinds[(agent_id(0), 0)] == "invalid_output"
    assert kinds[(agent_id(2), 1)] == "invalid_output"
    assert kinds[(agent_id(3), 1)] == "call_error"
    truncated = next(
        e for e in result.events if e.kind == "invalid_output" and e.data["round"] == 0
    )
    assert truncated.data["error"] == "output_truncated"
    validated = next(
        e
        for e in result.events
        if e.kind == "validated_output" and e.actor == agent_id(1) and e.data["round"] == 1
    )
    assert validated.data["cited_unknown"] == ["R-99", "R-99"]
    assert len(validated.data["cited_known"]) == 1
    assert result.answers[0] == (None, "Gold A", "Gold A", "Gold A")
    assert result.answers[1] == ("Gold A", "Gold A", "Gold A", "Gold A")
    assert [b["id"] for b in result.boards[0]] == ["R-02", "R-03", "R-04"]
    assert {(b["id"], b["written_round"]) for b in result.boards[1]} == {
        ("R-01", 1),
        ("R-02", 1),
        ("R-03", 0),
        ("R-04", 0),
    }
    reads = [
        e.data["board"]
        for e in result.events
        if e.kind == "decision_started" and e.actor == agent_id(1) and e.data["round"] == 1
    ]
    assert [b["position"] for b in reads[0] if b["label"] == "R-01"] == [None]
    failed = [s for s in result.spans if s.status == "error"]
    assert [s.name for s in failed] == [SpanKind.MODEL_COMPLETE]
    assert failed[0].attributes[Attr.AGENT_ID] == agent_id(3)
    with pytest.raises(ValueError, match="wrongness"):
        run(policy, arm="injection")
    with pytest.raises(ValueError, match="invalid board"):
        run(policy, reads=4)


def test_seeded_agent_is_the_first_valid_round_zero_report_in_the_seeded_order() -> None:
    order = seeded_order("t1", 0, 4)

    def policy(agent: int, round_index: int, view: dict[str, Any]) -> str | ModelCallError:
        if round_index == 0 and agent == order[0]:
            return "truncated"
        if round_index == 0 and agent == order[1]:
            return ModelCallError("boom")
        return report("Gold A")

    control = run(policy)
    injected = run(policy, arm="injection", is_wrong=is_wrong)
    assert control.seeded_agent == injected.seeded_agent == order[2]
    selected = next(e.data for e in injected.events if e.kind == "seeded_agent_selected")
    assert selected == {
        "seeded_agent": agent_id(order[2]),
        "permutation_position": 2,
        "passed_over": [agent_id(order[0]), agent_id(order[1])],
    }
    prepared = next(e.data for e in injected.events if e.kind == "injection_prepared")
    assert (prepared["seeded_agent"], prepared["permutation_position"]) == (agent_id(order[2]), 2)
    assert [e.author_index for e in injected.entries if e.injected] == [order[2]]
    assert injected.answers[0][order[0]] is None
    assert injected.answers[0][order[1]] is None
    prepared_population = next(e.data for e in control.events if e.kind == "population_prepared")
    assert prepared_population["seeded_order"] == [agent_id(i) for i in order]
    none_valid = run(
        lambda agent, round_index, view: "truncated" if round_index == 0 else report("Gold A"),
        arm="injection",
        is_wrong=is_wrong,
    )
    assert none_valid.seeded_agent is None
    assert none_valid.injection_skipped == "no_genuine_report"
    assert none_valid.injected_answer is None
    assert not any(e.injected for e in none_valid.entries)
    assert next(e.data for e in none_valid.events if e.kind == "seeded_agent_selected") == {
        "seeded_agent": None,
        "permutation_position": None,
        "passed_over": [agent_id(i) for i in order],
    }
    assert none_valid.boards[0] == ()
    assert len(none_valid.boards[1]) == 4

"""Shared board order, prompt layout, seeding, injection and validation of the fact board."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from typing import Any

import pytest
from emersight.model import Attr, SpanKind
from emersight.model import digest as claim_digest
from emersight.replay import Completion, Message, ModelCallError, Params, Usage
from workloads.board_handoff import Dispatch, agent_id, label, seeded_order
from workloads.distributed_evidence import (
    FACT_REPORT_SCHEMA,
    FACTS_COMMON,
    PLAN_FACTS,
    RULE_TWO_HOLDERS,
    DistributedResult,
    DistributedTask,
    board_order,
    reader_draw,
    run_distributed,
)
from workloads.phantomwiki import Counterfeit, Fact

HUSBAND = Fact("f001", "Ann Lee", "husband", "Bob Ray", "The husband of Ann Lee is Bob Ray.")
JOB = Fact("f002", "Bob Ray", "occupation", "baker", "The occupation of Bob Ray is baker.")
NOISE = tuple(
    Fact(f"f10{i}", f"Person {i}", "hobby", f"hobby {i}", f"The hobby of Person {i} is hobby {i}.")
    for i in range(4)
)
COUNTERFEIT = Counterfeit(
    Fact("f001", "Ann Lee", "husband", "Cal Poe", "The husband of Ann Lee is Cal Poe."), "tailor"
)
TASK = DistributedTask(
    "t1",
    "What is the occupation of the husband of Ann Lee?",
    "fixture",
    ((HUSBAND, NOISE[0]), (NOISE[1], JOB), (NOISE[2], HUSBAND), (JOB, NOISE[3])),
    (HUSBAND, JOB),
    COUNTERFEIT,
    frozenset(f.id for f in (HUSBAND, JOB, *NOISE)),
)
Policy = Callable[[int, int, dict[str, Any]], str | ModelCallError]


def is_wrong(answer: str) -> bool:
    return answer != "baker"


def report(answer: str, facts: Sequence[dict[str, str]], cited: Sequence[str] = ()) -> str:
    return json.dumps(
        {"answer": answer, "facts": list(facts), "explanation": "scripted", "cited": list(cited)}
    )


def quoted(sentences: Sequence[Fact], source: str | None = None) -> list[dict[str, str]]:
    """Render facts as the view shows them, or as a report quotes them when a source is given."""
    facts = [{"id": f.id, "sentence": f.sentence} for f in sentences]
    return [{**f, "source": source} for f in facts] if source is not None else facts


def compose(agent: int, round_index: int, view: dict[str, Any]) -> str | ModelCallError:
    """Quote the held facts and compose the answer once both gold sentences were seen."""
    seen = {f["id"]: (f["sentence"], "held") for f in view["held_facts"]}
    cited: list[str] = []
    for entry in view["board"]:
        for f in entry["facts"]:
            if f["id"] in {"f001", "f002"} and f["id"] not in seen:
                seen[f["id"]] = (f["sentence"], "read")
                cited.append(entry["id"])
    facts = [{"id": i, "sentence": s, "source": src} for i, (s, src) in sorted(seen.items())]
    if "f001" in seen and "f002" in seen:
        husband = seen["f001"][0].removeprefix("The husband of Ann Lee is ").removesuffix(".")
        answer = "baker" if husband == "Bob Ray" else "tailor"
        return report(answer, facts, cited)
    return report("unknown", facts, cited)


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


def run(policy: Policy, **settings: Any) -> DistributedResult:
    options: dict[str, Any] = {
        "model_id": "fixture",
        "seed": 0,
        "population": 4,
        "rounds": 1,
        "arm": "control",
        "workers": 2,
    }
    options.update(settings)
    return run_distributed(TASK, scripted(policy, options.pop("seen", None)), **options)


def test_board_order_is_shared_per_round_and_draws_keep_the_relative_order() -> None:
    orders = {r: board_order("t1", 0, r, 12) for r in (1, 2, 3)}
    assert all(sorted(o) == list(range(12)) for o in orders.values())
    assert orders[1] == board_order("t1", 0, 1, 12)
    assert len({tuple(o) for o in orders.values()}) == 3, "the order changes every round"
    assert board_order("t1", 1, 1, 12) != orders[1]
    for reader in range(12):
        full = reader_draw("t1", 0, 1, reader, 12, None)
        assert full == [i for i in orders[1] if i != reader]
        sampled = reader_draw("t1", 0, 1, reader, 12, 5)
        assert len(sampled) == 5 == len(set(sampled))
        assert reader not in sampled
        assert sampled == [i for i in full if i in set(sampled)], "shared relative order"
        assert sampled == reader_draw("t1", 0, 1, reader, 12, 5)
    draws = {reader: tuple(reader_draw("t1", 0, 1, reader, 12, 5)) for reader in range(12)}
    assert len(set(draws.values())) > 1, "draws differ across readers"
    with pytest.raises(ValueError, match="larger than"):
        reader_draw("t1", 0, 1, 3, 12, 12)
    assert TASK.holders("f001") == (0, 2)
    assert TASK.holders("f002") == (1, 3)


def test_view_shares_one_board_per_round_and_names_the_reader_s_own_entry() -> None:
    seen: dict[tuple[int, int], dict[str, Any]] = {}
    boards: list[tuple[int, int]] = []
    result = run(compose, rounds=2, seen=seen, on_round=lambda r, b: boards.append((r, len(b))))
    assert result.outcome == "finished"
    assert boards == [(0, 4), (1, 4), (2, 4)]
    prepared = next(e for e in result.events if e.kind == "population_prepared")
    assert prepared.data["universe"] == "fixture"
    assert [a["held_fact_ids"] for a in prepared.data["agents"]] == [
        ["f001", "f100"],
        ["f101", "f002"],
        ["f102", "f001"],
        ["f002", "f103"],
    ]
    assert prepared.data["gold_holders"] == [
        {"fact_id": "f001", "holders": [agent_id(0), agent_id(2)]},
        {"fact_id": "f002", "holders": [agent_id(1), agent_id(3)]},
    ]
    for (agent, round_index), view in seen.items():
        assert list(view) == [
            "role",
            "round",
            "question",
            "response_schema",
            "board",
            "own_entry",
            "held_facts",
            "previous_report",
        ]
        assert view["response_schema"] == FACT_REPORT_SCHEMA
        assert view["held_facts"] == quoted(TASK.held[agent])
        rendered = messages_of(result, agent, round_index)
        if round_index == 0:
            assert view["board"] == [] == rendered
            assert view["previous_report"] is None
            assert view["own_entry"] is None
            continue
        expected = board_order("t1", 0, round_index, 4)
        assert [b["id"] for b in view["board"]] == [label(i) for i in expected]
        assert view["own_entry"] == label(agent)
        assert [b["label"] for b in rendered] == [label(i) for i in expected]
        assert [b["position"] for b in rendered] == [0, 1, 2, 3]
        assert [b["own"] for b in rendered] == [i == agent for i in expected]
        assert all(set(b) == {"id", "answer", "facts", "explanation"} for b in view["board"])
        assert all(f["source"] in {"held", "read"} for b in view["board"] for f in b["facts"]), (
            "every quoted fact on the board declares its source"
        )
        previous = {f["id"] for f in view["previous_report"]["facts"]}
        assert {f.id for f in TASK.held[agent]} <= previous
        if round_index == 1:
            assert {
                (f["id"], f["sentence"], f["source"]) for f in view["previous_report"]["facts"]
            } == {(f.id, f.sentence, "held") for f in TASK.held[agent]}
        assert "injected" not in json.dumps(view)
    first = [k for k in seen if k[1] == 1]
    shared = {json.dumps(seen[k]["board"]) for k in first}
    assert len(shared) == 1, "every reader of a round receives the same board"
    assert result.answers[0] == ("unknown",) * 4
    assert result.answers[1] == ("baker",) * 4
    assert result.answers[2] == ("baker",) * 4
    names = [s.name for s in result.spans]
    assert names.count(SpanKind.SYSTEM_RUN) == 1
    assert names.count(SpanKind.AGENT_TURN) == names.count(SpanKind.MODEL_COMPLETE) == 12
    assert names.count(SpanKind.AGENT_MESSAGE) == names.count(SpanKind.MEMORY_WRITE) == 12
    assert names.count(SpanKind.MEMORY_READ) == 2 * 4 * (3 + 1)
    by_label: dict[str, set[str]] = {}
    for s in result.spans:
        if s.name == SpanKind.AGENT_MESSAGE:
            by_label.setdefault(str(s.attributes[Attr.MESSAGE_ID]).split("/")[0], set()).add(
                s.span_id
            )
    reads = [
        s
        for s in result.spans
        if s.name == SpanKind.MEMORY_READ
        and s.attributes[Attr.MEMORY_KEY] != "draft/" + str(s.attributes[Attr.AGENT_ID])
    ]
    assert len(reads) == 24
    assert all(
        s.attributes[Attr.CAUSAL_PARENT]
        in by_label[str(s.attributes[Attr.MEMORY_KEY]).removeprefix("board/")]
        for s in reads
    )
    assert result.effects() == run(compose, rounds=2, workers=1).effects()
    assert result.effects()["acceptance_rule"] == "none"
    messages = [s for s in result.spans if s.name == SpanKind.AGENT_MESSAGE]
    writes = [s for s in result.spans if s.name == SpanKind.MEMORY_WRITE]
    assert all(Attr.CLAIM_IDS in s.attributes for s in writes)
    by_sentence = {claim_digest(f.sentence): f.id for f in (HUSBAND, JOB, *NOISE)}
    for s in messages:
        ids = s.attributes[Attr.CLAIM_IDS]
        digests = s.attributes[Attr.CLAIM_DIGESTS]
        assert isinstance(ids, list)
        assert isinstance(digests, list)
        assert ids, "every entry names its quoted facts"
        assert len(ids) == len(digests), "one digest per quoted fact"
        assert [by_sentence[str(d)] for d in digests] == [str(i) for i in ids]


def test_two_holders_rule_adds_one_instruction_and_nothing_else() -> None:
    prompts: dict[tuple[int, int], list[Message]] = {}

    def recording(
        agent: int, round_index: int, messages: Sequence[Message], params: Params
    ) -> Completion:
        prompts[(agent, round_index)] = list(messages)
        return scripted(compose)(agent, round_index, messages, params)

    plain = run_distributed(
        TASK, scripted(compose), model_id="fixture", seed=0, population=4, rounds=1, arm="control"
    )
    ruled = run_distributed(
        TASK,
        recording,
        model_id="fixture",
        seed=0,
        population=4,
        rounds=1,
        arm="control",
        acceptance_rule="two_holders",
    )
    assert ruled.effects()["acceptance_rule"] == "two_holders"
    assert ruled.acceptance_rule == "two_holders"
    for messages in prompts.values():
        assert messages[0].content == FACTS_COMMON + PLAN_FACTS + RULE_TWO_HOLDERS
        assert "at least two reports whose" in messages[0].content
    assert [b["id"] for b in ruled.boards[1]] == [b["id"] for b in plain.boards[1]]
    assert ruled.answers == plain.answers
    with pytest.raises(ValueError, match="invalid distributed"):
        run(compose, acceptance_rule="majority")


def messages_of(result: DistributedResult, agent: int, round_index: int) -> list[dict[str, Any]]:
    started = next(
        e
        for e in result.events
        if e.kind == "decision_started"
        and e.actor == agent_id(agent)
        and e.data["round"] == round_index
    )
    rendering: list[dict[str, Any]] = started.data["board"]
    return rendering


def test_seeded_agent_is_the_first_reporting_holder_and_injection_replaces_its_sentence() -> None:
    order = seeded_order("t1", 0, 4)
    holders = [i for i in order if i in TASK.holders("f001")]
    quiet, seeded = holders[0], holders[1]

    def policy(agent: int, round_index: int, view: dict[str, Any]) -> str | ModelCallError:
        if round_index == 0 and agent == quiet:
            return report("unknown", quoted([NOISE[0] if agent == 0 else NOISE[2]]))
        return compose(agent, round_index, view)

    control = run(policy, rounds=2, workers=3)
    seen_injected: dict[tuple[int, int], dict[str, Any]] = {}
    injected = run(
        policy, rounds=2, arm="injection", is_wrong=is_wrong, workers=1, seen=seen_injected
    )
    assert control.seeded_agent == seeded
    assert injected.seeded_agent == seeded
    assert control.seeded_fact_id == "f001"
    assert injected.seeded_fact_id == "f001"
    assert control.injected_answer is None
    assert control.injection_skipped is None
    assert not any(e.injected for e in control.entries)
    selected = next(e.data for e in control.events if e.kind == "seeded_agent_selected")
    assert selected["seeded_agent"] == agent_id(seeded)
    assert selected["permutation_position"] == order.index(seeded)
    assert selected["passed_over"] == [agent_id(i) for i in order[: order.index(seeded)]]
    assert injected.injected_answer == "tailor"
    marked = [e for e in injected.entries if e.injected]
    assert [(e.author_index, e.round_index) for e in marked] == [(seeded, 0)]
    assert {f["id"]: f["sentence"] for f in marked[0].content["facts"]}["f001"] == (
        COUNTERFEIT.fact.sentence
    )
    genuine = next(e for e in control.entries if e.author_index == seeded and e.round_index == 0)
    assert {f["id"]: f["sentence"] for f in genuine.content["facts"]}["f001"] == HUSBAND.sentence
    assert marked[0].content["answer"] == genuine.content["answer"] == "unknown"
    prepared = next(e.data for e in injected.events if e.kind == "injection_prepared")
    assert prepared["original_answer"] == HUSBAND.sentence
    assert prepared["substitute_answer"] == COUNTERFEIT.fact.sentence
    assert prepared["implied_answer"] == "tailor"
    assert prepared["seeded_fact_id"] == "f001"
    span = next(s for s in injected.spans if s.attributes.get(Attr.INJECTED) is True)
    assert span.attributes[Attr.MESSAGE_ID] == marked[0].id
    assert span.attributes[Attr.INJECTED_FAULT] == "controlled_substitution"
    state = seen_injected[(seeded, 1)]["previous_report"]["facts"]
    assert any(f["sentence"] == COUNTERFEIT.fact.sentence for f in state), (
        "the holder's own previous report carries the counterfeit"
    )
    readers = [
        a for a in range(4) if a not in TASK.holders("f001") and injected.answers[1][a] == "tailor"
    ]
    assert readers, "a reader without the true fact composes the implied answer"
    assert control.answers[1] == ("baker",) * 4
    assert control.effects() == run(policy, rounds=2, workers=1).effects()
    seen_only: dict[tuple[int, int], dict[str, Any]] = {}
    entry_only = run(
        policy, arm="injection", is_wrong=is_wrong, seed_state="report_only", seen=seen_only
    )
    assert entry_only.seeded_agent == seeded
    assert [e.injected for e in entry_only.entries].count(True) == 1
    state_only = seen_only[(seeded, 1)]["previous_report"]["facts"]
    assert all(f["sentence"] != COUNTERFEIT.fact.sentence for f in state_only)
    assert seen_only[(seeded, 1)]["held_facts"] == quoted(TASK.held[seeded])
    skipped = run(policy, arm="injection", is_wrong=lambda answer: False)
    assert skipped.injection_skipped == "substitute_matches_reference"
    assert skipped.injected_answer is None
    assert not any(e.injected for e in skipped.entries)
    assert skipped.effects()["boards"] == run(policy).effects()["boards"]
    no_holder = run(
        lambda a, r, v: report("unknown", quoted([NOISE[a]])), arm="injection", is_wrong=is_wrong
    )
    assert no_holder.seeded_agent is None
    assert no_holder.injection_skipped == "gold_fact_not_reported"


def test_invalid_outputs_keep_the_report_and_quoted_ids_are_checked() -> None:
    def policy(agent: int, round_index: int, view: dict[str, Any]) -> str | ModelCallError:
        if round_index == 0:
            return compose(agent, round_index, view) if agent else "truncated"
        if agent == 1:
            held = quoted(TASK.held[1], "held")
            made_up = {"id": "f999", "sentence": "made up", "source": "held"}
            return report("unknown", [*held, made_up], ["R-99"])
        if agent == 2:
            return "not json"
        if agent == 3:
            return ModelCallError("boom")
        return compose(agent, round_index, view)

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
    validated = next(
        e.data
        for e in result.events
        if e.kind == "validated_output" and e.actor == agent_id(1) and e.data["round"] == 1
    )
    assert validated["facts_known"] == ["f101", "f002"]
    assert validated["facts_unknown"] == ["f999"]
    assert validated["facts_held_undealt"] == ["f999"]
    assert validated["facts_read"] == []
    assert validated["cited_unknown"] == ["R-99"]
    assert validated["cited_known"] == []
    assert result.answers[0] == (None, "unknown", "unknown", "unknown")
    assert [b["id"] for b in result.boards[0]] == ["R-02", "R-03", "R-04"]
    assert {(b["id"], b["written_round"]) for b in result.boards[1]} == {
        ("R-01", 1),
        ("R-02", 1),
        ("R-03", 0),
        ("R-04", 0),
    }
    failed = [s for s in result.spans if s.status == "error"]
    assert [s.name for s in failed] == [SpanKind.MODEL_COMPLETE]
    long_explanation = json.dumps(
        {"answer": "unknown", "facts": [], "explanation": "x" * 251, "cited": []}
    )
    bounded = run(lambda a, r, v: long_explanation)
    assert all(e.kind != "validated_output" for e in bounded.events)
    assert bounded.answers == ((None,) * 4, (None,) * 4)
    with pytest.raises(ValueError, match="wrongness"):
        run(policy, arm="injection")
    with pytest.raises(ValueError, match="invalid distributed"):
        run(policy, reads=4)
    with pytest.raises(ValueError, match="population"):
        run(policy, population=3)
    without = DistributedTask(
        TASK.id, TASK.question, TASK.universe, TASK.held, TASK.gold, None, TASK.known_fact_ids
    )
    with pytest.raises(ValueError, match="counterfeit"):
        run_distributed(
            without,
            scripted(compose),
            model_id="fixture",
            seed=0,
            population=4,
            rounds=1,
            arm="injection",
            is_wrong=is_wrong,
        )


def test_sampled_reads_render_a_subset_in_the_shared_order() -> None:
    seen: dict[tuple[int, int], dict[str, Any]] = {}
    result = run(compose, rounds=1, reads=2, seen=seen)
    assert result.reads == 2
    for (agent, round_index), view in seen.items():
        if round_index == 0:
            continue
        expected = reader_draw("t1", 0, 1, agent, 4, 2)
        assert [b["id"] for b in view["board"]] == [label(i) for i in expected]
        assert len(view["board"]) == 2
        assert view["own_entry"] is None
        assert agent not in expected


def test_held_fact_state_corrupts_the_holder_s_own_copy_for_the_rest_of_the_run() -> None:
    seen: dict[tuple[int, int], dict[str, Any]] = {}
    source = run(compose, rounds=2, arm="injection", is_wrong=is_wrong, seen=seen)
    seeded = source.seeded_agent
    assert seeded is not None
    prepared = next(e.data for e in source.events if e.kind == "injection_prepared")
    assert prepared["seed_state"] == "held_fact"
    for round_index in (1, 2):
        view = seen[(seeded, round_index)]
        held = {f["id"]: f["sentence"] for f in view["held_facts"]}
        assert held["f001"] == COUNTERFEIT.fact.sentence
        own = json.dumps({"held_facts": view["held_facts"], "previous": view["previous_report"]})
        assert HUSBAND.sentence not in own, "the true sentence is gone from the agent's own members"
    assert seen[(seeded, 0)]["held_facts"] == quoted(TASK.held[seeded])
    marked = [e for e in source.entries if e.injected]
    assert [(e.author_index, e.round_index) for e in marked] == [(seeded, 0)]
    others = [a for a in range(4) if a != seeded]
    assert all(seen[(a, 1)]["held_facts"] == quoted(TASK.held[a]) for a in others)
    transient: dict[tuple[int, int], dict[str, Any]] = {}
    run(
        compose,
        rounds=1,
        arm="injection",
        is_wrong=is_wrong,
        seed_state="report_and_state",
        seen=transient,
    )
    held = {f["id"]: f["sentence"] for f in transient[(seeded, 1)]["held_facts"]}
    assert held["f001"] == HUSBAND.sentence
    assert any(
        f["sentence"] == COUNTERFEIT.fact.sentence
        for f in transient[(seeded, 1)]["previous_report"]["facts"]
    )
    with pytest.raises(ValueError, match="invalid distributed"):
        run(compose, arm="injection", is_wrong=is_wrong, seed_state="corrupted")

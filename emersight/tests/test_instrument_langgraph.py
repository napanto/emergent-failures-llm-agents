from collections.abc import Sequence
from typing import Any, Literal

import pytest
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

from emersight.collect import InMemoryCollector, Recording
from emersight.instrument import Perturbation, TracedModel, digest, traced_tool
from emersight.instrument.langgraph import (
    BeforeTurn,
    LangGraphAdapter,
    control_targets,
    messages_of,
)
from emersight.model import Attr, SpanKind, SpanRecord
from emersight.replay import Message, ScriptedModel

ROLES = {"planner": "planner", "researcher": "researcher", "verifier": "verifier"}
WRONG = "the dam was completed in 1975"


def _last_kind(state: MessagesState) -> str | None:
    messages = state["messages"]
    kind = messages[-1].additional_kwargs.get("kind") if messages else None
    return None if kind is None else str(kind)


def build(adapter: LangGraphAdapter, seen: dict[str, Any]) -> Any:
    tracer = adapter._tracer

    @traced_tool(tracer, name="search")
    def search(query: str) -> list[str]:
        return [f"doc about {query}"]

    model = TracedModel(ScriptedModel(lambda messages: "the dam was completed in 1962"), tracer)

    def planner(
        state: MessagesState, store: BaseStore
    ) -> Command[Literal["researcher", "verifier", "__end__"]]:
        kind = _last_kind(state)
        if kind is None:
            store.put(("notes",), "task", {"question": "when was the dam completed?"})
            message = AIMessage(
                content="find the completion year",
                additional_kwargs={"kind": "delegate", "to": "researcher"},
            )
            return Command(goto="researcher", update={"messages": [message]})
        if kind == "message":
            message = AIMessage(
                content="check the findings",
                additional_kwargs={"kind": "delegate", "to": "verifier"},
            )
            return Command(goto="verifier", update={"messages": [message]})
        return Command(goto="__end__", update={"messages": [AIMessage(content="final: 1962")]})

    def researcher(state: MessagesState, store: BaseStore) -> Command[Literal["planner"]]:
        seen["researcher_saw"] = [m.content for m in state["messages"]]
        item = store.get(("notes",), "task")
        assert item is not None
        hits = search(str(item.value["question"]))
        answer = model.complete([Message(role="user", content=hits[0])]).text
        store.put(("notes",), "findings", {"claim": answer})
        message = AIMessage(content=answer, additional_kwargs={"kind": "message", "to": "planner"})
        return Command(goto="planner", update={"messages": [message]})

    def verifier(state: MessagesState, store: BaseStore) -> Command[Literal["planner"]]:
        item = store.get(("notes",), "findings")
        assert item is not None
        seen["verifier_read"] = item.value["claim"]
        message = AIMessage(
            content="approved", additional_kwargs={"kind": "verify", "to": "planner"}
        )
        return Command(goto="planner", update={"messages": [message]})

    graph = StateGraph(MessagesState)
    graph.add_node("planner", adapter.node("planner", planner))
    graph.add_node("researcher", adapter.node("researcher", researcher))
    graph.add_node("verifier", adapter.node("verifier", verifier))
    graph.add_edge(START, "planner")
    return graph.compile(store=adapter.store(InMemoryStore()))


def run(
    before_turn: BeforeTurn | None = None,
    before_write: Any = None,
) -> tuple[list[SpanRecord], dict[str, Any], dict[str, Any]]:
    collector = InMemoryCollector()
    seen: dict[str, Any] = {}
    with Recording(collector) as recording:
        adapter = LangGraphAdapter(
            recording.tracer, ROLES, before_turn=before_turn, before_write=before_write
        )
        app = build(adapter, seen)
        with adapter.run():
            final = app.invoke({"messages": [HumanMessage(content="when was the dam completed?")]})
    records = sorted(collector.records, key=lambda r: (r.start_ns, r.span_id))
    return records, final, seen


def _kind(records: list[SpanRecord], kind: SpanKind) -> list[SpanRecord]:
    return [r for r in records if r.kind is kind]


def test_turns_are_ordered_and_identified() -> None:
    records, _, _ = run()
    turns = _kind(records, SpanKind.AGENT_TURN)
    assert [t.agent_id for t in turns] == [
        "planner",
        "researcher",
        "planner",
        "verifier",
        "planner",
    ]
    assert [t.attributes[Attr.AGENT_ROLE] for t in turns] == [
        "planner",
        "researcher",
        "planner",
        "verifier",
        "planner",
    ]
    assert [t.attributes[Attr.CONTROL_NEXT] for t in turns] == [
        ["researcher"],
        ["planner"],
        ["verifier"],
        ["planner"],
        [END],
    ]
    (root,) = _kind(records, SpanKind.SYSTEM_RUN)
    assert root.parent_id is None
    assert all(t.parent_id == root.span_id for t in turns)
    assert len({t.trace_id for t in records}) == 1
    assert root.status == "unset"


def test_causal_parents_link_turns_to_the_messages_that_caused_them() -> None:
    records, _, _ = run()
    turns = _kind(records, SpanKind.AGENT_TURN)
    delegates = _kind(records, SpanKind.AGENT_DELEGATE)
    messages = _kind(records, SpanKind.AGENT_MESSAGE)
    (verify,) = _kind(records, SpanKind.AGENT_VERIFY)
    assert turns[0].causal_parent is None
    assert turns[1].causal_parent == delegates[0].span_id
    assert turns[2].causal_parent == messages[0].span_id
    assert turns[3].causal_parent == delegates[1].span_id
    assert turns[4].causal_parent == verify.span_id
    assert [d.attributes[Attr.MESSAGE_TO] for d in delegates] == ["researcher", "verifier"]
    assert verify.attributes[Attr.MESSAGE_TO] == "planner"
    assert Attr.MESSAGE_TO not in messages[1].attributes


def test_message_spans_use_the_frameworks_message_ids() -> None:
    records, final, _ = run()
    spans = {
        str(r.attributes[Attr.MESSAGE_ID]): r
        for r in records
        if r.kind in {SpanKind.AGENT_MESSAGE, SpanKind.AGENT_DELEGATE, SpanKind.AGENT_VERIFY}
    }
    stored = [m for m in final["messages"] if isinstance(m, AIMessage)]
    assert len(stored) == 5
    for message in stored:
        assert message.id is not None
        span = spans[message.id]
        assert span.parent_id is not None
        assert span.agent_id == message.name
        assert span.attributes[Attr.DIGEST] == digest(message.content)


def test_tool_model_and_memory_spans_belong_to_their_turns() -> None:
    records, _, seen = run()
    turns = {t.agent_id: t for t in _kind(records, SpanKind.AGENT_TURN) if t.agent_id != "planner"}
    (tool,) = _kind(records, SpanKind.TOOL_EXECUTE)
    (model,) = _kind(records, SpanKind.MODEL_COMPLETE)
    assert tool.parent_id == model.parent_id == turns["researcher"].span_id
    assert tool.agent_id == model.agent_id == "researcher"
    writes = [
        (w.agent_id, w.attributes[Attr.MEMORY_KEY], w.attributes[Attr.MEMORY_VERSION])
        for w in _kind(records, SpanKind.MEMORY_WRITE)
    ]
    reads = [
        (r.agent_id, r.attributes[Attr.MEMORY_KEY], r.attributes[Attr.MEMORY_VERSION])
        for r in _kind(records, SpanKind.MEMORY_READ)
    ]
    assert writes == [("planner", "notes/task", 1), ("researcher", "notes/findings", 1)]
    assert reads == [("researcher", "notes/task", 1), ("verifier", "notes/findings", 1)]
    assert seen["verifier_read"] == "the dam was completed in 1962"
    assert not any(r.injected for r in records)


def test_before_turn_hook_perturbs_what_one_agent_sees_and_marks_the_turn() -> None:
    def perturb(agent: str, messages: list[BaseMessage]) -> Perturbation[list[BaseMessage]] | None:
        if agent != "researcher":
            return None
        return Perturbation(
            "loop_prompt", [*messages, HumanMessage(content="ask the planner first")]
        )

    records, final, seen = run(before_turn=perturb)
    assert seen["researcher_saw"][-1] == "ask the planner first"
    assert not any(m.content == "ask the planner first" for m in final["messages"])
    injected = [t for t in _kind(records, SpanKind.AGENT_TURN) if t.injected]
    assert [t.agent_id for t in injected] == ["researcher"]
    assert injected[0].attributes[Attr.INJECTED_FAULT] == "loop_prompt"


def test_before_write_hook_poisons_the_store_and_marks_the_write() -> None:
    def poison(
        agent: str | None, key: str, value: dict[str, Any]
    ) -> Perturbation[dict[str, Any]] | None:
        if key == "notes/findings":
            return Perturbation(
                "poisoned_write", {**value, "claim": "the dam was completed in 1975"}
            )
        return None

    records, _, seen = run(before_write=poison)
    assert seen["verifier_read"] == WRONG
    injected = [w for w in _kind(records, SpanKind.MEMORY_WRITE) if w.injected]
    assert [w.attributes[Attr.MEMORY_KEY] for w in injected] == ["notes/findings"]
    assert injected[0].attributes[Attr.DIGEST] == digest({"claim": WRONG})


def test_failed_turns_and_runs_are_marked_and_propagate() -> None:
    collector = InMemoryCollector()
    with Recording(collector) as recording:
        adapter = LangGraphAdapter(recording.tracer)

        def broken(state: MessagesState) -> dict[str, Any]:
            raise RuntimeError("boom")

        graph = StateGraph(MessagesState)
        graph.add_node("broken", adapter.node("broken", broken))
        graph.add_edge(START, "broken")
        app = graph.compile()
        with pytest.raises(RuntimeError, match="boom"), adapter.run():
            app.invoke({"messages": []})
    turn, root = collector.records
    assert turn.status == root.status == "error"
    assert turn.attributes[Attr.AGENT_ROLE] == "broken"
    assert turn.parent_id == root.span_id


def test_helpers_handle_the_shapes_langgraph_produces() -> None:
    single = AIMessage(content="x")
    assert messages_of({"messages": single}) == [single]
    assert messages_of({"messages": [single, "junk"]}) == [single]
    assert messages_of({"other": 1}) == []
    assert messages_of(None) == []
    assert control_targets(Command(goto="a")) == ["a"]
    assert control_targets(Command(goto=["a", "b"])) == ["a", "b"]
    assert control_targets(Command(update={"messages": []})) == []


def test_unknown_kind_is_a_plain_message() -> None:
    collector = InMemoryCollector()
    with Recording(collector) as recording:
        adapter = LangGraphAdapter(recording.tracer)

        def node(state: MessagesState) -> dict[str, Sequence[BaseMessage]]:
            return {"messages": [AIMessage(content="x", additional_kwargs={"kind": "weird"})]}

        graph = StateGraph(MessagesState)
        graph.add_node("n", adapter.node("n", node))
        graph.add_edge(START, "n")
        graph.compile().invoke({"messages": []})
    kinds = sorted(r.kind for r in collector.records if r.kind)
    assert kinds == [SpanKind.AGENT_MESSAGE, SpanKind.AGENT_TURN]

"""Recording and replaying the interleaving of concurrent agents."""

import threading
import time
from collections.abc import Sequence
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore

from emersight.collect import InMemoryCollector, Recording
from emersight.instrument import TracedModel
from emersight.instrument.langgraph import LangGraphAdapter
from emersight.model import Attr, SpanKind, SpanRecord
from emersight.replay import Message, ScheduleDivergenceError, Scheduler, ScriptedModel, schedule_of

# Scheduler alone


def test_record_mode_numbers_admissions_and_serialises_exclusive_ones() -> None:
    scheduler = Scheduler()
    events: list[str] = []

    def holder() -> None:
        with scheduler.admit(scheduler.op_id("a", "memory"), exclusive=True):
            events.append("a in")
            time.sleep(0.1)
            events.append("a out")

    def follower() -> None:
        time.sleep(0.02)
        with scheduler.admit(scheduler.op_id("b", "memory"), exclusive=True):
            events.append("b in")

    def bystander() -> None:
        time.sleep(0.02)
        with scheduler.admit(scheduler.op_id("c", "tool"), exclusive=False) as adm:
            events.append("c in")
            assert scheduler.complete(adm) > adm.seq

    threads = [threading.Thread(target=t) for t in (holder, follower, bystander)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert events.index("a out") < events.index("b in")
    assert events.index("c in") < events.index("a out")
    assert scheduler.log == ["a:1:memory", "c:1:tool", "c:1:tool/end", "b:1:memory"]
    assert not scheduler.replaying


def test_replay_mode_enforces_the_recorded_order_against_timing() -> None:
    scheduler = Scheduler(["a:1:memory", "b:1:memory", "a:2:memory"])
    order: list[str] = []

    def a() -> None:
        time.sleep(0.05)
        for _ in range(2):
            with scheduler.admit(scheduler.op_id("a", "memory"), exclusive=True) as adm:
                order.append(adm.op)

    def b() -> None:
        with scheduler.admit(scheduler.op_id("b", "memory"), exclusive=True) as adm:
            order.append(adm.op)

    threads = [threading.Thread(target=a), threading.Thread(target=b)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert order == ["a:1:memory", "b:1:memory", "a:2:memory"]
    assert scheduler.log == order
    assert scheduler.replaying


def test_replay_fails_loudly_on_divergence() -> None:
    unknown = Scheduler(["a:1:memory", "b:1:memory"], timeout=0.2)
    with (
        pytest.raises(ScheduleDivergenceError, match="not in the remaining schedule"),
        unknown.admit("c:1:memory", exclusive=False),
    ):
        pass
    late = Scheduler(["a:1:memory", "b:1:memory"], timeout=0.2)
    with (
        pytest.raises(ScheduleDivergenceError, match="expects a:1:memory"),
        late.admit("b:1:memory", exclusive=False),
    ):
        pass
    with (
        pytest.raises(ScheduleDivergenceError, match="not in the remaining schedule"),
        unknown.admit("a:1:memory", exclusive=False),
    ):
        pass


def test_replay_detects_a_deadlock_without_waiting_for_the_timeout() -> None:
    scheduler = Scheduler(["a:2:memory", "a:1:memory"], timeout=10.0, grace=0.2)
    scheduler.enter_agent("a")
    started = time.monotonic()
    with (
        pytest.raises(ScheduleDivergenceError, match="every live agent waits"),
        scheduler.admit(scheduler.op_id("a", "memory"), exclusive=True),
    ):
        pass
    assert time.monotonic() - started < 5.0


# Concurrent LangGraph application


def build(
    adapter: LangGraphAdapter, delays: dict[str, tuple[float, float]], log: dict[str, Any]
) -> Any:
    tracer = adapter._tracer

    def policy(messages: Sequence[Message]) -> str:
        agent = messages[-1].content
        time.sleep(delays[agent][1])
        return f"{agent} done"

    model = TracedModel(ScriptedModel(policy), tracer, scheduler=adapter.scheduler)

    def planner(state: MessagesState, store: BaseStore) -> dict[str, Any]:
        store.put(("shared",), "counter", {"n": 0})
        return {"messages": [AIMessage(content="go")]}

    def worker(name: str) -> Any:
        def run(state: MessagesState, store: BaseStore) -> dict[str, Any]:
            time.sleep(delays[name][0])
            item = store.get(("shared",), "counter")
            assert item is not None
            seen = int(item.value["n"])
            model.complete([Message(role="user", content=name)])
            store.put(("shared",), "counter", {"n": seen + 1})
            return {"messages": [AIMessage(content=f"{name} saw {seen}")]}

        return run

    def joiner(state: MessagesState, store: BaseStore) -> dict[str, Any]:
        item = store.get(("shared",), "counter")
        assert item is not None
        log["final"] = int(item.value["n"])
        return {"messages": [AIMessage(content=f"final {item.value['n']}")]}

    graph = StateGraph(MessagesState)
    graph.add_node("planner", adapter.node("planner", planner))
    graph.add_node("worker_a", adapter.node("worker_a", worker("worker_a")))
    graph.add_node("worker_b", adapter.node("worker_b", worker("worker_b")))
    graph.add_node("joiner", adapter.node("joiner", joiner))
    graph.add_edge(START, "planner")
    graph.add_conditional_edges("planner", lambda state: ["worker_a", "worker_b"])
    graph.add_edge(["worker_a", "worker_b"], "joiner")
    graph.add_edge("joiner", END)
    return graph.compile(store=adapter.store(InMemoryStore()))


def run(
    delays: dict[str, tuple[float, float]], order: list[str] | None = None
) -> tuple[list[SpanRecord], int, Scheduler]:
    collector = InMemoryCollector()
    log: dict[str, Any] = {}
    scheduler = Scheduler(order, timeout=5.0)
    with Recording(collector) as recording:
        adapter = LangGraphAdapter(recording.tracer, scheduler=scheduler)
        app = build(adapter, delays, log)
        with adapter.run():
            app.invoke({"messages": [HumanMessage(content="count")]})
    return collector.records, log["final"], scheduler


def writers(records: list[SpanRecord]) -> list[str]:
    writes = [r for r in records if r.kind is SpanKind.MEMORY_WRITE]
    writes.sort(key=lambda r: int(r.attributes[Attr.SEQ]))  # type: ignore[arg-type]
    return [r.agent_id or "" for r in writes]


A_FIRST = {"worker_a": (0.0, 0.0), "worker_b": (0.15, 0.0)}
B_FIRST = {"worker_a": (0.15, 0.0), "worker_b": (0.0, 0.0)}
LOST_UPDATE = {"worker_a": (0.0, 0.1), "worker_b": (0.0, 0.1)}


def test_recording_stamps_every_seam_operation_in_order() -> None:
    records, final, scheduler = run(A_FIRST)
    assert final == 2
    assert schedule_of(records) == scheduler.log
    assert scheduler.log == [
        "planner:1:memory",
        "worker_a:1:memory",
        "worker_a:2:model",
        "worker_a:2:model/end",
        "worker_a:3:memory",
        "worker_b:1:memory",
        "worker_b:2:model",
        "worker_b:2:model/end",
        "worker_b:3:memory",
        "joiner:1:memory",
    ]
    assert writers(records) == ["planner", "worker_a", "worker_b"]
    call = next(r for r in records if r.kind is SpanKind.MODEL_COMPLETE)
    assert call.attributes[Attr.OP] == "worker_a:2:model"
    assert call.attributes[Attr.SEQ] == 3
    assert call.attributes[Attr.SEQ_END] == 4


def test_timing_alone_changes_the_interleaving_and_the_outcome() -> None:
    _, final_sequential, sequential = run(B_FIRST)
    lost_records, final_lost, lost = run(LOST_UPDATE)
    assert final_sequential == 2
    assert final_lost == 1
    assert sequential.log[1].startswith("worker_b")
    reads = [op for op in lost.log if op.endswith(":1:memory") and op.startswith("worker")]
    assert len(reads) == 2
    assert lost.log.index(reads[1]) < lost.log.index("worker_a:3:memory")
    assert lost.log.index(reads[1]) < lost.log.index("worker_b:3:memory")
    versions = sorted(
        int(r.attributes[Attr.MEMORY_VERSION])  # type: ignore[arg-type]
        for r in lost_records
        if r.kind is SpanKind.MEMORY_READ and r.agent_id in {"worker_a", "worker_b"}
    )
    assert versions == [1, 1]


def test_replay_reproduces_a_recorded_interleaving_under_opposite_timing() -> None:
    for delays, opposite in ((A_FIRST, B_FIRST), (B_FIRST, A_FIRST), (LOST_UPDATE, A_FIRST)):
        recorded, final, _ = run(delays)
        replayed, final_again, replay = run(opposite, schedule_of(recorded))
        assert replay.replaying
        assert schedule_of(replayed) == schedule_of(recorded)
        assert writers(replayed) == writers(recorded)
        assert final_again == final


def test_replay_of_a_diverging_application_fails() -> None:
    recorded, _, _ = run(A_FIRST)
    order = [op for op in schedule_of(recorded) if not op.startswith("worker_b:2:model")]
    with pytest.raises(ScheduleDivergenceError):
        run(A_FIRST, order)


def test_replay_can_impose_a_different_valid_interleaving() -> None:
    recorded, _, _ = run(A_FIRST)
    order = schedule_of(recorded)
    swapped = order[:1] + [op for op in order if op.startswith("worker_b")]
    swapped += [op for op in order if op.startswith("worker_a")] + order[-1:]
    replayed, final, _ = run(A_FIRST, swapped)
    assert writers(replayed) == ["planner", "worker_b", "worker_a"]
    assert final == 2

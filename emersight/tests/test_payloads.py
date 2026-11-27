from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore

from emersight.collect import InMemoryCollector, PayloadStore, Recording, capture
from emersight.instrument import TracedModel, digest, traced_tool
from emersight.instrument.langgraph import LangGraphAdapter
from emersight.model import Attr, SpanKind, SpanRecord
from emersight.replay import Message, ScriptedModel


def test_store_is_content_addressed_and_keeps_text_as_written(tmp_path: Path) -> None:
    store = PayloadStore(tmp_path / "payloads")
    key = store.put("Hello  World")
    assert key == digest("hello world")
    assert store.put("hello world\n") == key
    assert len(store) == 1
    assert store.get(key) == "Hello  World"
    assert key in store
    assert "0" * 16 not in store
    assert store.get("0" * 16) is None
    other = store.put({"b": 1, "a": ("x", 2)})
    assert store.get(other) == {"a": ["x", 2], "b": 1}
    assert len(store) == 2


def test_capture_digests_identically_with_and_without_a_store(tmp_path: Path) -> None:
    store = PayloadStore(tmp_path / "payloads")
    assert capture(None, "claim") == capture(store, "claim") == digest("claim")
    assert len(store) == 1
    assert not (tmp_path / "absent").exists()


def _one(records: list[SpanRecord], kind: SpanKind) -> SpanRecord:
    (record,) = [r for r in records if r.kind is kind]
    return record


def record_run(payloads: PayloadStore | None) -> list[SpanRecord]:
    collector = InMemoryCollector()
    with Recording(collector) as recording:
        adapter = LangGraphAdapter(recording.tracer, payloads=payloads)
        model = TracedModel(
            ScriptedModel(lambda messages: "1962"), recording.tracer, payloads=payloads
        )

        @traced_tool(recording.tracer, name="search", payloads=payloads)
        def search(query: str) -> list[str]:
            return [f"doc about {query}"]

        def researcher(state: MessagesState, store: BaseStore) -> dict[str, Any]:
            hits = search("dam")
            answer = model.complete([Message(role="user", content=hits[0])]).text
            store.put(("notes",), "findings", {"claim": answer})
            item = store.get(("notes",), "findings")
            assert item is not None
            return {"messages": [AIMessage(content=answer)]}

        graph = StateGraph(MessagesState)
        graph.add_node("researcher", adapter.node("researcher", researcher))
        graph.add_edge(START, "researcher")
        app = graph.compile(store=adapter.store(InMemoryStore()))
        with adapter.run():
            app.invoke({"messages": [HumanMessage(content="when?")]})
    return collector.records


def test_wrappers_capture_nothing_without_a_store(tmp_path: Path) -> None:
    store = PayloadStore(tmp_path / "payloads")
    records = record_run(None)
    assert len(store) == 0
    assert store.resolve(_one(records, SpanKind.AGENT_MESSAGE)) == {}
    assert Attr.DIGEST in _one(records, SpanKind.AGENT_MESSAGE).attributes


def test_wrappers_capture_every_payload_behind_its_digest(tmp_path: Path) -> None:
    store = PayloadStore(tmp_path / "payloads")
    records = record_run(store)
    tool = _one(records, SpanKind.TOOL_EXECUTE)
    call = _one(records, SpanKind.MODEL_COMPLETE)
    write = _one(records, SpanKind.MEMORY_WRITE)
    read = _one(records, SpanKind.MEMORY_READ)
    message = _one(records, SpanKind.AGENT_MESSAGE)
    assert store.resolve(tool) == {
        Attr.DIGEST_IN: {"args": ["dam"], "kwargs": {}},
        Attr.DIGEST: ["doc about dam"],
    }
    assert store.resolve(call)[Attr.DIGEST] == "1962"
    assert store.resolve(call)[Attr.DIGEST_IN] == [{"role": "user", "content": "doc about dam"}]
    assert store.resolve(write) == {
        Attr.DIGEST_IN: {"claim": "1962"},
        Attr.DIGEST: {"claim": "1962"},
    }
    assert store.resolve(read) == {Attr.DIGEST: {"claim": "1962"}}
    assert store.resolve(message) == {Attr.DIGEST: "1962"}
    assert len(store) == 5

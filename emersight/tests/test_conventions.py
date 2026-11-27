"""Every span also reads as OpenTelemetry GenAI telemetry."""

from collections.abc import Iterator, Sequence

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore

from emersight.collect import InMemoryCollector, Recording
from emersight.instrument import (
    Agent,
    MemoryTracer,
    TracedModel,
    agent_scope,
    run_span,
    traced_tool,
)
from emersight.instrument.langgraph import LangGraphAdapter
from emersight.model import Attr, GenAI, SpanKind, SpanRecord
from emersight.replay import Completion, Message, Usage


@pytest.fixture
def recording() -> Iterator[tuple[Recording, InMemoryCollector]]:
    collector = InMemoryCollector()
    with Recording(collector) as rec:
        yield rec, collector


def _only(records: list[SpanRecord], kind: SpanKind) -> SpanRecord:
    (record,) = [r for r in records if r.kind is kind]
    return record


class CountingModel:
    model_id = "vendor/m"

    def complete(self, messages: Sequence[Message], params: object = None) -> Completion:
        return Completion(
            text="ok", model="m-2026", usage=Usage(prompt_tokens=5, completion_tokens=1)
        )


def test_run_span_is_a_workflow_and_types_its_errors(
    recording: tuple[Recording, InMemoryCollector],
) -> None:
    rec, collector = recording
    with run_span(rec.tracer, workflow="w1"):
        pass
    with pytest.raises(KeyError), run_span(rec.tracer):
        raise KeyError("x")
    rec.close()
    good, bad = collector.records
    assert good.attributes[GenAI.OPERATION_NAME] == GenAI.OP_INVOKE_WORKFLOW
    assert good.attributes[GenAI.WORKFLOW_NAME] == "w1"
    assert GenAI.WORKFLOW_NAME not in bad.attributes
    assert bad.status == "error"
    assert bad.attributes[GenAI.ERROR_TYPE] == "KeyError"


def test_model_span_carries_chat_attributes(
    recording: tuple[Recording, InMemoryCollector],
) -> None:
    rec, collector = recording
    TracedModel(CountingModel(), rec.tracer, provider="openrouter").complete(
        [Message(role="user", content="q")]
    )
    rec.close()
    span = _only(collector.records, SpanKind.MODEL_COMPLETE)
    assert span.attributes[GenAI.OPERATION_NAME] == GenAI.OP_CHAT
    assert span.attributes[GenAI.REQUEST_MODEL] == "vendor/m"
    assert span.attributes[GenAI.RESPONSE_MODEL] == "m-2026"
    assert span.attributes[GenAI.PROVIDER_NAME] == "openrouter"
    assert span.attributes[GenAI.INPUT_TOKENS] == span.attributes[Attr.MODEL_PROMPT_TOKENS] == 5
    assert span.attributes[GenAI.OUTPUT_TOKENS] == 1


def test_tool_span_carries_tool_attributes_and_error_type(
    recording: tuple[Recording, InMemoryCollector],
) -> None:
    rec, collector = recording

    @traced_tool(rec.tracer)
    def lookup(key: str) -> str:
        if key == "bad":
            raise LookupError(key)
        return key

    with agent_scope(Agent("r", "researcher")):
        lookup("ok")
        with pytest.raises(LookupError):
            lookup("bad")
    rec.close()
    good, bad = collector.records
    assert good.attributes[GenAI.OPERATION_NAME] == GenAI.OP_EXECUTE_TOOL
    assert good.attributes[GenAI.TOOL_NAME] == "lookup"
    assert good.attributes[GenAI.TOOL_TYPE] == GenAI.TOOL_TYPE_FUNCTION
    assert good.attributes[GenAI.AGENT_NAME] == "r"
    assert bad.attributes[GenAI.ERROR_TYPE] == "LookupError"


def test_memory_spans_carry_operation_ids_digests_and_sequence(
    recording: tuple[Recording, InMemoryCollector],
) -> None:
    rec, collector = recording
    memory = MemoryTracer(rec.tracer)
    memory.read("notes/k", found=False, store="notes", record="k")
    memory.write("notes/k", {"claim": "a"}, store="notes", record="k")
    memory.read("notes/k", found=True, value={"claim": "a"}, store="notes", record="k")
    memory.write("notes/k", None, store="notes", record="k")
    rec.close()
    miss, write, hit, delete = collector.records
    assert [r.attributes[Attr.SEQ] for r in collector.records] == [1, 2, 3, 4]
    assert miss.attributes[GenAI.OPERATION_NAME] == GenAI.OP_SEARCH_MEMORY
    assert write.attributes[GenAI.OPERATION_NAME] == GenAI.OP_UPSERT_MEMORY
    assert delete.attributes[GenAI.OPERATION_NAME] == GenAI.OP_DELETE_MEMORY
    assert Attr.DIGEST not in miss.attributes
    assert hit.attributes[Attr.DIGEST] == write.attributes[Attr.DIGEST]
    assert hit.attributes[GenAI.MEMORY_STORE_ID] == "notes"
    assert hit.attributes[GenAI.MEMORY_RECORD_ID] == "k"


def test_langgraph_spans_carry_agent_and_memory_attributes() -> None:
    collector = InMemoryCollector()
    with Recording(collector) as recording:
        adapter = LangGraphAdapter(recording.tracer, {"a": "writer"}, workflow="two-step")

        def writer(state: MessagesState, store: BaseStore) -> dict[str, list[AIMessage]]:
            store.put(("notes",), "k", {"v": 1})
            item = store.get(("notes",), "k")
            assert item is not None
            return {"messages": [AIMessage(content="done")]}

        graph = StateGraph(MessagesState)
        graph.add_node("a", adapter.node("a", writer))
        graph.add_edge(START, "a")
        app = graph.compile(store=adapter.store(InMemoryStore()))
        with adapter.run():
            app.invoke({"messages": [HumanMessage(content="go")]})
    records = collector.records
    turn = _only(records, SpanKind.AGENT_TURN)
    assert turn.attributes[GenAI.OPERATION_NAME] == GenAI.OP_INVOKE_AGENT
    assert turn.attributes[GenAI.AGENT_NAME] == "a"
    assert _only(records, SpanKind.SYSTEM_RUN).attributes[GenAI.WORKFLOW_NAME] == "two-step"
    write = _only(records, SpanKind.MEMORY_WRITE)
    read = _only(records, SpanKind.MEMORY_READ)
    assert (
        write.attributes[GenAI.MEMORY_STORE_ID] == read.attributes[GenAI.MEMORY_STORE_ID] == "notes"
    )
    assert read.attributes[GenAI.MEMORY_RECORD_ID] == "k"
    assert read.attributes[Attr.DIGEST] == write.attributes[Attr.DIGEST]
    assert read.attributes[Attr.SEQ] == 2

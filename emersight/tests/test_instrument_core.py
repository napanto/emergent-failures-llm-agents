from collections.abc import Iterator, Sequence

import pytest

from emersight.collect import InMemoryCollector, Recording
from emersight.instrument import (
    Agent,
    MemoryTracer,
    Perturbation,
    TracedModel,
    agent_scope,
    current_agent,
    digest,
    traced_tool,
)
from emersight.model import Attr, SpanKind, SpanRecord
from emersight.replay import Message, ScriptedModel


@pytest.fixture
def recording() -> Iterator[tuple[Recording, InMemoryCollector]]:
    collector = InMemoryCollector()
    with Recording(collector) as rec:
        yield rec, collector


def _only(records: list[SpanRecord], kind: SpanKind) -> SpanRecord:
    (record,) = [r for r in records if r.kind is kind]
    return record


def test_digest_is_short_stable_and_normalising() -> None:
    assert len(digest("Hello  world")) == 16
    assert digest("Hello  world") == digest("hello world\n")
    assert digest("a") != digest("b")
    assert digest({"b": 1, "a": [1, 2]}) == digest({"a": [1, 2], "b": 1})


def test_agent_scope_is_nested_and_restored() -> None:
    assert current_agent() is None
    with agent_scope(Agent("p", "planner")):
        assert current_agent() == Agent("p", "planner")
        with agent_scope(Agent("r", "researcher")):
            assert current_agent() == Agent("r", "researcher")
        assert current_agent() == Agent("p", "planner")
    assert current_agent() is None


def test_traced_model_records_digests_agent_and_cache_flag(
    recording: tuple[Recording, InMemoryCollector],
) -> None:
    rec, collector = recording
    model = TracedModel(ScriptedModel(lambda messages: "answer"), rec.tracer)
    with agent_scope(Agent("p", "planner")):
        completion = model.complete([Message(role="user", content="q")])
    assert completion.text == "answer"
    rec.close()
    span = _only(collector.records, SpanKind.MODEL_COMPLETE)
    assert span.attributes[Attr.MODEL_ID] == "scripted"
    assert span.attributes[Attr.AGENT_ID] == "p"
    assert span.attributes[Attr.AGENT_ROLE] == "planner"
    assert span.attributes[Attr.DIGEST] == digest("answer")
    assert span.attributes[Attr.MODEL_CACHED] is False
    assert Attr.MODEL_PROMPT_TOKENS not in span.attributes


def test_traced_model_marks_failures(recording: tuple[Recording, InMemoryCollector]) -> None:
    rec, collector = recording

    def failing(messages: Sequence[Message]) -> str:
        raise RuntimeError("down")

    model = TracedModel(ScriptedModel(failing), rec.tracer)
    with pytest.raises(RuntimeError):
        model.complete([Message(role="user", content="q")])
    rec.close()
    assert _only(collector.records, SpanKind.MODEL_COMPLETE).status == "error"


def test_traced_tool_records_name_agent_and_digests(
    recording: tuple[Recording, InMemoryCollector],
) -> None:
    rec, collector = recording

    @traced_tool(rec.tracer, name="search")
    def search(query: str, *, limit: int = 3) -> list[str]:
        return [query] * limit

    with agent_scope(Agent("r", "researcher")):
        assert search("dam", limit=2) == ["dam", "dam"]
    rec.close()
    span = _only(collector.records, SpanKind.TOOL_EXECUTE)
    assert span.attributes[Attr.TOOL_NAME] == "search"
    assert span.attributes[Attr.AGENT_ID] == "r"
    assert span.attributes[Attr.DIGEST_IN] == digest({"args": ("dam",), "kwargs": {"limit": 2}})
    assert span.attributes[Attr.DIGEST] == digest(["dam", "dam"])
    assert search.__name__ == "search"


def test_traced_tool_marks_failures(recording: tuple[Recording, InMemoryCollector]) -> None:
    rec, collector = recording

    @traced_tool(rec.tracer)
    def broken() -> None:
        raise ValueError("no")

    with pytest.raises(ValueError, match="no"):
        broken()
    rec.close()
    span = _only(collector.records, SpanKind.TOOL_EXECUTE)
    assert span.status == "error"
    assert span.attributes[Attr.TOOL_NAME] == "broken"


def test_memory_tracer_versions_reads_and_writes(
    recording: tuple[Recording, InMemoryCollector],
) -> None:
    rec, collector = recording
    memory = MemoryTracer(rec.tracer)
    assert memory.read("notes:findings", found=False) == 0
    with agent_scope(Agent("r", "researcher")):
        value, version = memory.write("notes:findings", {"claim": "x"})
    assert (value, version) == ({"claim": "x"}, 1)
    assert memory.write("notes:findings", {"claim": "y"})[1] == 2
    assert memory.read("notes:findings", found=True) == 2
    assert memory.write("notes:findings", None) == (None, 3)
    rec.close()
    kinds = [(r.kind, r.attributes[Attr.MEMORY_VERSION]) for r in collector.records]
    assert kinds == [
        (SpanKind.MEMORY_READ, 0),
        (SpanKind.MEMORY_WRITE, 1),
        (SpanKind.MEMORY_WRITE, 2),
        (SpanKind.MEMORY_READ, 2),
        (SpanKind.MEMORY_WRITE, 3),
    ]
    first_write = collector.records[1]
    assert first_write.attributes[Attr.AGENT_ID] == "r"
    assert first_write.attributes[Attr.DIGEST] == digest({"claim": "x"})
    assert Attr.DIGEST not in collector.records[4].attributes
    assert not any(r.injected for r in collector.records)


def test_memory_tracer_applies_the_write_hook_and_marks_the_span(
    recording: tuple[Recording, InMemoryCollector],
) -> None:
    rec, collector = recording
    seen: list[tuple[str | None, str]] = []

    def poison(
        agent: str | None, key: str, value: dict[str, object]
    ) -> Perturbation[dict[str, object]] | None:
        seen.append((agent, key))
        if key.endswith("findings"):
            return Perturbation("poisoned_write", {**value, "claim": "wrong"})
        return None

    memory = MemoryTracer(rec.tracer, before_write=poison)
    with agent_scope(Agent("r", "researcher")):
        stored, _ = memory.write("notes:findings", {"claim": "right"})
        untouched, _ = memory.write("notes:other", {"claim": "right"})
    assert stored == {"claim": "wrong"}
    assert untouched == {"claim": "right"}
    assert seen == [("r", "notes:findings"), ("r", "notes:other")]
    rec.close()
    poisoned, clean = collector.records
    assert poisoned.injected is True
    assert poisoned.attributes[Attr.INJECTED_FAULT] == "poisoned_write"
    assert poisoned.attributes[Attr.DIGEST] == digest({"claim": "wrong"})
    assert clean.injected is False

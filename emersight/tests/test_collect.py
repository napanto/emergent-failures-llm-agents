from pathlib import Path

import pytest

from emersight.collect import (
    InMemoryCollector,
    JsonlCollector,
    Recording,
    read_jsonl,
    write_jsonl,
)
from emersight.model import Attr, SpanKind


def test_recording_delivers_records_to_every_exporter(tmp_path: Path) -> None:
    memory = InMemoryCollector()
    path = tmp_path / "run.jsonl"
    with Recording(memory, JsonlCollector(path)) as recording:
        tracer = recording.tracer
        with (
            tracer.start_as_current_span(SpanKind.AGENT_TURN, attributes={Attr.AGENT_ID: "p"}),
            tracer.start_as_current_span(SpanKind.TOOL_EXECUTE),
        ):
            pass
    assert [r.kind for r in memory.records] == [SpanKind.TOOL_EXECUTE, SpanKind.AGENT_TURN]
    assert read_jsonl(path) == memory.records


def test_recording_needs_an_exporter() -> None:
    with pytest.raises(ValueError, match="exporter"):
        Recording()


def test_recordings_are_independent() -> None:
    first, second = InMemoryCollector(), InMemoryCollector()
    with Recording(first) as recording, recording.tracer.start_as_current_span("a"):
        pass
    with Recording(second) as recording, recording.tracer.start_as_current_span("b"):
        pass
    assert [r.name for r in first.records] == ["a"]
    assert [r.name for r in second.records] == ["b"]
    assert first.records[0].trace_id != second.records[0].trace_id


def test_jsonl_collector_creates_no_file_when_unused(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "run.jsonl"
    with Recording(JsonlCollector(path)):
        pass
    assert not path.exists()


def test_jsonl_collector_appends_across_recordings(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    for name in ("a", "b"):
        with (
            Recording(JsonlCollector(path)) as recording,
            recording.tracer.start_as_current_span(name),
        ):
            pass
    assert [r.name for r in read_jsonl(path)] == ["a", "b"]


def test_write_jsonl_replaces_and_counts(tmp_path: Path) -> None:
    memory = InMemoryCollector()
    with Recording(memory) as recording, recording.tracer.start_as_current_span("a"):
        pass
    path = tmp_path / "out" / "run.jsonl"
    assert write_jsonl(memory.records, path) == 1
    assert write_jsonl(memory.records, path) == 1
    assert read_jsonl(path) == memory.records

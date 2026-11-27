import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode
from pydantic import ValidationError

from emersight.model import Attr, SpanKind, SpanRecord


def _finished_spans() -> list[SpanRecord]:
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracer = provider.get_tracer("test")
    with tracer.start_as_current_span(
        SpanKind.AGENT_TURN, attributes={Attr.AGENT_ID: "planner", "tags": ["a", "b"]}
    ) as turn:
        turn.set_attribute(Attr.INJECTED, True)
        with tracer.start_as_current_span("custom.thing") as child:
            child.set_status(StatusCode.ERROR, "boom")
    provider.shutdown()
    return [SpanRecord.from_readable_span(span) for span in exporter.get_finished_spans()]


def test_records_keep_identity_hierarchy_and_attributes() -> None:
    child, turn = _finished_spans()
    assert turn.parent_id is None
    assert child.parent_id == turn.span_id
    assert child.trace_id == turn.trace_id
    assert len(turn.trace_id) == 32
    assert len(turn.span_id) == 16
    assert turn.kind is SpanKind.AGENT_TURN
    assert child.kind is None
    assert turn.agent_id == "planner"
    assert turn.injected is True
    assert child.injected is False
    assert turn.attributes["tags"] == ["a", "b"]
    assert turn.duration_ns >= child.duration_ns >= 0


def test_status_is_mapped_to_three_values() -> None:
    child, turn = _finished_spans()
    assert child.status == "error"
    assert turn.status == "unset"


def test_records_round_trip_through_json() -> None:
    child, turn = _finished_spans()
    for record in (child, turn):
        assert SpanRecord.model_validate_json(record.model_dump_json()) == record


def test_identifiers_are_validated() -> None:
    with pytest.raises(ValidationError):
        SpanRecord(trace_id="xyz", span_id="0" * 16, name="n", start_ns=0, end_ns=0)

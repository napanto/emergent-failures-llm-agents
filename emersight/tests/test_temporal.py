"""Finite temporal contracts, delayed observation and missing-evidence boundaries."""

import itertools

import pytest

from emersight.detect.temporal import CompletionRate, ResponseObligation, TemporalMonitor
from emersight.model import Attr, GenAI, SpanKind, SpanRecord
from emersight.model.record import AttributeValue


def event(
    ident: int,
    when: int,
    *,
    kind: SpanKind = SpanKind.AGENT_MESSAGE,
    agent: str = "verifier",
    cause: int | None = None,
    argument: str | None = "same",
) -> SpanRecord:
    attrs: dict[str, AttributeValue] = {Attr.AGENT_ID: agent, GenAI.TOOL_NAME: "lookup"}
    if cause is not None:
        attrs[Attr.CAUSAL_PARENT] = f"{cause:016x}"
    if argument is not None:
        attrs[Attr.DIGEST_IN] = argument
    return SpanRecord(
        trace_id="1" * 32,
        span_id=f"{ident:016x}",
        name=kind,
        start_ns=when,
        end_ns=when,
        attributes=attrs,
    )


def request() -> SpanRecord:
    return event(1, 10, kind=SpanKind.AGENT_DELEGATE, agent="planner")


def test_arrival_after_deadline_does_not_make_an_on_time_response_late() -> None:
    monitor = TemporalMonitor()
    source = request()
    monitor.observe(source)
    contract = ResponseObligation(source.span_id, "verifier", 100)
    monitor.advance(19)
    assert monitor.response(contract).verdict == "pending"
    # Reception may happen much later; only event time and trusted progress matter.
    monitor.observe(event(2, 20, cause=1))
    monitor.advance(200)
    assert monitor.response(contract).verdict == "satisfied"


@pytest.mark.parametrize(("reply_time", "expected"), [(100, "satisfied"), (101, "violated")])
def test_inclusive_deadline_and_late_response(reply_time: int, expected: str) -> None:
    monitor = TemporalMonitor()
    monitor.observe(request())
    monitor.observe(event(2, reply_time, cause=1))
    contract = ResponseObligation(f"{1:016x}", "verifier", 100)
    if reply_time > 100:
        assert monitor.response(contract).verdict == "pending"
    monitor.advance(101)
    assert monitor.response(contract).verdict == expected


def test_absence_needs_progress_and_complete_capture() -> None:
    monitor = TemporalMonitor()
    monitor.observe(request())
    contract = ResponseObligation(f"{1:016x}", "verifier", 100)
    assert monitor.response(contract).verdict == "pending"
    monitor.advance(100)
    assert monitor.response(contract).verdict == "violated"
    assert monitor.response(contract, complete_capture=False).verdict == "unassessed"


def test_missing_correlation_is_unknown_but_a_known_other_request_is_not_a_reply() -> None:
    contract = ResponseObligation(f"{1:016x}", "verifier", 100)
    for cause, expected in [(None, "unassessed"), (9, "violated")]:
        monitor = TemporalMonitor()
        monitor.observe(request())
        monitor.observe(event(2, 50, cause=cause))
        monitor.advance(100)
        assert monitor.response(contract).verdict == expected


def test_watermarks_reject_new_old_events_but_allow_identical_redelivery() -> None:
    monitor = TemporalMonitor()
    original = request()
    monitor.observe(original)
    monitor.advance(100)
    monitor.observe(original)
    with pytest.raises(ValueError, match="watermark"):
        monitor.observe(event(2, 100, cause=1))
    with pytest.raises(ValueError, match="regress"):
        monitor.advance(99)
    with pytest.raises(ValueError, match="conflicting duplicate"):
        monitor.observe(original.model_copy(update={"end_ns": 11}))
    with pytest.raises(ValueError, match="one trace"):
        monitor.observe(event(2, 101).model_copy(update={"trace_id": "2" * 32}))


def test_monitor_owns_admitted_attribute_values() -> None:
    monitor = TemporalMonitor()
    monitor.observe(request())
    response = event(2, 20, cause=1)
    monitor.observe(response)
    response.attributes.pop(Attr.CAUSAL_PARENT)
    assert monitor.response(ResponseObligation(f"{1:016x}", "verifier", 30)).verdict == "satisfied"


@pytest.mark.parametrize(("spacing", "expected"), [(10, "violated"), (11, "satisfied")])
def test_rate_window_is_inclusive_and_uses_completed_events(spacing: int, expected: str) -> None:
    contract = CompletionRate("lookup", 5, 40, 0, 100)
    for order in itertools.permutations(range(1, 6)):
        monitor = TemporalMonitor()
        for index in order:
            monitor.observe(event(index, index * spacing, kind=SpanKind.TOOL_EXECUTE))
        monitor.advance(100)
        result = monitor.completion_rate(contract)
        assert result.verdict == expected
        assert len(result.spans) == (5 if expected == "violated" else 0)


def test_missing_arguments_do_not_become_equal_arguments() -> None:
    monitor = TemporalMonitor()
    contract = CompletionRate("lookup", 5, 100, 0, 100)
    for index in range(1, 5):
        monitor.observe(event(index, index, kind=SpanKind.TOOL_EXECUTE, argument=None))
    monitor.advance(4)
    assert monitor.completion_rate(contract).verdict == "pending"
    monitor.observe(event(5, 5, kind=SpanKind.TOOL_EXECUTE, argument=None))
    monitor.advance(100)
    assert monitor.completion_rate(contract).verdict == "unassessed"


def test_known_positive_witness_survives_incomplete_capture() -> None:
    monitor = TemporalMonitor()
    for index in range(1, 6):
        monitor.observe(event(index, index, kind=SpanKind.TOOL_EXECUTE))
    contract = CompletionRate("lookup", 5, 100, 0, 100)
    assert monitor.completion_rate(contract, complete_capture=False).verdict == "violated"


def test_rate_contract_does_not_count_redelivered_spans_or_other_tools() -> None:
    monitor = TemporalMonitor()
    item = event(1, 20, kind=SpanKind.TOOL_EXECUTE)
    for _ in range(10):
        monitor.observe(item)
    for index in range(2, 7):
        record = event(index, 20 + index, kind=SpanKind.TOOL_EXECUTE)
        record.attributes[GenAI.TOOL_NAME] = "other"
        monitor.observe(record)
    monitor.advance(100)
    contract = CompletionRate("lookup", 5, 50, 0, 100)
    assert monitor.completion_rate(contract).verdict == "satisfied"


def test_unknown_time_and_removed_capture_do_not_support_negatives() -> None:
    monitor = TemporalMonitor(time_available=False)
    monitor.observe(request())
    monitor.advance(200)
    assert (
        monitor.response(ResponseObligation(f"{1:016x}", "verifier", 100)).verdict == "unassessed"
    )
    contract = CompletionRate("lookup", 5, 100, 0, 100)
    for index in range(2, 7):
        monitor.observe(event(index, 0, kind=SpanKind.TOOL_EXECUTE))
    assert monitor.completion_rate(contract).verdict == "unassessed"
    other = TemporalMonitor()
    other.advance(100)
    assert other.completion_rate(contract, complete_capture=False).verdict == "unassessed"


def test_cardinality_can_exclude_bursts_without_timestamps() -> None:
    for distinct in (False, True):
        monitor = TemporalMonitor(time_available=False)
        count = 5 if distinct else 4
        for index in range(1, count + 1):
            monitor.observe(
                event(
                    index, 0, kind=SpanKind.TOOL_EXECUTE, argument=str(index) if distinct else None
                )
            )
        monitor.advance(100)
        contract = CompletionRate("lookup", 5, 20, 0, 100)
        assert monitor.completion_rate(contract).verdict == "satisfied"

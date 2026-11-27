"""Complete witnesses and missing-evidence controls for stale-generation checks."""

from dataclasses import replace

import pytest

from emersight.detect import MemoryOperation, stale_generation
from emersight.graph import CausalGraph
from emersight.model import Attr, SpanKind, SpanRecord
from support import Stream


def fixture(
    *,
    other_agent: str = "b",
    other_key: str = "board",
    other_value: str = "changed",
    other_sequence: int = 3,
) -> tuple[list[SpanRecord], MemoryOperation]:
    stream = Stream()
    a = stream.turn("a")
    b = stream.turn("b")
    read = stream.add(
        SpanKind.MEMORY_READ,
        "a",
        parent=a.span_id,
        attributes={Attr.MEMORY_KEY: "board", Attr.SEQ: 2, Attr.DIGEST: "original"},
    )
    stream.add(
        SpanKind.MEMORY_WRITE,
        other_agent,
        parent=b.span_id,
        attributes={Attr.MEMORY_KEY: other_key, Attr.SEQ: other_sequence, Attr.DIGEST: other_value},
    )
    write = stream.add(
        SpanKind.MEMORY_WRITE,
        "a",
        parent=a.span_id,
        attributes={Attr.MEMORY_KEY: "result", Attr.SEQ: 4, Attr.DIGEST: "answer"},
    )
    return stream.records, MemoryOperation((read.span_id,), write.span_id)


def test_intervening_cross_agent_value_change_flags_the_selected_write() -> None:
    records, operation = fixture()
    result = stale_generation(CausalGraph(records), [operation])
    assert len(result.findings) == 1
    assert result.findings[0].details["write"] == operation.write
    assert result.findings[0].agents == ("a", "b")
    assert operation.reads[0] in result.findings[0].spans
    assert not result.negative_writes
    assert not result.unassessed_writes


@pytest.mark.parametrize("change", ["same_value", "same_agent", "disjoint_key", "later_write"])
def test_legitimate_accesses_do_not_count_as_value_changes(change: str) -> None:
    records, operation = fixture(
        other_value="original" if change == "same_value" else "changed",
        other_agent="a" if change == "same_agent" else "b",
        other_key="other" if change == "disjoint_key" else "board",
        other_sequence=5 if change == "later_write" else 3,
    )
    result = stale_generation(CausalGraph(records), [operation])
    assert not result.findings
    assert not result.unassessed_writes
    assert result.negative_writes == (operation.write,)


@pytest.mark.parametrize("attribute", [Attr.DIGEST, Attr.SEQ, Attr.MEMORY_KEY, Attr.AGENT_ID])
def test_missing_intervening_metadata_does_not_become_a_negative(attribute: str) -> None:
    records, operation = fixture()
    other = records[-2]
    records[-2] = other.model_copy(
        update={
            "attributes": {
                key: value for key, value in other.attributes.items() if key != attribute
            }
        }
    )
    result = stale_generation(CausalGraph(records), [operation])
    assert not result.findings
    assert not result.negative_writes
    assert operation.write in result.unassessed_writes


def test_logical_order_is_independent_of_wall_clock_order() -> None:
    records, operation = fixture()
    other = records[-2]
    records[-2] = other.model_copy(update={"start_ns": 10000, "end_ns": 10001})
    result = stale_generation(CausalGraph(records), [operation])
    assert len(result.findings) == 1


def test_missing_reads_and_boolean_sequences_remain_unassessed() -> None:
    records, operation = fixture()
    result = stale_generation(CausalGraph(records), [replace(operation, reads=())])
    assert operation.write in result.unassessed_writes
    read = records[-3]
    records[-3] = read.model_copy(update={"attributes": {**read.attributes, Attr.SEQ: True}})
    result = stale_generation(CausalGraph(records), [operation])
    assert operation.write in result.unassessed_writes


def test_invalid_windows_and_mixed_traces_are_rejected() -> None:
    records, operation = fixture()
    graph = CausalGraph(records)
    with pytest.raises(ValueError, match="more than one"):
        stale_generation(graph, [operation, operation])
    with pytest.raises(ValueError, match="observed reads"):
        stale_generation(graph, [replace(operation, reads=("missing",))])
    records[-1] = records[-1].model_copy(update={"trace_id": "f" * 32})
    with pytest.raises(ValueError, match="one trace"):
        stale_generation(CausalGraph(records), [operation])

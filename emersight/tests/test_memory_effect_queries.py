"""Explicit uncertain effects cannot become data or stale-write witnesses."""

import itertools

import pytest

from emersight.detect import MemoryOperation, claim_origin, stale_generation
from emersight.graph import CausalGraph, EdgeKind, IncrementalGraph
from emersight.model import Attr, AttributeValue, SpanKind, SpanRecord
from emersight.replay import schedule_of
from support import Stream


@pytest.mark.parametrize("effect", ["accepted", "unknown", "not_applied", None])
def test_batch_and_incremental_queries_share_effect_eligibility(effect: str | None) -> None:
    stream = Stream()
    attributes: dict[str, AttributeValue] = {Attr.MEMORY_KEY: "k", Attr.MEMORY_VERSION: 1}
    if effect is not None:
        attributes[Attr.MEMORY_EFFECT] = effect
    write = stream.add(SpanKind.MEMORY_WRITE, "writer", attributes=attributes)
    read = stream.add(
        SpanKind.MEMORY_READ, "reader", attributes={Attr.MEMORY_KEY: "k", Attr.MEMORY_VERSION: 1}
    )
    expected = [(write.span_id, read.span_id)] if effect in {None, "accepted"} else []
    for order in itertools.permutations(stream.records):
        online = IncrementalGraph()
        for record in order:
            online.add(record)
        assert online.snapshot().edges(EdgeKind.DATA) == expected
        assert CausalGraph(order).edges(EdgeKind.DATA) == expected
        if effect in {"unknown", "not_applied"}:
            assert write.span_id in online.unsupported
    graph = CausalGraph(stream.records)
    # Even explicitly imported relationships cannot promote a rejected origin.
    graph.graph.add_edge(write.span_id, read.span_id, kind=EdgeKind.DATA)
    origin = claim_origin(graph, read.span_id, "k")
    assert (origin is not None) == (effect in {None, "accepted"})


@pytest.mark.parametrize(("version", "found"), [(None, True), (True, True), (1, False)])
def test_unknown_or_absent_read_is_unsupported_not_a_pending_writer(
    version: int | bool | None, found: bool
) -> None:
    stream = Stream()
    attributes: dict[str, AttributeValue] = {
        Attr.MEMORY_KEY: "k",
        f"{Attr.MEMORY_KEY}.found": found,
    }
    if version is not None:
        attributes[Attr.MEMORY_VERSION] = version
    read = stream.add(SpanKind.MEMORY_READ, attributes=attributes)
    graph = IncrementalGraph()
    graph.add(read)
    assert graph.pending["data"] == 0
    assert read.span_id in graph.unsupported
    assert not CausalGraph(stream.records).edges(EdgeKind.DATA)


def operation(effect: str) -> tuple[list[SpanRecord], MemoryOperation]:
    stream = Stream()
    read = stream.add(
        SpanKind.MEMORY_READ,
        "a",
        attributes={Attr.MEMORY_KEY: "k", Attr.SEQ: 1, Attr.DIGEST: "before"},
    )
    stream.add(
        SpanKind.MEMORY_WRITE,
        "b",
        attributes={
            Attr.MEMORY_KEY: "k",
            Attr.SEQ: 2,
            Attr.DIGEST: "after",
            Attr.MEMORY_EFFECT: effect,
        },
    )
    target = stream.add(
        SpanKind.MEMORY_WRITE,
        "a",
        attributes={
            Attr.MEMORY_KEY: "out",
            Attr.SEQ: 3,
            Attr.DIGEST: "answer",
            Attr.MEMORY_EFFECT: "accepted",
        },
    )
    return stream.records, MemoryOperation((read.span_id,), target.span_id)


@pytest.mark.parametrize("effect", ["accepted", "unknown", "not_applied"])
def test_stale_assessment_distinguishes_rejected_from_uncertain_candidates(effect: str) -> None:
    records, selected = operation(effect)
    result = stale_generation(CausalGraph(records), [selected])
    assert bool(result.findings) == (effect == "accepted")
    assert bool(result.negative_writes) == (effect == "not_applied")
    assert bool(result.unassessed_writes) == (effect == "unknown")


@pytest.mark.parametrize("effect", ["unknown", "not_applied"])
def test_unacknowledged_target_cannot_be_a_stale_positive(effect: str) -> None:
    records, selected = operation("accepted")
    records[-1].attributes[Attr.MEMORY_EFFECT] = effect
    result = stale_generation(CausalGraph(records), [selected])
    assert not result.findings
    assert not result.negative_writes
    assert selected.write in result.unassessed_writes


def test_unknown_read_provenance_cannot_establish_a_negative() -> None:
    records, selected = operation("not_applied")
    records[0].attributes[Attr.MEMORY_PROVENANCE_REASON] = "overlapping_write"
    result = stale_generation(CausalGraph(records), [selected])
    assert not result.findings
    assert not result.negative_writes
    assert selected.write in result.unassessed_writes


def test_known_positive_remains_when_a_separate_candidate_is_uncertain() -> None:
    records, selected = operation("accepted")
    other = records[1].model_copy(deep=True, update={"span_id": "f" * 16})
    other.attributes[Attr.MEMORY_EFFECT] = "unknown"
    result = stale_generation(CausalGraph([*records, other]), [selected])
    assert len(result.findings) == 1
    assert other.span_id not in result.findings[0].spans


@pytest.mark.parametrize(("attribute", "new_value"), [(Attr.SEQ, 2), (Attr.OP, "b:1:memory")])
def test_schedule_rejects_contradictory_batch_stamps(attribute: str, new_value: int | str) -> None:
    stream = Stream()
    original = stream.add(SpanKind.MEMORY_WRITE, attributes={Attr.OP: "a:1:memory", Attr.SEQ: 1})
    changed = original.model_copy(deep=True, update={"span_id": "f" * 16})
    changed.attributes[attribute] = new_value
    with pytest.raises(ValueError, match="contradictory"):
        schedule_of([original, changed])

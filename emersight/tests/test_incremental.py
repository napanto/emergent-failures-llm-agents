"""Explicit graph reconstruction under incomplete and reordered span delivery."""

import itertools
import random

import pytest

from emersight.graph import CausalGraph, EdgeKind, IncrementalGraph
from emersight.model import Attr, SpanKind, SpanRecord
from emersight.model.record import AttributeValue


def span(
    ident: int, kind: SpanKind, *, parent: int | None = 1, cause: int | None = None
) -> SpanRecord:
    attrs: dict[str, AttributeValue] = {Attr.AGENT_ID: f"agent-{ident % 2}"}
    if cause is not None:
        attrs[Attr.CAUSAL_PARENT] = f"{cause:016x}"
    if kind in (SpanKind.MEMORY_READ, SpanKind.MEMORY_WRITE):
        attrs.update({Attr.MEMORY_KEY: "shared/item", Attr.MEMORY_VERSION: 1})
    return SpanRecord(
        trace_id="1" * 32,
        span_id=f"{ident:016x}",
        parent_id=f"{parent:016x}" if parent is not None else None,
        name=kind,
        start_ns=ident * 10,
        end_ns=ident * 10 + 1,
        attributes=attrs,
    )


def relations(graph: CausalGraph) -> set[tuple[str, str, EdgeKind]]:
    return {(u, v, graph.graph[u][v]["kind"]) for u, v in graph.graph.edges}


def test_every_prefix_matches_batch_reconstruction_under_all_small_arrival_orders() -> None:
    records = [
        span(1, SpanKind.SYSTEM_RUN, parent=None),
        span(2, SpanKind.MEMORY_WRITE),
        span(3, SpanKind.MEMORY_READ),
        span(4, SpanKind.AGENT_DELEGATE),
        span(5, SpanKind.AGENT_TURN, cause=4),
    ]
    for order in itertools.permutations(records):
        stream = IncrementalGraph()
        received = []
        for record in order:
            stream.add(record)
            received.append(record)
            actual = stream.snapshot()
            assert relations(actual) == relations(CausalGraph(received))
            assert all(
                not data.get("inferred", False) for _, _, data in actual.graph.edges(data=True)
            )
        assert stream.pending == {"containment": 0, "causes": 0, "data": 0}


def test_known_but_unavailable_reference_is_pending_and_is_not_guessed() -> None:
    stream = IncrementalGraph()
    stream.add(span(6, SpanKind.AGENT_MESSAGE))
    stream.add(span(7, SpanKind.AGENT_TURN, cause=4))
    assert stream.pending["causes"] == 1
    assert not stream.snapshot().edges(EdgeKind.COMMUNICATION)
    assert not stream.snapshot().edges(EdgeKind.CONTROL)
    stream.add(span(4, SpanKind.AGENT_DELEGATE))
    assert stream.pending["causes"] == 0
    assert stream.snapshot().edges(EdgeKind.CONTROL) == [(f"{4:016x}", f"{7:016x}")]


def test_communication_edges_and_edge_priority_do_not_depend_on_arrival_order() -> None:
    records = [
        span(1, SpanKind.SYSTEM_RUN, parent=None),
        span(2, SpanKind.MEMORY_WRITE),
        span(3, SpanKind.MEMORY_READ, parent=2),
        span(6, SpanKind.AGENT_MESSAGE),
        span(7, SpanKind.AGENT_TURN, cause=6),
    ]
    expected = relations(CausalGraph(records))
    for seed in range(24):
        order = list(records)
        random.Random(seed).shuffle(order)
        stream = IncrementalGraph()
        for record in order:
            stream.add(record)
        assert relations(stream.snapshot()) == expected
        assert stream.snapshot().edge_kind(f"{2:016x}", f"{3:016x}") == EdgeKind.DATA


def test_invalid_identity_and_version_inputs_do_not_partially_change_the_graph() -> None:
    stream = IncrementalGraph()
    first = span(2, SpanKind.MEMORY_WRITE)
    stream.add(first)
    assert stream.add(first) == ()
    with pytest.raises(ValueError, match="conflicting duplicate"):
        stream.add(first.model_copy(update={"end_ns": 99}))
    with pytest.raises(ValueError, match="unique write"):
        stream.add(span(8, SpanKind.MEMORY_WRITE))
    with pytest.raises(ValueError, match="one trace"):
        stream.add(span(9, SpanKind.AGENT_TURN).model_copy(update={"trace_id": "2" * 32}))
    assert len(stream) == 1


def test_containment_cycles_are_rejected_and_snapshots_do_not_mutate_the_builder() -> None:
    stream = IncrementalGraph()
    stream.add(span(2, SpanKind.AGENT_TURN, parent=3))
    with pytest.raises(ValueError, match="cycle"):
        stream.add(span(3, SpanKind.AGENT_TURN, parent=2))
    copy = stream.snapshot()
    copy.records[f"{2:016x}"].attributes.clear()
    copy.graph.clear()
    assert len(stream.snapshot()) == 1
    assert stream.snapshot().records[f"{2:016x}"].agent_id is not None

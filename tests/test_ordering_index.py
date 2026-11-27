"""Efficient read-from inference retains the exhaustive baseline's semantics."""

import random

from emersight.graph import CausalGraph, EdgeKind
from emersight.model import Attr, AttributeValue, SpanKind, SpanRecord
from evaluation.research_graph import infer_ordered_memory


def test_ordering_index_matches_exhaustive_search_with_overlaps_and_boundary_ties() -> None:
    rng = random.Random(21891)
    records = []
    for index in range(250):
        generated_key = rng.choice(("a", "b", "c", False, None))
        attrs: dict[str, AttributeValue] = {}
        if generated_key is not None:
            attrs[Attr.MEMORY_KEY] = generated_key
        start = rng.randrange(50)
        records.append(
            SpanRecord(
                trace_id="0" * 32,
                span_id=f"{index + 1:016x}",
                start_ns=start,
                end_ns=start + rng.randrange(5),
                name=(SpanKind.MEMORY_READ if index % 3 else SpanKind.MEMORY_WRITE),
                attributes=attrs,
            )
        )
    rng.shuffle(records)
    graph = CausalGraph(records)
    expected = set()
    writes = graph.spans(SpanKind.MEMORY_WRITE)
    for read in graph.spans(SpanKind.MEMORY_READ):
        key = read.attributes.get(Attr.MEMORY_KEY)
        if not isinstance(key, str):
            continue
        possible = [
            w
            for w in writes
            if w.attributes.get(Attr.MEMORY_KEY) == key and w.end_ns <= read.start_ns
        ]
        if possible:
            chosen = max(possible, key=lambda r: (r.end_ns, r.start_ns))
            expected.add((chosen.span_id, read.span_id))
    infer_ordered_memory(graph)
    assert set(graph.edges(EdgeKind.DATA)) == expected

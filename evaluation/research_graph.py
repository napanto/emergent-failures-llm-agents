"""Independent read-from scoring and concrete telemetry input views."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from emersight.detect import circular_delegation
from emersight.graph import CausalGraph, EdgeKind
from emersight.model import CONVENTIONAL_FLOOR, Attr, GenAI, Signal, SpanKind, SpanRecord, without
from workloads.research import RunResult

MEMORY_KINDS = {SpanKind.MEMORY_READ, SpanKind.MEMORY_WRITE}


def detector_inputs(records: Iterable[SpanRecord]) -> list[SpanRecord]:
    """Remove intervention annotations without removing actual recorded behavior."""
    return [
        r.model_copy(
            update={
                "attributes": {
                    k: v
                    for k, v in r.attributes.items()
                    if k not in {Attr.INJECTED, Attr.INJECTED_FAULT}
                }
            }
        )
        for r in records
    ]


def ledger_edges(run: RunResult) -> set[tuple[str, str]]:
    """Align independently recorded store operations without using trace versions.

    Identity is checked by operation kind, agent and key in observed operation
    order. Versions and read-from indices come exclusively from the inner
    store ledger. Missing or differently ordered spans fail this integrity
    check instead of silently becoming reference labels.
    """
    spans = sorted(
        (r for r in run.spans if r.kind in MEMORY_KINDS), key=lambda r: (r.start_ns, r.end_ns)
    )
    if len(spans) != len(run.memory):
        raise ValueError("memory span count differs from the independent store history")
    edges = set()
    for event, span in zip(run.memory, spans, strict=True):
        kind = SpanKind.MEMORY_READ if event.access == "read" else SpanKind.MEMORY_WRITE
        if (
            span.kind != kind
            or span.agent_id != event.agent
            or span.attributes.get(Attr.MEMORY_KEY) != event.key
        ):
            raise ValueError("memory event identity differs between ledger and telemetry")
        if event.read_from is not None:
            edges.add((spans[event.read_from].span_id, span.span_id))
    return edges


def genai_memory_view(records: list[SpanRecord]) -> list[SpanRecord]:
    """Retain native structure and emitted standard GenAI memory fields.

    The retained operation names are normalized into the analysis vocabulary.
    Memory versions, custom causal links and digests are absent. Agent and
    memory identities are derived only from retained standard fields. This
    is a specified instrumentation view, not a limit on what OTel can encode.
    """
    reduced = without(records, [Signal.MESSAGES])
    result = []
    for record in reduced:
        attrs = {
            k: v
            for k, v in record.attributes.items()
            if k.startswith("gen_ai.") or k == GenAI.ERROR_TYPE
        }
        agent = attrs.get(GenAI.AGENT_NAME)
        if isinstance(agent, str):
            attrs[Attr.AGENT_ID] = agent
        store, item = attrs.get(GenAI.MEMORY_STORE_ID), attrs.get(GenAI.MEMORY_RECORD_ID)
        if isinstance(store, str) and isinstance(item, str):
            attrs[Attr.MEMORY_KEY] = store + "/" + item
        result.append(record.model_copy(update={"attributes": attrs}))
    return result


def infer_ordered_memory(graph: CausalGraph) -> None:
    """Infer read-from edges from the latest completed write to a record.

    This ordering baseline is appropriate to the recorded single-host timing
    contract. It is not assumed correct under concurrent unlogged effects,
    clock skew, or writes whose recorded duration differs from commit timing.
    """
    writes = sorted(
        graph.spans(SpanKind.MEMORY_WRITE), key=lambda r: (r.end_ns, r.start_ns, r.span_id)
    )
    latest_by_key: dict[str, SpanRecord] = {}
    position = 0
    for read in graph.spans(SpanKind.MEMORY_READ):
        while position < len(writes) and writes[position].end_ns <= read.start_ns:
            write = writes[position]
            position += 1
            write_key = write.attributes.get(Attr.MEMORY_KEY)
            if not isinstance(write_key, str):
                continue
            previous = latest_by_key.get(write_key)
            if previous is None or (write.end_ns, write.start_ns) > (
                previous.end_ns,
                previous.start_ns,
            ):
                latest_by_key[write_key] = write
        key = read.attributes.get(Attr.MEMORY_KEY)
        if not isinstance(key, str):
            continue
        latest = latest_by_key.get(key)
        if latest is not None:
            graph.graph.add_edge(latest.span_id, read.span_id, kind=EdgeKind.DATA, inferred=True)


def edge_scores(predicted: set[tuple[str, str]], expected: set[tuple[str, str]]) -> dict[str, Any]:
    """Retain exact counts and explicit undefined ratios for empty denominators."""
    tp, fp, fn = len(predicted & expected), len(predicted - expected), len(expected - predicted)
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall}


def analyze_graphs(run: RunResult) -> dict[str, object]:
    """Compare reconstruction views against independent operation-history edges."""
    expected = ledger_edges(run)
    records = detector_inputs(run.spans)
    views = {
        "full": records,
        "without_memory": without(records, [Signal.MEMORY]),
        "without_causal": without(records, [Signal.CAUSAL]),
        "without_messages": without(records, [Signal.MESSAGES]),
        "without_digests": without(records, [Signal.DIGESTS]),
        "basic_tracing": without(records, CONVENTIONAL_FLOOR),
        "genai_memory_ordering": genai_memory_view(records),
    }
    result: dict[str, object] = {}
    for name, view in views.items():
        graph = CausalGraph(view, infer_missing_causes=True)
        if name == "genai_memory_ordering":
            infer_ordered_memory(graph)
        predicted = set(graph.edges(EdgeKind.DATA))
        result[name] = {
            "read_from": edge_scores(predicted, expected),
            "delegation_cycles": len(circular_delegation(graph)),
            "spans": len(view),
        }
    return result


def graph_signature(records: list[SpanRecord]) -> dict[str, object]:
    """Canonicalize graph relations while excluding incidental identifiers/clocks."""
    ordered = sorted(records, key=lambda r: (r.start_ns, r.end_ns))
    identity = {record.span_id: i for i, record in enumerate(ordered)}
    graph = CausalGraph(records)
    nodes = [(r.name, r.agent_id) for r in ordered]
    edges = sorted(
        (identity[a], identity[b], str(data["kind"])) for a, b, data in graph.graph.edges(data=True)
    )
    return {"nodes": nodes, "edges": edges}

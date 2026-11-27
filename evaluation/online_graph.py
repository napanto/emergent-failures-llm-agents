"""Online graph consumption and independent prefix checks for native executions."""

from __future__ import annotations

import random
import time
from typing import Any

from emersight.graph import CausalGraph, EdgeKind, IncrementalGraph
from emersight.model import Attr, SpanRecord
from workloads.research import RunResult

from evaluation.research_graph import ledger_edges


def observations(record: SpanRecord) -> SpanRecord:
    """Exclude intervention and replay annotations without altering physical times."""
    excluded = {Attr.INJECTED, Attr.INJECTED_FAULT, Attr.MODEL_CACHED}
    return record.model_copy(
        update={"attributes": {k: v for k, v in record.attributes.items() if k not in excluded}}
    )


def relations(graph: CausalGraph) -> set[tuple[str, str, str]]:
    """Canonical relation identities, independent of graph insertion order."""
    return {
        (source, target, str(value["kind"]))
        for source, target, value in graph.graph.edges(data=True)
    }


class LiveGraph:
    """Update graph state directly from synchronous finished-span callbacks."""

    def __init__(self) -> None:
        self.builder = IncrementalGraph()
        self.records: list[SpanRecord] = []
        self.steps: list[dict[str, Any]] = []
        self.errors: list[str] = []

    def receive(self, raw: SpanRecord) -> None:
        """Retain callback failures explicitly; SDK exporters may catch exceptions."""
        received = time.time_ns()
        start = time.perf_counter_ns()
        record = observations(raw)
        self.records.append(record)
        changes: tuple[tuple[str, str, EdgeKind], ...] = ()
        try:
            changes = self.builder.add(record)
        except Exception as error:
            self.errors.append(type(error).__name__ + ": " + str(error))
        elapsed = time.perf_counter_ns() - start
        self.steps.append(
            {
                "span": record.span_id,
                "received_ns": received,
                "source_end_to_callback_ns": received - record.end_ns,
                "admission_ns": elapsed,
                "changes": [(source, target, str(kind)) for source, target, kind in changes],
                "pending": self.builder.pending,
            }
        )


def verify_prefixes(run: RunResult, records: list[SpanRecord]) -> dict[str, Any]:
    """Check every prefix against batch relations and independently aligned store receipts."""
    truth = ledger_edges(run)
    builder = IncrementalGraph()
    seen: set[str] = set()
    prefix = []
    batch_mismatches = false_data = missed_available = 0
    pending_peak = {"containment": 0, "causes": 0, "data": 0}
    newly_available_before_end = set()
    for index, record in enumerate(records):
        builder.add(record)
        seen.add(record.span_id)
        prefix.append(record)
        graph = builder.snapshot()
        batch_mismatches += relations(graph) != relations(CausalGraph(prefix))
        actual = set(graph.edges(EdgeKind.DATA))
        available = {
            (source, target) for source, target in truth if source in seen and target in seen
        }
        false_data += len(actual - available)
        missed_available += len(available - actual)
        if index + 1 < len(records):
            newly_available_before_end.update(actual)
        for key, count in builder.pending.items():
            pending_peak[key] = max(pending_peak[key], count)
    return {
        "prefixes": len(records),
        "batch_mismatched_prefixes": batch_mismatches,
        "false_data_edge_prefix_occurrences": false_data,
        "missed_available_data_edge_prefix_occurrences": missed_available,
        "reference_data_edges": len(truth),
        "data_edges_available_before_final_span": len(newly_available_before_end),
        "pending_peak": pending_peak,
        "final_pending": builder.pending,
        "unsupported_spans": builder.unsupported,
    }


def delayed_order(records: list[SpanRecord], seed: int) -> list[SpanRecord]:
    """Stress delivery order using seeded per-source delays, preserving source FIFO.

    This is a controlled replay permutation, not a measured network delay.
    Physical event timestamps remain unchanged and are not ranked or rescaled.
    """
    rng = random.Random(12013 + seed)
    sources = sorted({r.agent_id or "system" for r in records})
    span_range = max(r.end_ns for r in records) - min(r.start_ns for r in records) + 1
    offsets = {source: rng.randrange(4) * span_range for source in sources}
    return sorted(
        records, key=lambda r: (r.end_ns + offsets[r.agent_id or "system"], r.end_ns, r.span_id)
    )

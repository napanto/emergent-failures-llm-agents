"""Observation-only operation windows and comparisons for the task-board contract."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from emersight.detect import MemoryOperation, stale_generation
from emersight.detect.stale import sequence
from emersight.graph import CausalGraph, EdgeKind
from emersight.model import Attr, Signal, SpanKind, SpanRecord, without
from workloads.software import SoftwareRun

from evaluation.observations import structural_observations
from evaluation.research_graph import edge_scores, genai_memory_view, infer_ordered_memory
from evaluation.software_reference import align_memory, read_from_edges, stale_commits


def operations(graph: CausalGraph) -> list[MemoryOperation]:
    """Select worker writes and their latest reads using observations alone.

    The task-board contract performs at most one accepted write per worker
    activation and uses its most recently validated snapshot. This selector
    is not valid for applications that retain an earlier snapshot after a
    later read. Neither condition, seed priority nor independent receipts
    enter selection. Unknown read metadata remains in the window so the
    detector can report missing evidence instead of inventing a negative.
    """
    reads: dict[str, list[SpanRecord]] = defaultdict(list)
    writes: dict[str, list[SpanRecord]] = defaultdict(list)
    for record in graph:
        if record.kind not in {SpanKind.MEMORY_READ, SpanKind.MEMORY_WRITE}:
            continue
        turn = graph.turn_of(record.span_id)
        if turn is None or not (turn.agent_id or "").startswith("worker-"):
            continue
        (reads if record.kind == SpanKind.MEMORY_READ else writes)[turn.span_id].append(record)
    result = []
    for turn_id, group in writes.items():
        if len(group) != 1:
            raise ValueError(
                "task-board observation contract requires one accepted write per activation"
            )
        write = group[0]
        selected: dict[str, SpanRecord] = {}
        unknown = []
        for read in reads[turn_id]:
            order, end = sequence(read), sequence(write)
            key = read.attributes.get(Attr.MEMORY_KEY)
            if order is None or end is None or not isinstance(key, str):
                unknown.append(read.span_id)
            elif order < end and (key not in selected or order > (sequence(selected[key]) or 0)):
                selected[key] = read
        result.append(
            MemoryOperation(tuple([r.span_id for r in selected.values()] + unknown), write.span_id)
        )
    return result


def changed_version_proxy(graph: CausalGraph, windows: list[MemoryOperation]) -> set[str]:
    """Flag intervening newer versions without claiming they changed values."""
    flagged = set()
    for window in windows:
        target = graph.records[window.write]
        end = sequence(target)
        for ident in window.reads:
            read = graph.records[ident]
            start = sequence(read)
            version = read.attributes.get(Attr.MEMORY_VERSION)
            for other in graph.spans(SpanKind.MEMORY_WRITE):
                order = sequence(other)
                other_version = other.attributes.get(Attr.MEMORY_VERSION)
                if (
                    start is not None
                    and end is not None
                    and order is not None
                    and start < order < end
                    and other.agent_id != target.agent_id
                    and other.attributes.get(Attr.MEMORY_KEY)
                    == read.attributes.get(Attr.MEMORY_KEY)
                    and type(version) is int
                    and type(other_version) is int
                    and other_version > version
                ):
                    flagged.add(window.write)
    return flagged


def location_counts(predicted: set[str], expected: set[str]) -> dict[str, Any]:
    """Keep write identities and their undefined precision/recall explicit."""
    tp, fp, fn = len(predicted & expected), len(predicted - expected), len(expected - predicted)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
    }


def analyze_software(run: SoftwareRun) -> dict[str, Any]:
    """Compare predicted write locations and edges with independently aligned truth."""
    alignment = align_memory(run)
    expected = {alignment[row["write"]] for row in stale_commits(run)}
    expected_edges = read_from_edges(run)
    observed = structural_observations(list(run.spans))
    views = {
        "full": observed,
        "without_digests": without(observed, [Signal.DIGESTS]),
        "without_memory": without(observed, [Signal.MEMORY]),
        "without_causal": without(observed, [Signal.CAUSAL]),
        "without_messages": without(observed, [Signal.MESSAGES]),
        "without_model": without(observed, [Signal.MODEL]),
    }
    results = {}
    for name, records in views.items():
        graph = CausalGraph(records, infer_missing_causes=True)
        windows = operations(graph)
        assessed = stale_generation(graph, windows)
        predicted = {str(finding.details["write"]) for finding in assessed.findings}
        results[name] = {
            "stale_locations": location_counts(predicted, expected),
            "read_from": edge_scores(set(graph.edges(EdgeKind.DATA)), expected_edges),
            "assessed_writes": len(assessed.findings) + len(assessed.negative_writes),
            "unassessed_writes": len(assessed.unassessed_writes),
            "reference_worker_commits": len(run.commits),
        }
    full = CausalGraph(observed)
    proxy = changed_version_proxy(full, operations(full))
    results["version_change_proxy"] = {"stale_locations": location_counts(proxy, expected)}
    standard = CausalGraph(genai_memory_view(observed), infer_missing_causes=True)
    infer_ordered_memory(standard)
    results["genai_memory_ordering"] = {
        "read_from": edge_scores(set(standard.edges(EdgeKind.DATA)), expected_edges),
        "stale_locations": None,
        "reason": "this emitted standard-field view has no observed value comparisons",
    }
    return results

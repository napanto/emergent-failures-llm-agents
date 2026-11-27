"""Stale read/write operations under an explicit logical-clock contract."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass

from emersight.detect.findings import Finding
from emersight.graph import CausalGraph
from emersight.model import Attr, SpanKind, SpanRecord
from emersight.model.memory import accepted_write


@dataclass(frozen=True)
class MemoryOperation:
    """Observed reads used by one accepted write, selected by the caller.

    Selection requires an application operation contract. Agent turns are
    not automatically read/write transactions. Span IDs come from observed
    telemetry; independent reference effects must not select these windows.
    """

    reads: tuple[str, ...]
    write: str


@dataclass(frozen=True)
class StaleAssessment:
    """Positive witnesses, assessed negatives and explicitly missing evidence."""

    findings: tuple[Finding, ...]
    negative_writes: tuple[str, ...]
    unassessed_writes: dict[str, str]


def sequence(record: SpanRecord) -> int | None:
    """Return a real integer sequence; booleans and absent clocks are unknown."""
    value = record.attributes.get(Attr.SEQ)
    return value if type(value) is int else None


def stale_generation(graph: CausalGraph, operations: Iterable[MemoryOperation]) -> StaleAssessment:
    """Find cross-agent value changes between a selected read and its write.

    All relevant store operations must be captured with globally comparable
    sequence numbers within one trace, unambiguous keys and accepted effects.
    Values are compared by their recorded digests, not versions or timestamps.
    The caller declares which reads the write uses; this function does not
    infer whether an earlier proposal was discarded or semantically harmful.

    Missing evidence prevents a negative assessment. A complete positive
    witness remains positive even if another candidate lacks metadata.

    Args:
        graph: Observations from one trace, with a common logical clock.
        operations: Observed read/write windows defined by the application.

    Returns:
        Findings and separate negative/unassessed write identities.

    Raises:
        ValueError: For mixed traces, absent/incorrectly typed operation spans,
            or duplicate target writes.
    """
    if len({record.trace_id for record in graph}) > 1:
        raise ValueError("stale generation requires one trace with a common logical clock")
    writes = defaultdict(list)
    unknown_key = False
    for record in graph.spans(SpanKind.MEMORY_WRITE):
        if record.attributes.get(Attr.MEMORY_EFFECT) == "not_applied":
            continue
        key = record.attributes.get(Attr.MEMORY_KEY)
        if isinstance(key, str):
            writes[key].append(record)
        else:
            unknown_key = True
    findings = []
    negatives = []
    unassessed = {}
    seen = set()
    for operation in operations:
        if operation.write in seen:
            raise ValueError("a target write occurs in more than one operation")
        seen.add(operation.write)
        write = graph.records.get(operation.write)
        reads = [graph.records.get(ident) for ident in operation.reads]
        if (
            write is None
            or write.kind != SpanKind.MEMORY_WRITE
            or any(record is None or record.kind != SpanKind.MEMORY_READ for record in reads)
        ):
            raise ValueError("operation identities must name observed reads and a write")
        if not accepted_write(write):
            unassessed[write.span_id] = "target write effect is not acknowledged"
            continue
        end = sequence(write)
        missing = "unlocated write in trace" if unknown_key else None
        witnesses: dict[str, SpanRecord] = {}
        if not reads:
            missing = "operation has no observed reads"
        if end is None or write.agent_id is None:
            missing = "target write lacks sequence or agent identity"
        else:
            for read in reads:
                assert read is not None
                start = sequence(read)
                key = read.attributes.get(Attr.MEMORY_KEY)
                value = read.attributes.get(Attr.DIGEST)
                if (
                    start is None
                    or start >= end
                    or not isinstance(key, str)
                    or not isinstance(value, str)
                    or read.agent_id != write.agent_id
                    or (
                        Attr.MEMORY_PROVENANCE_REASON in read.attributes
                        and Attr.MEMORY_VERSION not in read.attributes
                    )
                ):
                    missing = "read lacks a valid sequence, key, value or matching agent"
                    continue
                for other in writes[key]:
                    if other.span_id == write.span_id:
                        continue
                    if not accepted_write(other):
                        # An uncertain same-key effect cannot supply a witness
                        # or establish absence of an intervening change. Its
                        # admission position alone is not effect ordering.
                        missing = "candidate write effect is unknown"
                        continue
                    order = sequence(other)
                    if order is None:
                        missing = "candidate write lacks sequence"
                        continue
                    if not start < order < end:
                        continue
                    if other.agent_id is None:
                        missing = "intervening write lacks agent identity"
                        continue
                    if other.agent_id == write.agent_id:
                        continue
                    changed = other.attributes.get(Attr.DIGEST)
                    if not isinstance(changed, str):
                        missing = "intervening write lacks a value digest"
                    elif value != changed:
                        witnesses[read.span_id] = read
                        witnesses[other.span_id] = other
        if witnesses:
            evidence = sorted(
                witnesses.values(), key=lambda record: (sequence(record) or 0, record.span_id)
            )
            findings.append(
                Finding(
                    detector="stale_generation",
                    pathology="stale_generation",
                    agents=tuple(
                        dict.fromkeys([write.agent_id or "", *[r.agent_id or "" for r in evidence]])
                    ),
                    spans=tuple([r.span_id for r in evidence] + [write.span_id]),
                    summary="Another agent changed an observed value before the selected write",
                    details={"write": write.span_id, "read_count": len(reads)},
                )
            )
        elif missing is not None:
            unassessed[write.span_id] = missing
        else:
            negatives.append(write.span_id)
    return StaleAssessment(tuple(findings), tuple(negatives), unassessed)

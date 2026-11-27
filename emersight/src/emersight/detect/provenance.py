"""Attribution of a claim to the memory write it came from."""

from __future__ import annotations

from typing import TYPE_CHECKING

from emersight.detect.findings import Finding
from emersight.model import Attr, SpanKind, SpanRecord
from emersight.model.memory import memory_reference

if TYPE_CHECKING:
    from emersight.graph import CausalGraph

DETECTOR = "claim_origin"


def claim_origin(graph: CausalGraph, span_id: str, key: str) -> Finding | None:
    """Which write of a memory key an event's content came from.

    Follows the provenance of the event back through messages, turns, reads
    and writes, and collects the writes of ``key`` on the way. With one
    write per version and reads that name the version they observed, the
    write with the lowest version is where the key's content entered the
    flow; the others are later versions that were also read on the way.

    Args:
        graph: The causal graph of one run.
        span_id: The event whose content is being attributed, typically the
            final message of a run.
        key: The memory key of the claim.

    Returns:
        A finding naming the originating agent and write, or ``None`` when no
        write of the key is on the event's provenance.
    """
    writes = [
        r
        for r in graph.provenance(span_id)
        if r.kind is SpanKind.MEMORY_WRITE
        and r.attributes.get(Attr.MEMORY_KEY) == key
        and memory_reference(r) is not None
    ]
    if not writes:
        return None
    writes.sort(key=lambda r: (_version(r), r.start_ns))
    origin = writes[0]
    return Finding(
        detector=DETECTOR,
        pathology="claim_provenance",
        agents=(origin.agent_id or "",),
        spans=tuple(r.span_id for r in writes),
        summary=(
            f"content of {key} reaching {span_id} was written by "
            f"{origin.agent_id} at version {_version(origin)}"
        ),
        details={"key": key, "origin": origin.span_id, "version": _version(origin)},
    )


def _version(record: SpanRecord) -> int:
    version = record.attributes.get(Attr.MEMORY_VERSION)
    return version if isinstance(version, int) else 0

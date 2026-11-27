"""Observation views that exclude experimental allocation and replay artifacts."""

from __future__ import annotations

from collections.abc import Iterable

from emersight.model import Attr, SpanRecord


def structural_observations(records: Iterable[SpanRecord]) -> list[SpanRecord]:
    """Keep ordering while removing injection markers, cache flags and elapsed times.

    A reused control prefix has short physical inference spans even though its
    original responses were generated earlier. Cache flags and those durations
    can expose the intervention boundary. This derived analysis view replaces
    clock values by their rank among distinct span boundaries, preserving every
    ordering and equality comparison. The resulting values are ordinal ranks,
    not nanoseconds; they must never be used for overhead or latency estimates.
    Raw records remain unchanged and retain their original timing evidence.
    """
    source = list(records)
    times = sorted({value for r in source for value in (r.start_ns, r.end_ns)})
    ranks = {value: index + 1 for index, value in enumerate(times)}
    excluded = {Attr.INJECTED, Attr.INJECTED_FAULT, Attr.MODEL_CACHED}
    return [
        r.model_copy(
            update={
                "start_ns": ranks[r.start_ns],
                "end_ns": ranks[r.end_ns],
                "attributes": {k: v for k, v in r.attributes.items() if k not in excluded},
            }
        )
        for r in source
    ]

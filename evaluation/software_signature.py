"""Concurrent graph identity independent of activation-start timing and span IDs."""

from __future__ import annotations

from collections import Counter
from typing import Any

from emersight.graph import CausalGraph
from emersight.model import Attr, SpanRecord


def graph_signature(records: tuple[SpanRecord, ...]) -> dict[str, Any]:
    """Compare topology and stable attributes under one activation per worker.

    Seam identities come from recorded operation IDs. Other spans use
    actor-local kind order; concurrent actors may start in different orders.
    Message UUIDs and causal-parent IDs are represented by graph relations.
    """
    counters: Counter[tuple[str, str]] = Counter()
    identities: dict[str, str] = {}
    nodes = []
    excluded = {Attr.MODEL_CACHED, Attr.MESSAGE_ID, Attr.CAUSAL_PARENT}
    for record in sorted(records, key=lambda r: (r.start_ns, r.end_ns, r.span_id)):
        operation = record.attributes.get(Attr.OP)
        if isinstance(operation, str):
            key = f"op/{record.name}/{operation}"
        else:
            pair = (record.agent_id or "system", record.name)
            counters[pair] += 1
            key = f"local/{pair[0]}/{pair[1]}/{counters[pair]}"
        if key in identities.values():
            raise ValueError("concurrent signature has duplicate operation identities")
        identities[record.span_id] = key
        nodes.append(
            {
                "id": key,
                "name": record.name,
                "agent": record.agent_id,
                "status": record.status,
                "attributes": {
                    name: value for name, value in record.attributes.items() if name not in excluded
                },
            }
        )
    graph = CausalGraph(records)
    edges = sorted(
        (identities[a], identities[b], str(data["kind"]))
        for a, b, data in graph.graph.edges(data=True)
    )
    return {"nodes": sorted(nodes, key=lambda row: row["id"]), "edges": edges}

"""Incremental explicit-relation reconstruction with deferred span references."""

from __future__ import annotations

from collections import defaultdict

import networkx as nx

from emersight.graph.causal import MESSAGE_KINDS, CausalGraph, EdgeKind
from emersight.model import Attr, SpanKind, SpanRecord
from emersight.model.memory import memory_reference

Relation = tuple[str, str, EdgeKind]


class IncrementalGraph:
    """Reconstruct known containment, explicit causes and versioned data edges online.

    One consumer admits one trace. Missing referenced spans remain pending;
    the builder does not replace an explicit unavailable cause with an ordering
    guess. Memory versions must identify one write per key within the trace.
    Invalid/absent data-reference metadata is reported separately. Exact
    duplicate delivery is idempotent; contradictory identities are rejected.

    State grows with the trace. Admission resolves each deferred reference
    once, while snapshot materialization sorts and copies the retained graph.
    There is no bounded-memory or arbitrary ordering-inference guarantee.
    """

    def __init__(self) -> None:
        self._records: dict[str, SpanRecord] = {}
        self._graph: nx.DiGraph[str] = nx.DiGraph()
        self._trace: str | None = None
        self._parents: dict[str, set[str]] = defaultdict(set)
        self._causes: dict[str, set[str]] = defaultdict(set)
        self._reads: dict[tuple[str, int], set[str]] = defaultdict(set)
        self._writes: dict[tuple[str, int], str] = {}
        self._pending = {"containment": 0, "causes": 0, "data": 0}
        self._unsupported: dict[str, str] = {}
        self._components: dict[str, str] = {}
        self._ranks: dict[str, int] = {}

    def _component(self, ident: str) -> str:
        path = []
        while self._components.get(ident, ident) != ident:
            path.append(ident)
            ident = self._components[ident]
        for previous in path:
            self._components[previous] = ident
        return ident

    @property
    def pending(self) -> dict[str, int]:
        """Counts of references whose declared targets have not arrived."""
        return dict(self._pending)

    @property
    def unsupported(self) -> dict[str, str]:
        """Missing or incompatible metadata, distinct from pending delivery."""
        return dict(self._unsupported)

    def _edge(
        self, source: str, target: str, kind: EdgeKind, changes: dict[tuple[str, str], EdgeKind]
    ) -> None:
        old = self._graph.get_edge_data(source, target)
        priority = {
            EdgeKind.CONTAINS: 0,
            EdgeKind.CONTROL: 1,
            EdgeKind.COMMUNICATION: 1,
            EdgeKind.DATA: 2,
        }
        if old is not None and priority[old["kind"]] >= priority[kind]:
            return
        attributes = {"kind": kind}
        if kind in (EdgeKind.CONTROL, EdgeKind.COMMUNICATION):
            self._graph.add_edge(source, target, kind=kind, inferred=False)
        else:
            self._graph.add_edge(source, target, **attributes)
        changes[source, target] = kind

    def _cause(self, source: str, target: str, changes: dict[tuple[str, str], EdgeKind]) -> None:
        kind = self._records[source].kind
        if kind not in MESSAGE_KINDS:
            self._unsupported[target] = "explicit cause is not a message-bus event"
            return
        edge = EdgeKind.CONTROL if kind == SpanKind.AGENT_DELEGATE else EdgeKind.COMMUNICATION
        self._edge(source, target, edge, changes)

    def add(self, record: SpanRecord) -> tuple[Relation, ...]:
        """Admit a span and return relations added or refined by this observation."""
        if self._trace is not None and self._trace != record.trace_id:
            raise ValueError("incremental reconstruction requires one trace")
        old = self._records.get(record.span_id)
        if old is not None:
            if old != record:
                raise ValueError("conflicting duplicate span")
            return ()
        if record.end_ns < record.start_ns:
            raise ValueError("invalid span interval")
        version = memory_reference(record)
        if record.kind == SpanKind.MEMORY_WRITE and version is not None and version in self._writes:
            raise ValueError("memory version does not identify a unique write")
        if record.parent_id is not None:
            child_root, parent_root = (
                self._component(record.span_id),
                self._component(record.parent_id),
            )
            if child_root == parent_root:
                raise ValueError("containment references form a cycle")
            # Each span has at most one native parent. In this directed forest,
            # joining two already connected components would create a cycle.
            if self._ranks.get(child_root, 0) < self._ranks.get(parent_root, 0):
                child_root, parent_root = parent_root, child_root
            self._components[parent_root] = child_root
            if self._ranks.get(child_root, 0) == self._ranks.get(parent_root, 0):
                self._ranks[child_root] = self._ranks.get(child_root, 0) + 1
        self._trace = record.trace_id
        record = record.model_copy(deep=True)
        self._records[record.span_id] = record
        self._graph.add_node(record.span_id, record=record)
        changes: dict[tuple[str, str], EdgeKind] = {}
        if record.parent_id is not None:
            if record.parent_id in self._records:
                self._edge(record.parent_id, record.span_id, EdgeKind.CONTAINS, changes)
            else:
                self._parents[record.parent_id].add(record.span_id)
                self._pending["containment"] += 1
        children = self._parents.pop(record.span_id, set())
        self._pending["containment"] -= len(children)
        for child in sorted(children):
            self._edge(record.span_id, child, EdgeKind.CONTAINS, changes)
        if record.kind == SpanKind.AGENT_TURN and record.causal_parent is not None:
            if record.causal_parent in self._records:
                self._cause(record.causal_parent, record.span_id, changes)
            else:
                self._causes[record.causal_parent].add(record.span_id)
                self._pending["causes"] += 1
        turns = self._causes.pop(record.span_id, set())
        self._pending["causes"] -= len(turns)
        for target in sorted(turns):
            self._cause(record.span_id, target, changes)
        if record.kind == SpanKind.MEMORY_WRITE and version is not None:
            self._writes[version] = record.span_id
            reads = self._reads.pop(version, set())
            self._pending["data"] -= len(reads)
            for target in sorted(reads):
                self._edge(record.span_id, target, EdgeKind.DATA, changes)
        elif record.kind == SpanKind.MEMORY_READ and version is not None:
            writer = self._writes.get(version)
            if writer is not None:
                self._edge(writer, record.span_id, EdgeKind.DATA, changes)
            else:
                self._reads[version].add(record.span_id)
                self._pending["data"] += 1
        elif record.kind in (SpanKind.MEMORY_WRITE, SpanKind.MEMORY_READ):
            initial_read = (
                record.kind == SpanKind.MEMORY_READ
                and isinstance(record.attributes.get(Attr.MEMORY_KEY), str)
                and type(record.attributes.get(Attr.MEMORY_VERSION)) is int
                and record.attributes.get(Attr.MEMORY_VERSION) == 0
            )
            if not initial_read:
                self._unsupported[record.span_id] = "no positive key/version reference"
        return tuple((source, target, kind) for (source, target), kind in changes.items())

    def snapshot(self) -> CausalGraph:
        """Materialize an independent, query-compatible view of current evidence."""
        result = CausalGraph(())
        result.records = {
            r.span_id: r.model_copy(deep=True)
            for r in sorted(self._records.values(), key=lambda r: (r.start_ns, r.end_ns, r.span_id))
        }
        result.graph = self._graph.copy()
        for ident, record in result.records.items():
            result.graph.nodes[ident]["record"] = record
        return result

    def __len__(self) -> int:
        return len(self._records)

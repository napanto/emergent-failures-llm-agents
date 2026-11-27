"""Construction of the causal interaction graph from a span stream."""

from __future__ import annotations

from collections import deque
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING

import networkx as nx

from emersight.collect import read_jsonl
from emersight.model import Attr, SpanKind, SpanRecord
from emersight.model.memory import memory_reference

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator


class EdgeKind(StrEnum):
    """The relations recorded between events."""

    CONTAINS = "contains"
    """OpenTelemetry parent to child: an activation and what it did."""
    CONTROL = "control"
    """A delegation to the activation it caused."""
    COMMUNICATION = "communication"
    """A message or verdict to the activation it caused."""
    DATA = "data"
    """A memory write to a read that observed that version."""


MESSAGE_KINDS = frozenset({SpanKind.AGENT_MESSAGE, SpanKind.AGENT_DELEGATE, SpanKind.AGENT_VERIFY})
INPUT_KINDS = frozenset({SpanKind.MEMORY_READ, SpanKind.TOOL_EXECUTE, SpanKind.MODEL_COMPLETE})
OUTPUT_KINDS = frozenset({SpanKind.MEMORY_WRITE, SpanKind.TOOL_EXECUTE, SpanKind.MODEL_COMPLETE})


class CausalGraph:
    """Events of a run and the causal relations between them.

    Nodes are span ids; every node carries its :class:`SpanRecord`. Edges
    carry an :class:`EdgeKind`. Containment comes from the OpenTelemetry
    parent, control and communication edges from the causal-parent
    attribute of agent turns, data edges from matching memory key and
    version between a write and a read.

    When ``infer_missing_causes`` is set, a turn without a causal parent is
    linked to the latest message-bus span that ended before it started,
    preferring one addressed to the turn's agent. Such edges are marked
    ``inferred``. This is the fallback an analysis has when the explicit
    signal is absent, and it is only as good as the ordering of events.
    """

    def __init__(
        self, records: Iterable[SpanRecord], *, infer_missing_causes: bool = False
    ) -> None:
        ordered = sorted(records, key=lambda r: (r.start_ns, r.end_ns, r.span_id))
        self.records: dict[str, SpanRecord] = {r.span_id: r for r in ordered}
        self.graph: nx.DiGraph[str] = nx.DiGraph()
        for record in self.records.values():
            self.graph.add_node(record.span_id, record=record)
        self._add_containment()
        self._add_causes(infer_missing_causes)
        self._add_data()

    @classmethod
    def from_file(cls, path: str | Path, *, infer_missing_causes: bool = False) -> CausalGraph:
        """Build the graph of a stored stream.

        Args:
            path: A JSONL file of span records.
            infer_missing_causes: See the class description.

        Returns:
            The graph.
        """
        return cls(read_jsonl(Path(path)), infer_missing_causes=infer_missing_causes)

    # Construction

    def _add_containment(self) -> None:
        for record in self.records.values():
            if record.parent_id is not None and record.parent_id in self.records:
                self.graph.add_edge(record.parent_id, record.span_id, kind=EdgeKind.CONTAINS)

    def _add_causes(self, infer: bool) -> None:
        turns = self.spans(SpanKind.AGENT_TURN)
        missing = [
            t for t in turns if t.causal_parent is None or t.causal_parent not in self.records
        ]
        inferred_causes = self._inferred_causes(missing) if infer and missing else {}
        for turn in turns:
            cause_id = turn.causal_parent
            inferred = False
            if cause_id is None or cause_id not in self.records:
                if not infer:
                    continue
                cause_id = inferred_causes.get(turn.span_id)
                inferred = True
                if cause_id is None:
                    continue
            cause = self.records[cause_id]
            if cause.kind not in MESSAGE_KINDS:
                continue
            kind = (
                EdgeKind.CONTROL
                if cause.kind is SpanKind.AGENT_DELEGATE
                else EdgeKind.COMMUNICATION
            )
            self.graph.add_edge(cause_id, turn.span_id, kind=kind, inferred=inferred)

    def _inferred_causes(self, turns: list[SpanRecord]) -> dict[str, str]:
        messages = [
            r
            for r in self.records.values()
            if r.kind in MESSAGE_KINDS and r.end_ns <= turns[-1].start_ns
        ]
        messages.sort(key=lambda r: (r.end_ns, r.start_ns, r.span_id))
        latest: SpanRecord | None = None
        addressed: dict[str | None, SpanRecord] = {}
        result = {}
        position = 0
        for turn in turns:
            while position < len(messages) and messages[position].end_ns <= turn.start_ns:
                message = messages[position]
                position += 1
                # Strict comparison preserves the original first-match rule
                # when end/start boundaries tie: the lowest span ID wins.
                rank = (message.end_ns, message.start_ns)
                if latest is None or rank > (latest.end_ns, latest.start_ns):
                    latest = message
                recipient = message.attributes.get(Attr.MESSAGE_TO)
                if recipient is None or isinstance(recipient, str):
                    previous = addressed.get(recipient)
                    if previous is None or rank > (previous.end_ns, previous.start_ns):
                        addressed[recipient] = message
            chosen = addressed.get(turn.agent_id, latest)
            if chosen is not None:
                result[turn.span_id] = chosen.span_id
        return result

    def _add_data(self) -> None:
        writes: dict[tuple[str, int], str] = {}
        for write in self.spans(SpanKind.MEMORY_WRITE):
            reference = memory_reference(write)
            if reference is not None:
                writes[reference] = write.span_id
        for read in self.spans(SpanKind.MEMORY_READ):
            reference = memory_reference(read)
            if reference is not None and (writer := writes.get(reference)) is not None:
                self.graph.add_edge(writer, read.span_id, kind=EdgeKind.DATA)

    # Queries

    def spans(self, kind: SpanKind | None = None) -> list[SpanRecord]:
        """Records in time order, optionally of one kind.

        Args:
            kind: Restrict to this kind; all records when ``None``.

        Returns:
            The records ordered by start time.
        """
        if kind is None:
            return list(self.records.values())
        return [r for r in self.records.values() if r.kind is kind]

    def edges(self, kind: EdgeKind | None = None) -> list[tuple[str, str]]:
        """Edges as ``(source, target)`` span ids, optionally of one kind.

        Args:
            kind: Restrict to this kind; all edges when ``None``.

        Returns:
            The edges.
        """
        return [
            (u, v)
            for u, v, data in self.graph.edges(data=True)
            if kind is None or data["kind"] is kind
        ]

    def edge_kind(self, source: str, target: str) -> EdgeKind | None:
        """The kind of the edge between two events, or ``None``."""
        data = self.graph.get_edge_data(source, target)
        return None if data is None else EdgeKind(data["kind"])

    def container(self, span_id: str) -> SpanRecord | None:
        """The event that contains this one (its OpenTelemetry parent)."""
        parent_id = self.records[span_id].parent_id
        return None if parent_id is None else self.records.get(parent_id)

    def turn_of(self, span_id: str) -> SpanRecord | None:
        """The agent turn an event happened in, or ``None`` for a top-level event."""
        current = self.records.get(span_id)
        while current is not None:
            if current.kind is SpanKind.AGENT_TURN:
                return current
            current = self.container(current.span_id)
        return None

    def children(self, span_id: str, kind: SpanKind | None = None) -> list[SpanRecord]:
        """Events contained in this one, in time order.

        Args:
            span_id: The container.
            kind: Restrict to this kind.

        Returns:
            The contained records.
        """
        found = [
            self.records[v]
            for _, v, data in self.graph.out_edges(span_id, data=True)
            if data["kind"] is EdgeKind.CONTAINS
        ]
        found.sort(key=lambda r: (r.start_ns, r.span_id))
        return [r for r in found if kind is None or r.kind is kind]

    def cause(self, turn_id: str) -> SpanRecord | None:
        """The message-bus event that caused a turn, if linked."""
        for u, _, data in self.graph.in_edges(turn_id, data=True):
            if data["kind"] in (EdgeKind.CONTROL, EdgeKind.COMMUNICATION):
                return self.records[u]
        return None

    def caused_turns(self, span_id: str) -> list[SpanRecord]:
        """The turns a message-bus event caused, in time order."""
        found = [
            self.records[v]
            for _, v, data in self.graph.out_edges(span_id, data=True)
            if data["kind"] in (EdgeKind.CONTROL, EdgeKind.COMMUNICATION)
        ]
        return sorted(found, key=lambda r: (r.start_ns, r.span_id))

    def predecessors(self, span_id: str) -> list[SpanRecord]:
        """Events whose content flowed into this one.

        A turn takes its inputs from the message-bus event that caused it
        and from the reads, tool calls and model calls it made; the outputs
        of a turn (messages, writes, tool and model calls) take theirs from
        the turn; a read takes its value from the write of the version it
        observed.

        Args:
            span_id: The event.

        Returns:
            The immediate predecessors, in time order.
        """
        record = self.records[span_id]
        found: list[SpanRecord] = []
        if record.kind is SpanKind.AGENT_TURN:
            cause = self.cause(span_id)
            if cause is not None:
                found.append(cause)
            found.extend(c for c in self.children(span_id) if c.kind in INPUT_KINDS)
        elif record.kind is SpanKind.MEMORY_READ:
            found.extend(
                self.records[u]
                for u, _, data in self.graph.in_edges(span_id, data=True)
                if data["kind"] is EdgeKind.DATA
            )
        elif record.kind in MESSAGE_KINDS or record.kind in OUTPUT_KINDS:
            turn = self.container(span_id)
            if turn is not None and turn.kind is SpanKind.AGENT_TURN:
                found.append(turn)
        return sorted(found, key=lambda r: (r.start_ns, r.span_id))

    def provenance(self, span_id: str) -> list[SpanRecord]:
        """Every event whose content flowed, directly or not, into this one.

        Args:
            span_id: The event.

        Returns:
            The closure under :meth:`predecessors`, in time order, without
            the event itself.
        """
        seen: set[str] = set()
        queue: deque[str] = deque([span_id])
        while queue:
            current = queue.popleft()
            for predecessor in self.predecessors(current):
                if predecessor.span_id not in seen:
                    seen.add(predecessor.span_id)
                    queue.append(predecessor.span_id)
        seen.discard(span_id)
        return sorted((self.records[s] for s in seen), key=lambda r: (r.start_ns, r.span_id))

    def agent_graph(self, kinds: Iterable[EdgeKind] | None = None) -> nx.DiGraph[str]:
        """Projection onto agents.

        Args:
            kinds: Edge kinds to project; control, communication and data
                by default.

        Returns:
            A graph whose nodes are agent ids and whose edge attribute
            ``count`` is the number of projected event edges between them.
        """
        wanted = (
            set(kinds)
            if kinds is not None
            else {
                EdgeKind.CONTROL,
                EdgeKind.COMMUNICATION,
                EdgeKind.DATA,
            }
        )
        projection: nx.DiGraph[str] = nx.DiGraph()
        for record in self.records.values():
            if record.agent_id is not None:
                projection.add_node(record.agent_id)
        for u, v, data in self.graph.edges(data=True):
            if data["kind"] not in wanted:
                continue
            source, target = self.records[u].agent_id, self.records[v].agent_id
            if source is None or target is None:
                continue
            if projection.has_edge(source, target):
                projection[source][target]["count"] += 1
            else:
                projection.add_edge(source, target, count=1)
        return projection

    def __len__(self) -> int:
        return len(self.records)

    def __iter__(self) -> Iterator[SpanRecord]:
        return iter(self.records.values())

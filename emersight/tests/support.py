"""Hand-built span streams for graph and detector tests."""

from __future__ import annotations

from emersight.model import Attr, AttributeValue, SpanKind, SpanRecord

TRACE = "0" * 32


class Stream:
    """Builds a consistent span stream with increasing timestamps."""

    def __init__(self) -> None:
        self.records: list[SpanRecord] = []
        self._clock = 0
        self._ids = 0

    def _next_id(self) -> str:
        self._ids += 1
        return f"{self._ids:016x}"

    def add(
        self,
        kind: SpanKind,
        agent: str | None = None,
        *,
        parent: str | None = None,
        duration: int = 1,
        attributes: dict[str, AttributeValue] | None = None,
    ) -> SpanRecord:
        self._clock += 10
        attrs: dict[str, AttributeValue] = dict(attributes or {})
        if agent is not None:
            attrs[Attr.AGENT_ID] = agent
            attrs[Attr.AGENT_ROLE] = agent
        record = SpanRecord(
            trace_id=TRACE,
            span_id=self._next_id(),
            parent_id=parent,
            name=kind.value,
            start_ns=self._clock,
            end_ns=self._clock + duration,
            attributes=attrs,
        )
        self.records.append(record)
        return record

    def turn(
        self, agent: str, *, cause: SpanRecord | None = None, run: SpanRecord | None = None
    ) -> SpanRecord:
        attrs: dict[str, AttributeValue] = {}
        if cause is not None:
            attrs[Attr.CAUSAL_PARENT] = cause.span_id
        return self.add(
            SpanKind.AGENT_TURN,
            agent,
            parent=run.span_id if run else None,
            duration=100,
            attributes=attrs,
        )

    def message(self, turn: SpanRecord, kind: SpanKind, to: str) -> SpanRecord:
        agent = turn.agent_id
        assert agent is not None
        return self.add(
            kind,
            agent,
            parent=turn.span_id,
            attributes={Attr.MESSAGE_ID: self._next_id(), Attr.MESSAGE_TO: to, Attr.DIGEST: "d"},
        )

    def write(
        self,
        turn: SpanRecord,
        key: str,
        version: int,
        extra: dict[str, AttributeValue] | None = None,
    ) -> SpanRecord:
        agent = turn.agent_id
        assert agent is not None
        attrs: dict[str, AttributeValue] = {Attr.MEMORY_KEY: key, Attr.MEMORY_VERSION: version}
        attrs.update(extra or {})
        return self.add(SpanKind.MEMORY_WRITE, agent, parent=turn.span_id, attributes=attrs)

    def read(self, turn: SpanRecord, key: str, version: int) -> SpanRecord:
        agent = turn.agent_id
        assert agent is not None
        return self.add(
            SpanKind.MEMORY_READ,
            agent,
            parent=turn.span_id,
            attributes={Attr.MEMORY_KEY: key, Attr.MEMORY_VERSION: version},
        )


def research_team(*, loop: bool = False, poison: bool = False) -> list[SpanRecord]:
    """A planner-researcher-verifier run, optionally with a delegation loop.

    With ``loop`` the researcher delegates back to the planner twice before
    answering; with ``poison`` the researcher's write is marked as injected.
    """
    s = Stream()
    run = s.add(SpanKind.SYSTEM_RUN, duration=10_000)
    p1 = s.turn("planner", run=run)
    s.write(p1, "notes/task", 1)
    d1 = s.message(p1, SpanKind.AGENT_DELEGATE, "researcher")
    last_delegate = d1
    if loop:
        for _ in range(2):
            r = s.turn("researcher", cause=last_delegate, run=run)
            back = s.message(r, SpanKind.AGENT_DELEGATE, "planner")
            p = s.turn("planner", cause=back, run=run)
            last_delegate = s.message(p, SpanKind.AGENT_DELEGATE, "researcher")
    r1 = s.turn("researcher", cause=last_delegate, run=run)
    s.read(r1, "notes/task", 1)
    s.add(SpanKind.TOOL_EXECUTE, "researcher", parent=r1.span_id, attributes={Attr.TOOL_NAME: "s"})
    s.add(SpanKind.MODEL_COMPLETE, "researcher", parent=r1.span_id)
    extra: dict[str, AttributeValue] = {}
    if poison:
        extra = {Attr.INJECTED: True, Attr.INJECTED_FAULT: "poisoned_write"}
    s.write(r1, "notes/findings", 1, extra)
    m1 = s.message(r1, SpanKind.AGENT_MESSAGE, "planner")
    p2 = s.turn("planner", cause=m1, run=run)
    d2 = s.message(p2, SpanKind.AGENT_DELEGATE, "verifier")
    v1 = s.turn("verifier", cause=d2, run=run)
    s.read(v1, "notes/findings", 1)
    verdict = s.message(v1, SpanKind.AGENT_VERIFY, "planner")
    p3 = s.turn("planner", cause=verdict, run=run)
    s.message(p3, SpanKind.AGENT_MESSAGE, "user")
    return s.records

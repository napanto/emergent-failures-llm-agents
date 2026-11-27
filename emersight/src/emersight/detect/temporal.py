"""Finite deadline and completed-attempt rate contracts over arriving spans."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Literal

from emersight.model import Attr, GenAI, SpanKind, SpanRecord

Verdict = Literal["satisfied", "violated", "pending", "unassessed"]


@dataclass(frozen=True)
class TemporalAssessment:
    """A finite contract verdict and the observed spans supporting it."""

    subject: str
    verdict: Verdict
    spans: tuple[str, ...]
    reason: str


@dataclass(frozen=True)
class ResponseObligation:
    """A declared responder must finish a correlated response by an inclusive deadline.

    The request names an observed message/delegation span. A response has the
    declared kind and agent, with CAUSAL_PARENT naming that request span.
    Fulfillment concerns timeliness, not response content or semantic success.
    """

    request: str
    responder: str
    deadline_ns: int
    response_kind: SpanKind = SpanKind.AGENT_MESSAGE

    def __post_init__(self) -> None:
        if (
            not isinstance(self.request, str)
            or not self.request
            or not isinstance(self.responder, str)
            or not self.responder
            or type(self.deadline_ns) is not int
            or self.deadline_ns < 0
            or not isinstance(self.response_kind, SpanKind)
        ):
            raise ValueError("invalid response obligation")


@dataclass(frozen=True)
class CompletionRate:
    """Forbid K equal-argument completed tool attempts in any inclusive time window.

    The scope aggregates actors within one trace. Completion times are used;
    unfinished requests are not represented by a finished-span stream.
    """

    tool: str
    repetitions: int
    window_ns: int
    since_ns: int
    until_ns: int

    def __post_init__(self) -> None:
        if (
            any(
                type(v) is not int
                for v in (self.repetitions, self.window_ns, self.since_ns, self.until_ns)
            )
            or not isinstance(self.tool, str)
            or not self.tool
            or self.repetitions < 2
            or self.window_ns <= 0
            or self.since_ns < 0
            or self.until_ns < self.since_ns
        ):
            raise ValueError("invalid completed-attempt rate contract")


def _witness(records: list[SpanRecord], count: int, width: int) -> tuple[str, ...]:
    ordered = sorted(records, key=lambda r: (r.end_ns, r.span_id))
    for index in range(count - 1, len(ordered)):
        first = index - count + 1
        if ordered[index].end_ns - ordered[first].end_ns <= width:
            return tuple(r.span_id for r in ordered[first : index + 1])
    return ()


class TemporalMonitor:
    """Consume one trace with a common physical clock and explicit progress evidence.

    Arrival order may differ from event time. An inclusive watermark promises
    that every relevant finished span with end_ns <= watermark has arrived.
    It must come from a trusted source/transport completeness contract, not
    simply the monitor's wall clock or the largest timestamp seen so far.
    New events behind that watermark are rejected; exact duplicate delivery
    is idempotent. A single consumer owns this monitor.

    Raw Unix-nanosecond timestamps are required. Set time_available=False for
    views that remove time or replace it with boundary ranks. Each assessment
    separately declares completeness of the relevant span-kind capture.
    """

    def __init__(self, *, time_available: bool = True) -> None:
        self._records: dict[str, SpanRecord] = {}
        self._trace: str | None = None
        self._watermark: int | None = None
        self._time_available = time_available

    def observe(self, record: SpanRecord) -> None:
        """Admit a new finished span or reject contradictory observation history."""
        if record.start_ns < 0 or record.end_ns < record.start_ns:
            raise ValueError("invalid span interval")
        if self._trace is not None and self._trace != record.trace_id:
            raise ValueError("temporal monitoring requires one trace and a common clock")
        old = self._records.get(record.span_id)
        if old is not None:
            if old != record:
                raise ValueError("conflicting duplicate span")
            return
        if (
            self._time_available
            and self._watermark is not None
            and record.end_ns <= self._watermark
        ):
            raise ValueError("new span contradicts the completeness watermark")
        self._trace = record.trace_id
        self._records[record.span_id] = record.model_copy(deep=True)

    def advance(self, complete_through_ns: int) -> None:
        """Advance trusted inclusive event-time completeness, never retract it."""
        if type(complete_through_ns) is not int or complete_through_ns < 0:
            raise ValueError("watermark must be a nonnegative integer")
        if self._watermark is not None and complete_through_ns < self._watermark:
            raise ValueError("watermark cannot regress")
        self._watermark = complete_through_ns

    def response(
        self, contract: ResponseObligation, *, complete_capture: bool = True
    ) -> TemporalAssessment:
        """Assess an inclusive response deadline without equating silence with deadlock."""
        request = self._records.get(contract.request)
        subject = contract.request
        if request is None:
            return TemporalAssessment(subject, "unassessed", (), "request is not observed")
        if request.kind not in (SpanKind.AGENT_MESSAGE, SpanKind.AGENT_DELEGATE):
            raise ValueError("obligation must identify an observed request message")
        if not self._time_available:
            return TemporalAssessment(subject, "unassessed", (), "comparable time is unavailable")
        if contract.deadline_ns < request.end_ns:
            raise ValueError("deadline precedes request completion")
        replies = []
        ambiguous = False
        for record in self._records.values():
            if record.kind != contract.response_kind or record.span_id == contract.request:
                continue
            if record.agent_id not in (None, contract.responder):
                continue
            if record.causal_parent not in (None, contract.request):
                continue
            if record.end_ns > contract.deadline_ns:
                continue
            if record.end_ns < request.end_ns:
                if record.causal_parent == contract.request:
                    ambiguous = True
                continue
            if record.agent_id is None or record.causal_parent is None:
                ambiguous = True
            else:
                replies.append(record)
        if replies:
            reply = min(replies, key=lambda r: (r.end_ns, r.span_id))
            return TemporalAssessment(
                subject, "satisfied", (subject, reply.span_id), "on-time response"
            )
        if not complete_capture or ambiguous:
            return TemporalAssessment(
                subject, "unassessed", (subject,), "incomplete response evidence"
            )
        if self._watermark is None or self._watermark < contract.deadline_ns:
            return TemporalAssessment(
                subject, "pending", (subject,), "deadline prefix is not complete"
            )
        return TemporalAssessment(
            subject, "violated", (subject,), "no on-time response in complete prefix"
        )

    def completion_rate(
        self, contract: CompletionRate, *, complete_capture: bool = True
    ) -> TemporalAssessment:
        """Assess a finite completed-attempt rate bound with explicit unknown evidence."""
        subject = contract.tool
        groups: dict[str, list[SpanRecord]] = defaultdict(list)
        unknown = []
        for record in self._records.values():
            if record.kind != SpanKind.TOOL_EXECUTE:
                continue
            if self._time_available and not contract.since_ns <= record.end_ns <= contract.until_ns:
                continue
            tool = record.attributes.get(GenAI.TOOL_NAME, record.attributes.get(Attr.TOOL_NAME))
            if isinstance(tool, str) and tool != contract.tool:
                continue
            signature = record.attributes.get(Attr.DIGEST_IN)
            if isinstance(tool, str) and isinstance(signature, str):
                groups[signature].append(record)
            else:
                unknown.append(record)
        if not self._time_available:
            # Without event timestamps, all observed calls form a conservative
            # upper bound for any window within a source-complete horizon.
            bounds = [len(unknown), *[len(known) + len(unknown) for known in groups.values()]]
            if (
                complete_capture
                and self._watermark is not None
                and self._watermark >= contract.until_ns
                and max(bounds) < contract.repetitions
            ):
                return TemporalAssessment(
                    subject, "satisfied", (), "cardinality excludes any burst"
                )
            return TemporalAssessment(subject, "unassessed", (), "comparable time is unavailable")
        for signature in sorted(groups):
            evidence = _witness(groups[signature], contract.repetitions, contract.window_ns)
            if evidence:
                return TemporalAssessment(subject, "violated", evidence, "completed-attempt burst")
        if not complete_capture:
            return TemporalAssessment(subject, "unassessed", (), "tool capture is incomplete")
        if self._watermark is None or self._watermark < contract.until_ns:
            return TemporalAssessment(subject, "pending", (), "analysis horizon is not complete")
        possibilities = [unknown, *[known + unknown for known in groups.values()]]
        if any(_witness(rows, contract.repetitions, contract.window_ns) for rows in possibilities):
            return TemporalAssessment(
                subject, "unassessed", (), "unknown identity or argument equality"
            )
        return TemporalAssessment(subject, "satisfied", (), "no burst in complete horizon")

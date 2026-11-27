"""Timed message and tool operations with separate business and delivery histories."""

from __future__ import annotations

import hashlib
import heapq
import json
import random
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from queue import Queue
from typing import Any, Literal

from emersight.collect import Recording
from emersight.collect.exporters import RecordExporter
from emersight.model import Attr, GenAI, SpanKind, SpanRecord
from emersight.model.digest import digest
from opentelemetry.trace import Span, StatusCode, Tracer, set_span_in_context

Family = Literal["response", "rate"]
RESPONSE_CONDITIONS = (
    "on_time",
    "late",
    "no_reply",
    "delayed_delivery",
    "wrong_correlation",
    "capture_loss",
)
RATE_CONDITIONS = ("rapid_equal", "spaced_equal", "rapid_distinct", "below_threshold")
DEADLINE_NS = 80_000_000
RATE_WINDOW_NS = 60_000_000
HORIZON_NS = {"response": 180_000_000, "rate": 250_000_000}


@dataclass(frozen=True)
class Effect:
    """A business operation recorded independently of trace attributes and span IDs."""

    operation: str
    actor: str
    at_ns: int
    message: str | None = None
    for_message: str | None = None
    arguments: dict[str, int] | None = None
    success: bool | None = None


@dataclass(frozen=True)
class Delivery:
    """A receiver batch and the source's inclusive completeness frontier."""

    at_ns: int
    complete_through_ns: int
    spans: tuple[str, ...]


@dataclass(frozen=True)
class TemporalContext:
    """Declared observation contract; contains no construction condition or references."""

    family: Family
    since_ns: int
    until_ns: int
    request_span: str | None
    deadline_ns: int | None
    complete_reply_capture: bool


@dataclass(frozen=True)
class TemporalRun:
    """One physical execution, including the source and receiver histories."""

    seed: int
    family: Family
    condition: str
    context: TemporalContext
    effects: tuple[Effect, ...]
    records: tuple[SpanRecord, ...]
    deliveries: tuple[Delivery, ...]

    def metadata(self) -> dict[str, Any]:
        """Serialize timing and effect evidence; span records are stored separately."""
        return {
            "seed": self.seed,
            "family": self.family,
            "condition": self.condition,
            "context": asdict(self.context),
            "effects": [asdict(e) for e in self.effects],
            "deliveries": [asdict(d) for d in self.deliveries],
        }


Receiver = Callable[[TemporalContext, Delivery, tuple[SpanRecord, ...], Callable[[], int]], None]


class TimedTransport(RecordExporter):
    """Serialize timestamp publication and delay cross-source observation delivery.

    Business receipts and span export occur under the same publication lock.
    The frontier cannot pass a captured event waiting for delivery. Future
    receipts receive later timestamps. Capture loss is declared separately;
    a frontier alone does not establish completeness of instrumentation.
    """

    def __init__(
        self, seed: int, family: Family, condition: str, journal: Path | None = None
    ) -> None:
        self.lock = threading.RLock()
        self._epoch = time.time_ns()
        self._monotonic = time.monotonic_ns()
        self._last = self._epoch
        self._pending: list[tuple[int, int, SpanRecord]] = []
        self._source_ready: dict[str, int] = {}
        self.records: list[SpanRecord] = []
        self.effects: list[Effect] = []
        self._rng = random.Random(seed + 60119)
        self._family = family
        self._condition = condition
        self._journal = journal

    def append(self, name: str, value: dict[str, Any]) -> None:
        """Flush a physical observation before continuing the measurement."""
        if self._journal is not None:
            with (self._journal / name).open("a") as output:
                output.write(json.dumps(value, sort_keys=True) + "\n")

    def effect(self, value: Effect) -> None:
        """Retain each independent business receipt even if the trial later stops."""
        self.effects.append(value)
        self.append("effects.partial.jsonl", asdict(value))

    def now(self) -> int:
        """Map strictly increasing monotonic elapsed time to a run-start Unix epoch."""
        with self.lock:
            value = self._epoch + time.monotonic_ns() - self._monotonic
            self._last = max(value, self._last + 1)
            return self._last

    def store(self, record: SpanRecord) -> None:
        """Capture every source span, while independently scheduling receiver delivery."""
        with self.lock:
            self.records.append(record)
            self.append("source.partial.jsonl", record.model_dump(mode="json"))
            if self._condition == "capture_loss" and record.kind == SpanKind.AGENT_VERIFY:
                return
            delay = self._rng.randrange(0, 4_000_001)
            if self._condition == "delayed_delivery" and record.kind == SpanKind.AGENT_VERIFY:
                delay += 220_000_000
            if self._family == "rate" and record.agent_id == "client-0":
                delay += 22_000_000
            source = record.agent_id or "system"
            ready = max(record.end_ns + delay, self._source_ready.get(source, 0) + 1)
            self._source_ready[source] = ready
            heapq.heappush(self._pending, (ready, len(self.records), record))

    def receive(self) -> tuple[Delivery, tuple[SpanRecord, ...]]:
        """Deliver ready records and advance only through already published evidence."""
        with self.lock:
            now = self.now()
            records = []
            while self._pending and self._pending[0][0] <= now:
                records.append(heapq.heappop(self._pending)[2])
            watermark = min(now, min((r.end_ns - 1 for _, _, r in self._pending), default=now))
            frame = Delivery(self.now(), watermark, tuple(r.span_id for r in records))
            self.append("delivery.partial.jsonl", asdict(frame))
            return frame, tuple(records)

    def pending(self) -> bool:
        """Report whether captured source events still await observation delivery."""
        with self.lock:
            return bool(self._pending)


@dataclass(frozen=True)
class Request:
    """A real mailbox item; its identity is independent of the tracing identifier."""

    ident: str
    payload: bytes
    checksum: str


class Operations:
    """Execute the message bus and tool gateway while publishing SDK span evidence."""

    def __init__(self, tracer: Tracer, root: Span, transport: TimedTransport) -> None:
        self.tracer, self.root, self.transport = tracer, root, transport
        self.mailbox: Queue[Request] = Queue()
        self.responses: Queue[tuple[str, str]] = Queue()
        self._request_spans: dict[str, str] = {}

    def request(self, item: Request, *, required: bool) -> tuple[str, int]:
        """Publish a request receipt and a finished message span atomically."""
        bus = self.transport
        with bus.lock:
            when = bus.now()
            self.mailbox.put(item)
            bus.effect(
                Effect(
                    "verification_request" if required else "notification",
                    "coordinator",
                    when,
                    message=item.ident,
                )
            )
            span = self.tracer.start_span(
                SpanKind.AGENT_DELEGATE if required else SpanKind.AGENT_MESSAGE,
                context=set_span_in_context(self.root),
                start_time=when,
                attributes={
                    Attr.AGENT_ID: "coordinator",
                    Attr.MESSAGE_ID: item.ident,
                    Attr.MESSAGE_TO: "verifier",
                    Attr.DIGEST: digest(item.payload.hex()),
                },
            )
            ident = f"{span.get_span_context().span_id:016x}"
            self._request_spans[item.ident] = ident
            span.end(end_time=when)
            return ident, when

    def verify(self, delay: float, *, missing: bool, wrong: bool) -> None:
        """Consume actual queued requests and optionally emit the selected verification."""
        received = []
        for _ in range(2):
            value = self.mailbox.get()
            received.append(value)
            with self.transport.lock:
                self.transport.effect(
                    Effect("receive", "verifier", self.transport.now(), message=value.ident)
                )
        item = received[1] if wrong else received[0]
        time.sleep(delay)
        if missing:
            return
        checked = hashlib.sha256(item.payload).hexdigest()
        verified = checked == item.checksum
        bus = self.transport
        with bus.lock:
            self.responses.put((item.ident, checked))
            when = bus.now()
            bus.effect(
                Effect(
                    "response",
                    "verifier",
                    when,
                    message="reply",
                    for_message=item.ident,
                    success=verified,
                )
            )
            span = self.tracer.start_span(
                SpanKind.AGENT_VERIFY,
                context=set_span_in_context(self.root),
                start_time=when,
                attributes={
                    Attr.AGENT_ID: "verifier",
                    Attr.MESSAGE_ID: "reply",
                    Attr.CAUSAL_PARENT: self._request_spans[item.ident],
                    Attr.DIGEST: digest({"verified": verified}),
                },
            )
            span.end(end_time=when)

    def attempts(self, seed: int, condition: str) -> None:
        """Execute a finite retry client; the final attempt succeeds in every pattern."""
        count = 4 if condition == "below_threshold" else 5
        gap = (0.035 if condition == "spaced_equal" else 0.004) + (seed % 4) * 0.0004
        for index in range(count):
            actor = f"client-{index % 2}"
            arguments = {"key": seed, "part": index if condition == "rapid_distinct" else 0}
            start = self.transport.now()
            span = self.tracer.start_span(
                SpanKind.TOOL_EXECUTE,
                context=set_span_in_context(self.root),
                start_time=start,
                attributes={
                    Attr.AGENT_ID: actor,
                    Attr.TOOL_NAME: "retry_lookup",
                    GenAI.TOOL_NAME: "retry_lookup",
                    GenAI.OPERATION_NAME: GenAI.OP_EXECUTE_TOOL,
                    Attr.DIGEST_IN: digest(arguments),
                },
            )
            # The gateway completes a real deterministic computation; the
            # controlled transient failure asks the client to retry it.
            result = sum(arguments.values())
            success = condition == "rapid_distinct" or index == count - 1
            if not success:
                span.set_status(StatusCode.ERROR)
                span.set_attribute(GenAI.ERROR_TYPE, "ControlledTransientFailure")
            span.set_attribute(Attr.DIGEST, digest({"value": result, "success": success}))
            with self.transport.lock:
                when = self.transport.now()
                self.transport.effect(
                    Effect("tool_completion", actor, when, arguments=arguments, success=success)
                )
                span.end(end_time=when)
            if index + 1 < count:
                time.sleep(gap)


def run_temporal(
    seed: int,
    family: Family,
    condition: str,
    receiver: Receiver | None = None,
    *,
    journal: Path | None = None,
) -> TemporalRun:
    """Run one timed trial; preserve actual timing deviations instead of repeating it."""
    allowed = RESPONSE_CONDITIONS if family == "response" else RATE_CONDITIONS
    if seed < 0 or condition not in allowed:
        raise ValueError("invalid timed trial")
    bus = TimedTransport(seed, family, condition, journal)
    deliveries = []
    with Recording(bus) as recording:
        start = bus.now()
        root = recording.tracer.start_span(SpanKind.SYSTEM_RUN, start_time=start)
        operations = Operations(recording.tracer, root, bus)
        request = deadline = None
        if family == "response":
            payload = f"claim {seed}".encode()
            request, emitted = operations.request(
                Request("primary", payload, hashlib.sha256(payload).hexdigest()), required=True
            )
            deadline = emitted + DEADLINE_NS
            payload = f"notice {seed}".encode()
            operations.request(
                Request("auxiliary", payload, hashlib.sha256(payload).hexdigest()), required=False
            )
        context = TemporalContext(
            family,
            start,
            start + HORIZON_NS[family],
            request,
            deadline,
            condition != "capture_loss",
        )

        def deliver() -> None:
            frame, records = bus.receive()
            deliveries.append(frame)
            if receiver is not None:
                receiver(context, frame, records, bus.now)

        with ThreadPoolExecutor(max_workers=1) as pool:
            if family == "response":
                delay = (0.120 if condition == "late" else 0.012) + (seed % 4) * 0.001
                future = pool.submit(
                    operations.verify,
                    delay,
                    missing=condition == "no_reply",
                    wrong=condition == "wrong_correlation",
                )
            else:
                future = pool.submit(operations.attempts, seed, condition)
            while not future.done() or bus.now() < context.until_ns:
                deliver()
                time.sleep(0.002)
            future.result()
        with bus.lock:
            root.end(end_time=bus.now())
        while bus.pending():
            deliver()
            time.sleep(0.002)
        deliver()
    return TemporalRun(
        seed, family, condition, context, tuple(bus.effects), tuple(bus.records), tuple(deliveries)
    )

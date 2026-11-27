"""Observation-only online temporal assessments and replayable verdict histories."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import asdict
from typing import Any

from emersight.detect.temporal import (
    CompletionRate,
    ResponseObligation,
    TemporalAssessment,
    TemporalMonitor,
)
from emersight.model import Signal, SpanKind, SpanRecord, without
from workloads.temporal import (
    RATE_WINDOW_NS,
    Delivery,
    TemporalContext,
    TemporalRun,
)


class OnlineAssessments:
    """Receive only declared contracts, delivered observations and source progress."""

    def __init__(self) -> None:
        self._monitors: dict[str, TemporalMonitor] = {}
        self._received: dict[str, tuple[SpanRecord, int]] = {}
        self.snapshots: list[dict[str, Any]] = []

    def receive(
        self,
        context: TemporalContext,
        delivery: Delivery,
        records: tuple[SpanRecord, ...],
        clock: Callable[[], int],
    ) -> None:
        """Assess each input view while retaining actual processing completion times."""
        names = (
            ("full", "without_time", "without_progress", "without_causal", "without_messages")
            if context.family == "response"
            else ("full", "without_time", "without_progress", "without_digests", "without_tools")
        )
        methods: dict[str, Any] = {}
        for record in records:
            self._received.setdefault(record.span_id, (record, delivery.at_ns))
        for name in names:
            monitor = self._monitors.get(name)
            if monitor is None:
                monitor = TemporalMonitor(time_available=name != "without_time")
                self._monitors[name] = monitor
            signals = {
                "without_causal": (Signal.CAUSAL,),
                "without_messages": (Signal.MESSAGES,),
                "without_digests": (Signal.DIGESTS,),
                "without_tools": (Signal.TOOLS,),
            }.get(name, ())
            projected = without(records, signals)
            if name == "without_time":
                projected = [r.model_copy(update={"start_ns": 0, "end_ns": 0}) for r in projected]
            for record in projected:
                monitor.observe(record)
            if name != "without_progress":
                monitor.advance(delivery.complete_through_ns)
            start = time.perf_counter_ns()
            if context.family == "response":
                assert context.request_span is not None
                assert context.deadline_ns is not None
                value = monitor.response(
                    ResponseObligation(
                        context.request_span, "verifier", context.deadline_ns, SpanKind.AGENT_VERIFY
                    ),
                    complete_capture=context.complete_reply_capture and name != "without_messages",
                )
            else:
                value = monitor.completion_rate(
                    CompletionRate(
                        "retry_lookup", 5, RATE_WINDOW_NS, context.since_ns, context.until_ns
                    ),
                    complete_capture=name != "without_tools",
                )
            elapsed = time.perf_counter_ns() - start
            methods[name] = {**asdict(value), "processing_ns": elapsed, "assessed_at_ns": clock()}
        if context.family == "response":
            for name in ("arrival_clock", "unkeyed_response"):
                start = time.perf_counter_ns()
                value = self._proxy(context, delivery, name)
                methods[name] = {
                    **asdict(value),
                    "processing_ns": time.perf_counter_ns() - start,
                    "assessed_at_ns": clock(),
                }
        self.snapshots.append({"delivery": asdict(delivery), "methods": methods})

    def _proxy(
        self, context: TemporalContext, delivery: Delivery, method: str
    ) -> TemporalAssessment:
        assert context.request_span is not None
        assert context.deadline_ns is not None
        subject = context.request_span
        request = self._received.get(subject)
        if request is None:
            return TemporalAssessment(subject, "unassessed", (), "request is not observed")
        replies = []
        for record, arrived in self._received.values():
            if record.kind != SpanKind.AGENT_VERIFY or record.agent_id != "verifier":
                continue
            if method == "arrival_clock" and record.causal_parent != subject:
                continue
            when = arrived if method == "arrival_clock" else record.end_ns
            if request[0].end_ns <= when <= context.deadline_ns:
                replies.append(record.span_id)
        if replies:
            return TemporalAssessment(subject, "satisfied", tuple(sorted(replies)), method)
        if not context.complete_reply_capture:
            return TemporalAssessment(subject, "unassessed", (), "response capture is incomplete")
        through = delivery.at_ns if method == "arrival_clock" else delivery.complete_through_ns
        return TemporalAssessment(
            subject, "violated" if through >= context.deadline_ns else "pending", (), method
        )


def semantic_history(snapshots: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Remove newly measured processing times, retaining original event/arrival inputs."""
    return [
        {
            "delivery": snapshot["delivery"],
            "methods": {
                name: {
                    k: v for k, v in value.items() if k not in {"processing_ns", "assessed_at_ns"}
                }
                for name, value in snapshot["methods"].items()
            },
        }
        for snapshot in snapshots
    ]


def replay(run: TemporalRun) -> list[dict[str, Any]]:
    """Replay saved receiver batches and progress without rerunning the timed workload."""
    lookup = {record.span_id: record for record in run.records}
    observer = OnlineAssessments()
    for delivery in run.deliveries:

        def saved_time(at: int = delivery.at_ns) -> int:
            return at

        observer.receive(
            run.context,
            delivery,
            tuple(lookup[i] for i in delivery.spans),
            saved_time,
        )
    return observer.snapshots

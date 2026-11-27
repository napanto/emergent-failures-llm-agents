"""Finite contract references from independent application-effect timestamps."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict
from statistics import mean
from typing import Any

from emersight.model import SpanKind
from workloads.temporal import DEADLINE_NS, RATE_WINDOW_NS, TemporalRun


def validate_source(run: TemporalRun) -> None:
    """Check the promised source coverage and clock against separate business receipts."""
    kinds = {
        "verification_request": SpanKind.AGENT_DELEGATE,
        "notification": SpanKind.AGENT_MESSAGE,
        "response": SpanKind.AGENT_VERIFY,
        "tool_completion": SpanKind.TOOL_EXECUTE,
    }
    expected: dict[tuple[str, str], list[int]] = defaultdict(list)
    for effect in run.effects:
        if effect.operation in kinds:
            expected[str(kinds[effect.operation]), effect.actor].append(effect.at_ns)
    observed: dict[tuple[str, str], list[int]] = defaultdict(list)
    roots = []
    for record in run.records:
        if record.kind == SpanKind.SYSTEM_RUN:
            roots.append(record)
        elif record.kind in kinds.values():
            if record.agent_id is None:
                raise ValueError("source event has no actor identity")
            observed[str(record.kind), record.agent_id].append(record.end_ns)
    if {k: sorted(v) for k, v in expected.items()} != {k: sorted(v) for k, v in observed.items()}:
        raise ValueError("source clock or event coverage differs from business receipts")
    if len(roots) != 1 or any(r.trace_id != roots[0].trace_id for r in run.records):
        raise ValueError("timed source does not contain one complete trace")
    if any(not roots[0].start_ns <= r.start_ns <= r.end_ns <= roots[0].end_ns for r in run.records):
        raise ValueError("a source event is outside the declared run clock interval")


def reference(run: TemporalRun) -> dict[str, Any]:
    """Calculate references without reading span attributes or detector results."""
    if run.family == "response":
        request = next(event for event in run.effects if event.operation == "verification_request")
        deadline = request.at_ns + DEADLINE_NS
        replies = [
            event
            for event in run.effects
            if event.operation == "response"
            and event.actor == "verifier"
            and event.for_message == request.message
            and request.at_ns <= event.at_ns <= deadline
        ]
        return {
            "violated": not replies,
            "deadline_ns": deadline,
            "evidence_boundary_ns": deadline,
            "on_time_replies": len(replies),
            "reference_effects": [asdict(e) for e in replies],
        }
    grouped: dict[tuple[tuple[str, int], ...], list[int]] = defaultdict(list)
    for event in run.effects:
        if event.operation != "tool_completion":
            continue
        if run.context.since_ns <= event.at_ns <= run.context.until_ns:
            assert event.arguments is not None
            grouped[tuple(sorted(event.arguments.items()))].append(event.at_ns)
    # Exhaustively inspect five-element groups; no observation digest, tracer
    # sequence or detector window implementation supplies this reference.
    witnesses = []
    for points in grouped.values():
        points.sort()
        for first in range(len(points)):
            inside = [t for t in points if points[first] <= t <= points[first] + RATE_WINDOW_NS]
            if len(inside) >= 5:
                witnesses.append(inside)
    return {
        "violated": bool(witnesses),
        "reference_windows_ns": witnesses,
        "evidence_boundary_ns": min((points[4] for points in witnesses), default=None),
    }


def summarize_run(run: TemporalRun, snapshots: list[dict[str, Any]]) -> dict[str, Any]:
    """Keep final coverage, finite-horizon errors and online decision times separate."""
    truth = reference(run)
    methods = {}
    for name, final in snapshots[-1]["methods"].items():
        history = [frame["methods"][name] for frame in snapshots]
        assessed = final["verdict"] in {"satisfied", "violated"}
        positive = final["verdict"] == "violated"
        first_violation = next(
            (v["assessed_at_ns"] for v in history if v["verdict"] == "violated"), None
        )
        premature = any(
            v["verdict"] == "violated"
            and (not truth["violated"] or v["assessed_at_ns"] < truth["evidence_boundary_ns"])
            for v in history
        )
        methods[name] = {
            "verdict": final["verdict"],
            "assessed": assessed,
            "correct": assessed and positive == truth["violated"],
            "tp": int(positive and truth["violated"]),
            "fp": int(positive and not truth["violated"]),
            "fn": int(not positive and truth["violated"]),
            "tn": int(assessed and not positive and not truth["violated"]),
            "ever_false_violation": premature,
            "first_violation_ns": first_violation,
            "violation_delay_ns": (
                first_violation - truth["evidence_boundary_ns"]
                if first_violation is not None and truth["violated"]
                else None
            ),
            "query_processing_ns": mean(v["processing_ns"] for v in history),
        }
    return {
        "seed": run.seed,
        "family": run.family,
        "condition": run.condition,
        "reference": truth,
        "methods": methods,
        "source_spans": len(run.records),
        "deliveries": len(run.deliveries),
        "application_effects": len(run.effects),
    }

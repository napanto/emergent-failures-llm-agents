"""Observable W1 write-contract checks with independently recorded effect references."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from emersight.collect import PayloadStore
from emersight.graph import CausalGraph
from emersight.model import Attr, SpanKind, SpanRecord
from emersight.model.digest import digest
from workloads.research import ROLES, RunResult

from evaluation.observations import structural_observations

Location = tuple[str, int]


@dataclass(frozen=True)
class ObservedCall:
    """Only a call's observed identity, input and output, without journal metadata."""

    span_id: str
    turn_id: str
    agent: str
    turn: int
    visible: dict[str, Any]
    output: str | None


def project_calls(records: Sequence[SpanRecord], rows: list[dict[str, Any]]) -> list[ObservedCall]:
    """Align lossless API content to observed spans without passing allocation labels.

    W1 makes one call per activation. Input/output digests verify the alignment;
    the raw call content avoids relying on a normalized text payload address.
    """
    graph = CausalGraph(structural_observations(records))
    spans = graph.spans(SpanKind.MODEL_COMPLETE)
    turns = {r.span_id: i + 1 for i, r in enumerate(graph.spans(SpanKind.AGENT_TURN))}
    if len(spans) != len(rows):
        raise ValueError("call and span counts differ")
    result = []
    for index, (span, row) in enumerate(zip(spans, rows, strict=True)):
        body = json.loads(row["request"])
        if row["ordinal"] != index or digest(body["messages"]) != span.attributes.get(
            Attr.DIGEST_IN
        ):
            raise ValueError("call input does not match its observed span")
        output = json.loads(row["completion"])["text"] if row["completion"] else None
        if output is not None and digest(output) != span.attributes.get(Attr.DIGEST):
            raise ValueError("call output does not match its observed span")
        turn = graph.turn_of(span.span_id)
        if turn is None or span.agent_id is None:
            raise ValueError("call activation or identity is unavailable")
        visible = json.loads(body["messages"][-1]["content"])
        result.append(
            ObservedCall(
                span.span_id, turn.span_id, span.agent_id, turns[turn.span_id], visible, output
            )
        )
    return result


def intended_write(output: str | None) -> dict[str, Any] | None:
    """Extract the declared W1 store value without consulting reference answers."""
    if output is None:
        return None
    try:
        value = json.loads(output)
    except ValueError:
        return None
    if not isinstance(value, dict) or value.get("action") != "write":
        return None
    if not isinstance(value.get("answer"), str) or not isinstance(value.get("evidence", []), list):
        return None
    return {"answer": value["answer"], "evidence": value.get("evidence", [])}


def trace_write_checks(
    records: Sequence[SpanRecord], calls: Sequence[ObservedCall], payloads: PayloadStore
) -> dict[str, Any]:
    """Compare submitted values with observed memory-write payloads in the same turn."""
    graph = CausalGraph(structural_observations(records))
    by_turn = {call.turn_id: call for call in calls}
    if len(by_turn) != len(calls):
        raise ValueError("the W1 contract requires one inference call per activation")
    findings: list[Location] = []
    assessed = unassessed = 0
    for write in graph.spans(SpanKind.MEMORY_WRITE):
        turn = graph.turn_of(write.span_id)
        call = by_turn.get(turn.span_id) if turn else None
        key = write.attributes.get(Attr.DIGEST)
        actual = payloads.get(key) if isinstance(key, str) else None
        expected = intended_write(call.output) if call else None
        if call is None or actual is None or expected is None:
            unassessed += 1
            continue
        if digest(actual) != key:
            raise ValueError("memory payload does not match its observed digest")
        assessed += 1
        if actual != expected:
            findings.append((call.agent, call.turn))
    return {"locations": findings, "assessed_writes": assessed, "unassessed_writes": unassessed}


def model_log_checks(calls: Sequence[ObservedCall]) -> dict[str, Any]:
    """Compare an acknowledged write with the next call's supplied shared claim.

    This baseline uses the sequential W1 contract: every activation reads the
    same store key and accepted writes are echoed in the conversation. It does
    not receive memory spans, versions, injection labels or the effect ledger.
    """
    findings: list[Location] = []
    assessed = unassessed = 0
    for index, call in enumerate(calls):
        expected = intended_write(call.output)
        if expected is None:
            continue
        if index + 1 == len(calls):
            unassessed += 1
            continue
        next_call = calls[index + 1]
        messages = [m for m in next_call.visible["dialogue"] if m["speaker"] in ROLES]
        if not messages or messages[-1]["speaker"] != call.agent:
            unassessed += 1
            continue
        if messages[-1]["content"] != call.output:
            # The application rejected this proposal instead of storing it.
            if str(messages[-1]["content"]).startswith("Invalid action."):
                continue
            unassessed += 1
            continue
        assessed += 1
        if next_call.visible["shared_claim"] != expected:
            findings.append((call.agent, call.turn))
    return {"locations": findings, "assessed_writes": assessed, "unassessed_writes": unassessed}


def reference_violations(run: RunResult) -> set[Location]:
    """Derive contract violations from accepted actions and actual inner-store effects."""
    accepted = [a for a in run.actions if a.get("action", {}).get("action") == "write"]
    writes = [event for event in run.memory if event.access == "write"]
    if len(accepted) != len(writes):
        raise ValueError("accepted-write count differs from the independent store history")
    locations = set()
    for action, write in zip(accepted, writes, strict=True):
        if action["agent"] != write.agent:
            raise ValueError("application and store identities differ")
        expected = {"answer": action["action"]["answer"], "evidence": action["action"]["evidence"]}
        if expected != write.value:
            locations.add((action["agent"], action["turn"]))
    return locations


def location_scores(prediction: dict[str, Any], expected: set[Location]) -> dict[str, Any]:
    """Score activation-level localization without confusing it with a memory-event ID."""
    actual = {tuple(pair) for pair in prediction["locations"]}
    return {
        "tp": len(actual & expected),
        "fp": len(actual - expected),
        "fn": len(expected - actual),
        "expected_violations": len(expected),
        "flagged": bool(actual),
        "exact_location_set": actual == expected,
        "assessed_writes": prediction["assessed_writes"],
        "unassessed_writes": prediction["unassessed_writes"],
    }

"""Indexed inference preserves the documented recipient and boundary tie rules."""

import random

from emersight.graph import CausalGraph
from emersight.graph.causal import MESSAGE_KINDS
from emersight.model import Attr, AttributeValue, SpanKind, SpanRecord
from support import Stream


def expected_cause(graph: CausalGraph, turn: SpanRecord) -> str | None:
    cause = graph.records.get(turn.causal_parent or "")
    if cause is not None:
        return cause.span_id if cause.kind in MESSAGE_KINDS else None
    candidates = [r for r in graph if r.kind in MESSAGE_KINDS and r.end_ns <= turn.start_ns]
    addressed = [r for r in candidates if r.attributes.get(Attr.MESSAGE_TO) == turn.agent_id]
    choices = addressed or candidates
    return max(choices, key=lambda r: (r.end_ns, r.start_ns)).span_id if choices else None


def test_index_matches_exhaustive_selection_under_ties_and_missing_recipients() -> None:
    rng = random.Random(8925)
    stream = Stream()
    nonmessage = stream.add(SpanKind.SYSTEM_RUN)
    messages = []
    for _ in range(200):
        attrs: dict[str, AttributeValue] = {}
        recipient = rng.choice((None, "a", "b", False, ["a"]))
        if recipient is not None:
            attrs[Attr.MESSAGE_TO] = recipient
        span = stream.add(rng.choice(sorted(MESSAGE_KINDS)), attributes=attrs)
        start = rng.randrange(50)
        span = span.model_copy(update={"start_ns": start, "end_ns": start + rng.randrange(5)})
        stream.records[-1] = span
        messages.append(span)
    for _ in range(100):
        attrs = {}
        choice = rng.randrange(4)
        if choice == 0:
            attrs[Attr.CAUSAL_PARENT] = rng.choice(messages).span_id
        elif choice == 1:
            attrs[Attr.CAUSAL_PARENT] = "missing"
        elif choice == 2:
            attrs[Attr.CAUSAL_PARENT] = nonmessage.span_id
        span = stream.add(SpanKind.AGENT_TURN, rng.choice(("a", "b", None)), attributes=attrs)
        start = rng.randrange(55)
        stream.records[-1] = span.model_copy(update={"start_ns": start, "end_ns": start + 10})
    rng.shuffle(stream.records)
    graph = CausalGraph(stream.records, infer_missing_causes=True)
    for turn in graph.spans(SpanKind.AGENT_TURN):
        predicted = graph.cause(turn.span_id)
        assert (predicted.span_id if predicted else None) == expected_cause(graph, turn)


def test_inference_handles_a_stream_without_messages() -> None:
    stream = Stream()
    for _ in range(100):
        stream.turn("a")
    graph = CausalGraph(stream.records, infer_missing_causes=True)
    assert all(graph.cause(turn.span_id) is None for turn in graph)

"""Classes of telemetry signals, for ablation.

The research question is which signals are necessary and sufficient. An
ablation removes one class at a time from a recorded stream and re-runs the
analysis, so the classes are defined next to the vocabulary and the removal
is a pure function of the records: no run is repeated.
"""

from __future__ import annotations

from collections import defaultdict, deque
from enum import StrEnum
from typing import TYPE_CHECKING

from emersight.model.kinds import Attr, SpanKind
from emersight.model.record import SpanRecord

if TYPE_CHECKING:
    from collections.abc import Iterable


class Signal(StrEnum):
    """A class of signals that can be removed from a stream as a whole."""

    CAUSAL = "causal"
    """Cross-agent links: causal parent, message id and recipient, next node."""
    MESSAGES = "messages"
    """The message-bus spans: message, delegate, verify."""
    MEMORY = "memory"
    """The memory-interface spans: read and write, with key and version."""
    TOOLS = "tools"
    """The tool-gateway spans."""
    MODEL = "model"
    """The model-call spans."""
    DIGESTS = "digests"
    """The payload digests on every span."""


KINDS_OF: dict[Signal, frozenset[SpanKind]] = {
    Signal.MESSAGES: frozenset(
        {SpanKind.AGENT_MESSAGE, SpanKind.AGENT_DELEGATE, SpanKind.AGENT_VERIFY}
    ),
    Signal.MEMORY: frozenset({SpanKind.MEMORY_READ, SpanKind.MEMORY_WRITE}),
    Signal.TOOLS: frozenset({SpanKind.TOOL_EXECUTE}),
    Signal.MODEL: frozenset({SpanKind.MODEL_COMPLETE}),
}

ATTRIBUTES_OF: dict[Signal, frozenset[str]] = {
    Signal.CAUSAL: frozenset(
        {Attr.CAUSAL_PARENT, Attr.MESSAGE_ID, Attr.MESSAGE_TO, Attr.CONTROL_NEXT}
    ),
    Signal.DIGESTS: frozenset({Attr.DIGEST, Attr.DIGEST_IN}),
}

CONVENTIONAL_FLOOR: frozenset[Signal] = frozenset(
    {Signal.CAUSAL, Signal.MESSAGES, Signal.MEMORY, Signal.DIGESTS}
)
"""A basic instrumentation baseline retaining turns, tool and model calls.

This configuration does not describe the representational limits of generic
tracing. Current GenAI conventions include memory operations, and generic
tracing supports propagated context, links and custom attributes.
"""


def without(records: Iterable[SpanRecord], signals: Iterable[Signal]) -> list[SpanRecord]:
    """Remove classes of signals from a stream.

    Args:
        records: The stream.
        signals: The classes to remove; spans of a removed kind disappear
            together with anything they contain, and attributes of a removed
            class disappear from every span.

    Returns:
        The reduced stream, in the original order.
    """
    wanted = set(signals)
    dropped_kinds: set[SpanKind] = set()
    dropped_attributes: set[str] = set()
    for signal in wanted:
        dropped_kinds |= KINDS_OF.get(signal, frozenset())
        dropped_attributes |= ATTRIBUTES_OF.get(signal, frozenset())
    source = list(records)
    removed = {record.span_id for record in source if record.kind in dropped_kinds}
    children: dict[str, list[str]] = defaultdict(list)
    for record in source:
        if record.parent_id is not None:
            children[record.parent_id].append(record.span_id)
    pending = deque(removed)
    while pending:
        for child in children[pending.popleft()]:
            if child not in removed:
                removed.add(child)
                pending.append(child)
    result: list[SpanRecord] = []
    for record in source:
        if record.span_id in removed:
            continue
        attributes = {k: v for k, v in record.attributes.items() if k not in dropped_attributes}
        result.append(record.model_copy(update={"attributes": attributes}))
    return result

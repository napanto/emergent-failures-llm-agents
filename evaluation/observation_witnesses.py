"""Finite information-loss witnesses from actual scripted store and mailbox effects."""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from emersight.collect import InMemoryCollector, Recording
from emersight.instrument.context import Agent, agent_scope, run_span, tag_agent
from emersight.instrument.langgraph import TracedStore
from emersight.instrument.memory import MemoryTracer
from emersight.model import Attr, GenAI, Signal, SpanKind, SpanRecord, without
from emersight.model.digest import digest
from emersight.replay import Scheduler
from opentelemetry.trace import NonRecordingSpan, Span, Tracer, set_span_in_context
from workloads.research import LedgerStore

from evaluation.observations import structural_observations
from evaluation.research_pilot import encoded, write_once


@dataclass(frozen=True)
class Witness:
    """One completed history and its separate application-effect reference."""

    family: str
    seed: int
    variant: int
    records: tuple[SpanRecord, ...]
    effects: tuple[dict[str, Any], ...]
    reference: str | bool


@contextmanager
def turn(tracer: Tracer, root: Span, name: str, actor: ContextVar[str | None]) -> Iterator[Span]:
    """Bind business identity separately from tracing and use a common run parent."""
    token = actor.set(name)
    parent = set_span_in_context(NonRecordingSpan(root.get_span_context()))
    try:
        with (
            tracer.start_as_current_span(SpanKind.AGENT_TURN, context=parent) as span,
            agent_scope(Agent(name, name)),
        ):
            tag_agent(span)
            span.set_attribute(GenAI.OPERATION_NAME, GenAI.OP_INVOKE_AGENT)
            yield span
    finally:
        actor.reset(token)


def stale_value(seed: int, variant: int) -> Witness:
    """Interleave a reader with either an identical rewrite or a changed value."""
    if seed < 0 or variant not in (0, 1):
        raise ValueError("invalid witness parameters")
    collector = InMemoryCollector()
    actor: ContextVar[str | None] = ContextVar("witness_actor", default=None)
    ledger = LedgerStore(actor.get)
    with (
        Recording(collector) as recording,
        run_span(recording.tracer, "stale-value-witness") as root,
    ):
        store = TracedStore(ledger, MemoryTracer(recording.tracer), Scheduler())
        with turn(recording.tracer, root, "initializer", actor):
            store.put(("witness",), "input", {"n": seed + 10})
        with turn(recording.tracer, root, "reader", actor):
            seen = store.get(("witness",), "input")
            assert seen is not None
            with turn(recording.tracer, root, "updater", actor):
                store.put(("witness",), "input", {"n": seed + 10 + variant})
            store.put(("witness",), "result", {"based_on": seen.value["n"]})
    read, update, write = ledger.events[1:]
    reference = (
        read.index < update.index < write.index
        and read.agent != update.agent
        and read.key == update.key
        and read.value != update.value
    )
    return Witness(
        "stale_value",
        seed,
        variant,
        tuple(collector.records),
        tuple(asdict(event) for event in ledger.events),
        reference,
    )


def message_origin(seed: int, variant: int) -> Witness:
    """Consume one of two already available messages with identical content."""
    if seed < 0 or variant not in (0, 1):
        raise ValueError("invalid witness parameters")
    collector = InMemoryCollector()
    actor: ContextVar[str | None] = ContextVar("mailbox_actor", default=None)
    mailbox: list[dict[str, Any]] = []
    effects = []
    spans = {}
    with (
        Recording(collector) as recording,
        run_span(recording.tracer, "message-origin-witness") as root,
    ):
        for producer in ("producer-a", "producer-b"):
            with turn(recording.tracer, root, producer, actor):
                item = {"id": f"{seed}/{producer}", "sender": producer, "content": f"item {seed}"}
                mailbox.append(item)
                effects.append({"operation": "enqueue", **item})
                with recording.tracer.start_as_current_span(SpanKind.AGENT_MESSAGE) as span:
                    tag_agent(span)
                    span.set_attribute(Attr.MESSAGE_ID, item["id"])
                    span.set_attribute(Attr.MESSAGE_TO, "consumer")
                    span.set_attribute(Attr.DIGEST, digest(item["content"]))
                    spans[item["id"]] = f"{span.get_span_context().span_id:016x}"
        selected = mailbox.pop(variant)
        effects.append({"operation": "dequeue", **selected})
        with turn(recording.tracer, root, "consumer", actor) as span:
            span.set_attribute(Attr.CAUSAL_PARENT, spans[selected["id"]])
    return Witness(
        "message_origin",
        seed,
        variant,
        tuple(collector.records),
        tuple(effects),
        selected["sender"],
    )


def observe(
    records: tuple[SpanRecord, ...], removed: tuple[Signal, ...] = ()
) -> list[dict[str, Any]]:
    """Retain every projected field and boundary order, normalizing incidental span IDs."""
    projected = without(structural_observations(records), removed)
    ordered = sorted(projected, key=lambda r: (r.start_ns, r.end_ns))
    identities = {r.span_id: f"{index + 1:016x}" for index, r in enumerate(ordered)}
    result = []
    for record in ordered:
        attrs = dict(record.attributes)
        cause = attrs.get(Attr.CAUSAL_PARENT)
        if isinstance(cause, str):
            attrs[Attr.CAUSAL_PARENT] = identities[cause]
        result.append(
            record.model_copy(
                update={
                    "trace_id": "0" * 32,
                    "span_id": identities[record.span_id],
                    "parent_id": identities.get(record.parent_id) if record.parent_id else None,
                    "attributes": attrs,
                }
            ).model_dump(mode="json")
        )
    return result


def main() -> None:
    """Generate finite witness pairs; do not interpret counts as sampled failure rates."""
    destination = Path("data/observation-witnesses")
    summary = []
    for family, generate, removed in (
        ("stale_value", stale_value, (Signal.DIGESTS,)),
        ("message_origin", message_origin, (Signal.CAUSAL,)),
    ):
        pairs = []
        for seed in range(12):
            first, second = generate(seed, 0), generate(seed, 1)
            full_a, full_b = observe(first.records), observe(second.records)
            reduced_a, reduced_b = observe(first.records, removed), observe(second.records, removed)
            if first.reference == second.reference or full_a == full_b or reduced_a != reduced_b:
                raise ValueError(
                    "constructed histories do not satisfy the information-loss witness"
                )
            pairs.append(
                {
                    "seed": seed,
                    "reference_a": first.reference,
                    "reference_b": second.reference,
                    "effects_a": first.effects,
                    "effects_b": second.effects,
                    "full_a": full_a,
                    "full_b": full_b,
                    "shared_reduced_observation": reduced_a,
                }
            )
        write_once(destination / f"{family}.json", encoded(pairs))
        summary.append(
            {
                "family": family,
                "removed": [str(signal) for signal in removed],
                "pairs": len(pairs),
                "different_references": len(pairs),
                "identical_reduced_observations": len(pairs),
            }
        )
    write_once(
        destination / "summary.json",
        encoded(
            {
                "families": summary,
                "scope": (
                    "Existence witnesses over finite terminated histories; "
                    "not frequency estimates or eventual diagnosability."
                ),
            }
        ),
    )
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()

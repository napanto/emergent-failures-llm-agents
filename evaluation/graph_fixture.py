"""Regenerable serialized interaction traces for analysis-cost measurements."""

from __future__ import annotations

import random
from dataclasses import dataclass

from emersight.model import Attr, AttributeValue, GenAI, SpanKind, SpanRecord
from emersight.model.digest import digest


@dataclass(frozen=True)
class Fixture:
    """Synthetic observations with separately maintained reference relationships."""

    records: tuple[SpanRecord, ...]
    data_edges: frozenset[tuple[str, str]]
    control_edges: frozenset[tuple[str, str]]
    query_target: str


def generate(turns: int, seed: int, *, agents: int = 4, keys: int = 8) -> Fixture:
    """Emit five spans per turn and one root, with completion-ordered arrival.

    Each turn reads a seeded key, performs a represented model operation,
    increments the stored value and delegates to the next actor. No inference
    takes place. Synthetic boundary positions are not physical latencies.
    """
    if turns < agents + 1 or seed < 0 or agents < 2 or keys < 1:
        raise ValueError("invalid graph fixture dimensions")
    rng = random.Random(seed)
    trace = f"{seed + 1:032x}"
    root = f"{1:016x}"
    records = [
        SpanRecord(
            trace_id=trace,
            span_id=root,
            name=SpanKind.SYSTEM_RUN,
            start_ns=0,
            end_ns=turns * 1000 + 101,
        )
    ]
    versions: dict[str, int] = {}
    writers: dict[str, str] = {}
    data = set()
    control = set()
    prior_message: str | None = None
    target = ""
    for index in range(turns):
        actor = f"agent-{index % agents}"
        following = f"agent-{(index + 1) % agents}"
        turn, read, model, write, message = (
            f"{2 + 5 * index + offset:016x}" for offset in range(5)
        )
        key = f"key-{rng.randrange(keys)}"
        address = "scaling/" + key
        version = versions.get(key, 0)
        if key in writers:
            data.add((writers[key], read))
        if prior_message is not None:
            control.add((prior_message, turn))
        common: dict[str, AttributeValue] = {
            Attr.AGENT_ID: actor,
            Attr.AGENT_ROLE: "worker",
            GenAI.AGENT_NAME: actor,
        }
        turn_attrs = {**common, GenAI.OPERATION_NAME: GenAI.OP_INVOKE_AGENT}
        if prior_message is not None:
            turn_attrs[Attr.CAUSAL_PARENT] = prior_message
        memory: dict[str, AttributeValue] = {
            **common,
            Attr.MEMORY_KEY: address,
            GenAI.MEMORY_STORE_ID: "scaling",
            GenAI.MEMORY_RECORD_ID: key,
        }
        read_attrs = {
            **memory,
            Attr.MEMORY_VERSION: version,
            Attr.SEQ: 4 * index + 1,
            GenAI.OPERATION_NAME: GenAI.OP_SEARCH_MEMORY,
            f"{Attr.MEMORY_KEY}.found": key in writers,
        }
        if key in writers:
            read_attrs[Attr.DIGEST] = digest({"value": version})
        versions[key] = version + 1
        writers[key] = write
        write_attrs = {
            **memory,
            Attr.MEMORY_VERSION: version + 1,
            Attr.SEQ: 4 * index + 4,
            Attr.DIGEST: digest({"value": version + 1}),
            GenAI.OPERATION_NAME: GenAI.OP_UPSERT_MEMORY,
        }
        model_attrs = {
            **common,
            Attr.MODEL_ID: "synthetic-fixture",
            GenAI.REQUEST_MODEL: "synthetic-fixture",
            GenAI.OPERATION_NAME: GenAI.OP_CHAT,
            Attr.SEQ: 4 * index + 2,
            Attr.SEQ_END: 4 * index + 3,
            Attr.DIGEST_IN: digest({"key": key, "version": version}),
            Attr.DIGEST: digest({"value": version + 1}),
            GenAI.INPUT_TOKENS: 128,
            GenAI.OUTPUT_TOKENS: 32,
        }
        message_attrs = {
            **common,
            Attr.MESSAGE_ID: f"message-{index}",
            Attr.MESSAGE_TO: following,
            Attr.DIGEST: digest(f"continue {index}"),
        }
        base = index * 1000
        for ident, kind, parent, start, end, attrs in (
            (turn, SpanKind.AGENT_TURN, root, base + 1, base + 100, turn_attrs),
            (read, SpanKind.MEMORY_READ, turn, base + 10, base + 11, read_attrs),
            (model, SpanKind.MODEL_COMPLETE, turn, base + 20, base + 50, model_attrs),
            (write, SpanKind.MEMORY_WRITE, turn, base + 60, base + 61, write_attrs),
            (message, SpanKind.AGENT_DELEGATE, turn, base + 70, base + 71, message_attrs),
        ):
            records.append(
                SpanRecord(
                    trace_id=trace,
                    span_id=ident,
                    parent_id=parent,
                    name=kind,
                    start_ns=start,
                    end_ns=end,
                    attributes=attrs,
                )
            )
        prior_message = message
        target = read
    ordered = tuple(sorted(records, key=lambda r: (r.end_ns, r.start_ns, r.span_id)))
    return Fixture(ordered, frozenset(data), frozenset(control), target)

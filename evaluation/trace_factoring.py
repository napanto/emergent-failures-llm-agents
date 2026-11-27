"""Reversible JSON-value encoding of repeated trace strings; not a judge result."""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Iterator

type JsonValue = str | int | float | bool | list[JsonValue] | dict[str, JsonValue] | None


def strings(value: JsonValue) -> Iterator[str]:
    """Yield original string values, preserving dictionary keys as structure."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, list):
        for item in value:
            yield from strings(item)
    elif isinstance(value, dict):
        for item in value.values():
            yield from strings(item)


def keys(value: JsonValue) -> Iterator[str]:
    """Find dictionary keys so the reference marker cannot collide with input."""
    if isinstance(value, list):
        for item in value:
            yield from keys(item)
    elif isinstance(value, dict):
        yield from value
        for item in value.values():
            yield from keys(item)


def pieces(text: str) -> list[str]:
    """Split at stable text boundaries without deleting any character."""
    return re.split(r'(?<=\n)|(?<=\\n)|(?<=",)|(?<=},)|(?<=],)', text)


def encode(value: JsonValue) -> dict[str, object]:
    """Factor repeated strings while preserving the complete JSON value tree."""
    counts = Counter(strings(value))
    whole = sorted(s for s, n in counts.items() if len(s) >= 128 and n >= 2)
    whole_ids = {s: i for i, s in enumerate(whole)}
    fragment_counts: Counter[str] = Counter()
    for text, n in counts.items():
        weight = 1 if text in whole_ids else n
        for part in pieces(text):
            if len(part) >= 48:
                fragment_counts[part] += weight
    fragments = sorted(
        s for s, n in fragment_counts.items() if n >= 2 and (n - 1) * len(s) > n * 12 + 32
    )
    fragment_ids = {s: i for i, s in enumerate(fragments)}
    marker = "__trace_text_reference__"
    present = set(keys(value))
    while marker in present:
        marker += "_"

    def factor(text: str) -> list[str | int]:
        result: list[str | int] = []
        literal = ""
        for part in pieces(text):
            if part in fragment_ids:
                if literal:
                    result.append(literal)
                    literal = ""
                result.append(fragment_ids[part])
            else:
                literal += part
        if literal:
            result.append(literal)
        return result

    def walk(item: JsonValue) -> JsonValue:
        if isinstance(item, str):
            if item in whole_ids:
                return {marker: whole_ids[item]}
            parts = factor(item)
            if any(isinstance(p, int) for p in parts):
                return {marker: list(parts)}
            return item
        if isinstance(item, list):
            return [walk(x) for x in item]
        if isinstance(item, dict):
            return {k: walk(v) for k, v in item.items()}
        return item

    return {
        "encoding": "trace-string-dag-v1",
        "reference_key": marker,
        "fragments": fragments,
        "strings": [factor(s) for s in whole],
        "trace": walk(value),
    }


def decode(packed: dict[str, object]) -> JsonValue:
    """Reconstruct JSON values and reject malformed encoding references.

    Args:
        packed: A packet produced by ``encode`` or parsed from its JSON form.

    Returns:
        The original value tree, including the exact string characters.

    Raises:
        ValueError: The packet schema, reference type or index is invalid.
    """
    required = {"encoding", "reference_key", "fragments", "strings", "trace"}
    if set(packed) != required or packed["encoding"] != "trace-string-dag-v1":
        raise ValueError("unknown or incomplete encoding")
    marker = packed["reference_key"]
    fragments = packed["fragments"]
    entries = packed["strings"]
    if not isinstance(marker, str) or not marker:
        raise ValueError("invalid reference key")
    if not isinstance(fragments, list) or not all(isinstance(p, str) for p in fragments):
        raise ValueError("fragments must be literal strings")
    if not isinstance(entries, list):
        raise ValueError("strings must be a list")

    def join(parts: object) -> str:
        if not isinstance(parts, list):
            raise ValueError("text parts must be a list")
        result: list[str] = []
        for part in parts:
            if isinstance(part, str):
                result.append(part)
            elif type(part) is int and 0 <= part < len(fragments):
                result.append(fragments[part])
            else:
                raise ValueError("invalid fragment reference")
        return "".join(result)

    table = [join(parts) for parts in entries]

    def walk(item: object) -> JsonValue:
        if isinstance(item, list):
            return [walk(x) for x in item]
        if isinstance(item, dict):
            if marker in item:
                if set(item) != {marker}:
                    raise ValueError("reference key collides with trace structure")
                reference = item[marker]
                if type(reference) is int:
                    if not 0 <= reference < len(table):
                        raise ValueError("invalid string reference")
                    return table[reference]
                return join(reference)
            if not all(isinstance(k, str) for k in item):
                raise ValueError("JSON object keys must be strings")
            return {k: walk(v) for k, v in item.items()}
        if item is None or isinstance(item, (str, int, float, bool)):
            return item
        raise ValueError("unsupported JSON value")

    return walk(packed["trace"])


def canonical(value: object) -> str:
    """Serialize JSON values deterministically, excluding non-finite numbers."""
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )

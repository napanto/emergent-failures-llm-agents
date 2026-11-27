"""Check exact value reconstruction, collision handling and corrupt references."""

import json
import random

import pytest
from evaluation.trace_factoring import JsonValue, canonical, decode, encode


@pytest.mark.parametrize("value", [None, False, 0, -2.5, "", [], {}, 'λ\\n\n"'])
def test_primitives_survive_json_transport(value: JsonValue) -> None:
    """A serialized packet preserves primitive values and their types."""
    restored = decode(json.loads(canonical(encode(value))))
    assert restored == value
    assert type(restored) is type(value)


def test_both_reference_levels_preserve_literal_characters() -> None:
    """Dictionary and fragment references preserve code and marker collisions."""
    repeated = 'if value is not None:\n    result = "λ\\nquoted"\n' * 4
    fragment = "Repeated punctuation and literal backslashes are retained: \\n\n"
    source: dict[str, JsonValue] = {
        "__trace_text_reference__": "ordinary key",
        "nested": {"__trace_text_reference___": "another ordinary key"},
        "values": [repeated, repeated, fragment * 3 + "first", fragment * 3 + "last"],
    }
    packet = encode(source)
    assert packet["strings"]
    assert packet["fragments"]
    assert packet["reference_key"] == "__trace_text_reference____"
    assert canonical(decode(json.loads(canonical(packet)))) == canonical(source)
    reordered = dict(reversed(list(source.items())))
    assert canonical(encode(reordered)) == canonical(packet)


@pytest.mark.parametrize("seed", range(40))
def test_seeded_nested_values_round_trip(seed: int) -> None:
    """Vary nesting and repeated payloads beyond the fixed demonstration."""
    rng = random.Random(seed)
    pool: list[JsonValue] = [None, True, False, -17, 0.125, "λ\n\\n" * 100]

    def sample(depth: int) -> JsonValue:
        if not depth or rng.random() < 0.35:
            return rng.choice(pool)
        if rng.random() < 0.5:
            return [sample(depth - 1) for _ in range(rng.randrange(1, 5))]
        return {f"key-{i}": sample(depth - 1) for i in range(rng.randrange(1, 5))}

    source = sample(5)
    assert canonical(decode(encode(source))) == canonical(source)


@pytest.mark.parametrize("reference", [-1, 1, True, 0.0, None, [True], [-1], [1], [{}]])
def test_invalid_references_are_rejected(reference: object) -> None:
    """Bad indices and scalar coercions must not silently change payloads."""
    packet: dict[str, object] = {
        "encoding": "trace-string-dag-v1",
        "reference_key": "marker",
        "fragments": ["literal"],
        "strings": [[0]],
        "trace": {"marker": reference},
    }
    with pytest.raises(ValueError, match=r"invalid|must be"):
        decode(packet)


def test_reserved_key_cannot_hide_additional_fields() -> None:
    """An ambiguous reference object is a malformed transport packet."""
    packet = encode(None)
    packet["trace"] = {str(packet["reference_key"]): [], "extra": "data"}
    with pytest.raises(ValueError, match="collides"):
        decode(packet)

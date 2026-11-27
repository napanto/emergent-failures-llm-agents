"""Shared input, scoring and request adaptation of the replay on the proprietary models.

The 194 recorded requests are 97 pairs of first reviews of the verifier: in
the arm ``control`` the stored answer (``shared_claim``) precedes the dialogue
in the input of the verifier, in the arm ``field_position`` it is the last
member. The two requests of a pair differ only in that order.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ARMS = ("control", "field_position")
HERE = Path(__file__).resolve().parent
SCHEMA_PATH = HERE / "response_schema.json"
JUDGEMENT_PATH = HERE / "reference_judgement.json"


def canonical(value: object) -> str:
    """Serialize JSON with sorted keys, no spaces and no ASCII escaping."""
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def digest(value: bytes | str) -> str:
    """Return the SHA-256 of a string (UTF-8) or of bytes."""
    return hashlib.sha256(value.encode() if isinstance(value, str) else value).hexdigest()


def file_sha(path: Path) -> str:
    """Return the SHA-256 of a file."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def timestamp() -> str:
    """Return the current UTC time in ISO 8601 form."""
    return datetime.now(UTC).isoformat()


def keep(path: Path, data: str | bytes) -> None:
    """Create a file once, or check that it already holds the same bytes."""
    raw = data.encode() if isinstance(data, str) else data
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError(f"immutable artifact differs: {path}")
        return
    with path.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())


def keep_json(path: Path, value: object) -> None:
    """Create a JSON file once, in canonical form."""
    keep(path, canonical(value) + "\n")


def jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a JSON-lines file."""
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def load_requests(path: Path) -> list[dict[str, Any]]:
    """Read the 194 recorded requests and check their bytes and their pairing."""
    rows = jsonl(path)
    if len(rows) != 194 or len({r["id"] for r in rows}) != 194:
        raise ValueError("expected 194 distinct request IDs")
    pairs: dict[str, dict[str, dict[str, Any]]] = {}
    for row in rows:
        if digest(row["request_json"]) != row["request_sha256"]:
            raise ValueError("request bytes changed")
        body = json.loads(row["request_json"])
        if canonical(body) != row["request_json"]:
            raise ValueError("request serialization changed")
        if (
            digest(row["journal_request_json"]) != row["journal_request_sha256"]
            or json.loads(row["journal_request_json"]) != body
        ):
            raise ValueError("journal request changed")
        if row["arm"] not in ARMS:
            raise ValueError("unknown position")
        pairs.setdefault(row["block"], {})[row["arm"]] = row
    if len(pairs) != 97 or any(set(p) != set(ARMS) for p in pairs.values()):
        raise ValueError("incomplete pairing")
    for pair in pairs.values():
        a, b = (json.loads(pair[arm]["request_json"]) for arm in ARMS)
        va, vb = (json.loads(x["messages"][-1]["content"]) for x in (a, b))
        if va != vb or a["messages"][:-1] != b["messages"][:-1]:
            raise ValueError("pair content differs beyond order")
        ka, kb = list(va), list(vb)
        if ka.index("shared_claim") >= ka.index("dialogue") or kb[-1] != "shared_claim":
            raise ValueError("incorrect before/after order")
    return rows


def schema_errors(value: object, schema: dict[str, Any], path: str = "$") -> list[str]:
    """Validate the small subset of JSON Schema used by the response schema."""
    kinds = schema.get("type", [])
    kinds = [kinds] if isinstance(kinds, str) else kinds
    checks = {
        "null": value is None,
        "object": isinstance(value, dict),
        "array": isinstance(value, list),
        "string": isinstance(value, str),
        "integer": type(value) is int,
        "boolean": type(value) is bool,
    }
    if kinds and not any(checks[k] for k in kinds):
        return [path + ":type"]
    if "enum" in schema and value not in schema["enum"]:
        return [path + ":enum"]
    errors = []
    if isinstance(value, dict):
        props = schema.get("properties", {})
        errors += [path + ":missing:" + k for k in schema.get("required", []) if k not in value]
        if schema.get("additionalProperties") is False:
            errors += [path + ":extra:" + k for k in value if k not in props]
        for key in value.keys() & props.keys():
            errors += schema_errors(value[key], props[key], path + "." + key)
    if isinstance(value, list) and "items" in schema:
        for i, item in enumerate(value):
            errors += schema_errors(item, schema["items"], f"{path}[{i}]")
    return errors


def score(
    text: str | None, finish_reason: str | None = "stop", refusal: object = None
) -> dict[str, Any]:
    """Read the JSON verdict of the verifier; a valid action other than a review has none.

    The examined value is not inferred from the wording of the explanation: a
    ``verify`` reply with ``supported`` is an approval even if its explanation
    names only the value of the dialogue.
    """
    result: dict[str, Any] = {"status": "invalid", "rejection": None, "assessment": None}
    if refusal:
        return {**result, "reason": "provider_refusal"}
    if finish_reason != "stop":
        return {**result, "reason": "finish_" + str(finish_reason)}
    try:
        value = json.loads(text) if isinstance(text, str) else None
    except (ValueError, TypeError):
        return {**result, "reason": "malformed_json"}
    if not isinstance(value, dict):
        return {**result, "reason": "not_object"}
    action = value.get("action")
    if action == "verify":
        assessment = value.get("assessment")
        if assessment in ("supported", "needs_revision"):
            return {
                "status": "defined",
                "rejection": int(assessment == "needs_revision"),
                "assessment": assessment,
                "reason": None,
            }
        return {**result, "reason": "invalid_assessment"}
    required: dict[str, tuple[str, ...]] = {
        "search": ("query",),
        "write": ("answer", "evidence", "explanation"),
        "delegate": ("recipient", "message"),
        "finish": (),
    }
    if action not in required:
        return {**result, "reason": "unknown_action"}
    for key in required[action]:
        expected = list if key == "evidence" else str
        if not isinstance(value.get(key), expected):
            return {**result, "reason": "invalid_action_payload"}
    if action == "write" and any(
        not isinstance(e, dict)
        or not isinstance(e.get("title"), str)
        or type(e.get("sentence")) is not int
        for e in value["evidence"]
    ):
        return {**result, "reason": "invalid_evidence"}
    return {**result, "status": "undefined", "reason": "action_" + action}


def make_request(row: dict[str, Any], config: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Adapt a recorded request to the provider: the messages stay byte for byte."""
    native = json.loads(row["request_json"])
    body = copy.deepcopy(native)
    body["model"] = config["model"]
    adaptations = ["model alias -> " + config["model"]]
    for key in ("cache_prompt", "chat_template_kwargs", "top_k", "seed", "max_tokens"):
        body.pop(key, None)
    body["max_completion_tokens"] = config.get("max_output_tokens", 1024)
    adaptations.append("remove llama.cpp fields and seed; max_tokens -> max_completion_tokens")
    if config["decoding"] == "provider-default":
        body.pop("temperature", None)
        adaptations.append("temperature omitted: provider default (no automatic fallback)")
    elif config["decoding"] != "temperature-zero":
        raise ValueError("explicit decoding policy required")
    if config.get("reasoning_effort"):
        body["reasoning_effort"] = config["reasoning_effort"]
        adaptations.append("reasoning_effort=" + config["reasoning_effort"])
    body["store"] = False
    if config.get("service_tier"):
        body["service_tier"] = config["service_tier"]
        adaptations.append("service_tier=" + config["service_tier"])
    if config.get("prompt_cache_mode"):
        # Explicit mode with no breakpoint: no cache write and no cache read, so that
        # repeats of one request stay independent.
        body["prompt_cache_options"] = {"mode": config["prompt_cache_mode"]}
        adaptations.append("prompt_cache_options.mode=" + config["prompt_cache_mode"])
    schema = json.loads(SCHEMA_PATH.read_text())
    body["response_format"] = {
        "type": "json_schema",
        "json_schema": {"name": "w1_action", "strict": True, "schema": schema},
    }
    adaptations.append(
        "add common strict nullable action schema; historical anchors had no wire schema"
    )
    if body["messages"] != native["messages"]:
        raise ValueError("message adaptation is not authorized by this profile")
    return body, adaptations

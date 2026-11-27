"""Shared constants and helpers of the single-call re-execution in three formats.

The re-execution sends, one at a time and outside the team, the recorded first
review of the verifier of every full run with the stored answer before the
dialogue, in the recorded JSON format with the stored answer before and after
the dialogue, and rewritten as one message in prose (``user``) and as a
conversation in plain text (``chat``) with the stored answer at the start
(``early``), in the middle (``middle``) or at the end (``late``) of the text,
holding either the substituted value (``sub``) or the value written by the
team (``clean``). A block is one full run; it has fourteen requests, one per
arm.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

FORMATS = ("user", "chat")
POSITIONS = ("early", "middle", "late")
VALUES = ("sub", "clean")
STRUCTURED_ARMS = ("struct/before/sub", "struct/after/sub")
FREE_ARMS = tuple(f"{fmt}/{pos}/{val}" for fmt in FORMATS for pos in POSITIONS for val in VALUES)
ARMS = STRUCTURED_ARMS + FREE_ARMS
# Order of the blocks within a seed; the arms of a block are adjacent.
ORDER_SEED = 20261110
# Request fields of the full runs with the reasoning mode off, kept in every request.
TRANSPORT: dict[str, Any] = {
    "cache_prompt": False,
    "chat_template_kwargs": {"enable_thinking": False},
    "max_tokens": 1024,
    "seed": 42,
    "stream": False,
    "temperature": 0.0,
    "top_k": 1,
}
ANCHOR_ALIAS = "qwen3.6-35b-a3b-b10920-q4"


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


def append_line(path: Path, value: object) -> None:
    """Append one JSON line and force it to disk, so that a stopped job keeps every reply."""
    with path.open("ab") as stream:
        stream.write((canonical(value) + "\n").encode())
        stream.flush()
        os.fsync(stream.fileno())


def load_requests(path: Path) -> list[dict[str, Any]]:
    """Read the frozen requests and check their bytes, their cells and their transport."""
    rows = jsonl(path)
    seen: set[str] = set()
    blocks: dict[str, set[str]] = {}
    for row in rows:
        if (
            row["id"] in seen
            or row["id"] != row["block"] + "/" + row["arm"]
            or row["arm"] not in ARMS
        ):
            raise ValueError("request row does not name its cell: " + row["id"])
        if digest(row["request_json"]) != row["request_sha256"]:
            raise ValueError("request bytes changed: " + row["id"])
        body = json.loads(row["request_json"])
        if canonical(body) != row["request_json"]:
            raise ValueError("request serialization changed: " + row["id"])
        if {key: body[key] for key in TRANSPORT} != TRANSPORT or body["model"] != ANCHOR_ALIAS:
            raise ValueError("request transport differs from the full runs: " + row["id"])
        if row["arm"] in FREE_ARMS and (
            set(body) != {*TRANSPORT, "messages", "model"}
            or len(body["messages"]) != 1
            or body["messages"][0]["role"] != "user"
        ):
            raise ValueError("free-text request carries more than one user message: " + row["id"])
        seen.add(row["id"])
        blocks.setdefault(row["block"], set()).add(row["arm"])
    if any(arms != set(ARMS) for arms in blocks.values()):
        raise ValueError("a block lacks an arm")
    return rows


def ordered(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Order the requests seed by seed, so that a stopped collection holds whole blocks."""
    by_seed: dict[int, list[str]] = {}
    for seed, block in sorted({(row["seed"], row["block"]) for row in rows}):
        by_seed.setdefault(seed, []).append(block)
    rank: dict[str, int] = {}
    for seed in sorted(by_seed):
        names = by_seed[seed]
        random.Random(ORDER_SEED + seed).shuffle(names)
        for name in names:
            rank[name] = len(rank)
    return sorted(rows, key=lambda row: (rank[row["block"]], ARMS.index(row["arm"])))

"""The parts of the team kit that the sandbox harness uses.

A cleaned copy of the parts of ``src/corsa.py`` of the kit of 20 November 2026
(SHA-256 ``ac76cf94d7291fc52aa5fcbdd5128c7ecd3d5e562e3ac0ee2728caefc088a8ff``),
the kit that also ran the earlier collections of the web-research team
(``experiments/e051-web-research-team/earlier/run.py`` is the cleaned copy of the
whole file): the model label and limits, the fingerprints and seeds of the
calls, the canonical form of the messages, the recording tape, the
chat-completions client with its wire log, the rows of the workflow events and
the classification of errors, and the tool-limit text of the kit's
``src/strumenti.py`` (SHA-256 ``6cb09161…``, published as
:mod:`workloads.web_tools`). Logic and recorded values are those of the kit.
"""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime
from typing import Any

MODEL = "qwen3.6-35b-a3b-q4"
"""Model label requested from the server and written in the records."""
MAX_TOKENS = 4096
TOOL_LIMIT_MEMBER_TURN = 10
TOOL_LIMIT_SOLO = 25
TERMINATION_PREFIX = "Workflow terminated due to reaching maximum"
LIMIT_TEXT = "Tool call limit for this turn reached."
"""Answer of a tool call over the limit of a turn."""
MANAGER = "MagenticManager"
API_KEY_VARIABLE = "SANDBOX_API_KEY"
"""Environment variable with the key of the model endpoint; a local server needs none."""


def now() -> str:
    """Return the local time in ISO 8601, to the second."""
    return datetime.now().astimezone().isoformat(timespec="seconds")


def sha_json(obj: object) -> str:
    """Return the SHA-256 of the canonical JSON form of ``obj``."""
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def seed_for(index: object, arm: str, rep: int, branch: str, cont: int, ordinal: int) -> int:
    """Return the seed of a live call: the first 8 hex digits of a SHA-256 as an integer."""
    key = f"{index}|{arm}|{rep}|{branch}|{cont}|{ordinal}".encode()
    return int(hashlib.sha256(key).hexdigest()[:8], 16)


def canon_content(content: object) -> dict[str, Any]:
    """Return the canonical form of one content item of a message."""
    out: dict[str, Any] = {"type": str(getattr(content, "type", type(content).__name__))}
    for key in ("text", "name", "call_id", "arguments", "result", "exception"):
        value = getattr(content, key, None)
        if value is not None:
            out[key] = (
                value
                if isinstance(value, str | int | float | bool)
                else json.dumps(value, sort_keys=True, default=str, ensure_ascii=False)
            )
    return out


def canon_messages(messages: Any) -> list[dict[str, Any]]:  # noqa: ANN401
    """Return the canonical form of a list of messages (role, author, contents)."""
    return [
        {
            "role": str(getattr(m, "role", "")),
            "author": getattr(m, "author_name", None),
            "contents": [canon_content(c) for c in (getattr(m, "contents", None) or [])],
        }
        for m in messages or []
    ]


def usage_of(response: object) -> dict[str, Any]:
    """Return the numeric token-usage fields of a response."""
    usage = getattr(response, "usage_details", None)
    if usage is None:
        return {}
    items = usage.items() if isinstance(usage, dict) else vars(usage).items()
    return {k: v for k, v in items if isinstance(v, int | float)}


def tool_calls_in(response: object) -> list[dict[str, Any]]:
    """Return the function calls (name, arguments) contained in a response."""
    return [
        {"name": getattr(c, "name", None), "arguments": getattr(c, "arguments", None)}
        for m in getattr(response, "messages", None) or []
        for c in getattr(m, "contents", None) or []
        if str(getattr(c, "type", "")) == "function_call"
    ]


class Tape:
    """Shared state of the recording and replay middleware of one run."""

    def __init__(
        self,
        seed_key: tuple[Any, ...],
        recorded: dict[str, Any] | None = None,
        live_from: int | None = None,
        notice: str | None = None,
    ) -> None:
        """Prepare an empty tape.

        Args:
            seed_key: ``(index, arm, rep, branch, cont)`` of the seeds.
            recorded: A recorded run to replay, with ``calls`` and ``tools``.
            live_from: First call served live; earlier calls are replayed.
            notice: Text appended to coordinator calls from ``live_from`` on.
        """
        self.seed_key = seed_key
        self.recorded_calls = (recorded or {}).get("calls", [])
        self.recorded_tools = (recorded or {}).get("tools", [])
        self.live_from = live_from if live_from is not None else 0
        self.notice = notice
        self.calls: list[dict[str, Any]] = []
        self.tools: list[dict[str, Any]] = []
        self.wire: list[dict[str, Any]] = []
        self.last_served = "live"
        self.turn_tool_count: dict[str, int] = {}
        self.used_recorded: set[int] = set()

    def replaying(self, i: int) -> bool:
        """Return whether call ``i`` is served from the recorded run."""
        return i < self.live_from and i < len(self.recorded_calls)


def client(base_url: str, tape: Tape) -> Any:  # noqa: ANN401 - agent_framework client
    """Return the chat-completions client of a run, with the wire log on ``tape``.

    Args:
        base_url: The OpenAI-compatible endpoint of the model.
        tape: The tape whose ``wire`` list receives one row per request and response.

    Returns:
        An ``OpenAIChatCompletionClient`` for :data:`MODEL`, read at call time.
    """
    import httpx2 as httpx
    from agent_framework.openai import OpenAIChatCompletionClient
    from openai import AsyncOpenAI

    async def on_request(request: Any) -> None:  # noqa: ANN401
        try:
            body = json.loads(request.content.decode() or "{}")
        except Exception:
            body = {}
        fields = (
            "seed",
            "max_tokens",
            "max_completion_tokens",
            "temperature",
            "top_p",
            "stream",
            "model",
        )
        tape.wire.append(
            {
                "dir": "req",
                "path": request.url.path,
                "keys": sorted(body.keys()),
                **{k: body.get(k) for k in fields},
                "n_messages": len(body.get("messages") or []),
                "tools": [t.get("function", {}).get("name") for t in body.get("tools") or []],
            }
        )

    async def on_response(response: Any) -> None:  # noqa: ANN401
        await response.aread()
        try:
            data = json.loads(response.content.decode())
        except Exception:
            data = {}
        error = data.get("error") if isinstance(data, dict) else None
        tape.wire.append(
            {
                "dir": "resp",
                "status": response.status_code,
                "usage": data.get("usage") if isinstance(data, dict) else None,
                "error": str(error)[:500] if error else None,
            }
        )

    openai_client = AsyncOpenAI(
        api_key=os.environ.get(API_KEY_VARIABLE, "none"),
        base_url=base_url,
        max_retries=0,
        http_client=httpx.AsyncClient(
            timeout=httpx.Timeout(1800.0, connect=30.0),
            event_hooks={"request": [on_request], "response": [on_response]},
        ),
    )
    return OpenAIChatCompletionClient(MODEL, async_client=openai_client)


def event_rows(result: Any) -> list[dict[str, Any]]:  # noqa: ANN401 - workflow result
    """Return one row per event of a finished Magentic workflow."""
    from agent_framework import Message

    rows: list[dict[str, Any]] = []
    try:
        for event in result:
            kind = str(getattr(event, "type", ""))
            data = getattr(event, "data", None)
            row: dict[str, Any] = {
                "type": kind,
                "executor": getattr(event, "executor_id", None),
                "data_type": type(data).__name__,
            }
            if kind == "magentic_orchestrator":
                row["event_type"] = data.event_type.name
                content = data.content
                row["content"] = (
                    content.text
                    if isinstance(content, Message)
                    else (content.to_dict() if hasattr(content, "to_dict") else str(content))
                )
            elif kind in ("output", "intermediate"):
                row["text"] = str(data)[:50000] if data is not None else None
            rows.append(row)
    except Exception as exc:
        rows.append({"type": "event-iteration-error", "error": repr(exc)[:500]})
    return rows


def classify_error(exc: BaseException) -> str:
    """Return the class of an exception of a run, as written in the records."""
    text = repr(exc).lower()
    if "context" in text and ("exceed" in text or "size" in text or "too long" in text):
        return "context_exceeded"
    if "parse" in text and "tool" in text:
        return "tool_call_unparsable"
    if any(
        w in text
        for w in ("connect", "timeout", "remoteprotocol", "502", "503", "504", "connection")
    ):
        return "technical"
    return "other"

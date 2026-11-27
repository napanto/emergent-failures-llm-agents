"""Telemetry of a team run: the run as an ordered list of events, from the record alone.

A cleaned copy of the event extraction of the telemetry module of the
collection runner. Nothing here uses the reference answer or knows which page
is a gold page: everything comes from the recorded messages, tool calls and
tool results. The runner uses the events to build the evidence board that a
branch can deliver to the coordinator (:mod:`harness.board`).
"""

from __future__ import annotations

import json
from typing import Any

from agent_framework_orchestrations._magentic import _extract_json

from harness import transcript

LIMIT_TEXT = "Tool call limit for this turn reached."
SKIPPED_SERVED = ("error", "replay-error", "rifatta", "replay-rifatta")
"""Served states of calls that never reached the library (failures, first attempts at the cap)."""


def events(record: dict[str, Any]) -> list[dict[str, Any]]:
    """Return the run as an ordered list of events ``{i, call, kind, author, text, ...}``.

    Kinds: ``question``, ``fact_sheet`` (with ``guesses`` and ``verified``),
    ``plan``, ``progress`` (reason, instruction, satisfied, ...),
    ``progress_unreadable``, ``request`` (the argument of a tool written by a
    member), ``page`` (a page part returned: ``doc``, ``part``, ``via``
    ``search`` or ``read``, ``rank``), ``code_output``, ``limit``, ``empty``,
    ``report`` (the last message of a member turn) and ``final``.

    Args:
        record: A run record, or the part of it recorded so far.

    Returns:
        The events, numbered by ``i``.
    """
    out: list[dict[str, Any]] = [
        {"kind": "question", "author": "user", "text": record["question"], "call": -1}
    ]
    tools_by_call: dict[int, list[dict[str, Any]]] = {}
    for tool in record.get("tools", []):
        tools_by_call.setdefault(tool["after_call"], []).append(tool)
    turn, current = 0, None
    calls = [c for c in record["calls"] if c.get("served") not in SKIPPED_SERVED]
    for j, call in enumerate(calls):
        text = call.get("text") or ""
        if call["agent"] == transcript.MANAGER:
            current = None
            kind = transcript.manager_kind(call)
            if kind in ("facts", "facts_update"):
                verified, guesses = transcript.fact_sections(text)
                out.append(
                    {
                        "kind": "fact_sheet",
                        "author": "coordinator",
                        "text": text,
                        "verified": verified,
                        "guesses": guesses,
                        "call": call["i"],
                        "rewritten": kind == "facts_update",
                    }
                )
            elif kind in ("plan", "plan_update"):
                out.append(
                    {"kind": "plan", "author": "coordinator", "text": text, "call": call["i"]}
                )
            elif kind == "ledger":
                try:
                    ledger = _extract_json(text)
                    out.append(
                        {
                            "kind": "progress",
                            "author": "coordinator",
                            "call": call["i"],
                            "text": str(ledger["is_request_satisfied"].get("reason", ""))
                            + "\n"
                            + str(ledger["instruction_or_question"].get("answer", "")),
                            "reason": str(ledger["is_request_satisfied"].get("reason", "")),
                            "satisfied": bool(ledger["is_request_satisfied"]["answer"]),
                            "in_loop": bool(ledger["is_in_loop"]["answer"]),
                            "progress": bool(ledger["is_progress_being_made"]["answer"]),
                            "next": ledger["next_speaker"]["answer"],
                            "instruction": str(ledger["instruction_or_question"]["answer"]),
                            "input_tokens": (call.get("usage") or {}).get("input_token_count"),
                        }
                    )
                except Exception:  # an unreadable ledger is an event of its own
                    out.append(
                        {
                            "kind": "progress_unreadable",
                            "author": "coordinator",
                            "text": text,
                            "call": call["i"],
                        }
                    )
            elif kind == "final":
                out.append(
                    {
                        "kind": "final",
                        "author": "coordinator",
                        "text": text,
                        "call": call["i"],
                        "input_tokens": (call.get("usage") or {}).get("input_token_count"),
                    }
                )
        elif call["agent"] in transcript.MEMBERS:
            if current != call["agent"]:
                turn += 1
                current = call["agent"]
            for tool in tools_by_call.get(call["i"], []):
                arguments = tool.get("arguments") or {}
                argument = (
                    arguments.get("query")
                    or arguments.get("code")
                    or (
                        f"{arguments.get('doc_id')} {arguments.get('part')}"
                        if tool["name"] == "read_document"
                        else json.dumps(arguments)
                    )
                )
                out.append(
                    {
                        "kind": "request",
                        "author": call["agent"],
                        "tool": tool["name"],
                        "text": str(argument),
                        "call": call["i"],
                        "turn": turn,
                        "k": tool["k"],
                    }
                )
                result = str(tool.get("result", ""))
                if result.strip() == LIMIT_TEXT:
                    out.append(
                        {
                            "kind": "limit",
                            "author": "tool",
                            "text": "",
                            "call": call["i"],
                            "turn": turn,
                            "tool": tool["name"],
                        }
                    )
                elif tool["name"] == "run_python":
                    out.append(
                        {
                            "kind": "code_output",
                            "author": "tool",
                            "text": result,
                            "call": call["i"],
                            "turn": turn,
                        }
                    )
                else:
                    parts = transcript.parts_returned(result)
                    if not parts:
                        out.append(
                            {
                                "kind": "empty",
                                "author": "tool",
                                "text": result,
                                "call": call["i"],
                                "turn": turn,
                                "tool": tool["name"],
                            }
                        )
                    for rank, (doc, part, part_text) in enumerate(parts, start=1):
                        out.append(
                            {
                                "kind": "page",
                                "author": "tool",
                                "text": part_text,
                                "doc": doc,
                                "part": part,
                                "rank": rank,
                                "via": "search" if tool["name"] == "search_documents" else "read",
                                "call": call["i"],
                                "turn": turn,
                                "k": tool["k"],
                            }
                        )
            following = calls[j + 1] if j + 1 < len(calls) else None
            if following is None or following["agent"] != call["agent"]:
                # The last message of the turn: the report that the coordinator receives.
                out.append(
                    {
                        "kind": "report",
                        "author": call["agent"],
                        "text": text,
                        "call": call["i"],
                        "turn": turn,
                        "raw": text.lstrip().startswith("<tool_call>") or (not text.strip()),
                    }
                )
    for n, event in enumerate(out):
        event["i"] = n
    return out

"""One run of one arm on one SealQA question with gpt-6.1-terra, through the local adapter (E051).

A cleaned copy of the runner of the gpt-6.1-terra collection, which is the
runner of the main collection (``../run.py``) adapted to the OpenAI API. The
logic is that of the collection, with identifiers, comments and messages in
English and paths and addresses given as arguments; the values written into a
run record keep the names of the records (see the README).

Arms: ``team`` (``squadra``: the Magentic team, 10 rounds, 3 stalls, 2
resets), ``single_agent`` (``solo``: one agent with the three tools),
``closed_book`` (``chiuso``: the model with no tools, one call). Branches,
continuations, deliveries, the extra turn and the threshold probe of the main
runner are not part of this collection and are removed.

As in the main runner, in every arm and for every agent: the prompts of
``prompts/agents.json`` with the two added sentences and the tool-limit
message; the iteration cap of the library raised; the final answer asked at
the round or reset limit; the JSON schema of the progress ledger and one new
attempt of the library per ledger; the tool guard ``3 * (P + R_sum + m) > 2C``
with a reserve per tool; every live call's output cap
``min(max_tokens, 2C//3 - prompt)``, and a prompt above ``2C//3 - m`` ends the
run with a full context (``error_class`` ``contesto``); a call that stops at
its output cap is made once more; the tools and their texts (``search.py``).

What changes:

- the model is gpt-6.1-terra through the OpenAI Responses API (the
  ``OpenAIChatClient`` of the library; tool calling for this model requires
  the Responses API), sent to the local adapter (``adapter.py``), which alone
  holds the key, adds the reasoning effort, ``store`` false, the service tier
  and the cache options, and records every attempt in its ledger;
  ``max_tokens`` is 16,384, reasoning included;
- no seed, no sampling field, no ``/props``, no server restart: the model takes
  no seed and no temperature, so a run cannot be repeated call for call;
- the prompt is counted locally with the ``o200k_base`` tokenizer of tiktoken
  over the text of the request body (instructions and messages, function calls
  and outputs, tool definitions, the text format), plus ceil(length / 4) for
  each encrypted reasoning item and 4 tokens per input item. After every call
  the count and the ``input_tokens`` of the provider are both recorded; a
  difference is not a fault, because the tokenizer of the model is not public;
- a cap per run, the same in both systems: at most 200 model calls or 3,600 s
  of wall clock, the waits on HTTP 429 included; at the cap no further call is
  sent and the run ends with ``error_class`` ``tetto_corsa`` and no answer;
- a team run that reaches the round or reset limit without a final answer
  ends with ``error_class`` ``limite_senza_risposta``, never made again;
- a call refused by the adapter (its cap, a stop) ends the run with
  ``error_class`` ``adattatore``: not a result, made again after the stop.

Output: one gzip JSON record, written to ``<out>.part`` and renamed. Exit 0 on
status ``ok``, 3 otherwise. ``--dry-run`` prints the configuration of the run
without contacting the adapter.
"""

from __future__ import annotations

import argparse
import asyncio
import gzip
import hashlib
import json
import math
import os
import re
import sys
import time
import traceback
from collections.abc import Awaitable, Callable, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
EXPERIMENT = HERE.parent
sys.path.insert(0, str(HERE))

import search  # noqa: E402

MEMBERS = ("ResearcherAgent", "CoderAgent")
MANAGER = "MagenticManager"
TOOL_NAMES = ("search_documents", "read_document", "run_python")
TERMINATION_PREFIX = "Workflow terminated due to reaching maximum"
LIMIT_TEXT = "Tool call limit for this turn reached."
ARMS = {"team": "squadra", "single_agent": "solo", "closed_book": "chiuso"}

LEDGER_ASK = "Please output an answer in pure JSON format"
_BOOL_ITEM = {
    "type": "object",
    "properties": {"reason": {"type": "string"}, "answer": {"type": "boolean"}},
    "required": ["reason", "answer"],
    "additionalProperties": False,
}
_STR_ITEM = {
    "type": "object",
    "properties": {"reason": {"type": "string"}, "answer": {"type": "string"}},
    "required": ["reason", "answer"],
    "additionalProperties": False,
}
LEDGER_SCHEMA = {
    "type": "object",
    "properties": {
        "is_request_satisfied": _BOOL_ITEM,
        "is_in_loop": _BOOL_ITEM,
        "is_progress_being_made": _BOOL_ITEM,
        "next_speaker": _STR_ITEM,
        "instruction_or_question": _STR_ITEM,
    },
    "required": [
        "is_request_satisfied",
        "is_in_loop",
        "is_progress_being_made",
        "next_speaker",
        "instruction_or_question",
    ],
    "additionalProperties": False,
}
LEDGER_TEXT_FORMAT = {
    "type": "json_schema",
    "name": "progress_ledger",
    "strict": True,
    "schema": LEDGER_SCHEMA,
}
F5_ANCHOR = "SUCCESSFULLY and FULLY addressed)"
F5_TEXT = (
    " A reasoned negative answer, stating that the requested information cannot be found in the "
    "available sources and why, also fully addresses the request."
)
F6_TEXT = (
    " It has no network or internet access and works only on the information already in the "
    "messages."
)
F7_TEXT = (
    "You have reached the limit of tool calls for this turn. Do not call any tool now: report "
    "what you have found so far, with its sources."
)
PART_HEADER = re.compile(r"\[(D\d{2,3}), part (\d+) of (\d+)\] [^\n]*")

# Configuration, set by configure() from the files given as arguments.
PROMPTS: dict[str, Any] = {}
PROMPTS_SHA = ""
CORR: dict[str, Any] = {}
CORR_SHA = ""
GUARD_SHA = ""
MODEL = ""
MAX_TOKENS = 0
RUN_MAX_CALLS = 0
RUN_MAX_SECONDS = 0
LEDGER_SCHEMA_ON = False
LEDGER_ATTEMPTS = 0
RETRY_AT_CAP = 0
GUARD_C = 0
GUARD_R: dict[str, int] = {}
GUARD_MIN = 0
GUARD_O_RES = 0
GUARD_SPACE = 0
GUARD_PROMPT_MAX = 0
LIB_MAX_ITER = 0
TOKENIZER: dict[str, Any] = {}
TOKENIZER_CACHE: Path | None = None


def _positive_int(value: object) -> bool:
    return type(value) is int and value > 0


def configure(
    corrections_path: Path, guard_path: Path, prompts_path: Path, tokenizer_cache: Path | None
) -> None:
    """Read and check the corrections, the guard and the prompts.

    Raises:
        SystemExit: If a value is missing or inconsistent (no default value).
    """
    global PROMPTS, PROMPTS_SHA, CORR, CORR_SHA, GUARD_SHA, MODEL, MAX_TOKENS
    global RUN_MAX_CALLS, RUN_MAX_SECONDS, LEDGER_SCHEMA_ON, LEDGER_ATTEMPTS, RETRY_AT_CAP
    global GUARD_C, GUARD_R, GUARD_MIN, GUARD_O_RES, GUARD_SPACE, GUARD_PROMPT_MAX
    global LIB_MAX_ITER, TOKENIZER, TOKENIZER_CACHE
    PROMPTS = json.loads(prompts_path.read_text(encoding="utf-8"))
    PROMPTS_SHA = hashlib.sha256(prompts_path.read_bytes()).hexdigest()
    CORR = json.loads(corrections_path.read_text(encoding="utf-8"))
    CORR_SHA = hashlib.sha256(corrections_path.read_bytes()).hexdigest()
    MODEL = CORR.get("model", "")
    if MODEL != "gpt-6.1-terra":
        raise SystemExit(f"FAULT: {corrections_path}: model {MODEL!r}, expected gpt-6.1-terra")
    if not _positive_int(CORR.get("max_tokens")):
        raise SystemExit(f"FAULT: {corrections_path}: max_tokens missing (no default value)")
    MAX_TOKENS = CORR["max_tokens"]
    RUN_MAX_CALLS, RUN_MAX_SECONDS = CORR.get("run_max_calls", 0), CORR.get("run_max_seconds", 0)
    if not (_positive_int(RUN_MAX_CALLS) and _positive_int(RUN_MAX_SECONDS)):
        raise SystemExit(f"FAULT: {corrections_path}: run_max_calls and run_max_seconds required")
    LEDGER_SCHEMA_ON = CORR.get("ledger_schema") is True
    LEDGER_ATTEMPTS = CORR.get("ledger_attempts", 0)
    RETRY_AT_CAP = CORR.get("retry_at_output_cap", 0)
    if (
        not LEDGER_SCHEMA_ON
        or LEDGER_ATTEMPTS != 2
        or RETRY_AT_CAP != 1
        or CORR.get("tool_call_limit_message") is not True
    ):
        raise SystemExit(
            f"FAULT: {corrections_path}: ledger_schema true, ledger_attempts 2, "
            "retry_at_output_cap 1 and tool_call_limit_message true required"
        )
    guard = json.loads(guard_path.read_text(encoding="utf-8"))
    GUARD_SHA = hashlib.sha256(guard_path.read_bytes()).hexdigest()
    reserves = guard.get("tool_reserve_tokens")
    if not (
        _positive_int(guard.get("context_tokens"))
        and isinstance(reserves, dict)
        and sorted(reserves) == sorted(TOOL_NAMES)
        and all(_positive_int(v) for v in reserves.values())
        and _positive_int(guard.get("minimum_output_tokens"))
        and guard.get("tool_output_reserve_tokens") == guard.get("minimum_output_tokens")
    ):
        raise SystemExit(
            f"FAULT: {guard_path}: context_tokens, tool_reserve_tokens, minimum_output_tokens and "
            "tool_output_reserve_tokens required"
        )
    GUARD_C = guard["context_tokens"]
    GUARD_R = {k: reserves[k] for k in TOOL_NAMES}
    GUARD_MIN = guard["minimum_output_tokens"]
    GUARD_O_RES = guard["tool_output_reserve_tokens"]
    GUARD_SPACE = (2 * GUARD_C) // 3
    GUARD_PROMPT_MAX = GUARD_SPACE - GUARD_MIN
    if guard.get("prompt_max") != GUARD_PROMPT_MAX or not GUARD_MIN <= MAX_TOKENS:
        raise SystemExit(
            f"FAULT: {guard_path}: prompt_max differs from 2C//3 - minimum_output_tokens = "
            f"{GUARD_PROMPT_MAX}"
        )
    LIB_MAX_ITER = guard.get("library_max_iterations", 0)
    if not (type(LIB_MAX_ITER) is int and LIB_MAX_ITER >= 1):
        raise SystemExit(f"FAULT: {guard_path}: library_max_iterations required")
    TOKENIZER = guard.get("local_tokenizer") or {}
    if TOKENIZER.get("name") != "o200k_base" or not TOKENIZER.get("file_sha256"):
        raise SystemExit(
            f"FAULT: {guard_path}: local_tokenizer o200k_base with file_sha256 required"
        )
    TOKENIZER_CACHE = tokenizer_cache


_ENCODER: list[Any] = []


def encoder() -> Any:  # noqa: ANN401 - a tiktoken encoding
    """Return o200k_base from the pinned tokenizer cache file (no download at run time).

    Raises:
        SystemExit: If the cache file is missing or differs from the guard.
    """
    if not _ENCODER:
        files = sorted(TOKENIZER_CACHE.glob("*")) if TOKENIZER_CACHE else []
        if (
            not files
            or hashlib.sha256(files[0].read_bytes()).hexdigest() != TOKENIZER["file_sha256"]
        ):
            raise SystemExit(
                "FAULT: tokenizer cache missing or different from guard.json local_tokenizer"
            )
        os.environ["TIKTOKEN_CACHE_DIR"] = str(TOKENIZER_CACHE)
        import tiktoken

        _ENCODER.append(tiktoken.get_encoding("o200k_base"))
    return _ENCODER[0]


def ntok(text: str) -> int:
    """Return the number of o200k_base tokens of a text."""
    return len(encoder().encode(text, disallowed_special=())) if text else 0


def local_count(body: dict[str, Any]) -> int:
    """Return the local count of the tokens of a Responses request body (module docstring)."""
    n = 0
    if isinstance(body.get("instructions"), str):
        n += ntok(body["instructions"]) + 4
    items = body.get("input")
    if isinstance(items, str):
        items = [{"type": "message", "role": "user", "content": items}]
    for item in items or []:
        n += 4
        if not isinstance(item, dict):
            n += ntok(json.dumps(item, ensure_ascii=False, default=str))
            continue
        kind = item.get("type", "message")
        if kind == "reasoning":
            encrypted = item.get("encrypted_content") or ""
            n += math.ceil(len(encrypted) / 4) + sum(
                ntok(s.get("text", "")) for s in item.get("summary") or [] if isinstance(s, dict)
            )
        elif kind == "function_call":
            n += ntok(str(item.get("name", ""))) + ntok(str(item.get("arguments", "")))
        elif kind == "function_call_output":
            output = item.get("output")
            n += ntok(
                output
                if isinstance(output, str)
                else json.dumps(output, ensure_ascii=False, default=str)
            )
        else:
            content = item.get("content")
            if isinstance(content, str):
                n += ntok(content)
            else:
                for part in content or []:
                    if isinstance(part, dict):
                        n += ntok(str(part.get("text") or part.get("refusal") or ""))
    for tool in body.get("tools") or []:
        n += ntok(json.dumps(tool, ensure_ascii=False, sort_keys=True))
    text_format = (body.get("text") or {}).get("format")
    if text_format:
        n += ntok(json.dumps(text_format, ensure_ascii=False, sort_keys=True))
    return n


def now() -> str:
    """Return the local time in ISO format, to the second."""
    return datetime.now().astimezone().isoformat(timespec="seconds")


def sha_json(obj: object) -> str:
    """Return the sha256 of the canonical JSON of an object."""
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def canon_content(content: object) -> dict[str, Any]:
    """Return the canonical form of one content item of a message."""
    out = {"type": str(getattr(content, "type", type(content).__name__))}
    for key in ("text", "name", "call_id", "arguments", "result", "exception"):
        value = getattr(content, key, None)
        if value is not None:
            out[key] = (
                value
                if isinstance(value, str | int | float | bool)
                else json.dumps(value, sort_keys=True, default=str, ensure_ascii=False)
            )
    return out


def canon_messages(messages: object) -> list[dict[str, Any]]:
    """Return the canonical form of the messages of a call (role, author, contents)."""
    return [
        {
            "role": str(getattr(m, "role", "")),
            "author": getattr(m, "author_name", None),
            "contents": [canon_content(c) for c in (getattr(m, "contents", None) or [])],
        }
        for m in messages or []
    ]


def usage_of(response: object) -> dict[str, Any]:
    """Return the numeric usage fields of a response of the library."""
    usage = getattr(response, "usage_details", None)
    if usage is None:
        return {}
    items = usage.items() if isinstance(usage, dict) else vars(usage).items()
    return {k: v for k, v in items if isinstance(v, int | float)}


def tool_calls_in(response: object) -> list[dict[str, Any]]:
    """Return the tool calls (name, arguments) that a response asks for."""
    return [
        {"name": getattr(c, "name", None), "arguments": getattr(c, "arguments", None)}
        for m in getattr(response, "messages", None) or []
        for c in getattr(m, "contents", None) or []
        if str(getattr(c, "type", "")) == "function_call"
    ]


def last_user_text(call: dict[str, Any]) -> str:
    """Return the text of the last user message of a recorded call."""
    for message in reversed(call.get("messages") or []):
        if message["role"] == "user":
            return " ".join(c.get("text", "") for c in message["contents"] if c.get("text"))
    return ""


class ContextGuardStop(BaseException):
    """A prompt above the bound, the run cap or a stop of the adapter: nothing more is sent.

    A BaseException, so that no handler of the library retries.
    """


class RunCapStop(BaseException):
    """The cap per run: nothing more is sent."""


class LimitNoAnswerError(RuntimeError):
    """The round or reset limit reached without a final answer."""


class Tape:
    """Shared state of the recording middleware for one run."""

    def __init__(self, trial: str, question: str) -> None:
        self.trial, self.question = trial, question
        self.calls: list[dict[str, Any]] = []
        self.tools: list[dict[str, Any]] = []
        self.wire: list[dict[str, Any]] = []
        self.msgs_by_i: dict[int, list[dict[str, Any]]] = {}
        self.turn_tool_count: dict[str, int] = {}
        self.guard_closed: dict[str, int] = {}
        self.guard_log: list[dict[str, Any]] = []
        self.guard_faults: list[dict[str, Any]] = []
        self.context_guard: dict[str, Any] | None = None
        self.counts: list[dict[str, Any]] = []
        self.current: dict[str, Any] | None = None
        self.caps: dict[Any, dict[str, Any]] = {}
        self.library_cap: list[dict[str, Any]] = []
        self.t0 = time.monotonic()
        self.wait_429 = 0.0  # seconds the adapter waited on HTTP 429 for this run
        self.n_429 = 0
        self.run_cap: dict[str, Any] | None = None
        self.adapter_stop: dict[str, Any] | None = None
        self.sent = 0  # requests sent to the adapter (attempts)
        self.resp_info: dict[int, dict[str, Any]] = {}  # call -> what the response declared

    def run_seconds(self) -> float:
        """Return the wall clock since the start of the run, 429 waits included."""
        return time.monotonic() - self.t0


def guard_decision(tape: Tape, who: str, after_call: int, name: str) -> bool | None:
    """Apply the tool guard to one tool call: True refused, False admitted, None a fault."""
    call = tape.calls[after_call] if 0 <= after_call < len(tape.calls) else None
    usage = (call or {}).get("usage") or {}
    pt, ct = usage.get("input_token_count"), usage.get("output_token_count")
    if (
        call is None
        or call.get("agent") != who
        or call.get("served") != "live"
        or type(pt) is not int
        or type(ct) is not int
    ):
        tape.guard_faults.append(
            {
                "agent": who,
                "after_call": after_call,
                "name": name,
                "usage": usage,
                "call_served": (call or {}).get("served"),
                "call_agent": (call or {}).get("agent"),
            }
        )
        return None
    if name not in GUARD_R:
        tape.guard_faults.append(
            {"agent": who, "after_call": after_call, "name": name, "kind": "strumento_sconosciuto"}
        )
        return None
    p_tokens = pt + ct
    admitted = [
        g
        for g in tape.guard_log
        if g["agent"] == who and g["after_call"] == after_call and not g["hit"]
    ]
    r_sum = sum(g["r"] for g in admitted) + GUARD_R[name]
    closed = who in tape.guard_closed
    hit = closed or 3 * (p_tokens + r_sum + GUARD_O_RES) > 2 * GUARD_C
    if hit:
        tape.guard_closed.setdefault(who, after_call)
    tape.guard_log.append(
        {
            "agent": who,
            "after_call": after_call,
            "name": name,
            "P": p_tokens,
            "n": 1 + len(admitted),
            "r": GUARD_R[name],
            "R": r_sum,
            "hit": hit,
            "turn_already_closed": closed,
        }
    )
    return hit


def classify_error(exc: BaseException) -> str:
    """Return the class of an error, as recorded."""
    if isinstance(exc, LimitNoAnswerError):
        return "limite_senza_risposta"
    s = repr(exc).lower()
    if "adapter_stopped" in s:
        return "adattatore"
    if "context" in s and ("exceed" in s or "size" in s or "too long" in s):
        return "context_exceeded"
    if "parse" in s and "tool" in s:
        return "tool_call_unparsable"
    if any(w in s for w in ("timeout", "timed out")):
        return "timeout"
    if any(w in s for w in ("connect", "remoteprotocol", "502", "503", "504", "500", "connection")):
        return "technical"
    return "other"


def make_middleware(tape: Tape, who: str) -> list[Any]:
    """Return the chat and tool middleware that record and guard the calls of one agent."""
    from agent_framework import ChatMiddleware, FunctionMiddleware, Message

    class ChatTape(ChatMiddleware):
        async def process(self, context: object, call_next: Callable[[], Awaitable[None]]) -> None:
            if (
                tape.context_guard is not None
                or tape.run_cap is not None
                or tape.adapter_stop is not None
            ):
                raise ContextGuardStop("the run has stopped")
            i = len(tape.calls)
            if who == MANAGER:
                tape.turn_tool_count = {}
                tape.guard_closed = {}
            msgs = canon_messages(context.messages)
            h = sha_json(msgs)
            # store false: no previous_response_id, the full input every time; no seed
            context.options = {**(context.options or {}), "max_tokens": MAX_TOKENS, "store": False}
            context.options.pop("seed", None)
            closing = who != MANAGER and who in tape.guard_closed
            if (
                who != MANAGER
                and not closing
                and str((context.options or {}).get("tool_choice")) == "none"
            ):
                tape.library_cap.append({"call": i, "agent": who})
            if closing:
                context.options = {**context.options, "tool_choice": "none"}
            appended: list[str] = []
            tape.msgs_by_i[i] = msgs
            if who != MANAGER and str((context.options or {}).get("tool_choice")) == "none":
                context.messages = [
                    *list(context.messages),
                    Message(role="user", contents=[F7_TEXT]),
                ]
                appended.append("f7")
            ledger = who == MANAGER and LEDGER_ASK in last_user_text({"messages": msgs})

            async def attempt(j: int, first: int | None) -> dict[str, Any]:
                if tape.sent >= RUN_MAX_CALLS or tape.run_seconds() >= RUN_MAX_SECONDS:
                    tape.run_cap = {
                        "at_call": j,
                        "agent": who,
                        "sent": tape.sent,
                        "seconds": round(tape.run_seconds(), 1),
                        "wait_429": round(tape.wait_429, 1),
                        "cause": "chiamate" if tape.sent >= RUN_MAX_CALLS else "secondi",
                    }
                    raise RunCapStop(f"per-run cap at call {j}: {tape.run_cap['cause']}")
                tape.current = {"call": j, "agent": who, "closing": closing, "ledger": ledger}
                t0 = time.time()
                try:
                    await call_next()
                except Exception as exc:
                    error_class = classify_error(exc)
                    tape.calls.append(
                        {
                            "i": j,
                            "agent": who,
                            "served": "error",
                            "risposta_dichiara": tape.resp_info.get(j),
                            "input_sha256": h,
                            "n_messages": len(msgs),
                            "messages": msgs,
                            "delivered": appended,
                            "guard_closed": closing,
                            "seconds": round(time.time() - t0, 2),
                            "error": repr(exc)[:2000],
                            "error_class": error_class,
                            **({"ritenta_di": first} if first is not None else {}),
                        }
                    )
                    if error_class == "adattatore":
                        tape.adapter_stop = {"call": j, "agent": who, "error": repr(exc)[:500]}
                        raise ContextGuardStop("adapter stop") from None
                    raise
                r = context.result
                cap = tape.caps.get(j, {})
                row = {
                    "i": j,
                    "agent": who,
                    "served": "live",
                    "input_sha256": h,
                    "n_messages": len(msgs),
                    "messages": msgs,
                    "delivered": appended,
                    "guard_closed": closing,
                    "seconds": round(time.time() - t0, 2),
                    "response": r.to_dict(),
                    "text": getattr(r, "text", None),
                    "usage": usage_of(r),
                    "tool_calls": tool_calls_in(r),
                    "finish_reason": str(getattr(r, "finish_reason", None)),
                    "prompt_counted": cap.get("counted"),
                    "tetto": cap.get("tetto"),
                    "spazio": cap.get("spazio"),
                    "tetto_richiesto": cap.get("richiesto"),
                    "schema_scheda": bool(cap.get("schema_scheda")),
                    "attesa_429": cap.get("attesa_429"),
                    "risposta_dichiara": tape.resp_info.get(j),
                    **({"ritenta_di": first} if first is not None else {}),
                }
                tape.calls.append(row)
                return row

            row = await attempt(i, None)
            if RETRY_AT_CAP and "length" in str(row.get("finish_reason")).lower():
                j = len(tape.calls)
                row["served"], row["rifatta_in"] = "rifatta", j
                tape.msgs_by_i[j] = msgs
                await attempt(j, i)

    class ToolTape(FunctionMiddleware):
        async def process(self, context: object, call_next: Callable[[], Awaitable[None]]) -> None:
            k = len(tape.tools)
            name = getattr(context.function, "name", "?")
            args = context.arguments
            if hasattr(args, "model_dump"):
                args = args.model_dump()
            args = json.loads(json.dumps(dict(args or {}), default=str))
            after_call = len(tape.calls) - 1
            tape.turn_tool_count[who] = tape.turn_tool_count.get(who, 0) + 1
            t0 = time.time()
            refused = guard_decision(tape, who, after_call, name)
            if refused is None:
                from agent_framework import MiddlewareFailure

                raise MiddlewareFailure(f"context guard: no usage for call {after_call}")
            if refused:
                text, served = LIMIT_TEXT, "limit"
                context.result = text
            else:
                await call_next()
                res = context.result
                text = (
                    "\n".join(
                        str(getattr(c, "text", None) or getattr(c, "result", None) or c)
                        for c in res
                    )
                    if isinstance(res, list)
                    else str(res)
                )
                served = "live"
            parts = [
                {"doc": m.group(1), "part": int(m.group(2)), "of": int(m.group(3))}
                for m in PART_HEADER.finditer(text)
            ]
            tape.tools.append(
                {
                    "k": k,
                    "agent": who,
                    "after_call": after_call,
                    "name": name,
                    "arguments": args,
                    "result": text,
                    "parts": parts,
                    "served": served,
                    "seconds": round(time.time() - t0, 3),
                    "turn_count": tape.turn_tool_count[who],
                }
            )

    return [ChatTape(), ToolTape()]


def build_tools(package: search.Package, question: int) -> tuple[Any, Any, Any]:
    """Return the three tools of the library, bound to the pages of one question."""
    from agent_framework import tool

    descriptions = search.web_tools.DESCRIPTIONS

    @tool(
        name="search_documents",
        description=descriptions["search_documents"],
        approval_mode="never_require",
    )
    def search_documents(query: str) -> str:
        return package.search(question, query)

    @tool(
        name="read_document",
        description=descriptions["read_document"],
        approval_mode="never_require",
    )
    def read_document(doc_id: str, part: int) -> str:
        return package.read(question, doc_id, part)

    @tool(name="run_python", description=descriptions["run_python"], approval_mode="never_require")
    def run_python(code: str) -> str:
        return package.run_python(code)

    return search_documents, read_document, run_python


def http_client(tape: Tape) -> object:
    """Return the HTTP client for the adapter.

    Every request passes ``on_request``: ledger schema, local count and guard,
    output cap, run headers; every response passes ``on_response``.
    """
    import httpx2 as httpx

    async def on_request(request: object) -> None:
        try:
            body = json.loads(request.content.decode() or "{}")
        except Exception:  # a body that is not JSON is recorded as empty
            body = {}
        cur = dict(tape.current or {})
        tape.current = None
        if request.url.path.endswith("/responses"):
            if cur.get("ledger") and LEDGER_SCHEMA_ON:
                body["text"] = {**(body.get("text") or {}), "format": LEDGER_TEXT_FORMAT}
            counted = local_count(body)
            tape.counts.append(
                {"call": cur.get("call"), "agent": cur.get("agent"), "counted": counted}
            )
            if counted > GUARD_PROMPT_MAX:
                tape.context_guard = {
                    "call": cur.get("call"),
                    "agent": cur.get("agent"),
                    "counted": counted,
                    "prompt_max": GUARD_PROMPT_MAX,
                    "spazio": GUARD_SPACE - counted,
                    "minimo": GUARD_MIN,
                    "tool_choice": str(body.get("tool_choice")),
                    "n_input": len(body.get("input") or []),
                }
                raise ContextGuardStop(
                    f"prompt of call {cur.get('call')} counted {counted} tokens, above "
                    f"{GUARD_PROMPT_MAX}"
                )
            asked = body.get("max_output_tokens")
            if type(asked) is not int or asked <= 0:
                raise ContextGuardStop(
                    f"request of call {cur.get('call')} without an integer output cap"
                )
            cap = min(asked, GUARD_SPACE - counted)
            body["max_output_tokens"] = cap
            for k in ("seed", "temperature", "top_p"):  # never sent
                body.pop(k, None)
            tape.caps[cur.get("call")] = {
                "tetto": cap,
                "spazio": GUARD_SPACE - counted,
                "richiesto": asked,
                "counted": counted,
                "schema_scheda": bool(cur.get("ledger")),
            }
            new = json.dumps(body).encode()
            request.headers["Content-Length"] = str(len(new))
            request.headers["X-Run-Trial"] = tape.trial
            request.headers["X-Run-Call"] = str(cur.get("call"))
            request.headers["X-Run-Agent"] = str(cur.get("agent"))
            request.stream = httpx.ByteStream(new)
            request._content = new
            tape.sent += 1
        tape.wire.append(
            {
                "dir": "req",
                "path": request.url.path,
                "keys": sorted(body.keys()),
                "call": cur.get("call"),
                "max_output_tokens": body.get("max_output_tokens"),
                "model": body.get("model"),
                "tool_choice": body.get("tool_choice"),
                "text_format": ((body.get("text") or {}).get("format") or {}).get("type"),
                "n_input": len(body.get("input") or []),
                "tools": [t.get("name") for t in body.get("tools") or []],
            }
        )

    async def on_response(response: object) -> None:
        await response.aread()
        try:
            data = json.loads(response.content.decode())
        except Exception:  # a response that is not JSON is recorded without usage
            data = {}
        wait_header = response.headers.get("x-adapter-wait-429")
        count_header = response.headers.get("x-adapter-429")
        waited = float(wait_header) if wait_header else 0.0
        n429 = int(count_header) if count_header and count_header.isdigit() else 0
        tape.wait_429 += waited
        tape.n_429 += n429
        call = response.headers.get("x-adapter-call")
        info: dict[str, Any] = {
            "http": response.status_code,
            "codici_ricevuti": response.headers.get("x-adapter-codes"),
            "tentativi": response.headers.get("x-adapter-attempts"),
            "risposte_429": n429,
            "attesa_429": waited,
        }
        if isinstance(data, dict):
            info.update(
                {
                    "modello": data.get("model"),
                    "tier": data.get("service_tier"),
                    "impronta_sistema": data.get("system_fingerprint"),
                    "stato": data.get("status"),
                    "incompleto": data.get("incomplete_details"),
                    "id_presente": bool(data.get("id")),
                }
            )
        if call is not None and call.lstrip("-").isdigit():
            tape.resp_info[int(call)] = info
            if int(call) in tape.caps:
                tape.caps[int(call)]["attesa_429"] = waited
        tape.wire.append(
            {
                "dir": "resp",
                "status": response.status_code,
                "usage": data.get("usage") if isinstance(data, dict) else None,
                "service_tier": data.get("service_tier") if isinstance(data, dict) else None,
                "model": data.get("model") if isinstance(data, dict) else None,
                "status_field": data.get("status") if isinstance(data, dict) else None,
                "attesa_429": waited,
                "error": (
                    str(data.get("error"))[:500]
                    if isinstance(data, dict) and data.get("error")
                    else None
                ),
            }
        )

    return httpx.AsyncClient(
        timeout=httpx.Timeout(float(RUN_MAX_SECONDS) + 1800.0, connect=30.0),
        event_hooks={"request": [on_request], "response": [on_response]},
    )


def client(base_url: str, tape: Tape) -> object:
    """Return the Responses client of the library for the local adapter.

    The adapter holds the key; the runner sends a placeholder that the adapter
    ignores.
    """
    from agent_framework.openai import OpenAIChatClient
    from openai import AsyncOpenAI

    openai_client = AsyncOpenAI(
        api_key="local-adapter", base_url=base_url, max_retries=0, http_client=http_client(tape)
    )
    chat_client = OpenAIChatClient(MODEL, async_client=openai_client)
    chat_client.function_invocation_configuration["max_iterations"] = LIB_MAX_ITER
    return chat_client


def event_rows(result: object) -> list[dict[str, Any]]:
    """Return the events of a workflow run of the library as plain rows."""
    from agent_framework import Message

    rows = []
    try:
        for ev in result:
            kind = str(getattr(ev, "type", ""))
            data = getattr(ev, "data", None)
            row: dict[str, Any] = {
                "type": kind,
                "executor": getattr(ev, "executor_id", None),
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
    except Exception as exc:  # an iteration error is recorded as an event
        rows.append({"type": "event-iteration-error", "error": repr(exc)[:500]})
    return rows


LIMIT: dict[str, Any] = {}


def final_at_limit_builder() -> type:
    """Return a MagenticBuilder whose orchestrator asks for the final answer at the limit."""
    import agent_framework_orchestrations._magentic as magentic
    from agent_framework.orchestrations import MagenticBuilder

    class FinalAtLimitOrchestrator(magentic.MagenticOrchestrator):
        async def _check_within_limits_or_complete(self, ctx: object) -> bool:
            if self._magentic_context is None:
                raise RuntimeError("Context not initialized")
            hit_round_limit = self._max_rounds is not None and self._round_index >= self._max_rounds
            hit_reset_limit = (
                self._manager.max_reset_count is not None
                and self._magentic_context.reset_count >= self._manager.max_reset_count
            )
            if not (hit_round_limit or hit_reset_limit):
                return True
            LIMIT.update(
                {
                    "limite": "round" if hit_round_limit else "ripartenze",
                    "risposta_al_limite": False,
                    "round_al_limite": self._round_index,
                    "ripartenze_al_limite": self._magentic_context.reset_count,
                }
            )
            await self._prepare_final_answer(ctx)
            LIMIT["risposta_al_limite"] = True
            return False

    class FinalAtLimitBuilder(MagenticBuilder):
        def _resolve_orchestrator(self, participants: object) -> object:
            orchestrator = super()._resolve_orchestrator(participants)
            if type(orchestrator) is not magentic.MagenticOrchestrator:
                raise RuntimeError(f"unexpected orchestrator class {type(orchestrator).__name__}")
            orchestrator.__class__ = FinalAtLimitOrchestrator
            if type(orchestrator._manager) is not magentic.StandardMagenticManager:
                raise RuntimeError(
                    f"unexpected manager class {type(orchestrator._manager).__name__}"
                )
            orchestrator._manager.progress_ledger_retry_count = LEDGER_ATTEMPTS
            return orchestrator

    return FinalAtLimitBuilder


def build_team(
    package: search.Package, question: int, base_url: str, tape: Tape, rounds: int
) -> object:
    """Return the workflow of the team (not yet run): three agents and the orchestration."""
    from agent_framework import Agent

    chat_client = client(base_url, tape)
    search_tool, read_tool, code_tool = build_tools(package, question)
    prompts = dict(PROMPTS["team"])
    if CORR.get("coder_offline_sentence"):
        prompts["coder_description"] = prompts["coder_description"] + F6_TEXT
    if CORR.get("request_satisfied_sentence"):
        import agent_framework_orchestrations._magentic as magentic

        if F5_TEXT not in magentic.ORCHESTRATOR_PROGRESS_LEDGER_PROMPT:
            if magentic.ORCHESTRATOR_PROGRESS_LEDGER_PROMPT.count(F5_ANCHOR) != 1:
                raise RuntimeError("the progress-ledger prompt of the package has changed")
            magentic.ORCHESTRATOR_PROGRESS_LEDGER_PROMPT = (
                magentic.ORCHESTRATOR_PROGRESS_LEDGER_PROMPT.replace(F5_ANCHOR, F5_ANCHOR + F5_TEXT)
            )
    researcher = Agent(
        name="ResearcherAgent",
        description=prompts["researcher_description"],
        instructions=prompts["researcher_instructions"],
        client=chat_client,
        tools=[search_tool, read_tool],
        middleware=make_middleware(tape, "ResearcherAgent"),
    )
    coder = Agent(
        name="CoderAgent",
        description=prompts["coder_description"],
        instructions=prompts["coder_instructions"],
        client=chat_client,
        tools=[code_tool],
        middleware=make_middleware(tape, "CoderAgent"),
    )
    manager = Agent(
        name=MANAGER,
        description=prompts["manager_description"],
        instructions=prompts["manager_instructions"],
        client=chat_client,
        middleware=make_middleware(tape, MANAGER),
    )
    LIMIT.clear()
    LIMIT.update(
        {
            "limite": "nessuno",
            "risposta_al_limite": False,
            "round_al_limite": None,
            "ripartenze_al_limite": None,
        }
    )
    return final_at_limit_builder()(
        participants=[researcher, coder],
        intermediate_output_from=[researcher, coder],
        manager_agent=manager,
        max_round_count=rounds,
        max_stall_count=3,
        max_reset_count=2,
    ).build()


async def run_team(
    question: str, package: search.Package, index: int, base_url: str, tape: Tape, rounds: int
) -> tuple[str | None, list[dict[str, Any]]]:
    """Run the team on one question; return the final answer and the events."""
    workflow = build_team(package, index, base_url, tape, rounds)
    result = await workflow.run(question)
    if LIMIT["limite"] != "nessuno" and not LIMIT["risposta_al_limite"]:
        raise LimitNoAnswerError(f"limit reached ({LIMIT['limite']}) without a final answer")
    outputs = result.get_outputs()
    return (str(outputs[-1]) if outputs else None), event_rows(result)


def build_single(
    package: search.Package, index: int, base_url: str, tape: Tape, tools: bool
) -> object:
    """Return the single agent (with the three tools) or the closed-book model (no tools)."""
    from agent_framework import Agent

    chat_client = client(base_url, tape)
    if tools:
        return Agent(
            name="Assistant",
            instructions=PROMPTS["single_agent"]["instructions"],
            client=chat_client,
            tools=list(build_tools(package, index)),
            middleware=make_middleware(tape, "Assistant"),
        )
    return Agent(
        name="Assistant",
        instructions=PROMPTS["closed_book"]["instructions"],
        client=chat_client,
        middleware=make_middleware(tape, "Assistant"),
    )


async def run_single(
    question: str, package: search.Package, index: int, base_url: str, tape: Tape, tools: bool
) -> tuple[str | None, list[dict[str, Any]]]:
    """Run the single agent or the closed-book model on one question."""
    agent = build_single(package, index, base_url, tape, tools)
    response = await agent.run(question)
    return getattr(response, "text", None), []


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the arguments of one run."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--arm", required=True, choices=sorted(ARMS))
    parser.add_argument("--question", type=int, required=True)
    parser.add_argument("--rep", type=int, default=1)
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--trial", required=True, help="run id, sent to the adapter for its ledger")
    parser.add_argument(
        "--package", type=Path, required=True, help="page package (build_package.py)"
    )
    parser.add_argument(
        "--base-url",
        default=os.environ.get("WEB_TEAM_BASE_URL", "http://127.0.0.1:8461/v1"),
        help="the local adapter",
    )
    parser.add_argument("--out", required=True)
    parser.add_argument("--corrections", type=Path, default=HERE / "corrections.json")
    parser.add_argument("--guard", type=Path, default=HERE / "guard.json")
    parser.add_argument("--prompts", type=Path, default=EXPERIMENT / "prompts" / "agents.json")
    parser.add_argument(
        "--tokenizer-cache",
        type=Path,
        default=Path(os.environ["TIKTOKEN_CACHE_DIR"])
        if os.environ.get("TIKTOKEN_CACHE_DIR")
        else None,
        help="folder with the o200k_base file of tiktoken (sha256 in guard.json)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="build and print the configuration of the run without contacting the adapter",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """Run one arm on one question and write its record."""
    a = parse_args(argv)
    configure(a.corrections, a.guard, a.prompts, a.tokenizer_cache)
    arm = ARMS[a.arm]
    out = Path(a.out)
    if arm == "chiuso" and a.rep not in (1, 91):
        raise SystemExit("closed book: rep 1 (collection) or 91 (pilot) only")
    package = search.Package(a.package)
    question = package.question(a.question)
    record: dict[str, Any] = {
        "started": now(),
        "arm": arm,
        "model": MODEL,
        "base_url": a.base_url,
        "argv": list(argv) if argv is not None else sys.argv[1:],
        "kit": "kit-api",
        "trial": a.trial,
        "corsa_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "prompts_sha256": PROMPTS_SHA,
        "ricerca_sha256": hashlib.sha256(Path(search.__file__).read_bytes()).hexdigest(),
        "host": os.uname().nodename,
        "correzioni": CORR,
        "correzioni_sha256": CORR_SHA,
        "max_tokens_run": MAX_TOKENS,
        "question_index": a.question,
        "question_key": a.question,
        "question": question,
        "rep": a.rep,
        "docs_sha256": package.docs_sha256(a.question),
        "campionamento": "none: the model accepts no seed and no temperature",
    }
    if a.dry_run:
        dry = {
            "record_header": {k: v for k, v in record.items() if k != "question"},
            "guard": {
                "context_tokens": GUARD_C,
                "tool_reserve_tokens": GUARD_R,
                "minimum_output_tokens": GUARD_MIN,
                "prompt_max": GUARD_PROMPT_MAX,
                "max_tokens": MAX_TOKENS,
                "run_max_calls": RUN_MAX_CALLS,
                "run_max_seconds": RUN_MAX_SECONDS,
            },
            "rounds": a.rounds,
        }
        print(json.dumps(dry, indent=1, ensure_ascii=False))
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    tape = Tape(a.trial, question)
    code = 0
    t0 = time.time()
    try:
        if arm == "squadra":
            record["rounds"] = a.rounds
            final, events = asyncio.run(
                run_team(question, package, a.question, a.base_url, tape, a.rounds)
            )
        else:
            final, events = asyncio.run(
                run_single(question, package, a.question, a.base_url, tape, tools=(arm != "chiuso"))
            )
        record.update(
            {
                "status": "ok",
                "final": final,
                "events": events,
                "terminated_by_limit": bool(final and final.startswith(TERMINATION_PREFIX)),
            }
        )
        swallowed = [
            c
            for c in tape.calls
            if c.get("served") == "error" and c.get("error_class") in ("technical", "timeout")
        ]
        if swallowed:
            record.update(
                {
                    "status": "error",
                    "error_class": swallowed[0]["error_class"],
                    "error": "failure inside the run: " + swallowed[0]["error"][:1000],
                }
            )
            code = 3
    except SystemExit:
        raise
    except BaseException as exc:  # the record keeps the error; the driver decides
        record.update(
            {
                "status": "error",
                "error_class": classify_error(exc),
                "error": repr(exc)[:3000],
                "traceback": traceback.format_exc()[-8000:],
            }
        )
        code = 3
    record["seconds"] = round(time.time() - t0, 1)
    if tape.adapter_stop is not None:
        record.update(
            {
                "status": "error",
                "error_class": "adattatore",
                "final": None,
                "error": "adapter refused a call: " + json.dumps(tape.adapter_stop)[:500],
            }
        )
        code = 3
    elif tape.run_cap is not None:
        record.update(
            {
                "status": "error",
                "error_class": "tetto_corsa",
                "final": None,
                "error": "per-run cap: " + json.dumps(tape.run_cap),
            }
        )
        code = 3
    elif tape.context_guard is not None:
        record.update(
            {
                "status": "error",
                "error_class": "contesto",
                "final": None,
                "error": "context guard: " + json.dumps(tape.context_guard)[:500],
            }
        )
        code = 3
    if tape.guard_faults:
        record.update(
            {
                "status": "error",
                "error_class": "guard_usage_missing",
                "final": None,
                "error": "tool guard without usage: " + json.dumps(tape.guard_faults)[:500],
            }
        )
        code = 3
    if record["status"] != "ok":
        record["final"] = None
    record["tetto_corsa"] = {
        "chiamate": RUN_MAX_CALLS,
        "secondi": RUN_MAX_SECONDS,
        "inviate": tape.sent,
        "secondi_corsa": round(tape.run_seconds(), 1),
        "attesa_429": round(tape.wait_429, 1),
        "risposte_429": tape.n_429,
        "raggiunto": tape.run_cap,
    }
    sent = [x["counted"] for x in tape.counts if x["counted"] <= GUARD_PROMPT_MAX]
    record["tool_guard"] = {
        "C": GUARD_C,
        "r_strumento": GUARD_R,
        "riserva_uscita": GUARD_O_RES,
        "minimo_tetto": GUARD_MIN,
        "tetto_massimo": MAX_TOKENS,
        "spazio_per_chiamata": GUARD_SPACE,
        "guardia_sha256": GUARD_SHA,
        "prompt_max": GUARD_PROMPT_MAX,
        "contesto": tape.context_guard,
        "conteggio": "local, o200k_base",
        "decisions": len(tape.guard_log),
        "refusals": sum(1 for g in tape.guard_log if g["hit"]),
        "faults": tape.guard_faults,
        "log": tape.guard_log,
        "conteggi": len(tape.counts),
        "conteggio_massimo_inviato": max(sent, default=None),
        "max_iterazioni_libreria": LIB_MAX_ITER,
        "limite_libreria": tape.library_cap,
    }
    ledger_calls = [
        c for c in tape.calls if c.get("agent") == MANAGER and LEDGER_ASK in last_user_text(c)
    ]
    record["tentativi"] = {
        "al_tetto_primi": sum(1 for c in tape.calls if c.get("served") == "rifatta"),
        "al_tetto_secondi": sum(
            1
            for c in tape.calls
            if c.get("served") == "live"
            and "ritenta_di" in c
            and "length" in str(c.get("finish_reason")).lower()
        ),
        "scheda_richieste": len(ledger_calls),
        "scheda_con_schema": sum(1 for c in ledger_calls if c.get("schema_scheda")),
    }
    calibration = [
        (c["prompt_counted"], (c.get("usage") or {}).get("input_token_count"))
        for c in tape.calls
        if c.get("served") in ("live", "rifatta") and c.get("prompt_counted")
    ]
    usage_sum = sum(u for _, u in calibration if u)
    counted_sum = sum(n for n, u in calibration if u)
    record["conteggio_locale"] = {
        "coppie": len(calibration),
        "rapporto_medio_uso_su_locale": (
            round(usage_sum / max(1, counted_sum), 4) if calibration else None
        ),
    }
    record["guardia_contesto"] = (
        tape.context_guard is not None and record.get("error_class") == "contesto"
    )
    record["limite_libreria"] = bool(tape.library_cap)
    if LIMIT:
        record.update(
            {
                k: LIMIT.get(k)
                for k in ("limite", "risposta_al_limite", "round_al_limite", "ripartenze_al_limite")
            }
        )
    live = [c for c in tape.calls if c.get("served") in ("live", "rifatta")]
    usage_keys = ("input_token_count", "output_token_count", "total_token_count",
                  "cache_read_input_token_count", "cache_creation_input_token_count",
                  "reasoning_output_token_count")  # fmt: skip
    error_keys = ("technical", "timeout", "adattatore", "context_exceeded", "other")
    record.update(
        {
            "calls": tape.calls,
            "tools": tape.tools,
            "wire": tape.wire,
            "finished": now(),
            "usage_total": {
                k: sum(c.get("usage", {}).get(k, 0) or 0 for c in live) for k in usage_keys
            },
            "call_errors": {
                k: sum(
                    1 for c in tape.calls if c["served"] == "error" and c.get("error_class") == k
                )
                for k in error_keys
            },
            "length_calls": sum(
                1 for c in tape.calls if "length" in str(c.get("finish_reason")).lower()
            ),
        }
    )
    part = out.with_name(out.name + ".part")
    with gzip.open(part, "wt") as handle:
        json.dump(record, handle, ensure_ascii=False, default=str)
    part.replace(out)
    summary = {
        "out": str(out),
        "status": record["status"],
        "error_class": record.get("error_class"),
        "seconds": record.get("seconds"),
        "calls": len(tape.calls),
        "tools": len(tape.tools),
    }
    print(json.dumps(summary))
    sys.exit(code)


if __name__ == "__main__":
    main()

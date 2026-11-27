"""One run of one arm on one SealQA question, against a llama.cpp server (E051).

A cleaned copy of the runner of the main collection: the logic is that of the
collection, with identifiers, comments and messages in English, paths and
addresses given as arguments and the configuration read from files given as
arguments (``config/guard.json``, ``config/corrections.json``,
``prompts/agents.json`` by default). The values that the runner writes into a
run record, and the arm and branch labels that enter the seed of every call,
are kept as they are in the records of the collection (see the README).

Arms (``--arm``; the label written in the record is in brackets):

- ``team`` (``squadra``): the Magentic team of the Microsoft Agent Framework as
  documented (coordinator, researcher, coder), limits 10 rounds, 3 stalls and
  2 resets; the researcher has ``search_documents`` and ``read_document``,
  the coder ``run_python``; the prompts of the coordinator are those of the
  package, with the two added sentences of ``prompts/agents.json``.
- ``single_agent`` (``solo``): one agent with the three tools.
- ``closed_book`` (``chiuso``): the model with no tools.
- ``branch`` (``ramo``): a continuation of a recorded team run. Every call
  before the restart point is served from the record (input fingerprint
  checked; search and read executed again and checked; code never executed
  again), then live. Restart point (``--restart``): ``last_ledger`` (the last
  progress-ledger request before the final answer; round limit raised by 4)
  or ``first_member`` (the first call of a member). Deliveries, only on live
  calls: ``--notice-file`` (a text inserted before the last message of every
  coordinator call), ``--member-delivery`` (the original request, with or
  without the date of the record, or a neutral note, inserted after the last
  user message of every member call), ``--coord-board`` (the evidence board
  of :mod:`harness.board`, or its placebo, inserted before the last message of
  every coordinator call that asks for a progress ledger or the final answer,
  once the record holds a page part). ``--extra-turn`` answers the
  coordinator call at the last progress-ledger request with a synthetic
  ledger that hands the researcher one more turn with the date of
  ``--turn-date`` and the question word for word. A branch of a branch
  repeats the deliveries of its source.
- ``test`` (``prova``): a question outside the benchmark (``--question-text``,
  ``--docs-file``), only with an output under a ``runs/test/`` directory.

Recording: every model call (agent, ordinal, messages received and their
fingerprint, options sent, full response, token usage, seconds), every tool
call (agent, after which model call, name, arguments, result, page parts
returned, seconds), and the sampling fields of the HTTP request bodies (no
headers). The seed of a live call is the integer of the first 8 hex digits of
``sha256("{index}|{arm}|{rep}|{branch}|{cont}|{ordinal}")``. Every sampling
value of :data:`SAMPLING` is written in every request, and the server's
``/props`` is checked at the first request (defaults, build, slot context).

Context guard, the same for every agent with tools. With ``C`` the context of
the slot, ``R`` the reserve of a tool (``config/guard.json``) and ``m`` the
minimum output cap:

- before every live model call its prompt is counted on the server
  (``/apply-template`` with the request body, then ``/tokenize``); a prompt
  above ``2C//3 - m`` is not sent and the run ends with ``error_class``
  ``contesto`` and ``guardia_contesto`` true; otherwise the output cap of the
  call is ``min(max_tokens, 2C//3 - prompt)``; a count that differs from the
  usage of the server is a fault of the run;
- before every live tool call: the call is refused when
  ``3 * (P + R_sum + m) > 2C``, where ``P`` is the input plus the output of the
  model call that asked for the tool and ``R_sum`` the reserves of the calls of
  the same response already admitted plus this one. A refused call returns the
  tool-limit text and closes the turn of the agent: its next model call is the
  request without tools (``tool_choice`` none) with the tool-limit message;
- a live call that stops at its output cap is made once more with a new seed;
  the first attempt stays in the record as ``rifatta``;
- the progress-ledger request of the coordinator carries a JSON schema with
  the five keys of the prompt of the library, and the library makes at most
  one new attempt per ledger;
- the iteration cap of the library (40 model calls per turn) is raised to
  ``library_max_iterations``; a request without tools that no guard refusal
  explains is the stop of the library and is recorded.

At the round or reset limit the coordinator writes the final answer with the
method of the library (:func:`final_at_limit_builder`).

Output: one gzip JSON record, written atomically. Exit 0 when the record is
written with status ``ok``, 3 otherwise. ``--dry-run`` builds the configuration
of the run and prints it, without contacting the server.
"""

from __future__ import annotations

import argparse
import asyncio
import gzip
import hashlib
import itertools
import json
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
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))

from harness import board as board_module  # noqa: E402
from harness import deliveries, transcript  # noqa: E402
from workloads import web_tools  # noqa: E402

BRANCH_LABEL = re.compile(r"^[a-z0-9+_-]+$")
MEMBERS = ("ResearcherAgent", "CoderAgent")
BOARD_K = 6
MANAGER = "MagenticManager"
MODEL = "qwen3.6-35b-a3b-q4"
KIT = "kit8"
TERMINATION_PREFIX = "Workflow terminated due to reaching maximum"
TOOL_NAMES = ("search_documents", "read_document", "run_python")
PART_HEADER = re.compile(r"\[(D\d{2,3}), part (\d+) of (\d+)\] [^\n]*")

# Labels written in the record and entering the seed of every call, as in the collection.
ARMS = {
    "team": "squadra",
    "single_agent": "solo",
    "closed_book": "chiuso",
    "branch": "ramo",
    "test": "prova",
}
NATURAL_BRANCH = "naturale"
RESTARTS = {"last_ledger": "ultima_scheda", "first_member": "primo_membro"}
MEMBER_DELIVERIES = {"question": "domanda", "question_date": "domanda_data", "neutral": "neutro"}
COORDINATOR_BOARDS = {"board": "bacheca", "random_board": "bacheca_a_caso"}
TEST_DIR = "/runs/test/"
SERVER_SCRIPT = HERE / "server.sh"

# Continuation of a stopped run.
CONT_MAX_TOKENS = 16384
CONT_N_CTX = 262144
CONT_CLASSES = ("context_exceeded", "tool_call_unparsable")
CONT_SAME = (
    "arm", "model", "kit", "kit_release_sha256", "prompts_sha256", "config_sha256",
    "question_index", "question_key", "question", "rep", "question_text_test", "docs_sha256",
    "rounds", "branch", "cont", "restart", "live_from", "notice", "notice_sha256",
    "member_delivery", "member_text", "coord_board", "board_seed", "source_sha256", "extra_turn",
)  # fmt: skip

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
LEDGER_FORMAT = {
    "type": "json_schema",
    "json_schema": {"name": "progress_ledger", "strict": True, "schema": LEDGER_SCHEMA},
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

# The extra turn: synthetic progress ledger that hands the researcher one more turn.
TODAY = "November 21, 2026"

# Sampling values written in every request; the defaults of the server must equal them.
SAMPLING = {
    "temperature": 0.7,
    "top_k": 20,
    "top_p": 0.8,
    "min_p": 0.0,
    "typical_p": 1.0,
    "top_n_sigma": -1.0,
    "xtc_probability": 0.0,
    "repeat_last_n": 64,
    "repeat_penalty": 1.0,
    "presence_penalty": 1.5,
    "frequency_penalty": 0.0,
    "dry_multiplier": 0.0,
}
SERVER_BUILD = "d854d98"
_PROPS: dict[str, Any] = {}

# Configuration, set by configure() from the files given as arguments.
PROMPTS: dict[str, Any] = {}
PROMPTS_SHA = ""
CORR: dict[str, Any] = {}
CORR_SHA = ""
GUARD_SHA = ""
MAX_TOKENS = 0
GUARD_C = 0
GUARD_O_MAX = 0
GUARD_R: dict[str, int] = {}
GUARD_MIN = 0
GUARD_O_RES = 0
GUARD_SPACE = 0
GUARD_PROMPT_MAX = 0
LEDGER_SCHEMA_ON = False
LEDGER_ATTEMPTS = 0
RETRY_AT_CAP = 0
LIB_MAX_ITER = 0


class ConfigurationError(SystemExit):
    """A configuration file is missing a value or holds an inconsistent one (no default value)."""

    def __init__(self, message: str) -> None:
        super().__init__(f"FAULT: {message}")


def _positive_int(value: object) -> bool:
    return type(value) is int and value > 0


def configure(guard_path: Path, corrections_path: Path, prompts_path: Path) -> None:
    """Read the guard, the corrections and the prompts, and check them.

    Args:
        guard_path: Numbers of the context guard.
        corrections_path: Output cap, the switches of the added sentences, the
            ledger schema and the retries.
        prompts_path: Instructions and descriptions of the agents.

    Raises:
        ConfigurationError: If a value is missing or inconsistent.
    """
    global PROMPTS, PROMPTS_SHA, CORR, CORR_SHA, GUARD_SHA, MAX_TOKENS, GUARD_C, GUARD_O_MAX
    global GUARD_R, GUARD_MIN, GUARD_O_RES, GUARD_SPACE, GUARD_PROMPT_MAX
    global LEDGER_SCHEMA_ON, LEDGER_ATTEMPTS, RETRY_AT_CAP, LIB_MAX_ITER
    PROMPTS = json.loads(prompts_path.read_text(encoding="utf-8"))
    PROMPTS_SHA = hashlib.sha256(prompts_path.read_bytes()).hexdigest()
    CORR = json.loads(corrections_path.read_text(encoding="utf-8"))
    CORR_SHA = hashlib.sha256(corrections_path.read_bytes()).hexdigest()
    if not _positive_int(CORR.get("max_tokens")):
        raise ConfigurationError(f"{corrections_path}: max_tokens missing (no default value)")
    MAX_TOKENS = CORR["max_tokens"]
    try:
        guard = json.loads(guard_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ConfigurationError(
            f"{guard_path}: guard missing, empty or unreadable ({exc!r})"
        ) from None
    reserves = guard.get("tool_reserve_tokens") if isinstance(guard, dict) else None
    if not (
        isinstance(guard, dict)
        and _positive_int(guard.get("context_tokens"))
        and isinstance(reserves, dict)
        and sorted(reserves) == sorted(TOOL_NAMES)
        and all(_positive_int(v) for v in reserves.values())
        and _positive_int(guard.get("minimum_output_tokens"))
        and _positive_int(guard.get("tool_output_reserve_tokens"))
    ):
        raise ConfigurationError(
            f"{guard_path}: context_tokens, tool_reserve_tokens (three tools), "
            "minimum_output_tokens and tool_output_reserve_tokens must be positive integers"
        )
    measured = guard.get("tool_reserve_measured") or {}
    if any(reserves[k] != measured.get(k) for k in TOOL_NAMES):
        raise ConfigurationError(f"{guard_path}: tool_reserve_tokens differ from the measurement")
    if guard["context_tokens"] != CORR.get("context_tokens"):
        raise ConfigurationError(
            f"{guard_path}: context_tokens {guard['context_tokens']} differ from "
            f"{corrections_path} context_tokens {CORR.get('context_tokens')}"
        )
    if CORR.get("tool_call_limit_message") is not True:
        raise ConfigurationError(
            f"{corrections_path}: tool_call_limit_message must be true (the guard closes the "
            "turn with it)"
        )
    GUARD_C, GUARD_O_MAX = guard["context_tokens"], MAX_TOKENS
    GUARD_R = {k: reserves[k] for k in TOOL_NAMES}
    GUARD_MIN = guard["minimum_output_tokens"]
    GUARD_O_RES = guard["tool_output_reserve_tokens"]
    if GUARD_O_RES != GUARD_MIN:
        raise ConfigurationError(
            f"{guard_path}: tool_output_reserve_tokens {GUARD_O_RES} differ from "
            f"minimum_output_tokens {GUARD_MIN}"
        )
    GUARD_SPACE = (2 * GUARD_C) // 3
    GUARD_PROMPT_MAX = GUARD_SPACE - GUARD_MIN
    if not GUARD_MIN <= GUARD_O_MAX:
        raise ConfigurationError(
            f"{guard_path}: minimum_output_tokens {GUARD_MIN} above max_tokens {GUARD_O_MAX}"
        )
    if type(guard.get("prompt_max")) is not int or guard["prompt_max"] != GUARD_PROMPT_MAX:
        raise ConfigurationError(
            f"{guard_path}: prompt_max {guard.get('prompt_max')!r} differs from "
            f"2C//3 - minimum_output_tokens = {GUARD_PROMPT_MAX}"
        )
    LEDGER_SCHEMA_ON = CORR.get("ledger_schema") is True
    LEDGER_ATTEMPTS = CORR.get("ledger_attempts")
    RETRY_AT_CAP = CORR.get("retry_at_output_cap")
    if not LEDGER_SCHEMA_ON or LEDGER_ATTEMPTS != 2 or RETRY_AT_CAP != 1:
        raise ConfigurationError(
            f"{corrections_path}: ledger_schema true, ledger_attempts 2 and "
            f"retry_at_output_cap 1 are required ({CORR.get('ledger_schema')!r}, "
            f"{LEDGER_ATTEMPTS!r}, {RETRY_AT_CAP!r})"
        )
    LIB_MAX_ITER = guard.get("library_max_iterations")
    if not (type(LIB_MAX_ITER) is int and LIB_MAX_ITER >= 1):
        raise ConfigurationError(
            f"{guard_path}: library_max_iterations must be an integer >= 1 ({LIB_MAX_ITER!r})"
        )
    GUARD_SHA = hashlib.sha256(guard_path.read_bytes()).hexdigest()


def date_note(today: str = TODAY) -> str:
    """Return the note on the date given with the extra turn."""
    return (
        f"Today's date is {today}. The documents you will work with may be more recent than what "
        'you remember: "latest", "current" and "most recent" refer to today\'s date, not to an '
        "earlier year."
    )


def ledger_text(
    instruction: str, reason: str = "One more check is needed before the final answer."
) -> str:
    """Return the synthetic progress ledger that hands the researcher one more turn."""
    ledger = {
        "is_request_satisfied": {"reason": reason, "answer": False},
        "is_in_loop": {"reason": "This check has not been requested before.", "answer": False},
        "is_progress_being_made": {
            "reason": "The team has gathered material; one more check will complete the work.",
            "answer": True,
        },
        "next_speaker": {
            "reason": "The ResearcherAgent can search and read the documents.",
            "answer": "ResearcherAgent",
        },
        "instruction_or_question": {
            "reason": "The answer must be checked against the documents.",
            "answer": instruction,
        },
    }
    return json.dumps(ledger, indent=4, ensure_ascii=False)


def reask(question: str) -> str:
    """Return the instruction of the extra turn, with the question word for word."""
    return (
        "Before we finish, one more check. Answer the original request again, directly from the "
        f'documents and without relying on earlier assumptions: "{question}" Search with the '
        "words of the request itself, list every candidate answer you find with its document id "
        "and date, prefer the most specific and most recent source, and quote the sentence or "
        "table row that supports the answer you choose."
    )


def extra_turn_instruction(question: str, today: str = TODAY) -> str:
    """Return the date note followed by the instruction of the extra turn."""
    return date_note(today) + " " + reask(question)


def synth_response(text: str, model: str) -> dict[str, Any]:
    """Return a chat response of the library that carries a given text."""
    return {
        "type": "chat_response",
        "messages": [
            {
                "type": "message",
                "role": "assistant",
                "contents": [{"type": "text", "text": text, "additional_properties": {}}],
                "additional_properties": {},
            }
        ],
        "response_id": "synthetic",
        "model": model,
        "finish_reason": "stop",
        "usage_details": {},
    }


def now() -> str:
    """Return the local time in ISO format, to the second."""
    return datetime.now().astimezone().isoformat(timespec="seconds")


def sha_json(obj: object) -> str:
    """Return the sha256 of the canonical JSON of an object."""
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def seed_for(index: object, arm: str, rep: int, branch: str, cont: int, ordinal: int) -> int:
    """Return the seed of a live call."""
    key = f"{index}|{arm}|{rep}|{branch}|{cont}|{ordinal}"
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)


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


class Tape:
    """Shared state of the recording and replay middleware for one run."""

    def __init__(
        self,
        seed_key: tuple[Any, ...],
        recorded: dict[str, Any] | None = None,
        live_from: int | None = None,
        notice: str | None = None,
        member_text: str | None = None,
        board: str | None = None,
        board_seed: int = 0,
        question: str = "",
        meta: dict[str, Any] | None = None,
    ) -> None:
        self.seed_key = seed_key  # (index, arm, rep, branch, cont)
        self.recorded_calls: list[dict[str, Any]] = (recorded or {}).get("calls", [])
        self.recorded_tools: list[dict[str, Any]] = (recorded or {}).get("tools", [])
        self.live_from = live_from if live_from is not None else 0
        self.notice = notice  # coordinator: before the last message of every live call
        self.member_text = member_text  # member: after the last user message of every live call
        self.board = board  # coordinator: "bacheca" | "bacheca_a_caso" at live ledger/final calls
        self.board_seed = board_seed
        self.question = question
        self.meta = meta or {}
        self.deliveries: list[dict[str, Any]] = []
        self.msgs_by_i: dict[int, list[dict[str, Any]]] = {}
        self.calls: list[dict[str, Any]] = []
        self.tools: list[dict[str, Any]] = []
        self.wire: list[dict[str, Any]] = []
        self.last_served = "live"
        self.turn_tool_count: dict[str, int] = {}
        self.guard_closed: dict[str, int] = {}  # agent -> model call after which the guard refused
        self.guard_log: list[dict[str, Any]] = []
        self.guard_faults: list[dict[str, Any]] = []
        self.context_guard: dict[str, Any] | None = None  # the call refused over the prompt bound
        self.count_faults: list[dict[str, Any]] = []  # prompt counts that failed or differ
        self.counts: list[dict[str, Any]] = []  # one row per live request (call, agent, prompt)
        self.current: dict[str, Any] | None = None  # the live call whose request is being sent
        self.caps: dict[Any, dict[str, Any]] = {}  # call -> {"tetto", "spazio", ...}
        self.first_chat_body: dict[str, Any] | None = None  # base of the threshold probe
        self.library_cap: list[dict[str, Any]] = []  # no-tools requests no refusal explains
        self.used_recorded: set[int] = set()
        self.max_tokens_at: dict[int, int] = {}  # call index -> max_tokens (continuation point)
        self.synthetic: dict[int, dict[str, Any]] = {}  # call index -> {"agent", "text"}
        self.edit_errors: list[dict[str, Any]] = []

    def replaying(self, i: int) -> bool:
        """Whether call i is served from the recorded source run."""
        return i < self.live_from and i < len(self.recorded_calls)

    def telemetry_record(self) -> dict[str, Any]:
        """Return the record so far, shaped as a finished run for the telemetry.

        Messages are as received, before any delivery.
        """
        calls = [
            {
                "i": c["i"],
                "agent": c["agent"],
                "served": c["served"],
                "text": c.get("text"),
                "tool_calls": c.get("tool_calls", []),
                "messages": self.msgs_by_i.get(c["i"], []),
                "usage": c.get("usage", {}),
            }
            for c in self.calls
            if c["served"] not in ("rifatta", "replay-rifatta")
        ]
        keys = ("k", "agent", "after_call", "name", "arguments", "result", "parts")
        tools = [{k: t.get(k) for k in keys} for t in self.tools]
        return {"question": self.question, "calls": calls, "tools": tools}


def insert_coordinator(messages: list[Any], texts: list[str]) -> tuple[list[Any], int]:
    """Insert user messages immediately before the last message; return the list and the index."""
    from agent_framework import Message

    items = list(messages)
    pos = max(0, len(items) - 1)
    return items[:pos] + [Message(role="user", contents=[t]) for t in texts] + items[pos:], pos


def insert_member(messages: list[Any], text: str) -> tuple[list[Any], int]:
    """Insert a user message immediately after the last user message (the latest instruction)."""
    from agent_framework import Message

    items = list(messages)
    last = max(
        (j for j, x in enumerate(items) if str(getattr(x, "role", "")) == "user"),
        default=len(items) - 1,
    )
    pos = last + 1
    return [*items[:pos], Message(role="user", contents=[text]), *items[pos:]], pos


def board_text(tape: Tape) -> str | None:
    """Return the evidence board for the coordinator, or None before any page part."""
    from harness import telemetry

    events = telemetry.events(tape.telemetry_record())
    if not board_module.recorded_parts(events):
        return None
    chosen = (
        board_module.choose_at_random(events, BOARD_K, tape.board_seed)
        if tape.board == "bacheca_a_caso"
        else board_module.choose(events, BOARD_K)
    )
    return board_module.board_text(events, chosen, tape.meta, question=tape.question)


def manager_kind(messages: list[dict[str, Any]]) -> str:
    """Return what a coordinator call asks (see :func:`harness.transcript.manager_kind`)."""
    return transcript.manager_kind({"messages": messages})


class GuardUsageMissingError(RuntimeError):
    """The context guard found no integer usage of the model call that asked for a tool."""


class ContextGuardStop(BaseException):
    """A prompt above the bound, or a prompt count that failed or differed: the run stops.

    A BaseException, so that no handler of the library turns it into a reset or
    a retry.
    """


class CountTransportError(RuntimeError):
    """``/apply-template`` or ``/tokenize`` answered HTTP 5xx (a server failure)."""


async def guard_prompt(request: object, tape: Tape, httpx: object) -> int:
    """Count the prompt of a ``/chat/completions`` request on the server before it is sent.

    Above the prompt bound the request is refused (:class:`ContextGuardStop`).
    A count that fails is a fault, of kind ``transport`` when the server did
    not answer (a technical error of the run).

    Args:
        request: The outgoing HTTP request.
        tape: The state of the run.
        httpx: The HTTP client module.

    Returns:
        The number of tokens of the prompt.

    Raises:
        ContextGuardStop: If the prompt is above the bound or cannot be counted.
    """
    cur = tape.current or {"call": None, "agent": None, "closing": None}
    tape.current = None
    row = {
        "call": cur["call"],
        "agent": cur["agent"],
        "closing": cur["closing"],
        "counted": None,
        "ms": None,
    }
    t_count = time.monotonic()  # the latency of the two extra requests, recorded per call
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(600.0, connect=30.0)) as cl:
            r1 = await cl.post(
                str(request.url.copy_with(path="/apply-template", query=None)),
                content=request.content,
                headers={"Content-Type": "application/json"},
            )
            if r1.status_code >= 500:
                raise CountTransportError(f"/apply-template: HTTP {r1.status_code}")
            d1 = r1.json() if r1.status_code == 200 else None
            prompt = d1.get("prompt") if isinstance(d1, dict) else None
            if not isinstance(prompt, str) or not prompt:
                raise ValueError(f"/apply-template: HTTP {r1.status_code}, no prompt")
            r2 = await cl.post(
                str(request.url.copy_with(path="/tokenize", query=None)),
                json={"content": prompt, "add_special": True, "parse_special": True},
            )
            if r2.status_code >= 500:
                raise CountTransportError(f"/tokenize: HTTP {r2.status_code}")
            d2 = r2.json() if r2.status_code == 200 else None
            toks = d2.get("tokens") if isinstance(d2, dict) else None
            if not isinstance(toks, list) or not toks:
                raise ValueError(f"/tokenize: HTTP {r2.status_code}, no tokens")
    except Exception as exc:  # no count, no request
        kind = (
            "transport"
            if isinstance(exc, httpx.TransportError | CountTransportError)
            else "count_failed"
        )
        tape.count_faults.append({**row, "kind": kind, "error": repr(exc)[:500]})
        raise ContextGuardStop(f"prompt count failed for call {cur['call']}") from None
    row["counted"], row["ms"] = len(toks), round(1000 * (time.monotonic() - t_count), 1)
    tape.counts.append(row)
    if len(toks) > GUARD_PROMPT_MAX:  # the space 2C//3 - prompt is below the minimum cap
        body = json.loads(request.content)
        tape.context_guard = {
            **row,
            "prompt_max": GUARD_PROMPT_MAX,
            "spazio": GUARD_SPACE - len(toks),
            "minimo": GUARD_MIN,
            "tool_choice": str(body.get("tool_choice")),
            "n_messages": len(body.get("messages") or []),
        }
        raise ContextGuardStop(
            f"prompt of call {cur['call']} ({cur['agent']}) has {len(toks)} tokens, "
            f"above {GUARD_PROMPT_MAX}"
        )
    return len(toks)


APPLY500 = "/apply-template: HTTP 500"  # the error text of CountTransportError above


def cut_tool_call_500(tape: Tape) -> dict[str, Any] | None:
    """Return the transport fault that is a tool call cut by the output cap, or None.

    The fault ``/apply-template: HTTP 500`` at call i of agent A, when the last
    live call of A before i stopped at the output cap, is the cut tool call of
    the model: the template step of the server refuses its JSON arguments.
    """
    fault = next(
        (
            x
            for x in tape.count_faults
            if x.get("kind") == "transport" and APPLY500 in str(x.get("error"))
        ),
        None,
    )
    if fault is None:
        return None
    previous = [
        c
        for c in tape.calls
        if c.get("served") == "live"
        and c.get("agent") == fault.get("agent")
        and isinstance(c.get("i"), int)
        and isinstance(fault.get("call"), int)
        and c["i"] < fault["call"]
    ]
    last = max(previous, key=lambda c: c["i"]) if previous else None
    if last is None or "length" not in str(last.get("finish_reason")).lower():
        return None
    return {
        "call": fault.get("call"),
        "agent": fault.get("agent"),
        "length_call": last["i"],
        "finish_reason": last.get("finish_reason"),
    }


def guard_decision(tape: Tape, who: str, after_call: int, name: str) -> bool | None:
    """Apply the context guard to one live tool call.

    Returns:
        True when the call is refused, False when it is admitted, None when
        the usage of the model call is missing or the tool has no reserve (a
        fault: no decision).
    """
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
    if name not in GUARD_R:  # no reserve for this tool, no decision
        tape.guard_faults.append(
            {"agent": who, "after_call": after_call, "name": name, "kind": "strumento_sconosciuto"}
        )
        return None
    p_tokens = pt + ct
    # The reserves of the calls of the same response already admitted, plus this one.
    admitted = [
        g
        for g in tape.guard_log
        if g["agent"] == who and g["after_call"] == after_call and not g["hit"]
    ]
    n = 1 + len(admitted)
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
            "n": n,
            "r": GUARD_R[name],
            "R": r_sum,
            "hit": hit,
            "turn_already_closed": closed,
        }
    )
    return hit


def make_middleware(tape: Tape, who: str) -> list[Any]:
    """Return the chat and tool middleware that record, replay and guard the calls of one agent."""
    from agent_framework import ChatMiddleware, ChatResponse, FunctionMiddleware

    class ChatTape(ChatMiddleware):
        async def process(self, context: object, call_next: Callable[[], Awaitable[None]]) -> None:
            i = len(tape.calls)
            if tape.context_guard is not None or tape.count_faults:  # the run has stopped
                raise ContextGuardStop("the run has stopped (context guard or prompt count)")
            if who == MANAGER:
                tape.turn_tool_count = {}  # a coordinator call closes every member turn
                tape.guard_closed = {}  # and opens new ones
            msgs = canon_messages(context.messages)
            h = sha_json(msgs)
            while tape.replaying(i) and tape.recorded_calls[i].get("served") == "rifatta":
                # A recorded first attempt at the cap never reached the library; its new
                # attempt follows.
                rec = tape.recorded_calls[i]
                tape.msgs_by_i[i] = msgs
                tape.calls.append(
                    {
                        "i": i,
                        "agent": who,
                        "served": "replay-rifatta",
                        "same_input": rec["agent"] == who and rec["input_sha256"] == h,
                        "input_sha256": h,
                        "n_messages": len(msgs),
                        "rifatta_in": rec.get("rifatta_in"),
                        "usage": rec.get("usage", {}),
                        "finish_reason": rec.get("finish_reason"),
                    }
                )
                i = len(tape.calls)
            syn = tape.synthetic.get(i)
            if syn is not None and syn["agent"] != who:
                tape.edit_errors.append(
                    {"at": i, "expected_agent": syn["agent"], "found_agent": who}
                )
                syn = None
            if syn is not None:  # the extra turn, served as a synthetic response
                resp = synth_response(syn["text"], MODEL)
                tape.msgs_by_i[i] = msgs
                context.result = ChatResponse.from_dict(resp)
                tape.last_served = "live"
                tape.calls.append(
                    {
                        "i": i,
                        "agent": who,
                        "served": "synthetic",
                        "input_sha256": h,
                        "n_messages": len(msgs),
                        "messages": msgs,
                        "response": resp,
                        "text": syn["text"],
                        "usage": {},
                        "tool_calls": [],
                    }
                )
                return
            if tape.replaying(i) and tape.recorded_calls[i].get("served") in (
                "error",
                "replay-error",
            ):
                # A call that failed in the source run fails again in the replayed prefix, so
                # that the library takes the same path (for a ledger call: a reset and replan).
                rec = tape.recorded_calls[i]
                tape.msgs_by_i[i] = msgs
                tape.calls.append(
                    {
                        "i": i,
                        "agent": who,
                        "served": "replay-error",
                        "same_input": rec["agent"] == who and rec["input_sha256"] == h,
                        "input_sha256": h,
                        "n_messages": len(msgs),
                        "error": rec.get("error"),
                        "error_class": rec.get("error_class"),
                    }
                )
                tape.last_served = "replay"
                raise RuntimeError("replayed failure: " + str(rec.get("error"))[:500])
            if tape.replaying(i):
                tape.msgs_by_i[i] = msgs
                rec = tape.recorded_calls[i]
                same = rec["agent"] == who and rec["input_sha256"] == h
                context.result = ChatResponse.from_dict(rec["response"])
                tape.last_served = "replay"
                tape.calls.append(
                    {
                        "i": i,
                        "agent": who,
                        "served": "replay",
                        "same_input": same,
                        "input_sha256": h,
                        "n_messages": len(msgs),
                        "messages": msgs,
                        "response": rec["response"],
                        "text": rec.get("text"),
                        "usage": rec.get("usage", {}),
                        "tool_calls": rec.get("tool_calls", []),
                    }
                )
                return
            seed = seed_for(*tape.seed_key, i)
            context.options = {
                **(context.options or {}),
                "seed": seed,
                "max_tokens": tape.max_tokens_at.get(i, MAX_TOKENS),
            }
            closing = who != MANAGER and who in tape.guard_closed
            if (
                who != MANAGER
                and not closing
                and str((context.options or {}).get("tool_choice")) == "none"
            ):  # the stop of the library itself
                tape.library_cap.append({"call": i, "agent": who})
            if closing:  # the guard refused a tool call in this turn: the no-tools request now
                context.options = {**context.options, "tool_choice": "none"}
            appended: list[str] = []
            tape.msgs_by_i[i] = msgs
            if i >= tape.live_from:
                if who == MANAGER:
                    texts: list[tuple[str, str]] = []
                    if tape.notice:
                        texts.append(("avviso", tape.notice))
                    if tape.board and manager_kind(msgs) in ("ledger", "final"):
                        board = board_text(tape)
                        if board is not None:
                            texts.append((tape.board, board))
                    if texts:
                        context.messages, pos = insert_coordinator(
                            context.messages, [t for _, t in texts]
                        )
                        for n, (kind, text) in enumerate(texts):
                            appended.append(kind)
                            tape.deliveries.append(
                                {
                                    "call": i,
                                    "recipient": who,
                                    "kind": kind,
                                    "sha256": hashlib.sha256(text.encode()).hexdigest(),
                                    "chars": len(text),
                                    "inserted_at": pos + n,
                                    "n_messages_before": len(msgs),
                                }
                            )
                elif who in MEMBERS and tape.member_text:
                    context.messages, pos = insert_member(context.messages, tape.member_text)
                    appended.append("membro")
                    tape.deliveries.append(
                        {
                            "call": i,
                            "recipient": who,
                            "kind": "membro",
                            "sha256": hashlib.sha256(tape.member_text.encode()).hexdigest(),
                            "chars": len(tape.member_text),
                            "inserted_at": pos,
                            "n_messages_before": len(msgs),
                        }
                    )
            if (
                CORR.get("tool_call_limit_message")
                and who != MANAGER
                and str((context.options or {}).get("tool_choice")) == "none"
            ):
                # The final no-tools request of a turn gets one user message.
                from agent_framework import Message

                context.messages = [
                    *list(context.messages),
                    Message(role="user", contents=[F7_TEXT]),
                ]
                appended.append("f7")
                tape.deliveries.append(
                    {
                        "call": i,
                        "recipient": who,
                        "kind": "f7",
                        "sha256": hashlib.sha256(F7_TEXT.encode()).hexdigest(),
                        "chars": len(F7_TEXT),
                        "inserted_at": len(msgs),
                        "n_messages_before": len(msgs),
                    }
                )
            ledger = who == MANAGER and LEDGER_ASK in last_user_text({"messages": msgs})

            async def attempt(j: int, sd: int, first: int | None) -> dict[str, Any]:
                tape.current = {"call": j, "agent": who, "closing": closing, "ledger": ledger}
                t0 = time.time()
                try:
                    await call_next()
                except Exception as exc:  # recorded, then raised again: the library decides
                    tape.last_served = "live"
                    tape.calls.append(
                        {
                            "i": j,
                            "agent": who,
                            "served": "error",
                            "input_sha256": h,
                            "n_messages": len(msgs),
                            "messages": msgs,
                            "seed": sd,
                            "delivered": appended,
                            "guard_closed": closing,
                            "seconds": round(time.time() - t0, 2),
                            "error": repr(exc)[:2000],
                            "error_class": classify_error(exc),
                            **({"ritenta_di": first} if first is not None else {}),
                        }
                    )
                    raise
                r = context.result
                tape.last_served = "live"
                count_row = next((x for x in reversed(tape.counts) if x["call"] == j), {})
                counted = count_row.get("counted")
                cap = tape.caps.get(j, {})
                row = {
                    "i": j,
                    "agent": who,
                    "served": "live",
                    "input_sha256": h,
                    "n_messages": len(msgs),
                    "messages": msgs,
                    "seed": sd,
                    "delivered": appended,
                    "guard_closed": closing,
                    "seconds": round(time.time() - t0, 2),
                    "response": r.to_dict(),
                    "text": getattr(r, "text", None),
                    "usage": usage_of(r),
                    "tool_calls": tool_calls_in(r),
                    "finish_reason": str(getattr(r, "finish_reason", None)),
                    "prompt_counted": counted,
                    "prompt_count_ms": count_row.get("ms"),
                    "tetto": cap.get("tetto"),
                    "spazio": cap.get("spazio"),
                    "tetto_richiesto": cap.get("richiesto"),
                    "schema_scheda": bool(cap.get("schema_scheda")),
                    **({"ritenta_di": first} if first is not None else {}),
                }
                tape.calls.append(row)
                if counted is None or row["usage"].get("input_token_count") != counted:
                    tape.count_faults.append(
                        {
                            "call": j,
                            "agent": who,
                            "closing": closing,
                            "counted": counted,
                            "kind": "mismatch",
                            "usage_input": row["usage"].get("input_token_count"),
                        }
                    )
                if type(cap.get("tetto")) is not int:  # a live call without its applied cap
                    tape.count_faults.append(
                        {
                            "call": j,
                            "agent": who,
                            "closing": closing,
                            "counted": counted,
                            "kind": "cap_missing",
                        }
                    )
                return row

            row = await attempt(i, seed, None)
            if (
                RETRY_AT_CAP
                and "length" in str(row.get("finish_reason")).lower()
                and not tape.count_faults
            ):
                # One new attempt with a new seed (a new ordinal); the first stays as "rifatta".
                j = len(tape.calls)
                row["served"], row["rifatta_in"] = "rifatta", j
                seed2 = seed_for(*tape.seed_key, j)
                context.options = {**context.options, "seed": seed2}
                tape.msgs_by_i[j] = msgs
                await attempt(j, seed2, i)

    class ToolTape(FunctionMiddleware):
        async def process(self, context: object, call_next: Callable[[], Awaitable[None]]) -> None:
            k = len(tape.tools)
            name = getattr(context.function, "name", "?")
            args = context.arguments
            if hasattr(args, "model_dump"):
                args = args.model_dump()
            args = json.loads(json.dumps(dict(args or {}), default=str))
            after_call = len(tape.calls) - 1
            in_prefix = tape.last_served == "replay"
            rec = None
            if in_prefix:
                # Parallel tool calls of one response may run in any order: match the recorded
                # call by the model call that asked for it, the tool name and the arguments.
                for j, x in enumerate(tape.recorded_tools):
                    if (
                        j not in tape.used_recorded
                        and x["after_call"] == after_call
                        and x["name"] == name
                        and x["arguments"] == args
                    ):
                        rec = x
                        tape.used_recorded.add(j)
                        break
            tape.turn_tool_count[who] = tape.turn_tool_count.get(who, 0) + 1
            t0 = time.time()
            if in_prefix:  # the record decides; a recorded refusal closes the turn as it did
                refused: bool | None = rec is not None and str(rec.get("served", "")).startswith(
                    "limit"
                )
                if refused:
                    tape.guard_closed.setdefault(who, after_call)
            else:
                refused = guard_decision(tape, who, after_call, name)
                if refused is None:  # no usage, no decision: the tool does not run, the run stops
                    from agent_framework import MiddlewareFailure

                    raise MiddlewareFailure(f"context guard: no server usage for call {after_call}")
            if refused:
                text, served = web_tools.LIMIT_TEXT, ("limit-replay" if in_prefix else "limit")
                context.result = text
            elif in_prefix and name == "run_python" and rec is not None:
                text, served = rec["result"], "replay"
                context.result = text
            else:
                await call_next()
                res = context.result
                if isinstance(res, list):
                    text = "\n".join(
                        str(getattr(c, "text", None) or getattr(c, "result", None) or c)
                        for c in res
                    )
                else:
                    text = str(res)
                served = "replay-reexecuted" if in_prefix else "live"
            parts = [
                {"doc": m.group(1), "part": int(m.group(2)), "of": int(m.group(3))}
                for m in PART_HEADER.finditer(text)
            ]
            row = {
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
            if in_prefix:
                row["same_as_recorded"] = rec is not None and rec["result"] == text
            tape.tools.append(row)

    return [ChatTape(), ToolTape()]


def build_tools(index: web_tools.DocIndex) -> tuple[Any, Any, Any]:
    """Return the three tools of the library, bound to the pages of one question."""
    from agent_framework import tool

    descriptions = web_tools.DESCRIPTIONS

    @tool(
        name="search_documents",
        description=descriptions["search_documents"],
        approval_mode="never_require",
    )
    def search_documents(query: str) -> str:
        return index.search(query)

    @tool(
        name="read_document",
        description=descriptions["read_document"],
        approval_mode="never_require",
    )
    def read_document(doc_id: str, part: int) -> str:
        return index.read(doc_id, part)

    @tool(name="run_python", description=descriptions["run_python"], approval_mode="never_require")
    def run_python(code: str) -> str:
        return web_tools.run_code(code)

    return search_documents, read_document, run_python


async def explicit_sampling(
    request: object,
    body: dict[str, Any],
    httpx: object,
) -> dict[str, Any] | None:
    """Write every :data:`SAMPLING` key that a ``/chat/completions`` body lacks.

    At the first request of the process, read the ``/props`` of the server:
    its defaults must equal :data:`SAMPLING`, its build must name
    :data:`SERVER_BUILD` and its slot context must equal ``context_tokens``
    (any difference raises, at every later request too).

    Returns:
        The defaults of the server at the first request, None afterwards.

    Raises:
        RuntimeError: If the server differs from the configuration.
    """
    if not request.url.path.endswith("/chat/completions"):
        return None
    first = "defaults" not in _PROPS
    if first:
        async with httpx.AsyncClient(timeout=60) as cl:
            r = await cl.get(str(request.url.copy_with(path="/props", query=None)))
        props = r.json() or {}
        generation = props.get("default_generation_settings") or {}
        params = generation.get("params") or {}
        _PROPS["defaults"] = {k: params.get(k) for k in SAMPLING}
        _PROPS["server"] = {
            "build_info": props.get("build_info"),
            "n_ctx": generation.get("n_ctx", props.get("n_ctx")),
            "total_slots": props.get("total_slots"),
            "model_path": props.get("model_path"),
        }
        _PROPS["bad"] = sorted(
            k
            for k, v in SAMPLING.items()
            if not (
                isinstance(params.get(k), int | float) and abs(float(params[k]) - float(v)) < 1e-6
            )
        )
        if SERVER_BUILD not in str(props.get("build_info")):
            _PROPS["bad"].append("build_info")
        if _PROPS["server"]["n_ctx"] != CORR.get("context_tokens"):
            _PROPS["bad"].append("n_ctx")
    if _PROPS["bad"]:
        raise RuntimeError(
            "server /props differ from the configuration (sampling defaults, build, slot size): "
            f"{_PROPS['bad']}"
        )
    add = {k: v for k, v in SAMPLING.items() if k not in body}
    if add:
        body.update(add)
        rewrite_body(request, body, httpx)
    return dict(_PROPS["defaults"]) if first else None


def rewrite_body(request: object, body: dict[str, Any], httpx: object) -> None:
    """Rewrite the body of an outgoing request in place."""
    new = json.dumps(body).encode()
    request.headers["Content-Length"] = str(len(new))
    request.stream = httpx.ByteStream(new)
    request._content = new


def http_client(tape: Tape) -> object:
    """Return the HTTP client for the model server.

    Every request passes ``on_request`` (explicit sampling; for
    ``/chat/completions`` the ledger schema, the prompt count and the output
    cap) before it is sent; every response is recorded on the wire.
    """
    import httpx2 as httpx

    async def on_request(request: object) -> None:
        try:
            body = json.loads(request.content.decode() or "{}")
        except Exception:  # a body that is not JSON is recorded as empty
            body = {}
        props = await explicit_sampling(request, body, httpx)
        if request.url.path.endswith("/chat/completions"):
            cur = dict(tape.current or {})
            if cur.get("ledger") and LEDGER_SCHEMA_ON:  # the ledger request only
                body["response_format"] = LEDGER_FORMAT
                rewrite_body(request, body, httpx)
            counted = await guard_prompt(request, tape, httpx)  # above the bound: not sent
            keys = [k for k in ("max_completion_tokens", "max_tokens") if k in body]
            asked = [body[k] for k in keys]
            if not keys or any(type(v) is not int or v <= 0 for v in asked):  # no cap to cut
                tape.count_faults.append(
                    {
                        "call": cur.get("call"),
                        "agent": cur.get("agent"),
                        "closing": cur.get("closing"),
                        "counted": counted,
                        "kind": "cap_missing",
                        "asked": asked,
                    }
                )
                raise ContextGuardStop(
                    f"request of call {cur.get('call')} without an integer output cap"
                )
            cap = min(min(asked), GUARD_SPACE - counted)  # at least the minimum cap
            for k in keys:
                body[k] = cap
            rewrite_body(request, body, httpx)
            tape.caps[cur.get("call")] = {
                "tetto": cap,
                "spazio": GUARD_SPACE - counted,
                "richiesto": min(asked),
                "schema_scheda": "response_format" in body and bool(cur.get("ledger")),
            }
            if tape.first_chat_body is None:  # base of the threshold probe, in memory only
                tape.first_chat_body = json.loads(json.dumps(body))
        recorded = ("seed", "max_tokens", "max_completion_tokens", "temperature", "top_p",
                    "stream", "model", "tool_choice")  # fmt: skip
        tape.wire.append(
            {
                "dir": "req",
                "path": request.url.path,
                "keys": sorted(body.keys()),
                **{k: body.get(k) for k in recorded},
                "response_format": (body.get("response_format") or {}).get("type"),
                **(
                    {"sampling": {k: body.get(k) for k in SAMPLING}}
                    if request.url.path.endswith("/chat/completions")
                    else {}
                ),
                **({"props_defaults": props} if props else {}),
                "n_messages": len(body.get("messages") or []),
                "tools": [t.get("function", {}).get("name") for t in body.get("tools") or []],
            }
        )

    async def on_response(response: object) -> None:
        await response.aread()
        try:
            data = json.loads(response.content.decode())
        except Exception:  # a response that is not JSON is recorded without usage
            data = {}
        tape.wire.append(
            {
                "dir": "resp",
                "status": response.status_code,
                "usage": data.get("usage") if isinstance(data, dict) else None,
                "error": (
                    str(data.get("error"))[:500]
                    if isinstance(data, dict) and data.get("error")
                    else None
                ),
            }
        )

    return httpx.AsyncClient(
        timeout=httpx.Timeout(1800.0, connect=30.0),
        event_hooks={"request": [on_request], "response": [on_response]},
    )


def client(base_url: str, tape: Tape) -> object:
    """Return the chat client of the library for the model server.

    The server is a local llama.cpp server, which needs no key; a key, if any,
    is read from the environment variable ``WEB_TEAM_API_KEY``.
    """
    from agent_framework.openai import OpenAIChatCompletionClient
    from openai import AsyncOpenAI

    openai_client = AsyncOpenAI(
        api_key=os.environ.get("WEB_TEAM_API_KEY", "none"),
        base_url=base_url,
        max_retries=0,
        http_client=http_client(tape),
    )
    chat_client = OpenAIChatCompletionClient(MODEL, async_client=openai_client)
    chat_client.function_invocation_configuration["max_iterations"] = LIB_MAX_ITER
    return chat_client


PROBE_UNIT = " a"  # filler of the threshold probe; the count of the server decides its length
PROBE_STEPS = 12


async def threshold_probe(base_url: str, run_tape: Tape) -> dict[str, Any]:
    """Probe the context guard at the bound after a run, on the same server.

    The first ``/chat/completions`` body of the run plus one user message of
    filler is sent through the HTTP client of the runner at exactly the prompt
    bound and one token above it: the first must be admitted and served with
    the minimum cap, the second refused with no request on the wire and no
    counter of the server's ``/metrics`` moved. Never raises: a failure is the
    outcome of the block (record block ``sonda_soglia``).
    """
    import httpx2 as httpx

    t0 = time.monotonic()
    out: dict[str, Any] = {
        "prompt_max": GUARD_PROMPT_MAX,
        "unita": PROBE_UNIT,
        "esito": None,
        "motivi": [],
    }
    url = base_url.rstrip("/") + "/chat/completions"
    u = httpx.URL(url)

    def body_with(k: int) -> dict[str, Any]:
        b: dict[str, Any] = json.loads(json.dumps(run_tape.first_chat_body))
        b["messages"] = [*list(b["messages"]), {"role": "user", "content": PROBE_UNIT * k}]
        b.pop("max_completion_tokens", None)
        b["max_tokens"] = GUARD_O_MAX  # the cap of the run; at the bound the guard cuts it
        b["stream"] = False
        return b

    async def count(cl: object, b: dict[str, Any]) -> int:
        r1 = await cl.post(
            str(u.copy_with(path="/apply-template", query=None)),
            content=json.dumps(b).encode(),
            headers={"Content-Type": "application/json"},
        )
        r2 = await cl.post(
            str(u.copy_with(path="/tokenize", query=None)),
            json={"content": r1.json()["prompt"], "add_special": True, "parse_special": True},
        )
        return len(r2.json()["tokens"])

    async def metrics(cl: object) -> dict[str, float]:
        r = await cl.get(str(u.copy_with(path="/metrics", query=None)))
        found = {}
        for line in (r.text if r.status_code == 200 else "").splitlines():
            p = line.split()
            if len(p) == 2 and not line.startswith("#") and p[0].endswith("_total"):
                found[p[0]] = float(p[1])
        return found

    try:
        base = run_tape.first_chat_body
        if not isinstance(base, dict) or not base.get("messages"):
            raise ValueError(
                "no /chat/completions request admitted in the run: no base for the probe"
            )
        targets = {"ammessa": GUARD_PROMPT_MAX, "rifiutata": GUARD_PROMPT_MAX + 1}
        ks: dict[str, int] = {}
        async with httpx.AsyncClient(timeout=httpx.Timeout(600.0, connect=30.0)) as cl:
            c0 = await count(cl, body_with(0))
            out["base"] = {
                "n_messages": len(base["messages"]),
                "tools": len(base.get("tools") or []),
                "tool_choice": base.get("tool_choice"),
                "conteggio_senza_riempitivo": c0,
            }
            for name, target in targets.items():
                k, tried = max(0, target - c0), []
                for _ in range(PROBE_STEPS):
                    n = await count(cl, body_with(k))
                    tried.append([k, n])
                    if n == target:
                        break
                    k = max(0, k + target - n)
                out["ricerca_" + name] = tried
                if tried[-1][1] != target:
                    raise ValueError(
                        f"no filler length gives {target} tokens in {PROBE_STEPS} steps"
                    )
                ks[name] = k
            ptape = Tape(("sonda",))
            hc = http_client(ptape)
            try:
                ptape.current = {"call": "sonda-ammessa", "agent": "sonda", "closing": None}
                r = await hc.post(url, json=body_with(ks["ammessa"]))
                d = r.json() if r.status_code == 200 else {}
                a_row = next((x for x in ptape.counts if x["call"] == "sonda-ammessa"), {})
                out["ammessa"] = {
                    "contata": a_row.get("counted"),
                    "conteggio_ms": a_row.get("ms"),
                    "http": r.status_code,
                    "usage_prompt_tokens": (d.get("usage") or {}).get("prompt_tokens"),
                    "richieste_sul_filo": sum(1 for w in ptape.wire if w["dir"] == "req"),
                    "tetto": (ptape.caps.get("sonda-ammessa") or {}).get("tetto"),
                }
                m0 = await metrics(cl)
                n_wire, refused = sum(1 for w in ptape.wire if w["dir"] == "req"), False
                ptape.current = {"call": "sonda-rifiutata", "agent": "sonda", "closing": None}
                try:
                    await hc.post(url, json=body_with(ks["rifiutata"]))
                except ContextGuardStop:
                    refused = True
                m1 = await metrics(cl)
            finally:
                await hc.aclose()
        cg = ptape.context_guard or {}
        out["rifiutata"] = {
            "contata": cg.get("counted"),
            "rifiutata_dalla_guardia": refused,
            "richieste_sul_filo": sum(1 for w in ptape.wire if w["dir"] == "req") - n_wire,
            "contatori_letti": len(m0),
            "contatori_mossi": sorted(k for k in set(m0) | set(m1) if m0.get(k) != m1.get(k)),
        }
        out["conteggio_guasti"] = ptape.count_faults
        admitted, refused_row = out["ammessa"], out["rifiutata"]
        why = []
        if not (
            admitted["contata"] == GUARD_PROMPT_MAX
            and admitted["http"] == 200
            and admitted["usage_prompt_tokens"] == GUARD_PROMPT_MAX
            and admitted["richieste_sul_filo"] == 1
            and admitted["tetto"] == GUARD_MIN
        ):
            why.append("admitted: count, HTTP status, usage, wire or cap differ from the expected")
        if not (
            refused
            and refused_row["contata"] == GUARD_PROMPT_MAX + 1
            and refused_row["richieste_sul_filo"] == 0
        ):
            why.append(
                "refused: not refused by the guard at the bound + 1, or a request on the wire"
            )
        if not m0 or refused_row["contatori_mossi"]:
            why.append(
                "server /metrics: no counter read, or a counter moved across the refused request"
            )
        if ptape.count_faults:
            why.append("prompt count faults in the probe")
        out["esito"], out["motivi"] = ("ok" if not why else "fallita"), why
    except BaseException as exc:  # recorded in the block; the run is not changed
        out["esito"], out["motivi"] = "guasto", [repr(exc)[:1000]]
    out["secondi"] = round(time.monotonic() - t0, 1)
    return out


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


# At the round or reset limit agent-framework-orchestrations 1.4.2 ends the run with "Workflow
# terminated due to reaching maximum ... count." and no final answer
# (MagenticOrchestrator._check_within_limits_or_complete), although the class has
# _prepare_final_answer. The subclass below asks for the final answer there with that method of
# the library (the final-answer prompt of the manager on the context that the library holds at
# that moment; after a reset, the new fact sheet and plan) and then ends the run. The files of the
# library are not changed; the limits are the same and are not told to the agents. LIMIT goes into
# the record of every team run: limite ("round", "ripartenze" for resets, "nessuno" for none),
# risposta_al_limite (true only when a limit was reached and the final answer came back),
# round_al_limite and ripartenze_al_limite (the counters of the library at the limit). A limit
# without a final answer ends the run with status error.
LIMIT: dict[str, Any] = {}


def final_at_limit_builder() -> type:
    """Return a MagenticBuilder whose orchestrator asks for the final answer at the limit."""
    import agent_framework_orchestrations._magentic as magentic
    from agent_framework.orchestrations import MagenticBuilder

    class FinalAtLimitOrchestrator(magentic.MagenticOrchestrator):
        async def _check_within_limits_or_complete(self, ctx: object) -> bool:
            if self._magentic_context is None:
                raise RuntimeError("Context not initialized")
            # The two conditions of the library, unchanged.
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
            await self._prepare_final_answer(ctx)  # the method of the library: yields the answer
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


def team_prompts() -> dict[str, str]:
    """Return the prompts of the team with the added sentences that the configuration switches on.

    The sentence on a satisfied request is written into the progress-ledger
    prompt of the package, after the definition of a satisfied request.
    """
    prompts = dict(PROMPTS["team"])
    if CORR.get("coder_offline_sentence"):  # the coordinator reads that the coder has no network
        prompts["coder_description"] = prompts["coder_description"] + F6_TEXT
    if CORR.get("request_satisfied_sentence"):  # one sentence in the progress-ledger request
        import agent_framework_orchestrations._magentic as magentic

        if F5_TEXT not in magentic.ORCHESTRATOR_PROGRESS_LEDGER_PROMPT:
            if magentic.ORCHESTRATOR_PROGRESS_LEDGER_PROMPT.count(F5_ANCHOR) != 1:
                raise RuntimeError("the progress-ledger prompt of the package has changed")
            magentic.ORCHESTRATOR_PROGRESS_LEDGER_PROMPT = (
                magentic.ORCHESTRATOR_PROGRESS_LEDGER_PROMPT.replace(F5_ANCHOR, F5_ANCHOR + F5_TEXT)
            )
    return prompts


def build_team(index: web_tools.DocIndex, base_url: str, tape: Tape, rounds: int) -> object:
    """Return the workflow of the team (not yet run): three agents and the orchestration."""
    from agent_framework import Agent

    chat_client = client(base_url, tape)
    search, read, code = build_tools(index)
    prompts = team_prompts()
    researcher = Agent(
        name="ResearcherAgent",
        description=prompts["researcher_description"],
        instructions=prompts["researcher_instructions"],
        client=chat_client,
        tools=[search, read],
        middleware=make_middleware(tape, "ResearcherAgent"),
    )
    coder = Agent(
        name="CoderAgent",
        description=prompts["coder_description"],
        instructions=prompts["coder_instructions"],
        client=chat_client,
        tools=[code],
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
    question: str, index: web_tools.DocIndex, base_url: str, tape: Tape, rounds: int
) -> tuple[str | None, list[dict[str, Any]]]:
    """Run the team on one question; return the final answer and the events."""
    workflow = build_team(index, base_url, tape, rounds)
    result = await workflow.run(question)
    if LIMIT["limite"] != "nessuno" and not LIMIT["risposta_al_limite"]:
        raise RuntimeError(f"limit reached ({LIMIT['limite']}) without a final answer")
    outputs = result.get_outputs()
    return (str(outputs[-1]) if outputs else None), event_rows(result)


def build_single(
    index: web_tools.DocIndex,
    base_url: str,
    tape: Tape,
    tools: bool,
) -> object:
    """Return the single agent (with the three tools) or the closed-book model (no tools)."""
    from agent_framework import Agent

    chat_client = client(base_url, tape)
    if tools:
        return Agent(
            name="Assistant",
            instructions=PROMPTS["single_agent"]["instructions"],
            client=chat_client,
            tools=list(build_tools(index)),
            middleware=make_middleware(tape, "Assistant"),
        )
    return Agent(
        name="Assistant",
        instructions=PROMPTS["closed_book"]["instructions"],
        client=chat_client,
        middleware=make_middleware(tape, "Assistant"),
    )


async def run_single(
    question: str,
    index: web_tools.DocIndex,
    base_url: str,
    tape: Tape,
    tools: bool,
) -> tuple[str | None, list[dict[str, Any]]]:
    """Run the single agent or the closed-book model on one question."""
    agent = build_single(index, base_url, tape, tools)
    response = await agent.run(question)
    return getattr(response, "text", None), []


def last_user_text(call: dict[str, Any]) -> str:
    """Return the text of the last user message of a recorded call."""
    for message in reversed(call.get("messages") or []):
        if message["role"] == "user":
            return " ".join(c.get("text", "") for c in message["contents"] if c.get("text"))
    return ""


def restart_index(calls: list[dict[str, Any]]) -> int:
    """Return the first call of the last progress-ledger request of a recorded run.

    The retries of the library of the same request have the same input; if
    the run ended with no final-answer call, the point after the last call.
    """
    manager_calls = [c for c in calls if c["agent"] == MANAGER]
    ledger = [c for c in manager_calls if LEDGER_ASK in last_user_text(c)]
    final = [
        c
        for c in manager_calls
        if "provide the final answer to the original request" in last_user_text(c)
    ]
    if not final or not ledger:
        return len(calls)
    last = ledger[-1]
    j = last["i"]
    while (
        j - 1 >= 0
        and calls[j - 1]["agent"] == MANAGER
        and calls[j - 1]["input_sha256"] == last["input_sha256"]
    ):
        j -= 1
    return j


def first_member_index(calls: list[dict[str, Any]]) -> int:
    """Return the first call of a member; if there is none, the point after the last call."""
    return next((c["i"] for c in calls if c["agent"] in MEMBERS), len(calls))


def classify_error(exc: BaseException) -> str:
    """Return the class of an error: context_exceeded, tool_call_unparsable, technical or other."""
    s = repr(exc).lower()
    if "context" in s and ("exceed" in s or "size" in s or "too long" in s):
        return "context_exceeded"
    if "parse" in s and "tool" in s:
        return "tool_call_unparsable"
    if any(
        w in s for w in ("connect", "timeout", "remoteprotocol", "502", "503", "504", "connection")
    ):
        return "technical"
    return "other"


def continuation_point(record: dict[str, Any]) -> int | None:
    """Return the first call made live that failed for a full context or an unparsable tool call."""
    return next(
        (
            c["i"]
            for c in record.get("calls") or []
            if c.get("served") == "error" and c.get("error_class") in CONT_CLASSES
        ),
        None,
    )


def load_stopped(path: str, out: str) -> tuple[dict[str, Any], int]:
    """Return a stopped run to continue and its continuation point.

    Raises:
        SystemExit: If the run cannot be continued here.
    """
    if Path(path).resolve() == Path(out).resolve():
        raise SystemExit("--continue-from: the output would overwrite the stopped run")
    with gzip.open(path, "rt") as handle:
        record = json.load(handle)
    f = continuation_point(record)
    if f is None:
        raise SystemExit(
            "--continue-from: no call failed live for a full context or an unparsable tool call"
        )
    if record.get("model") != MODEL:
        raise SystemExit(
            f"--continue-from: the stopped run used model {record.get('model')}, this runner "
            f"serves {MODEL}"
        )
    if [c.get("i") for c in record["calls"]] != list(range(len(record["calls"]))):
        raise SystemExit("--continue-from: the call indices of the stopped run are not 0..n-1")
    return record, f


def server_props(base_url: str) -> dict[str, Any]:
    """Return what the server says about itself (``GET /props``): slot context, slots, build."""
    import urllib.request

    root = base_url.rstrip("/")
    root = root[:-3] if root.endswith("/v1") else root
    try:
        with urllib.request.urlopen(root + "/props", timeout=60) as response:
            props = json.loads(response.read().decode())
        generation = props.get("default_generation_settings") or {}
        return {
            "n_ctx": generation.get("n_ctx", props.get("n_ctx")),
            "total_slots": props.get("total_slots"),
            "build_info": props.get("build_info"),
            "model_path": props.get("model_path"),
            "model_alias": props.get("model_alias"),
        }
    except Exception as exc:  # the caller refuses a missing context
        return {"n_ctx": None, "error": repr(exc)[:300]}


def start_continuation(
    record: dict[str, Any], tape: Tape, stopped: dict[str, Any], path: str, base_url: str
) -> dict[str, Any]:
    """Check that the arguments rebuild the stopped run; serve it up to f, then go live.

    Raises:
        SystemExit: If the arguments, the restart point or the server differ.
    """
    f = continuation_point(stopped)
    diff = [k for k in CONT_SAME if record.get(k) != stopped.get(k)]
    if diff:
        raise SystemExit(
            "--continue-from: the arguments do not rebuild the stopped run: " + ", ".join(diff)
        )
    if f < tape.live_from:
        raise SystemExit(
            "--continue-from: the continuation point precedes the restart point of the branch"
        )
    props = server_props(base_url)
    if props.get("n_ctx") != CONT_N_CTX:
        raise SystemExit(
            f"--continue-from: the server reports a context of {props.get('n_ctx')}, not "
            f"{CONT_N_CTX}: {props.get('error', '')}"
        )
    tape.recorded_calls = stopped["calls"]
    tape.recorded_tools = stopped.get("tools") or []
    tape.live_from = f
    tape.max_tokens_at = {f: CONT_MAX_TOKENS}
    failed = stopped["calls"][f]
    return {
        "of": path,
        "of_sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
        "of_status": stopped.get("status"),
        "of_error_class": stopped.get("error_class"),
        "at": f,
        "agent": failed["agent"],
        "cause": failed.get("error_class"),
        "error": str(failed.get("error"))[:500],
        "max_tokens_at": CONT_MAX_TOKENS,
        "max_tokens_after": MAX_TOKENS,
        "server": props,
        "t0": time.time(),
    }


def _call_errors(calls: list[dict[str, Any]]) -> dict[str, int]:
    errors = [c for c in calls if c["served"] == "error"]
    return {
        "context_exceeded": sum(1 for c in errors if c.get("error_class") == "context_exceeded"),
        "technical": sum(1 for c in errors if c.get("error_class") == "technical"),
        "other": sum(
            1 for c in errors if c.get("error_class") not in ("context_exceeded", "technical")
        ),
    }


def _replay_checks(calls: list[dict[str, Any]], tools: list[dict[str, Any]]) -> dict[str, int]:
    replayed = [c for c in calls if c["served"] in ("replay", "replay-error")]
    in_prefix = [t for t in tools if t["served"] not in ("live", "limit")]
    return {
        "replayed": len(replayed),
        "identical": sum(1 for c in replayed if c.get("same_input")),
        "tools_in_prefix": len(in_prefix),
        "tools_in_prefix_identical": sum(1 for t in in_prefix if t.get("same_as_recorded")),
    }


def _usage_total(calls: list[dict[str, Any]]) -> dict[str, int]:
    live = [c for c in calls if c.get("served") == "live"]
    keys = ("input_token_count", "output_token_count", "total_token_count")
    return {k: sum(c.get("usage", {}).get(k, 0) or 0 for c in live) for k in keys}


def splice_continuation(
    stopped: dict[str, Any], record: dict[str, Any], tape: Tape, info: dict[str, Any]
) -> dict[str, Any]:
    """Return the stopped run as if it had gone on.

    Its calls 0..f-1 and the tools after them as it recorded them, then the
    calls and tools of this run from f on; its header; the outcome of this run;
    totals recomputed on the merged calls.
    """
    f = info.pop("at")
    t0 = info.pop("t0")
    own = [c for c in tape.calls if c["i"] < f]
    replayed = [c for c in own if c["served"] in ("replay", "replay-error")]
    synthetic = [c for c in own if c["served"] == "synthetic"]
    own_tools = [t for t in tape.tools if t["after_call"] < f]
    rec_tools = [t for t in stopped.get("tools") or [] if t["after_call"] < f]
    at = next((c for c in tape.calls if c["i"] == f), None)
    prefix = {
        "calls": f,
        "served": len(own),
        "replayed": len(replayed),
        "identical": sum(1 for c in replayed if c.get("same_input")),
        "replayed_failures": sum(1 for c in replayed if c["served"] == "replay-error"),
        "synthetic": len(synthetic),
        "synthetic_identical": sum(
            1
            for c in synthetic
            if stopped["calls"][c["i"]].get("served") == "synthetic"
            and stopped["calls"][c["i"]].get("input_sha256") == c["input_sha256"]
        ),
        "tools_recorded": len(rec_tools),
        "tools": len(own_tools),
        "tools_identical": sum(1 for t in own_tools if t.get("same_as_recorded")),
        "first_live_call": next(
            (c["i"] for c in tape.calls if c["served"] in ("live", "error")), None
        ),
    }
    recorded_synthetic = sum(1 for c in stopped["calls"][:f] if c.get("served") == "synthetic")
    prefix["identical_all"] = (
        len(own) == f
        and prefix["identical"] == prefix["replayed"]
        and prefix["synthetic_identical"] == prefix["synthetic"] == recorded_synthetic
        and prefix["tools"] == prefix["tools_recorded"] == prefix["tools_identical"]
        and prefix["first_live_call"] == f
    )
    calls = list(stopped["calls"][:f]) + [c for c in tape.calls if c["i"] >= f]
    tools = [t for t in stopped.get("tools") or [] if t["after_call"] < f] + [
        t for t in tape.tools if t["after_call"] >= f
    ]
    stopped_wire = stopped.get("wire") or []
    n_requests = sum(1 for c in stopped["calls"][:f] if c.get("served") in ("live", "error"))
    cut, seen = len(stopped_wire), 0
    for j, w in enumerate(stopped_wire):
        if w.get("dir") == "req":
            if seen == n_requests:
                cut = j
                break
            seen += 1
    outcome = ("status", "error_class", "error", "traceback", "seconds", "final",
               "terminated_by_limit", "events")  # fmt: skip
    out = {k: v for k, v in stopped.items() if k not in (*outcome, "continuation")}
    for k in (*outcome, "guardia_contesto", "limite_libreria"):
        if k in record:
            out[k] = record[k]
    out.update(
        {
            "calls": calls,
            "tools": tools,
            "wire": stopped_wire[:cut] + record["wire"],
            "finished": record["finished"],
        }
    )
    if "deliveries" in stopped or "deliveries" in record:
        out["deliveries"] = [d for d in stopped.get("deliveries") or [] if d["call"] < f] + [
            d for d in record.get("deliveries") or [] if d["call"] >= f
        ]
    if "edit_errors" in record:
        out["edit_errors"] = record["edit_errors"]
    if "synthetic_calls" in stopped or "synthetic_calls" in record:
        out["synthetic_calls"] = sum(1 for c in calls if c["served"] == "synthetic")
    out.update(
        {
            "usage_total": _usage_total(calls),
            "call_errors": _call_errors(calls),
            "replay_checks": _replay_checks(calls, tools),
        }
    )
    wire_cap = next(
        (
            w.get("max_completion_tokens") or w.get("max_tokens")
            for w in record["wire"]
            if w.get("dir") == "req"
        ),
        None,
    )
    out["continuation"] = {
        **info,
        "at": f,
        "seed_at": (at or {}).get("seed"),
        "wire_max_tokens_at": wire_cap,
        "prefix": prefix,
        "wire_from_stopped": cut,
        "argv": record["argv"],
        "host": record["host"],
        "base_url": record["base_url"],
        "started": record["started"],
        "finished": record["finished"],
        "seconds": round(time.time() - t0, 1),
        "status": record.get("status"),
        "tool_guard": record.get("tool_guard"),
        "corsa_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "server_sh_sha256": (
            hashlib.sha256(SERVER_SCRIPT.read_bytes()).hexdigest()
            if SERVER_SCRIPT.exists()
            else None
        ),
    }
    if not prefix["identical_all"]:
        out.update(
            {
                "status": "error",
                "error_class": "continuation_prefix_differs",
                "error": "the prefix of the stopped run did not replay identically: "
                + json.dumps(prefix),
            }
        )
    return out


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the arguments of one run."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--arm", required=True, choices=sorted(ARMS))
    parser.add_argument("--question", type=int)
    parser.add_argument("--rep", type=int, default=1)
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--source", help="recorded team run (branch)")
    parser.add_argument("--branch", help="branch label, [a-z0-9+_-]+; enters the seed")
    parser.add_argument("--cont", type=int, default=1)
    parser.add_argument("--restart", choices=sorted(RESTARTS), default="last_ledger")
    parser.add_argument(
        "--notice-file",
        help="coordinator delivery: inserted before the last message of every live "
        "coordinator call",
    )
    parser.add_argument("--member-delivery", choices=sorted(MEMBER_DELIVERIES))
    parser.add_argument("--coord-board", choices=sorted(COORDINATOR_BOARDS))
    parser.add_argument(
        "--extra-turn",
        action="store_true",
        help="answer the last progress-ledger request with a synthetic ledger (one more turn)",
    )
    parser.add_argument("--turn-date", default=TODAY, help="the date in the extra turn")
    parser.add_argument("--config", help="a configuration file of the system, recorded in the run")
    parser.add_argument(
        "--force-restart", type=int, help="test only: restart index for a branch, under runs/test/"
    )
    parser.add_argument("--question-text", help="test only: a question outside the benchmark")
    parser.add_argument("--docs-file", help="test only: the page collection for --question-text")
    parser.add_argument(
        "--team", action="store_true", help="arm test: the team (default: single agent)"
    )
    parser.add_argument(
        "--data",
        required=True,
        help="directory with questions.jsonl and pages/NNN.json (prepare_data.py)",
    )
    parser.add_argument(
        "--base-url",
        default=os.environ.get("WEB_TEAM_BASE_URL", "http://127.0.0.1:8080/v1"),
        help="OpenAI-compatible endpoint of the llama.cpp server",
    )
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--continue-from",
        help="a stopped run to continue from its first full-context or unparsable call",
    )
    parser.add_argument(
        "--threshold-probe",
        action="store_true",
        help="probe the context guard at its bound after the run (record block sonda_soglia)",
    )
    parser.add_argument("--guard", type=Path, default=HERE / "config" / "guard.json")
    parser.add_argument("--corrections", type=Path, default=HERE / "config" / "corrections.json")
    parser.add_argument("--prompts", type=Path, default=HERE / "prompts" / "agents.json")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="build and print the configuration of the run without contacting the server",
    )
    return parser.parse_args(argv)


def load_question(data: Path, index: int) -> tuple[str, list[dict[str, Any]]]:
    """Return the question and the saved pages of one SealQA question."""
    question = next(
        row
        for row in (
            json.loads(line)
            for line in (data / "questions.jsonl").read_text(encoding="utf-8").splitlines()
        )
        if row["index"] == index
    )
    pages = json.loads((data / "pages" / f"{index:03d}.json").read_text(encoding="utf-8"))["docs"]
    return question["question"], pages


def dry_configuration(
    record: dict[str, Any], index: web_tools.DocIndex, rounds: int
) -> dict[str, Any]:
    """Return the configuration of a run as the runner would use it, without any call."""
    arm = record["arm"]
    out: dict[str, Any] = {
        "record_header": {k: v for k, v in record.items() if k != "question"},
        "pages": len(index.ids),
        "parts": len(index.parts),
        "sampling": SAMPLING,
        "server_build": SERVER_BUILD,
        "guard": {
            "context_tokens": GUARD_C,
            "tool_reserve_tokens": GUARD_R,
            "minimum_output_tokens": GUARD_MIN,
            "space_per_call": GUARD_SPACE,
            "prompt_max": GUARD_PROMPT_MAX,
            "max_tokens": MAX_TOKENS,
            "library_max_iterations": LIB_MAX_ITER,
        },
        "first_seed": seed_for(record["question_key"], arm, record["rep"], NATURAL_BRANCH, 0, 0),
    }
    if arm in ("squadra", "ramo") or (arm == "prova" and record.get("team")):
        prompts = dict(PROMPTS["team"])
        if CORR.get("coder_offline_sentence"):
            prompts["coder_description"] = prompts["coder_description"] + F6_TEXT
        out["team"] = {
            "agents": ["ResearcherAgent", "CoderAgent", MANAGER],
            "tools": {
                "ResearcherAgent": ["search_documents", "read_document"],
                "CoderAgent": ["run_python"],
            },
            "prompts": prompts,
            "progress_ledger_sentence": F5_TEXT if CORR.get("request_satisfied_sentence") else None,
            "max_round_count": rounds,
            "max_stall_count": 3,
            "max_reset_count": 2,
            "progress_ledger_retry_count": LEDGER_ATTEMPTS,
        }
    else:
        key = "closed_book" if arm == "chiuso" else "single_agent"
        out["single_agent"] = {
            "instructions": PROMPTS[key]["instructions"],
            "tools": [] if arm == "chiuso" else list(TOOL_NAMES),
        }
    return out


def main(argv: Sequence[str] | None = None) -> None:
    """Run one arm on one question and write its record."""
    a = parse_args(argv)
    configure(a.guard, a.corrections, a.prompts)
    arm = ARMS[a.arm]
    restart = RESTARTS[a.restart]
    member_delivery = MEMBER_DELIVERIES.get(a.member_delivery) if a.member_delivery else None
    coord_board = COORDINATOR_BOARDS.get(a.coord_board) if a.coord_board else None
    stopped, cont_info = load_stopped(a.continue_from, a.out) if a.continue_from else (None, None)
    if arm == "ramo" and (
        not a.branch
        or not BRANCH_LABEL.match(a.branch)
        or a.branch == NATURAL_BRANCH
        or a.cont not in (1, 2, 3)
    ):
        raise SystemExit(
            f"a branch needs --branch [a-z0-9+_-]+ (not {NATURAL_BRANCH!r}) and --cont 1, 2 or 3"
        )
    if a.extra_turn and (
        arm != "ramo" or restart != "ultima_scheda" or a.force_restart is not None
    ):
        raise SystemExit(
            "--extra-turn only for a branch restarted at the last progress-ledger request"
        )
    if arm != "ramo" and (
        a.notice_file or member_delivery or coord_board or restart != "ultima_scheda"
    ):
        raise SystemExit("deliveries and --restart only for a branch")
    out = Path(a.out)
    if not a.dry_run:
        out.parent.mkdir(parents=True, exist_ok=True)
    in_test_dir = TEST_DIR in str(out.resolve())
    data = Path(a.data)
    record: dict[str, Any] = {
        "started": now(),
        "arm": arm,
        "model": MODEL,
        "base_url": a.base_url,
        "argv": list(argv) if argv is not None else sys.argv[1:],
        "kit_release_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "prompts_sha256": PROMPTS_SHA,
        "host": os.uname().nodename,
        "kit": KIT,
        "correzioni": CORR,
        "correzioni_sha256": CORR_SHA,
        "max_tokens_run": MAX_TOKENS,
    }
    if a.config:
        config_bytes = Path(a.config).read_bytes()
        record.update(
            {
                "config": json.loads(config_bytes),
                "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
            }
        )
    source = None
    if arm == "ramo":
        with gzip.open(a.source, "rt") as handle:
            source = json.load(handle)
        if source["arm"] not in ("squadra", "prova", "ramo") or source.get("status") != "ok":
            raise SystemExit("a branch starts from a completed team run or a completed branch")
        a.question, a.rep = source["question_index"], source["rep"]
    if a.question_text or (source is not None and source.get("question_text_test")):
        if not in_test_dir:
            raise SystemExit(f"test questions only under {TEST_DIR}")
        question = a.question_text or source["question"]
        docs_file = a.docs_file or source["docs_file"]
        docs = json.loads(Path(docs_file).read_text(encoding="utf-8"))["docs"]
        qkey: object = "prova-" + hashlib.sha256(question.encode()).hexdigest()[:12]
    else:
        question, docs = load_question(data, a.question)
        docs_file, qkey = None, a.question
    index = web_tools.DocIndex([web_tools.Page.from_mapping(d) for d in docs])
    if (
        source is not None
        and not (a.question_text or source.get("question_text_test"))
        and (question != source["question"] or sha_json(docs) != source["docs_sha256"])
    ):
        raise SystemExit("question or pages differ from the recorded run")
    record.update(
        {
            "question_index": a.question,
            "question_key": qkey,
            "question": question,
            "rep": a.rep,
            "question_text_test": docs_file is not None,
            "docs_file": docs_file,
            "docs_sha256": sha_json(docs),
        }
    )
    if a.dry_run:
        if arm == "prova":
            record["team"] = a.team
        rounds = source["rounds"] + (4 if restart == "ultima_scheda" else 0) if source else a.rounds
        print(json.dumps(dry_configuration(record, index, rounds), indent=1, ensure_ascii=False))
        return
    tape = Tape((qkey, arm, a.rep, NATURAL_BRANCH, 0))
    code = 0
    t0 = time.time()
    try:
        if arm == "ramo":
            if a.force_restart is not None:
                live_from = a.force_restart
            elif restart == "primo_membro":
                live_from = first_member_index(source["calls"])
            else:
                live_from = restart_index(source["calls"])
            if a.force_restart is not None and not in_test_dir:
                raise SystemExit(f"--force-restart only under {TEST_DIR}")
            notice = (
                Path(a.notice_file).read_text(encoding="utf-8").strip() if a.notice_file else None
            )
            source_meta = {"question": question, "started": source.get("started", "")}
            member_text = {
                None: None,
                "neutro": deliveries.TEXTS["member_neutral"],
                "domanda": deliveries.question_for_member(source_meta, with_date=False),
                "domanda_data": deliveries.question_for_member(source_meta, with_date=True),
            }[member_delivery]
            board_seed = (
                20261121 + (a.question if isinstance(a.question, int) else 0) * 10 + (a.rep or 0)
            )
            rounds = source["rounds"] + (4 if restart == "ultima_scheda" else 0)
            if source.get("arm") == "ramo" and member_delivery is not None:
                # A branch of a branch keeps the member delivery of its source word for word
                # (for the question with the date, the date of the original run).
                if source.get("member_delivery") != member_delivery or not source.get(
                    "member_text"
                ):
                    raise SystemExit(
                        "the member delivery differs from the one of the source branch"
                    )
                member_text = source["member_text"]
            if source.get("arm") == "ramo" and (coord_board or None) != (
                source.get("coord_board") or None
            ):
                raise SystemExit("the coordinator board differs from the one of the source branch")
            tape = Tape(
                (qkey, "squadra", a.rep, a.branch, a.cont),
                recorded=source,
                live_from=live_from,
                notice=notice,
                member_text=member_text,
                board=coord_board,
                board_seed=board_seed,
                question=question,
                meta={d["id"]: d for d in docs},
            )
            if a.extra_turn:
                if live_from >= len(source["calls"]):
                    raise SystemExit(
                        "no last progress-ledger request before a final answer: no extra turn"
                    )
                instruction = extra_turn_instruction(question, a.turn_date)
                ltext = ledger_text(instruction)
                tape.synthetic[live_from] = {"agent": MANAGER, "text": ltext}
                tape.deliveries.append(
                    {
                        "call": live_from,
                        "recipient": "ResearcherAgent",
                        "kind": "turno_in_piu",
                        "sha256": hashlib.sha256(instruction.encode()).hexdigest(),
                        "chars": len(instruction),
                        "via": "synthetic progress ledger of the coordinator",
                        "ledger_sha256": hashlib.sha256(ltext.encode()).hexdigest(),
                        "ledger_chars": len(ltext),
                    }
                )
                record["extra_turn"] = {
                    "at": live_from,
                    "date": a.turn_date,
                    "instruction": instruction,
                    "instruction_sha256": hashlib.sha256(instruction.encode()).hexdigest(),
                    "ledger_sha256": hashlib.sha256(ltext.encode()).hexdigest(),
                    "extra_rounds": 4,
                }
            record.update(
                {
                    "branch": a.branch,
                    "cont": a.cont,
                    "restart": restart,
                    "live_from": live_from,
                    "notice": notice,
                    "notice_sha256": hashlib.sha256(notice.encode()).hexdigest()
                    if notice
                    else None,
                    "member_delivery": member_delivery,
                    "member_text": member_text,
                    "coord_board": coord_board,
                    "board_seed": board_seed if coord_board == "bacheca_a_caso" else None,
                    "rounds": rounds,
                    "source_sha256": hashlib.sha256(Path(a.source).read_bytes()).hexdigest(),
                    "source_final": source.get("final"),
                }
            )
            if stopped is not None:
                cont_info = start_continuation(record, tape, stopped, a.continue_from, a.base_url)
            t0 = time.time()
            final, events = asyncio.run(run_team(question, index, a.base_url, tape, rounds))
        elif arm == "squadra" or (arm == "prova" and a.team):
            record["rounds"] = a.rounds
            if stopped is not None:
                cont_info = start_continuation(record, tape, stopped, a.continue_from, a.base_url)
            t0 = time.time()
            final, events = asyncio.run(run_team(question, index, a.base_url, tape, a.rounds))
        else:
            if arm == "chiuso" and a.rep not in (1, 2, 3):
                raise SystemExit("closed book: rep 1, 2 or 3")
            if stopped is not None:
                cont_info = start_continuation(record, tape, stopped, a.continue_from, a.base_url)
            t0 = time.time()
            final, events = asyncio.run(
                run_single(question, index, a.base_url, tape, tools=(arm != "chiuso"))
            )
        record.update(
            {
                "status": "ok",
                "seconds": round(time.time() - t0, 1),
                "final": final,
                "terminated_by_limit": bool(final and final.startswith(TERMINATION_PREFIX)),
                "events": events,
            }
        )
        swallowed = [
            c
            for c in tape.calls
            if c.get("served") == "error" and c.get("error_class") == "technical"
        ]
        if swallowed:  # a server or network failure that the library turned into a reset
            record.update(
                {
                    "status": "error",
                    "error_class": "technical",
                    "error": "technical failure inside the run: " + swallowed[0]["error"][:1000],
                }
            )
            code = 3
        elif tape.edit_errors or any(
            i not in {c["i"] for c in tape.calls if c["served"] == "synthetic"}
            for i in tape.synthetic
        ):
            record.update(
                {
                    "status": "error",
                    "error_class": "edit_not_applied",
                    "error": "the extra turn was not applied as planned: "
                    + json.dumps(tape.edit_errors)[:500],
                }
            )
            code = 3
    except SystemExit:
        raise
    except BaseException as exc:  # the record keeps the error; the job runner decides
        record.update(
            {
                "status": "error",
                "error_class": classify_error(exc),
                "error": repr(exc)[:3000],
                "traceback": traceback.format_exc()[-8000:],
            }
        )
        code = 3
    sent = [x["counted"] for x in tape.counts if x["counted"] <= GUARD_PROMPT_MAX]
    record["tool_guard"] = {
        "C": GUARD_C,
        "margin": (
            "1.5 (kit8: tool refused when 3*(P + R + o_res) > 2*C; every live call "
            "prompt + max_tokens <= 2*C//3, max_tokens >= minimo_tetto)"
        ),
        "r_strumento": GUARD_R,
        "riserva_uscita": GUARD_O_RES,
        "minimo_tetto": GUARD_MIN,
        "tetto_massimo": GUARD_O_MAX,
        "spazio_per_chiamata": GUARD_SPACE,
        "guardia_sha256": GUARD_SHA,
        "decisions": len(tape.guard_log),
        "refusals": sum(1 for g in tape.guard_log if g["hit"]),
        "faults": tape.guard_faults,
        "closed_calls": [c["i"] for c in tape.calls if c.get("guard_closed")],
        "log": tape.guard_log,
        "prompt_max": GUARD_PROMPT_MAX,
        "contesto": tape.context_guard,
        "conteggi": len(tape.counts),
        "conteggio_massimo_inviato": max(sent, default=None),
        "conteggio_ms_somma": round(float(sum(x["ms"] for x in tape.counts)), 1),
        "conteggio_ms_massimo": max((x["ms"] for x in tape.counts), default=None),
        "conteggio_guasti": tape.count_faults,
        "max_iterazioni_libreria": LIB_MAX_ITER,
        "limite_libreria": tape.library_cap,
    }
    at_cap = [c for c in tape.calls if c.get("served") == "rifatta"]
    ledger_calls = [
        c
        for c in tape.calls
        if c.get("served") in ("live", "rifatta", "error")
        and c.get("agent") == MANAGER
        and LEDGER_ASK in last_user_text(c)
    ]
    record["tentativi"] = {
        "al_tetto_primi": len(at_cap),
        "al_tetto_secondi": sum(
            1
            for c in tape.calls
            if c.get("served") == "live"
            and "ritenta_di" in c
            and "length" in str(c.get("finish_reason")).lower()
        ),
        "scheda_richieste": len(ledger_calls),
        "scheda_con_schema": sum(1 for c in ledger_calls if c.get("schema_scheda")),
        "scheda_nuovi_tentativi_libreria": sum(
            1
            for x, y in itertools.pairwise(ledger_calls)
            if y["input_sha256"] == x["input_sha256"] and "ritenta_di" not in y
        ),
        "scheda_tentativi_libreria": LEDGER_ATTEMPTS,
        "ritenta_al_tetto": RETRY_AT_CAP,
    }
    guard_count_faults = [f for f in tape.count_faults if f["kind"] != "transport"]
    swallowed_technical = any(
        c.get("served") == "error" and c.get("error_class") == "technical" for c in tape.calls
    )
    cut = cut_tool_call_500(tape)
    if guard_count_faults:  # a prompt count that failed or differs from the usage of the server
        record.update(
            {
                "status": "error",
                "error_class": (
                    "guard_count_mismatch"
                    if any(f["kind"] == "mismatch" for f in guard_count_faults)
                    else "guard_count_failed"
                ),
                "error": "prompt count: " + json.dumps(tape.count_faults)[:500],
            }
        )
        code = 3
    elif cut is not None and not swallowed_technical:  # the cut tool call of the model, not redone
        record.update(
            {
                "status": "error",
                "error_class": "tool_call_unparsable",
                "error": "tool call cut by the output cap, then HTTP 500 on /apply-template: "
                + json.dumps(cut)[:500],
            }
        )
        code = 3
    elif tape.count_faults or (tape.context_guard is not None and swallowed_technical):
        # A server failure while counting, or a full-context run after a swallowed server
        # failure: technical in both systems, redone by the job runner.
        record.update(
            {
                "status": "error",
                "error_class": "technical",
                "error": "technical failure: "
                + json.dumps(tape.count_faults or tape.context_guard)[:500],
            }
        )
        code = 3
    elif tape.context_guard is not None:  # the run ended with a full context
        record.update(
            {
                "status": "error",
                "error_class": "contesto",
                "error": "context guard: " + json.dumps(tape.context_guard)[:500],
            }
        )
        code = 3
    if tape.guard_faults:  # a guard without the usage of the server is a fault of the run
        record.update(
            {
                "status": "error",
                "error_class": (
                    "guard_unknown_tool"
                    if any(f.get("kind") == "strumento_sconosciuto" for f in tape.guard_faults)
                    else "guard_usage_missing"
                ),
                "error": "context guard without server usage: "
                + json.dumps(tape.guard_faults)[:500],
            }
        )
        code = 3
    record["guardia_contesto"] = (
        tape.context_guard is not None and record.get("error_class") == "contesto"
    )
    record["limite_libreria"] = bool(tape.library_cap)
    if LIMIT:  # team runs only
        record.update(
            {
                k: LIMIT.get(k)
                for k in ("limite", "risposta_al_limite", "round_al_limite", "ripartenze_al_limite")
            }
        )
    record["server_props"] = _PROPS.get("server")
    record.update(
        {
            "calls": tape.calls,
            "tools": tape.tools,
            "wire": tape.wire,
            "finished": now(),
            "deliveries": tape.deliveries,
            "edit_errors": tape.edit_errors,
            "synthetic_calls": sum(1 for c in tape.calls if c["served"] == "synthetic"),
            "usage_total": _usage_total(tape.calls),
            "call_errors": _call_errors(tape.calls),
            "replay_checks": _replay_checks(tape.calls, tape.tools),
        }
    )
    if stopped is not None:
        if cont_info is None:
            raise SystemExit(
                "--continue-from: the run failed before the continuation started: "
                + str(record.get("error"))[:1000]
            )
        record = splice_continuation(stopped, record, tape, cont_info)
        code = 0 if record["status"] == "ok" else 3
    if a.threshold_probe:  # after the run, on the same server; the status of the run is unchanged
        record["sonda_soglia"] = asyncio.run(threshold_probe(a.base_url, tape))
    tmp = out.with_suffix(out.suffix + ".tmp")
    with gzip.open(tmp, "wt") as handle:
        json.dump(record, handle, ensure_ascii=False, default=str)
    tmp.replace(out)
    summary = {
        "out": str(out),
        "status": record["status"],
        "error_class": record.get("error_class"),
        "seconds": record.get("seconds"),
        "calls": len(tape.calls),
        "tools": len(tape.tools),
        "final": (record.get("final") or "")[:200],
    }
    print(json.dumps(summary))
    sys.exit(code)


if __name__ == "__main__":
    main()

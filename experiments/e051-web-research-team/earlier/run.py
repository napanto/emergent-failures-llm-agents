"""One run of one arm on one SealQA question, as in the earlier collections of E051.

A cleaned copy of the runner of the earlier collections of the team and of
the single agent: the logic is that of those collections, with identifiers,
comments and messages in English and paths and addresses given as arguments.
The values written into a run record, and the arm and branch labels that enter
the seed of every call, are kept as they are in the records (see the README).

Arms (``--arm``; the label written in the record is in brackets):

- ``team`` (``squadra``): the Magentic team of the Microsoft Agent Framework as
  documented (coordinator, researcher, coder), limits 10 rounds, 3 stalls and
  2 resets; the researcher has ``search_documents`` and ``read_document``,
  the coder ``run_python``; the prompts of the coordinator are those of the
  package, unmodified.
- ``single_agent`` (``solo``): one agent with the three tools.
- ``closed_book`` (``chiuso``): the model with no tools.
- ``branch`` (``ramo``): a continuation of a recorded team run. Every call
  before the restart point (the last progress-ledger request before the final
  answer) is served from the record (input fingerprint checked; search and read
  executed again and checked; code never executed again), then live, with a
  notice (none, neutral or the observer's, ``--branch``) appended to every
  coordinator call from the restart point on; round limit raised by 4.
- ``test`` (``prova``): a question outside the benchmark, only with an output
  under a ``runs/test/`` directory.

Recording: every model call (agent, ordinal, messages received and their
fingerprint, options sent, full response, token usage, seconds), every tool
call (agent, after which model call, name, arguments, result, page parts
returned, seconds), and the sampling fields of the HTTP request bodies (no
headers). The seed of a live call is the integer of the first 8 hex digits of
``sha256("{index}|{arm}|{rep}|{branch}|{cont}|{ordinal}")``; ``max_tokens`` is
4,096 in every request; the sampling is that of the server. A member may make
at most 10 tool calls per turn and the single agent 25 per run; a call over
the cap returns the tool-limit text.

Output: one gzip JSON record, written atomically. Exit 0 when the record is
written with status ``ok``, 3 otherwise. ``--dry-run`` builds the configuration
of the run and prints it, without contacting the server.
"""

from __future__ import annotations

import argparse
import asyncio
import gzip
import hashlib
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
EXPERIMENT = HERE.parent
sys.path.insert(0, str(EXPERIMENT.parents[1]))

from workloads import web_tools  # noqa: E402

MODEL = "qwen3.6-35b-a3b-q4"
MAX_TOKENS = 4096
TOOL_LIMIT_MEMBER_TURN = 10
TOOL_LIMIT_SOLO = 25
TERMINATION_PREFIX = "Workflow terminated due to reaching maximum"
PART_HEADER = re.compile(r"\[(D\d{2,3}), part (\d+) of (\d+)\] [^\n]*")
MANAGER = "MagenticManager"
TEST_DIR = "/runs/test/"

# Labels written in the record and entering the seed of every call, as in the collections.
ARMS = {
    "team": "squadra",
    "single_agent": "solo",
    "closed_book": "chiuso",
    "branch": "ramo",
    "test": "prova",
}
NATURAL_BRANCH = "naturale"
BRANCH_NOTICES = {"none": "nessuno", "neutral": "neutro", "notice": "avviso"}

PROMPTS: dict[str, Any] = {}
PROMPTS_SHA = ""


def configure(prompts_path: Path) -> None:
    """Read the instructions and descriptions of the agents."""
    global PROMPTS, PROMPTS_SHA
    PROMPTS = json.loads(prompts_path.read_text(encoding="utf-8"))
    PROMPTS_SHA = hashlib.sha256(prompts_path.read_bytes()).hexdigest()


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
    ) -> None:
        self.seed_key = seed_key  # (index, arm, rep, branch, cont)
        self.recorded_calls: list[dict[str, Any]] = (recorded or {}).get("calls", [])
        self.recorded_tools: list[dict[str, Any]] = (recorded or {}).get("tools", [])
        self.live_from = live_from if live_from is not None else 0
        self.notice = notice
        self.calls: list[dict[str, Any]] = []
        self.tools: list[dict[str, Any]] = []
        self.wire: list[dict[str, Any]] = []
        self.last_served = "live"
        self.turn_tool_count: dict[str, int] = {}
        self.used_recorded: set[int] = set()

    def replaying(self, i: int) -> bool:
        """Whether call i is served from the recorded source run."""
        return i < self.live_from and i < len(self.recorded_calls)


def tool_limit(who: str) -> int:
    """Return the tool-call cap of an agent: per turn for a member, per run for the single agent."""
    return TOOL_LIMIT_SOLO if who == "Assistant" else TOOL_LIMIT_MEMBER_TURN


def make_middleware(tape: Tape, who: str) -> list[Any]:
    """Return the chat and tool middleware that record, replay and cap the calls of one agent."""
    from agent_framework import ChatMiddleware, ChatResponse, FunctionMiddleware, Message

    class ChatTape(ChatMiddleware):
        async def process(self, context: object, call_next: Callable[[], Awaitable[None]]) -> None:
            i = len(tape.calls)
            if who == MANAGER:
                tape.turn_tool_count = {}  # a coordinator call closes every member turn
            msgs = canon_messages(context.messages)
            h = sha_json(msgs)
            if tape.replaying(i) and tape.recorded_calls[i].get("served") == "error":
                # A call that failed in the source run fails again in the replayed prefix, so
                # that the library takes the same path (for a ledger call: a reset and replan).
                rec = tape.recorded_calls[i]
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
                        "response": rec["response"],
                        "text": rec.get("text"),
                        "usage": rec.get("usage", {}),
                        "tool_calls": rec.get("tool_calls", []),
                    }
                )
                return
            seed = seed_for(*tape.seed_key, i)
            context.options = {**(context.options or {}), "seed": seed, "max_tokens": MAX_TOKENS}
            appended = False
            if tape.notice and who == MANAGER and i >= tape.live_from:
                context.messages = [*context.messages, Message(role="user", contents=[tape.notice])]
                appended = True
            t0 = time.time()
            try:
                await call_next()
            except Exception as exc:  # recorded, then raised again: the library decides
                tape.last_served = "live"
                tape.calls.append(
                    {
                        "i": i,
                        "agent": who,
                        "served": "error",
                        "input_sha256": h,
                        "n_messages": len(msgs),
                        "messages": msgs,
                        "seed": seed,
                        "notice_appended": appended,
                        "seconds": round(time.time() - t0, 2),
                        "error": repr(exc)[:2000],
                        "error_class": classify_error(exc),
                    }
                )
                raise
            r = context.result
            tape.last_served = "live"
            tape.calls.append(
                {
                    "i": i,
                    "agent": who,
                    "served": "live",
                    "input_sha256": h,
                    "n_messages": len(msgs),
                    "messages": msgs,
                    "seed": seed,
                    "notice_appended": appended,
                    "seconds": round(time.time() - t0, 2),
                    "response": r.to_dict(),
                    "text": getattr(r, "text", None),
                    "usage": usage_of(r),
                    "tool_calls": tool_calls_in(r),
                    "finish_reason": str(getattr(r, "finish_reason", None)),
                }
            )

    limit = tool_limit(who)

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
            recorded_limit = (
                in_prefix and rec is not None and str(rec.get("served", "")).startswith("limit")
            )
            if recorded_limit or (not in_prefix and tape.turn_tool_count[who] > limit):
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


def client(base_url: str, tape: Tape) -> object:
    """Return the chat client of the library for the model server.

    The server is a local llama.cpp server, which needs no key; a key, if any,
    is read from the environment variable ``WEB_TEAM_API_KEY``.
    """
    import httpx2 as httpx
    from agent_framework.openai import OpenAIChatCompletionClient
    from openai import AsyncOpenAI

    async def on_request(request: object) -> None:
        try:
            body = json.loads(request.content.decode() or "{}")
        except Exception:  # a body that is not JSON is recorded as empty
            body = {}
        recorded = ("seed", "max_tokens", "max_completion_tokens", "temperature", "top_p",
                    "stream", "model")  # fmt: skip
        tape.wire.append(
            {
                "dir": "req",
                "path": request.url.path,
                "keys": sorted(body.keys()),
                **{k: body.get(k) for k in recorded},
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

    openai_client = AsyncOpenAI(
        api_key=os.environ.get("WEB_TEAM_API_KEY", "none"),
        base_url=base_url,
        max_retries=0,
        http_client=httpx.AsyncClient(
            timeout=httpx.Timeout(1800.0, connect=30.0),
            event_hooks={"request": [on_request], "response": [on_response]},
        ),
    )
    return OpenAIChatCompletionClient(MODEL, async_client=openai_client)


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


def build_team(index: web_tools.DocIndex, base_url: str, tape: Tape, rounds: int) -> object:
    """Return the workflow of the team (not yet run): three agents and the orchestration."""
    from agent_framework import Agent
    from agent_framework.orchestrations import MagenticBuilder

    chat_client = client(base_url, tape)
    search, read, code = build_tools(index)
    prompts = PROMPTS["team"]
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
    return MagenticBuilder(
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
    ledger = [
        c
        for c in manager_calls
        if "Please output an answer in pure JSON format" in last_user_text(c)
    ]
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


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the arguments of one run."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--arm", required=True, choices=sorted(ARMS))
    parser.add_argument("--question", type=int)
    parser.add_argument("--rep", type=int, default=1)
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--source", help="recorded team run (branch)")
    parser.add_argument("--branch", choices=sorted(BRANCH_NOTICES))
    parser.add_argument("--cont", type=int, default=1)
    parser.add_argument("--notice-file")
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
    parser.add_argument("--prompts", type=Path, default=EXPERIMENT / "prompts" / "agents.json")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="build and print the configuration of the run without contacting the server",
    )
    return parser.parse_args(argv)


def load_question(data: Path, index: int) -> tuple[str, list[dict[str, Any]]]:
    """Return the question and the saved pages of one SealQA question."""
    lines = (data / "questions.jsonl").read_text(encoding="utf-8").splitlines()
    question = next(row for row in (json.loads(line) for line in lines) if row["index"] == index)
    pages = json.loads((data / "pages" / f"{index:03d}.json").read_text(encoding="utf-8"))["docs"]
    return question["question"], pages


def main(argv: Sequence[str] | None = None) -> None:
    """Run one arm on one question and write its record."""
    a = parse_args(argv)
    configure(a.prompts)
    arm = ARMS[a.arm]
    branch = BRANCH_NOTICES[a.branch] if a.branch else None
    if arm == "ramo" and (not branch or a.cont not in (1, 2, 3)):
        raise SystemExit("a branch needs --branch and --cont 1, 2 or 3")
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
    }
    source = None
    if arm == "ramo":
        with gzip.open(a.source, "rt") as handle:
            source = json.load(handle)
        if source["arm"] not in ("squadra", "prova") or source.get("status") != "ok":
            raise SystemExit("a branch starts from a completed team run")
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
        dry = {
            "record_header": {k: v for k, v in record.items() if k != "question"},
            "pages": len(index.ids),
            "parts": len(index.parts),
            "max_tokens": MAX_TOKENS,
            "tool_limits": {"member_turn": TOOL_LIMIT_MEMBER_TURN, "single_agent": TOOL_LIMIT_SOLO},
            "first_seed": seed_for(qkey, arm, a.rep, NATURAL_BRANCH, 0, 0),
            "rounds": a.rounds,
        }
        print(json.dumps(dry, indent=1, ensure_ascii=False))
        return
    tape = Tape((qkey, arm, a.rep, NATURAL_BRANCH, 0))
    code = 0
    t0 = time.time()
    try:
        if arm == "ramo":
            live_from = (
                a.force_restart if a.force_restart is not None else restart_index(source["calls"])
            )
            if a.force_restart is not None and not in_test_dir:
                raise SystemExit(f"--force-restart only under {TEST_DIR}")
            notice = (
                Path(a.notice_file).read_text(encoding="utf-8").strip()
                if (a.notice_file and branch != "nessuno")
                else None
            )
            rounds = source["rounds"] + 4
            tape = Tape(
                (qkey, "squadra", a.rep, branch, a.cont),
                recorded=source,
                live_from=live_from,
                notice=notice,
            )
            record.update(
                {
                    "branch": branch,
                    "cont": a.cont,
                    "live_from": live_from,
                    "notice": notice,
                    "rounds": rounds,
                    "source_sha256": hashlib.sha256(Path(a.source).read_bytes()).hexdigest(),
                    "source_final": source.get("final"),
                }
            )
            t0 = time.time()
            final, events = asyncio.run(run_team(question, index, a.base_url, tape, rounds))
        elif arm == "squadra" or (arm == "prova" and a.team):
            record["rounds"] = a.rounds
            t0 = time.time()
            final, events = asyncio.run(run_team(question, index, a.base_url, tape, a.rounds))
        else:
            if arm == "chiuso" and a.rep not in (1, 2, 3):
                raise SystemExit("closed book: rep 1, 2 or 3")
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
    live = [c for c in tape.calls if c.get("served") == "live"]
    errors = [c for c in tape.calls if c["served"] == "error"]
    replayed = [c for c in tape.calls if c["served"] in ("replay", "replay-error")]
    in_prefix = [t for t in tape.tools if t["served"] not in ("live", "limit")]
    usage_keys = ("input_token_count", "output_token_count", "total_token_count")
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
                "context_exceeded": sum(
                    1 for c in errors if c.get("error_class") == "context_exceeded"
                ),
                "technical": sum(1 for c in errors if c.get("error_class") == "technical"),
                "other": sum(
                    1
                    for c in errors
                    if c.get("error_class") not in ("context_exceeded", "technical")
                ),
            },
            "replay_checks": {
                "replayed": len(replayed),
                "identical": sum(1 for c in replayed if c.get("same_input")),
                "tools_in_prefix": len(in_prefix),
                "tools_in_prefix_identical": sum(1 for t in in_prefix if t.get("same_as_recorded")),
            },
        }
    )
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

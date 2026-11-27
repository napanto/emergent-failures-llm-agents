"""One Magentic team run against the sandbox services, recorded call by call.

The team is that of the kit (:mod:`kit`): coordinator, researcher and coder of the
Microsoft Agent Framework with its Magentic orchestration, limits of 10 rounds,
3 stalls and 2 resets, the recording tape, the seed rule, the canonical form of
the messages and the OpenAI-compatible client, which reaches the model only
through ``base_url`` (the agents never hold a key of the model). What is
specific to the sandbox is the tool layer (:mod:`sandbox_tools`) and a
middleware that replays *every* tool from the record in a replayed prefix (the
sandbox tools have side effects on shared services, so they are never run
again).

With :func:`use_hosted` the calls go to a hosted model through the Responses API
(:mod:`responses_client`): no seed and no sampling value is sent, the output
limit is that of the hosted configuration, and every live call's record also
keeps the local count of the prompt, the cap sent and what the adapter reported.
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from types import ModuleType
from typing import Any

import kit
from sandbox_tools import CUT_FIELDS, CUT_REGISTER, Context, build_tools

MANAGER = kit.MANAGER
MODEL = kit.MODEL
MAX_TOKENS = kit.MAX_TOKENS
"""Default output limit of a model call (4096); a run may choose another (``--max-token``)."""
TERMINATION_PREFIX = kit.TERMINATION_PREFIX
HOSTED: ModuleType | None = None
"""The Responses client when the teams run on a hosted model, otherwise ``None``."""

# Tool calls per member turn. agent_framework checks max_function_calls AFTER each batch of parallel
# tool calls (FunctionInvocationConfiguration): once a batch brings the turn's count to
# MAX_FUNCTION_CALLS or more, the tools are switched off (tool_choice="none") and the model answers
# with text, so every call of that last batch runs. The harness's own net (``make_middleware``)
# answers a member's call with the kit's limit text only when the member had already made
# MAX_FUNCTION_CALLS calls in the turn BEFORE the model response that asked for it, that is only if
# the framework failed to switch the tools off: the calls of one parallel batch are never split.
MAX_FUNCTION_CALLS = 10

# Sampling values sent explicitly in every live model call: the values that the servers of the
# collections applied, read on /props. min_p 0 is written because llama.cpp's default is 0.05.
SAMPLING_A: dict[str, float | int] = {
    "temperature": 0.7,
    "top_k": 20,
    "top_p": 0.8,
    "min_p": 0.0,
    "presence_penalty": 1.5,
    "repeat_penalty": 1.0,
    "frequency_penalty": 0.0,
}
# OpenAI chat parameters go as request options; top_k, min_p and repeat_penalty are llama-server
# body fields, sent through the OpenAI client's extra_body (merged into the same JSON body).
_OPENAI_OPTIONS = ("temperature", "top_p", "presence_penalty", "frequency_penalty")
_LLAMA_BODY = ("top_k", "min_p", "repeat_penalty")
HOSTED_SAMPLING = "nessuno: il modello non accetta seme né temperatura"
"""Value recorded under ``campionamento`` for a hosted model (no seed, no sampling value)."""


def use_hosted(module: ModuleType) -> None:
    """Run the teams on the hosted model configured in ``module`` (:mod:`responses_client`)."""
    global HOSTED, MODEL, MAX_TOKENS
    HOSTED = module
    MODEL = module.MODEL
    MAX_TOKENS = module.MAX_TOKENS


def sampling_options(values_: dict[str, float | int] = SAMPLING_A) -> dict[str, Any]:
    """Return request options that put the seven sampling values in the request body."""
    if set(values_) != set(_OPENAI_OPTIONS) | set(_LLAMA_BODY):
        names = sorted(set(_OPENAI_OPTIONS) | set(_LLAMA_BODY))
        raise ValueError(f"sampling values must name exactly {names}")
    return {
        **{k: values_[k] for k in _OPENAI_OPTIONS},
        "extra_body": {k: values_[k] for k in _LLAMA_BODY},
    }


def make_middleware(tape: kit.Tape, who: str, max_token: int = MAX_TOKENS) -> list[Any]:
    """Return the recording and replay middleware of one agent.

    Like the kit's, but it replays all tools in a replayed prefix. ``max_token`` is
    sent as ``max_tokens`` with the seed and the seven sampling values of
    :data:`SAMPLING_A` in every live model call, and each live call's record keeps
    them under ``campionamento``. On a hosted model ``max_token`` is sent as the
    Responses ``max_output_tokens`` with ``store: false``, reduced by the local
    context guard, with no seed and no sampling value.
    """
    from agent_framework import ChatMiddleware, ChatResponse, FunctionMiddleware, Message

    hosted = HOSTED

    class ChatTape(ChatMiddleware):
        async def process(self, context: Any, call_next: Any) -> None:  # noqa: ANN401
            i = len(tape.calls)
            if who == MANAGER:
                tape.turn_tool_count = {}
                tape.turn_batch = {}  # type: ignore[attr-defined]
            msgs = kit.canon_messages(context.messages)
            h = kit.sha_json(msgs)
            if tape.replaying(i) and tape.recorded_calls[i].get("served") in (
                "error",
                "replay-error",
            ):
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
            if hosted is None:
                seed: int | None = kit.seed_for(*tape.seed_key, i)
                sampling: Any = dict(SAMPLING_A)
                context.options = {
                    **(context.options or {}),
                    **sampling_options(),
                    "seed": seed,
                    "max_tokens": int(max_token),
                }
            else:
                seed, sampling = None, HOSTED_SAMPLING
                context.options = {
                    **(context.options or {}),
                    "max_tokens": int(max_token),
                    "store": False,
                }
                context.options.pop("seed", None)
            appended = False
            if tape.notice and who == MANAGER and i >= tape.live_from:
                context.messages = [*context.messages, Message(role="user", contents=[tape.notice])]
                appended = True
            state = hosted.state(tape) if hosted is not None else None
            t0 = time.time()
            try:
                if hosted is not None:
                    hosted.before_call(tape, i, who)
                await call_next()
            except BaseException as exc:
                if hosted is None and not isinstance(exc, Exception):
                    raise
                error_class = (hosted or kit).classify_error(exc)
                if (
                    hosted is not None
                    and error_class == "adattatore"
                    and state.adapter_stop is None
                ):
                    hosted.mark_stopped(state, i, who, exc)
                tape.last_served = "live"
                entry = {
                    "i": i,
                    "agent": who,
                    "served": "error",
                    "input_sha256": h,
                    "n_messages": len(msgs),
                    "messages": msgs,
                    "seed": seed,
                    "campionamento": sampling,
                    "notice_appended": appended,
                    "seconds": round(time.time() - t0, 2),
                    "error": repr(exc)[:2000],
                    "error_class": error_class,
                }
                if hosted is not None:
                    entry["risposta_dichiara"] = state.resp_info.get(i)
                tape.calls.append(entry)
                if (
                    hosted is not None
                    and error_class == "adattatore"
                    and not isinstance(exc, hosted.AdapterStopped)
                ):
                    raise hosted.AdapterStopped(repr(exc)[:500]) from None
                raise
            r = context.result
            tape.last_served = "live"
            entry = {
                "i": i,
                "agent": who,
                "served": "live",
                "input_sha256": h,
                "n_messages": len(msgs),
                "messages": msgs,
                "seed": seed,
                "campionamento": sampling,
                "notice_appended": appended,
                "seconds": round(time.time() - t0, 2),
                "response": r.to_dict(),
                "text": getattr(r, "text", None),
                "usage": kit.usage_of(r),
                "tool_calls": kit.tool_calls_in(r),
                "finish_reason": str(getattr(r, "finish_reason", None)),
            }
            if hosted is not None:
                cap = state.caps.get(i, {})
                declared = state.resp_info.get(i)
                entry.update(
                    {
                        "prompt_counted": cap.get("counted"),
                        "tetto": cap.get("tetto"),
                        "spazio": cap.get("spazio"),
                        "tetto_richiesto": cap.get("richiesto"),
                        "risposta_dichiara": declared,
                        "rifiuto_fornitore": bool((declared or {}).get("rifiuti_fornitore")),
                    }
                )
            tape.calls.append(entry)

    # the single agent (no sequence uses it) keeps the kit's net: more than 25 calls per turn
    single = who == "Assistant"

    def past_the_net(counted: int, before_batch: int) -> bool:
        """Return whether the harness answers the call with the limit text instead of running it."""
        if single:
            return counted > kit.TOOL_LIMIT_SOLO
        return before_batch >= MAX_FUNCTION_CALLS

    class ToolTape(FunctionMiddleware):
        async def process(self, context: Any, call_next: Any) -> None:  # noqa: ANN401
            k = len(tape.tools)
            name = getattr(context.function, "name", "?")
            args = context.arguments
            if hasattr(args, "model_dump"):
                args = args.model_dump()
            import json as _json

            args = _json.loads(_json.dumps(dict(args or {}), default=str))
            after_call = len(tape.calls) - 1
            in_prefix = tape.last_served == "replay"
            rec = None
            if in_prefix:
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
            # the batch = the tool calls of one model response (same ``after_call``); its calls
            # start one after the
            # other with no await before this point, so the first one sees the member's count before
            # the batch
            batches = getattr(tape, "turn_batch", None)
            if batches is None:
                batches = tape.turn_batch = {}
            if batches.get(who, (None, 0))[0] != after_call:
                batches[who] = (after_call, tape.turn_tool_count.get(who, 0))
            before_batch = batches[who][1]
            tape.turn_tool_count[who] = tape.turn_tool_count.get(who, 0) + 1
            t0 = time.time()
            # in a replayed prefix, the recorded tool calls named in ``tape.rerun`` are executed
            # again
            rerun = rec is not None and rec.get("k") in getattr(tape, "rerun", ())
            cut: dict[str, int] | None = (
                None  # run_python only: counts of what its output cap removed
            )
            if in_prefix and rec is not None and not rerun:
                # Replay every recorded tool result in the prefix (sandbox tools have side effects).
                context.result = rec["result"]
                served = "replay"
            elif not in_prefix and past_the_net(tape.turn_tool_count[who], before_batch):
                context.result = kit.LIMIT_TEXT
                served = "limit"
            else:
                hook_fn = None
                if name == "run_python":
                    cut = {}
                    hook_fn = CUT_REGISTER.set(
                        cut
                    )  # filled by sandbox_tools, in this call's own context
                try:
                    await call_next()
                finally:
                    if hook_fn is not None:
                        CUT_REGISTER.reset(hook_fn)
                res = context.result
                if isinstance(res, list):
                    res = "\n".join(
                        str(getattr(c, "text", None) or getattr(c, "result", None) or c)
                        for c in res
                    )
                    context.result = res
                served = (
                    ("replay-reexecuted" if rerun else "replay-miss-live") if in_prefix else "live"
                )
            row = {
                "k": k,
                "agent": who,
                "after_call": after_call,
                "name": name,
                "arguments": args,
                "result": context.result,
                "parts": [],
                "served": served,
                "seconds": round(time.time() - t0, 3),
                "turn_count": tape.turn_tool_count[who],
                "conteggio_prima_del_lotto": before_batch,
            }
            if cut is not None:
                # counts only, never text; None when the program did not run in the container
                # (disabled, refused)
                row.update({c: cut.get(c) for c in CUT_FIELDS})
            if in_prefix:
                row["same_as_recorded"] = rec is not None and rec["result"] == context.result
            tape.tools.append(row)

    return [ChatTape(), ToolTape()]


async def run_team(
    text: str,
    ctx: Context,
    base_url: str,
    tape: kit.Tape,
    rounds: int,
    instructions: Mapping[str, str],
    max_iterations: int = 40,
    max_token: int = MAX_TOKENS,
) -> tuple[str | None, list[dict[str, Any]]]:
    """Run the three-agent Magentic team on one task against the sandbox services."""
    from agent_framework import Agent
    from agent_framework.orchestrations import MagenticBuilder

    cl = kit.client(base_url, tape) if HOSTED is None else HOSTED.client(base_url, tape, MODEL)
    # Model round trips inside ONE agent turn (agent_framework's function-invocation loop). The
    # framework default is DEFAULT_MAX_ITERATIONS = 40; it is set explicitly so that a library
    # upgrade
    # cannot change it. max_function_calls closes a member turn after the batch that reaches
    # MAX_FUNCTION_CALLS calls (tool_choice=none, text answer); the harness's net is in
    # make_middleware.
    cl.function_invocation_configuration["max_iterations"] = int(max_iterations)
    cl.function_invocation_configuration["max_function_calls"] = MAX_FUNCTION_CALLS
    researcher = Agent(
        name="ResearcherAgent",
        description=instructions.get("researcher_description", ""),
        instructions=instructions["researcher_instructions"],
        client=cl,
        tools=build_tools(ctx, "ResearcherAgent"),
        middleware=make_middleware(tape, "ResearcherAgent", max_token),
    )
    coder = Agent(
        name="CoderAgent",
        description=instructions.get("coder_description", ""),
        instructions=instructions["coder_instructions"],
        client=cl,
        tools=build_tools(ctx, "CoderAgent"),
        middleware=make_middleware(tape, "CoderAgent", max_token),
    )
    manager = Agent(
        name=MANAGER,
        description=instructions.get("manager_description", ""),
        instructions=instructions["manager_instructions"],
        client=cl,
        middleware=make_middleware(tape, MANAGER, max_token),
    )
    wf = MagenticBuilder(
        participants=[researcher, coder],
        intermediate_output_from=[researcher, coder],
        manager_agent=manager,
        max_round_count=rounds,
        max_stall_count=3,
        max_reset_count=2,
    ).build()
    res = await wf.run(text)
    outs = res.get_outputs()
    return (str(outs[-1]) if outs else None), kit.event_rows(res)

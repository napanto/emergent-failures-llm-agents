"""Tracing wrapper for tools."""

from __future__ import annotations

import functools
from contextlib import nullcontext
from typing import TYPE_CHECKING, ParamSpec, TypeVar

from emersight.collect.payloads import capture
from emersight.instrument.context import current_agent, fail, tag_agent
from emersight.model import Attr, GenAI, SpanKind

if TYPE_CHECKING:
    from collections.abc import Callable

    from opentelemetry.trace import Tracer

    from emersight.collect.payloads import PayloadStore
    from emersight.replay import Scheduler

P = ParamSpec("P")
R = TypeVar("R")


def traced_tool(
    tracer: Tracer,
    name: str | None = None,
    *,
    payloads: PayloadStore | None = None,
    scheduler: Scheduler | None = None,
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Decorate a tool function so that every call emits a ``tool.execute`` span.

    The span carries the tool name, the executing agent and digests of the
    arguments and of the result; an exception marks the span as failed and
    propagates. With a scheduler, each call is admitted as a non-exclusive
    operation in issue order and its completion is recorded.

    Args:
        tracer: Tracer of the current recording.
        name: Tool name on the span; defaults to the function name.
        payloads: Capture arguments and results behind their digests.
        scheduler: Record or replay the interleaving of calls.

    Returns:
        The decorator.
    """

    def decorate(fn: Callable[P, R]) -> Callable[P, R]:
        tool_name = name or fn.__name__

        @functools.wraps(fn)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            agent = current_agent()
            admitting = (
                nullcontext(None)
                if scheduler is None
                else scheduler.admit(
                    scheduler.op_id(agent.id if agent else None, "tool"), exclusive=False
                )
            )
            with tracer.start_as_current_span(SpanKind.TOOL_EXECUTE) as span, admitting as adm:
                span.set_attribute(GenAI.OPERATION_NAME, GenAI.OP_EXECUTE_TOOL)
                span.set_attribute(Attr.TOOL_NAME, tool_name)
                span.set_attribute(GenAI.TOOL_NAME, tool_name)
                span.set_attribute(GenAI.TOOL_TYPE, GenAI.TOOL_TYPE_FUNCTION)
                if adm is not None:
                    span.set_attribute(Attr.OP, adm.op)
                    span.set_attribute(Attr.SEQ, adm.seq)
                span.set_attribute(
                    Attr.DIGEST_IN, capture(payloads, {"args": args, "kwargs": kwargs})
                )
                tag_agent(span, agent)
                try:
                    result = fn(*args, **kwargs)
                except Exception as error:
                    fail(span, error)
                    raise
                if adm is not None and scheduler is not None:
                    span.set_attribute(Attr.SEQ_END, scheduler.complete(adm))
                span.set_attribute(Attr.DIGEST, capture(payloads, result))
                return result

        return wrapper

    return decorate

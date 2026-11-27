"""Which agent is currently executing.

Tool, memory and model wrappers run inside an agent's activation and need
its identity for their spans. The adapters set it through
:func:`agent_scope`; the wrappers read it through :func:`current_agent`.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING, NamedTuple

from opentelemetry.trace import StatusCode

from emersight.model import Attr, GenAI, SpanKind

if TYPE_CHECKING:
    from collections.abc import Iterator

    from opentelemetry.trace import Span, Tracer


class Agent(NamedTuple):
    """Identity and role of an agent."""

    id: str
    role: str


_current: ContextVar[Agent | None] = ContextVar("emersight_agent", default=None)


def current_agent() -> Agent | None:
    """The agent whose activation is executing, if any."""
    return _current.get()


@contextmanager
def agent_scope(agent: Agent) -> Iterator[None]:
    """Mark the enclosed block as executed by ``agent``.

    Args:
        agent: The executing agent.

    Yields:
        Nothing; the scope ends with the block.
    """
    token = _current.set(agent)
    try:
        yield
    finally:
        _current.reset(token)


def tag_agent(span: Span, agent: Agent | None = None) -> None:
    """Record the executing agent on a span.

    Args:
        span: The span to annotate.
        agent: The agent; defaults to the current one, and nothing is
            recorded when no agent is executing.
    """
    agent = agent or current_agent()
    if agent is not None:
        span.set_attribute(Attr.AGENT_ID, agent.id)
        span.set_attribute(Attr.AGENT_ROLE, agent.role)
        span.set_attribute(GenAI.AGENT_NAME, agent.id)


def fail(span: Span, error: BaseException) -> None:
    """Mark a span as failed by an exception.

    Args:
        span: The span in which the exception was raised.
        error: The exception; its class name becomes ``error.type``.
    """
    span.set_status(StatusCode.ERROR, type(error).__name__)
    span.set_attribute(GenAI.ERROR_TYPE, type(error).__qualname__)


@contextmanager
def run_span(tracer: Tracer, workflow: str | None = None) -> Iterator[Span]:
    """Open the root span of one run of a multi-agent application.

    Every agent turn started inside the block becomes a child of this span
    and shares its trace id, which is what identifies the run in a stored
    stream. An exception marks the run as failed and propagates.

    Args:
        tracer: Tracer of the current recording.
        workflow: Name of the application, recorded as the convention's
            workflow name when given.

    Yields:
        The root span.
    """
    with tracer.start_as_current_span(SpanKind.SYSTEM_RUN) as span:
        span.set_attribute(GenAI.OPERATION_NAME, GenAI.OP_INVOKE_WORKFLOW)
        if workflow is not None:
            span.set_attribute(GenAI.WORKFLOW_NAME, workflow)
        try:
            yield span
        except Exception as error:
            fail(span, error)
            raise

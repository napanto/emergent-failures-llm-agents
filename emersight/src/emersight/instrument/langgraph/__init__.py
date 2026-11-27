"""Adapter for LangGraph.

LangGraph runs agents as nodes of a state graph. A node's activation is one
agent turn; the messages it appends to the ``messages`` channel are what it
says; a ``Command`` it returns is a transfer of control; the store passed to
the compiled graph is the shared memory. The adapter wraps nodes and the
store and emits the vocabulary accordingly:

- ``system.run`` around one invocation of the compiled graph, opened by
  :meth:`LangGraphAdapter.run`, so that every span of the run shares one
  trace id;
- ``agent.turn`` around each activation, carrying agent id and role, the
  next node(s) named by a returned ``Command``, and the causal parent, which
  is the span of the latest message addressed to this agent (through the
  ``to`` entry of ``additional_kwargs``) or, failing that, of the latest
  message in the channel;
- ``agent.delegate``, ``agent.verify`` or ``agent.message`` for each new
  message, chosen by its ``kind`` entry in ``additional_kwargs`` (a message
  without one is a plain message), with message id, recipient and a digest
  of the content;
- ``memory.read`` and ``memory.write`` through :class:`TracedStore`;
- ``tool.execute`` and ``model.complete`` through the framework-independent
  wrappers, which pick up the agent identity from the turn.

Every span also carries the attributes of the OpenTelemetry GenAI semantic
conventions that apply to it (``gen_ai.operation.name`` and the agent,
model, tool and memory names), so the stream reads as ordinary GenAI
telemetry to any backend; the message-bus spans and the cross-agent
attributes are the extension.

Message ids are the framework's own (assigned before the reducer sees the
message if absent), so spans and state refer to the same objects. The
intent of a message (delegation, verification, reply) is not something the
framework knows: LangGraph only routes. The adapter therefore reads it from
message metadata that the application sets, and records nothing when it is
absent.
"""

from __future__ import annotations

import functools
import uuid
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager
from typing import TYPE_CHECKING, Any, cast

from langchain_core.messages import BaseMessage
from langgraph.types import Command, Send

from emersight.collect.payloads import capture
from emersight.instrument.context import Agent, agent_scope, fail, run_span, tag_agent
from emersight.instrument.hooks import Perturbation
from emersight.instrument.langgraph.store import TracedStore, memory_key
from emersight.instrument.memory import MemoryTracer
from emersight.model import Attr, GenAI, SpanKind

if TYPE_CHECKING:
    from langgraph.store.base import BaseStore
    from opentelemetry.trace import Span, Tracer

    from emersight.collect.payloads import PayloadStore
    from emersight.instrument.hooks import BeforeWrite
    from emersight.replay import Scheduler

__all__ = ["BeforeTurn", "LangGraphAdapter", "TracedStore", "memory_key"]

type BeforeTurn = Callable[[str, list[BaseMessage]], Perturbation[list[BaseMessage]] | None]
"""Sees ``(agent id, messages)`` before an agent's activation starts."""


MESSAGE_KINDS: Mapping[str, SpanKind] = {
    "delegate": SpanKind.AGENT_DELEGATE,
    "verify": SpanKind.AGENT_VERIFY,
    "message": SpanKind.AGENT_MESSAGE,
}


class LangGraphAdapter:
    """Emits the vocabulary for a LangGraph application.

    One adapter serves one recording: it holds the tracer, the agent roles,
    the injection hooks, the optional payload store and scheduler, and the
    registry that maps message ids to the spans that recorded them. The
    scheduler is shared with the model and tool wrappers of the same run.
    """

    def __init__(
        self,
        tracer: Tracer,
        roles: Mapping[str, str] | None = None,
        *,
        workflow: str | None = None,
        before_turn: BeforeTurn | None = None,
        before_write: BeforeWrite | None = None,
        payloads: PayloadStore | None = None,
        scheduler: Scheduler | None = None,
    ) -> None:
        self._tracer = tracer
        self._roles = dict(roles or {})
        self._workflow = workflow
        self._before_turn = before_turn
        self._payloads = payloads
        self.scheduler = scheduler
        self.memory = MemoryTracer(tracer, before_write, payloads=payloads)
        self.message_spans: dict[str, str] = {}

    def agent(self, name: str) -> Agent:
        """The identity of a node.

        Args:
            name: The node name.

        Returns:
            The agent, with the registered role or the name itself as role.
        """
        return Agent(name, self._roles.get(name, name))

    def run(self) -> AbstractContextManager[Span]:
        """The ``system.run`` span to invoke the compiled graph in.

        Returns:
            A context manager; call ``invoke`` inside the block.
        """
        return run_span(self._tracer, self._workflow)

    def store(self, inner: BaseStore) -> TracedStore:
        """Wrap the store to pass to the compiled graph.

        Args:
            inner: Any LangGraph store.

        Returns:
            The traced store.
        """
        return TracedStore(inner, self.memory, self.scheduler)

    def node[F: Callable[..., Any]](self, name: str, fn: F) -> F:
        """Wrap a node function so that its activations are agent turns.

        The wrapper keeps the function's signature and type, so LangGraph
        still injects ``store``, ``config`` or ``runtime`` when the node asks
        for them.

        Args:
            name: The node name, used as agent id.
            fn: The node function; its first positional argument is the state.

        Returns:
            The wrapped function.
        """
        agent = self.agent(name)

        @functools.wraps(fn)
        def wrapper(state: object, /, *args: object, **kwargs: object) -> object:
            messages = messages_of(state)
            fault: str | None = None
            if self._before_turn is not None:
                perturbation = self._before_turn(name, list(messages))
                if perturbation is not None:
                    fault = perturbation.fault
                    state = with_messages(state, perturbation.payload)
            cause = self._cause_of(name, messages)
            with (
                self._tracer.start_as_current_span(SpanKind.AGENT_TURN) as span,
                agent_scope(agent),
            ):
                span.set_attribute(GenAI.OPERATION_NAME, GenAI.OP_INVOKE_AGENT)
                tag_agent(span, agent)
                if cause is not None:
                    span.set_attribute(Attr.CAUSAL_PARENT, cause)
                if fault is not None:
                    span.set_attribute(Attr.INJECTED, True)
                    span.set_attribute(Attr.INJECTED_FAULT, fault)
                if self.scheduler is not None:
                    self.scheduler.enter_agent(agent.id)
                try:
                    result = fn(state, *args, **kwargs)
                except Exception as error:
                    fail(span, error)
                    raise
                finally:
                    if self.scheduler is not None:
                        self.scheduler.leave_agent(agent.id)
                self._record_result(span, agent, result)
                return result

        return cast("F", wrapper)

    def _cause_of(self, name: str, messages: Sequence[BaseMessage]) -> str | None:
        fallback: str | None = None
        for message in reversed(messages):
            span_id = self.message_spans.get(message.id or "")
            if span_id is None:
                continue
            if message.additional_kwargs.get("to") == name:
                return span_id
            fallback = fallback or span_id
        return fallback

    def _record_result(self, turn: Span, agent: Agent, result: object) -> None:
        update = result
        targets: list[str] = []
        if isinstance(result, Command):
            update = result.update
            targets = control_targets(result)
        for message in messages_of(update):
            self._record_message(agent, message)
        if targets:
            turn.set_attribute(Attr.CONTROL_NEXT, targets)

    def _record_message(self, agent: Agent, message: BaseMessage) -> None:
        if message.id is None:
            message.id = str(uuid.uuid4())
        if message.name is None:
            message.name = agent.id
        kind = MESSAGE_KINDS.get(str(message.additional_kwargs.get("kind", "message")))
        if kind is None:
            kind = SpanKind.AGENT_MESSAGE
        with self._tracer.start_as_current_span(kind) as span:
            tag_agent(span, agent)
            span.set_attribute(Attr.MESSAGE_ID, message.id)
            recipient = message.additional_kwargs.get("to")
            if isinstance(recipient, str):
                span.set_attribute(Attr.MESSAGE_TO, recipient)
            span.set_attribute(Attr.DIGEST, capture(self._payloads, message.content))
            fault = message.additional_kwargs.get("injected")
            if isinstance(fault, str):
                span.set_attribute(Attr.INJECTED, True)
                span.set_attribute(Attr.INJECTED_FAULT, fault)
            self.message_spans[message.id] = f"{span.get_span_context().span_id:016x}"


def messages_of(state: object) -> list[BaseMessage]:
    """The messages channel of a state or state update.

    Args:
        state: A mapping with a ``messages`` entry, an object with a
            ``messages`` attribute, or anything else.

    Returns:
        The messages, or an empty list when there is no such channel.
    """
    if isinstance(state, Mapping):
        channel = state.get("messages")
    else:
        channel = getattr(state, "messages", None)
    if isinstance(channel, BaseMessage):
        return [channel]
    if isinstance(channel, Sequence) and not isinstance(channel, str):
        return [item for item in channel if isinstance(item, BaseMessage)]
    return []


def with_messages[S](state: S, messages: list[BaseMessage]) -> S:
    """A copy of the state whose messages channel is replaced.

    Args:
        state: A mapping with a ``messages`` entry.
        messages: The replacement channel.

    Returns:
        The copy; the original is untouched, so the perturbation is confined
        to what one activation sees.

    Raises:
        TypeError: If the state is not a mapping.
    """
    if isinstance(state, Mapping):
        copy: Any = {**state, "messages": messages}
        return copy  # type: ignore[no-any-return]
    msg = f"cannot replace messages of a {type(state).__name__} state"
    raise TypeError(msg)


def control_targets(command: Command[Any]) -> list[str]:
    """Node names a command transfers control to.

    Args:
        command: The command a node returned.

    Returns:
        The target names, in order; a ``Send`` contributes its node.
    """
    goto = command.goto
    items = [goto] if isinstance(goto, str | Send) else list(goto)
    return [item.node if isinstance(item, Send) else str(item) for item in items]

"""Synchronous AG2 Classic turns and semantic message emissions.

The optional AG2 dependency supplies the real conversation and GroupChat
runtime. This adapter subclasses its supported agent abstraction, preserving
native reply generation and sending. Model, tool and memory calls use the
framework-independent wrappers. Message context carries application-declared
intent and the identity used to correlate a later activation.
"""

from __future__ import annotations

import copy
import uuid
from collections.abc import Callable, Container, Mapping
from contextlib import AbstractContextManager
from typing import Any

from autogen import Agent as NativeAgent
from autogen import ConversableAgent
from opentelemetry.trace import NonRecordingSpan, Span, SpanContext, Tracer, set_span_in_context

from emersight.collect.payloads import PayloadStore, capture
from emersight.instrument.context import Agent, agent_scope, fail, run_span, tag_agent
from emersight.instrument.hooks import BeforeWrite, Perturbation
from emersight.instrument.memory import MemoryTracer
from emersight.model import Attr, GenAI, SpanKind
from emersight.replay import Scheduler

type NativeMessage = dict[str, Any]
type Reply = str | NativeMessage | None
type BeforeReply = Callable[[str, list[NativeMessage]], Perturbation[list[NativeMessage]] | None]
CONTEXT_KEY = "emersight"
KINDS = {
    "message": SpanKind.AGENT_MESSAGE,
    "delegate": SpanKind.AGENT_DELEGATE,
    "verify": SpanKind.AGENT_VERIFY,
}


def metadata(message: NativeMessage) -> dict[str, Any]:
    """Read declared intent from AG2's supported message-context field."""
    context = message.get("context", {})
    value = context.get(CONTEXT_KEY, {}) if isinstance(context, dict) else {}
    return value if isinstance(value, dict) else {}


class AG2Adapter:
    """Own tracing state for one synchronous AG2 Classic conversation."""

    def __init__(
        self,
        tracer: Tracer,
        roles: Mapping[str, str] | None = None,
        *,
        workflow: str | None = None,
        before_reply: BeforeReply | None = None,
        before_write: BeforeWrite | None = None,
        payloads: PayloadStore | None = None,
        scheduler: Scheduler | None = None,
    ) -> None:
        self.tracer = tracer
        self.roles = dict(roles or {})
        self.workflow = workflow
        self.before_reply = before_reply
        self.payloads = payloads
        self.scheduler = scheduler
        self.memory = MemoryTracer(tracer, before_write, payloads=payloads)
        self.message_spans: dict[str, str] = {}
        self.pending: dict[str, tuple[str, SpanContext]] = {}

    def identity(self, name: str) -> Agent:
        """Resolve an observed native agent name into its tracing identity."""
        return Agent(name, self.roles.get(name, name))

    def create_agent(self, name: str, **options: Any) -> TracedAgent:  # noqa: ANN401
        """Create a native agent, forwarding its explicit configuration unchanged."""
        return TracedAgent(self, name=name, **options)

    def run(self) -> AbstractContextManager[Span]:
        """Open one system run around the native conversation invocation."""
        return run_span(self.tracer, self.workflow)

    def cause(self, name: str, messages: list[NativeMessage]) -> str | None:
        """Use actual native histories to find the latest addressed or broadcast emission."""
        fallback = None
        for message in reversed(messages):
            info = metadata(message)
            ident = info.get("message_id")
            recorded = self.message_spans.get(ident) if isinstance(ident, str) else None
            if recorded is not None:
                if info.get("to") == name:
                    return recorded
                fallback = fallback or recorded
        return fallback

    def prepare_reply(self, name: str, value: Reply, span: Span) -> Reply:
        """Correlate a returned reply with its completed generation activation."""
        if value is None:
            return None
        result: NativeMessage = (
            {"content": value} if isinstance(value, str) else copy.deepcopy(value)
        )
        context = result.setdefault("context", {})
        if not isinstance(context, dict):
            raise TypeError("AG2 message context must be a mapping")
        info = dict(metadata(result))
        ident = str(uuid.uuid4())
        info["message_id"] = ident
        context[CONTEXT_KEY] = info
        self.pending[ident] = (name, span.get_span_context())
        target = info.get("to")
        if isinstance(target, str):
            span.set_attribute(Attr.CONTROL_NEXT, [target])
        return result

    def emit(self, name: str, value: str | NativeMessage, recipient: str) -> NativeMessage:
        """Record semantic emission before native delivery and preserve its context.

        Manager broadcast copies retain the same identity. This event does
        not claim that every recipient consumed or acted on the message.
        """
        result: NativeMessage = (
            {"content": value} if isinstance(value, str) else copy.deepcopy(value)
        )
        context = result.setdefault("context", {})
        if not isinstance(context, dict):
            raise TypeError("AG2 message context must be a mapping")
        info = dict(metadata(result))
        ident = info.get("message_id")
        pending = self.pending.pop(ident, None) if isinstance(ident, str) else None
        if pending is None or pending[0] != name:
            ident = str(uuid.uuid4())
            pending = None
        assert isinstance(ident, str)
        info["message_id"] = ident
        context[CONTEXT_KEY] = info
        parent = set_span_in_context(NonRecordingSpan(pending[1])) if pending else None
        kind = KINDS.get(str(info.get("kind", "message")), SpanKind.AGENT_MESSAGE)
        with self.tracer.start_as_current_span(kind, context=parent) as span:
            tag_agent(span, self.identity(name))
            span.set_attribute(Attr.MESSAGE_ID, ident)
            target = info.get("to", recipient)
            if isinstance(target, str):
                span.set_attribute(Attr.MESSAGE_TO, target)
            span.set_attribute(Attr.DIGEST, capture(self.payloads, result.get("content")))
            self.message_spans[ident] = f"{span.get_span_context().span_id:016x}"
        return result


class TracedAgent(ConversableAgent):
    """A native synchronous conversable agent with observed replies and emissions."""

    def __init__(self, adapter: AG2Adapter, name: str, **options: Any) -> None:  # noqa: ANN401
        self.observation = adapter
        super().__init__(name=name, **options)

    def generate_reply(
        self,
        messages: list[NativeMessage] | None = None,
        sender: NativeAgent | None = None,
        exclude: Container[Any] = (),
    ) -> Reply:
        """Execute the native reply pipeline inside one agent-turn span."""
        adapter = self.observation
        incoming = (
            messages
            if messages is not None
            else (self.chat_messages.get(sender, []) if sender is not None else [])
        )
        cause = adapter.cause(self.name, incoming)
        changed = adapter.before_reply(self.name, list(incoming)) if adapter.before_reply else None
        if changed is not None:
            messages = changed.payload
        agent = adapter.identity(self.name)
        with adapter.tracer.start_as_current_span(SpanKind.AGENT_TURN) as span, agent_scope(agent):
            tag_agent(span, agent)
            span.set_attribute(GenAI.OPERATION_NAME, GenAI.OP_INVOKE_AGENT)
            if cause is not None:
                span.set_attribute(Attr.CAUSAL_PARENT, cause)
            if changed is not None:
                span.set_attribute(Attr.INJECTED, True)
                span.set_attribute(Attr.INJECTED_FAULT, changed.fault)
            if adapter.scheduler is not None:
                adapter.scheduler.enter_agent(agent.id)
            try:
                value = super().generate_reply(messages=messages, sender=sender, exclude=exclude)
                return adapter.prepare_reply(self.name, value, span)
            except Exception as error:
                fail(span, error)
                raise
            finally:
                if adapter.scheduler is not None:
                    adapter.scheduler.leave_agent(agent.id)

    def send(
        self,
        message: str | NativeMessage,
        recipient: NativeAgent,
        request_reply: bool | None = None,
        silent: bool | None = False,
    ) -> None:
        """Emit an observed message, then perform the original native send."""
        prepared = self.observation.emit(self.name, message, recipient.name)
        super().send(prepared, recipient, request_reply=request_reply, silent=silent)

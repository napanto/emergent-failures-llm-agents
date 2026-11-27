"""Tracing wrapper for chat models."""

from __future__ import annotations

from contextlib import nullcontext
from typing import TYPE_CHECKING

from emersight.collect.payloads import capture
from emersight.instrument.context import current_agent, fail, tag_agent
from emersight.model import Attr, GenAI, SpanKind

if TYPE_CHECKING:
    from collections.abc import Sequence

    from opentelemetry.trace import Tracer

    from emersight.collect.payloads import PayloadStore
    from emersight.replay import ChatModel, Completion, Message, Params, Scheduler


class TracedModel:
    """Emits one ``model.complete`` span per call to the wrapped backend.

    The span carries the model identity, the executing agent, digests of the
    prompt and of the answer, whether the answer was replayed from the cache,
    and token counts when the backend reports them, under both the
    substrate's and the GenAI convention's attribute names. Wrap the cached
    model, not the raw backend, so that replayed calls are traced as well.
    With a payload store, prompt and completion are captured behind their
    digests. With a scheduler, each call is admitted as a non-exclusive
    operation and its identity and sequence go on the span.
    """

    def __init__(
        self,
        inner: ChatModel,
        tracer: Tracer,
        *,
        provider: str | None = None,
        payloads: PayloadStore | None = None,
        scheduler: Scheduler | None = None,
    ) -> None:
        self._inner = inner
        self._tracer = tracer
        self._provider = provider
        self._payloads = payloads
        self._scheduler = scheduler

    @property
    def model_id(self) -> str:
        """The wrapped backend's identifier."""
        return self._inner.model_id

    def complete(self, messages: Sequence[Message], params: Params | None = None) -> Completion:
        """Call the backend inside a span.

        Args:
            messages: The prompt, in order.
            params: Sampling parameters.

        Returns:
            The backend's completion.
        """
        scheduler = self._scheduler
        agent = current_agent()
        admitting = (
            nullcontext(None)
            if scheduler is None
            else scheduler.admit(
                scheduler.op_id(agent.id if agent else None, "model"), exclusive=False
            )
        )
        with self._tracer.start_as_current_span(SpanKind.MODEL_COMPLETE) as span, admitting as adm:
            span.set_attribute(GenAI.OPERATION_NAME, GenAI.OP_CHAT)
            span.set_attribute(Attr.MODEL_ID, self.model_id)
            span.set_attribute(GenAI.REQUEST_MODEL, self.model_id)
            if self._provider is not None:
                span.set_attribute(GenAI.PROVIDER_NAME, self._provider)
            if adm is not None:
                span.set_attribute(Attr.OP, adm.op)
                span.set_attribute(Attr.SEQ, adm.seq)
            prompt = [m.model_dump() for m in messages]
            span.set_attribute(Attr.DIGEST_IN, capture(self._payloads, prompt))
            tag_agent(span, agent)
            try:
                completion = self._inner.complete(messages, params)
            except Exception as error:
                fail(span, error)
                raise
            if adm is not None and scheduler is not None:
                span.set_attribute(Attr.SEQ_END, scheduler.complete(adm))
            span.set_attribute(Attr.DIGEST, capture(self._payloads, completion.text))
            span.set_attribute(Attr.MODEL_CACHED, completion.cached)
            span.set_attribute(GenAI.RESPONSE_MODEL, completion.model)
            if completion.usage is not None:
                span.set_attribute(Attr.MODEL_PROMPT_TOKENS, completion.usage.prompt_tokens)
                span.set_attribute(Attr.MODEL_COMPLETION_TOKENS, completion.usage.completion_tokens)
                span.set_attribute(GenAI.INPUT_TOKENS, completion.usage.prompt_tokens)
                span.set_attribute(GenAI.OUTPUT_TOKENS, completion.usage.completion_tokens)
            return completion

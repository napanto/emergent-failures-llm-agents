"""Portable representation of a finished span."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

from opentelemetry.trace import StatusCode as OtelStatusCode
from pydantic import BaseModel, ConfigDict, Field

from emersight.model.kinds import Attr, SpanKind

if TYPE_CHECKING:
    from opentelemetry.sdk.trace import ReadableSpan

AttributeValue = str | bool | int | float | list[str] | list[bool] | list[int] | list[float]
"""Attribute values as allowed by the OpenTelemetry specification."""

StatusCode = Literal["unset", "ok", "error"]


class SpanRecord(BaseModel):
    """One finished span, decoupled from the OpenTelemetry SDK objects.

    Records are what collectors write and what the graph builder reads, so
    that analyses run on stored streams without the SDK in the loop.
    Identifiers are lowercase hexadecimal strings as printed by the SDK; times
    are nanoseconds since the Unix epoch.
    """

    model_config = ConfigDict(frozen=True)

    trace_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    span_id: str = Field(pattern=r"^[0-9a-f]{16}$")
    parent_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{16}$")
    name: str
    start_ns: int
    end_ns: int
    status: StatusCode = "unset"
    attributes: dict[str, AttributeValue] = Field(default_factory=dict)

    @classmethod
    def from_readable_span(cls, span: ReadableSpan) -> SpanRecord:
        """Convert a span finished by the SDK.

        Args:
            span: A span handed to a span exporter.

        Returns:
            The equivalent record.
        """
        context = span.get_span_context()
        if context is None:
            msg = "span has no context"
            raise ValueError(msg)
        parent = span.parent
        return cls(
            trace_id=f"{context.trace_id:032x}",
            span_id=f"{context.span_id:016x}",
            parent_id=None if parent is None else f"{parent.span_id:016x}",
            name=span.name,
            start_ns=span.start_time or 0,
            end_ns=span.end_time or 0,
            status=_status_code(span),
            attributes=_attributes(span),
        )

    @property
    def kind(self) -> SpanKind | None:
        """The span kind, or ``None`` for spans outside the vocabulary."""
        try:
            return SpanKind(self.name)
        except ValueError:
            return None

    @property
    def duration_ns(self) -> int:
        """Elapsed nanoseconds between start and end."""
        return self.end_ns - self.start_ns

    @property
    def agent_id(self) -> str | None:
        """Identity of the agent that produced the span, if recorded."""
        return self._string(Attr.AGENT_ID)

    @property
    def causal_parent(self) -> str | None:
        """Span id of the cross-agent cause, if recorded."""
        return self._string(Attr.CAUSAL_PARENT)

    @property
    def injected(self) -> bool:
        """Whether the event was produced or altered by fault injection."""
        return self.attributes.get(Attr.INJECTED) is True

    def _string(self, key: str) -> str | None:
        value = self.attributes.get(key)
        return value if isinstance(value, str) else None


def _status_code(span: ReadableSpan) -> StatusCode:
    code = span.status.status_code
    if code is OtelStatusCode.OK:
        return "ok"
    if code is OtelStatusCode.ERROR:
        return "error"
    return "unset"


def _attributes(span: ReadableSpan) -> dict[str, AttributeValue]:
    raw: Any = span.attributes or {}
    result: dict[str, AttributeValue] = {}
    for key, value in raw.items():
        result[key] = list(value) if isinstance(value, tuple) else value
    return result

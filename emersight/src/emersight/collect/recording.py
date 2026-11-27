"""A tracer provider scoped to one run."""

from __future__ import annotations

from types import TracebackType
from typing import TYPE_CHECKING, Self

from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExporter

if TYPE_CHECKING:
    from opentelemetry.trace import Tracer

INSTRUMENTATION_NAME = "emersight"


class Recording:
    """Owns a tracer provider for the duration of one run.

    The OpenTelemetry global provider can be set once per process, which does
    not fit an experiment that records many runs in one process. A
    ``Recording`` builds a private provider with a synchronous processor per
    exporter, hands out its tracer, and shuts the provider down on exit, which
    flushes and closes every exporter.

    Example:
        >>> collector = InMemoryCollector()
        >>> with Recording(collector) as recording:
        ...     with recording.tracer.start_as_current_span("agent.turn"):
        ...         pass
        >>> len(collector.records)
        1
    """

    def __init__(self, *exporters: SpanExporter, service_name: str = "emersight") -> None:
        if not exporters:
            msg = "a recording needs at least one exporter"
            raise ValueError(msg)
        self._provider = TracerProvider(
            resource=Resource.create({"service.name": service_name}),
        )
        for exporter in exporters:
            self._provider.add_span_processor(SimpleSpanProcessor(exporter))
        self.tracer: Tracer = self._provider.get_tracer(INSTRUMENTATION_NAME)

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        """Flush and shut down the provider and its exporters."""
        self._provider.shutdown()

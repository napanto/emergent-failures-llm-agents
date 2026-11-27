"""Explicit observation configurations for matched workload cost measurements."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from types import TracebackType
from typing import Any, Literal, Self

from emersight.collect import InMemoryCollector, PayloadStore, Recording
from emersight.instrument.hooks import BeforeWrite
from emersight.instrument.langgraph import BeforeTurn, LangGraphAdapter
from emersight.instrument.model import TracedModel
from emersight.instrument.tool import traced_tool
from emersight.replay import ChatModel, Scheduler
from langgraph.store.base import BaseStore
from opentelemetry.trace import NoOpTracer, Span

Mode = Literal["full", "uncollected", "disabled"]


class ResearchObservation:
    """Keep the controller fixed while selecting actual observation components.

    Disabled observation bypasses adapters, wrappers and scheduling. The
    uncollected mode keeps those components with a non-recording tracer.
    Full observation uses the original synchronous in-memory collector.
    """

    def __init__(
        self,
        mode: Mode,
        collector: InMemoryCollector,
        scheduler: Scheduler,
        *,
        roles: tuple[str, ...],
        before_turn: BeforeTurn,
        before_write: BeforeWrite | None,
        payloads: PayloadStore | None,
    ) -> None:
        self.mode = mode
        self.recording = Recording(collector) if mode == "full" else None
        self.tracer = self.recording.tracer if self.recording is not None else NoOpTracer()
        self.scheduler = scheduler
        self.payloads = payloads
        self.adapter = (
            LangGraphAdapter(
                self.tracer,
                roles={r: r for r in roles},
                workflow="research-team",
                before_turn=before_turn,
                before_write=before_write,
                payloads=payloads,
                scheduler=scheduler,
            )
            if mode != "disabled"
            else None
        )

    def __enter__(self) -> Self:
        """Return the already configured per-run observation scope."""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        """Flush the collector before the measured workload returns."""
        if self.recording is not None:
            self.recording.close()

    def store(self, store: BaseStore) -> BaseStore:
        """Wrap the actual shared store only when instrumentation is enabled."""
        return self.adapter.store(store) if self.adapter is not None else store

    def model(self, model: ChatModel) -> ChatModel:
        """Return either the direct backend or the normal model-call wrapper."""
        if self.mode == "disabled":
            return model
        return TracedModel(model, self.tracer, payloads=self.payloads, scheduler=self.scheduler)

    def tool[**P, R](self, fn: Callable[P, R]) -> Callable[P, R]:
        """Apply the original search-tool wrapper when observation is enabled."""
        if self.mode == "disabled":
            return fn
        return traced_tool(
            self.tracer, "search_documents", payloads=self.payloads, scheduler=self.scheduler
        )(fn)

    def node[F: Callable[..., Any]](self, name: str, fn: F) -> F:
        """Preserve framework function signatures in both enabled and disabled modes."""
        return self.adapter.node(name, fn) if self.adapter is not None else fn

    def run(self) -> AbstractContextManager[Span | None]:
        """Open the system run span only for enabled observation."""
        return self.adapter.run() if self.adapter is not None else nullcontext(None)

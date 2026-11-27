"""Memory observations with acknowledged write effects and explicit unknown provenance."""

from __future__ import annotations

from dataclasses import dataclass, field
from threading import RLock
from typing import TYPE_CHECKING, Any, Literal

from emersight.collect.payloads import capture
from emersight.instrument.context import current_agent, fail, tag_agent
from emersight.model import Attr, GenAI, SpanKind

if TYPE_CHECKING:
    from collections.abc import Iterable

    from opentelemetry.trace import Span, Tracer

    from emersight.collect.payloads import PayloadStore
    from emersight.instrument.hooks import BeforeWrite

Effect = Literal["accepted", "not_applied", "unknown"]


@dataclass
class PreparedWrite:
    """One attempted write, closed exactly once after its store outcome is known."""

    key: str
    value: dict[str, Any] | None
    _span: Span
    _owner: MemoryTracer
    _finished: bool = False
    _digest: str | None = None


@dataclass(eq=False)
class _Access:
    writes: dict[str, int]
    versions: dict[str, int | None]
    ambiguous_writes: set[str] = field(default_factory=set)
    ambiguous_reads: set[str] = field(default_factory=set)


class _TrackedVersion:
    pass


_TRACKED = _TrackedVersion()


class MemoryTracer:
    """Trace accepted writes separately from preparations and uncertain effects.

    Versions identify acknowledged writes under a fully wrapped, value-preserving
    store contract with current-state/read-after-write consistency. They do not
    independently establish storage durability or a cached result's freshness.
    Unknown provenance is ``None``; zero denotes an initially unobserved key.
    """

    def __init__(
        self,
        tracer: Tracer,
        before_write: BeforeWrite | None = None,
        *,
        payloads: PayloadStore | None = None,
    ) -> None:
        self._tracer = tracer
        self._before_write = before_write
        self._payloads = payloads
        self.versions: dict[str, int | None] = {}
        self._identities: dict[str, int] = {}
        self._reasons: dict[str, str] = {}
        # A cancelled await or raised batch can leave executor/server work alive.
        # The generic store interface supplies no quiescence acknowledgment.
        self._unresolved: set[str] = set()
        self._lock = RLock()
        self._active: set[_Access] = set()
        self.seq = 0

    def version(self, key: str) -> int | None:
        """Return known provenance, zero initially, or ``None`` after uncertainty."""
        with self._lock:
            return self.versions.get(key, 0)

    def invalidate(self, keys: Iterable[str], *, reason: str) -> None:
        """Forget writer identities without asserting that attempted effects failed."""
        with self._lock:
            for key in keys:
                self.versions[key] = None
                self._reasons[key] = reason

    def read(
        self,
        key: str,
        found: bool,
        value: dict[str, Any] | None = None,
        *,
        store: str | None = None,
        record: str | None = None,
        seq: int | None = None,
        op: str | None = None,
        observed_version: int | _TrackedVersion | None = _TRACKED,
        reason: str | None = None,
    ) -> int | None:
        """Record a read with optional explicit read-from evidence.

        Omitting ``observed_version`` uses tracked provenance. Explicit ``None``
        means unknown and never falls back to the current counter. A not-found
        result cannot establish a positive data-value edge, including after a
        successful deletion. The initial missing-key convention remains zero.
        """
        with self._lock:
            version = (
                self.version(key)
                if isinstance(observed_version, _TrackedVersion)
                else observed_version
            )
            if not found and version != 0:
                version, reason = None, "absent_value"
            if version is None:
                reason = reason or self._reasons.get(key, "unobserved_state")
        with self._tracer.start_as_current_span(SpanKind.MEMORY_READ) as span:
            span.set_attribute(GenAI.OPERATION_NAME, GenAI.OP_SEARCH_MEMORY)
            self._describe(span, key, version, store, record, seq, op)
            span.set_attribute(f"{Attr.MEMORY_KEY}.found", found)
            if reason is not None:
                span.set_attribute(Attr.MEMORY_PROVENANCE_REASON, reason)
            if found and value is not None:
                span.set_attribute(Attr.DIGEST, capture(self._payloads, value))
            tag_agent(span)
        return version

    def prepare_write(
        self,
        key: str,
        value: dict[str, Any] | None,
        *,
        store: str | None = None,
        record: str | None = None,
        seq: int | None = None,
        op: str | None = None,
    ) -> PreparedWrite:
        """Apply the hook once and start an attempt without advancing a version.

        The returned token exposes the value to pass to storage. Hooks must not
        modify the backing store themselves. A preparation exception is recorded
        as not applied and re-raised; it cannot attest to external hook effects.
        """
        span = self._tracer.start_span(SpanKind.MEMORY_WRITE)
        prepared = PreparedWrite(key, value, span, self)
        try:
            self._describe(span, key, None, store, record, seq, op)
            tag_agent(span)
            span.set_attribute(
                GenAI.OPERATION_NAME,
                GenAI.OP_DELETE_MEMORY if value is None else GenAI.OP_UPSERT_MEMORY,
            )
            if value is not None:
                span.set_attribute(Attr.DIGEST_IN, capture(self._payloads, value))
            if value is not None and self._before_write is not None:
                agent = current_agent()
                perturbation = self._before_write(agent.id if agent else None, key, value)
                if perturbation is not None:
                    prepared.value = perturbation.payload
                    span.set_attribute(Attr.INJECTED, True)
                    span.set_attribute(Attr.INJECTED_FAULT, perturbation.fault)
            if prepared.value is not None:
                prepared._digest = capture(self._payloads, prepared.value)
                span.set_attribute(Attr.DIGEST_IN, prepared._digest)
            span.set_attribute(
                GenAI.OPERATION_NAME,
                GenAI.OP_DELETE_MEMORY if prepared.value is None else GenAI.OP_UPSERT_MEMORY,
            )
        except BaseException as error:
            self.finish_write(
                prepared, effect="not_applied", reason="preparation_failed", error=error
            )
            raise
        return prepared

    def finish_write(
        self,
        prepared: PreparedWrite,
        *,
        effect: Effect,
        reason: str | None = None,
        error: BaseException | None = None,
        quiescent: bool = False,
    ) -> int | None:
        """Close an attempt, allocating a version only with unambiguous acknowledgment.

        Unknown effects fence the key by default, even without an exception.
        ``quiescent=True`` explicitly attests that this attempt cannot produce
        further effects; adapters may use it for ambiguity after normal batch
        completion. An exception still fences the key, and existing fences are
        never cleared. Later acknowledgment cannot prove that earlier executor
        or remote work stopped. A fresh trace after external quiescence is
        needed to establish new known provenance for a fenced key.
        """
        if effect not in {"accepted", "not_applied", "unknown"}:
            raise ValueError("invalid write effect")
        with self._lock:
            if prepared._owner is not self or prepared._finished:
                raise ValueError("write token belongs to another tracer or is already finished")
            prepared._finished = True
            version = None
            if effect == "unknown" and (not quiescent or error is not None):
                self._unresolved.add(prepared.key)
            if effect == "accepted" and prepared.key in self._unresolved:
                effect, reason = "unknown", "unresolved_prior_batch"
            if effect == "accepted":
                version = self._identities.get(prepared.key, 0) + 1
                self._identities[prepared.key] = version
                self.versions[prepared.key] = version
                self._reasons.pop(prepared.key, None)
            elif effect == "unknown":
                self.invalidate([prepared.key], reason=reason or "unobserved_state")
        span = prepared._span
        try:
            span.set_attribute(Attr.MEMORY_EFFECT, effect)
            if reason is not None:
                span.set_attribute(Attr.MEMORY_PROVENANCE_REASON, reason)
            if version is not None:
                span.set_attribute(Attr.MEMORY_VERSION, version)
                if prepared._digest is not None:
                    span.set_attribute(Attr.DIGEST, prepared._digest)
            if error is not None:
                fail(span, error)
        finally:
            span.end()
        return version

    def write(
        self,
        key: str,
        value: dict[str, Any] | None,
        *,
        store: str | None = None,
        record: str | None = None,
        seq: int | None = None,
        op: str | None = None,
    ) -> tuple[dict[str, Any] | None, int]:
        """Emit a caller-attested successful write, retaining the direct-emitter API.

        This shorthand cannot discover whether an external store accepted a
        write. Store adapters must use preparation and outcome acknowledgment.
        """
        prepared = self.prepare_write(key, value, store=store, record=record, seq=seq, op=op)
        version = self.finish_write(prepared, effect="accepted")
        if version is None:
            raise ValueError("write provenance remains unresolved after an earlier batch failure")
        return prepared.value, version

    def _begin_access(self, writes: dict[str, int]) -> _Access:
        with self._lock:
            access = _Access(writes, dict(self.versions), ambiguous_reads=set(writes))
            for active in self._active:
                shared = writes.keys() & active.writes.keys()
                access.ambiguous_writes.update(shared)
                active.ambiguous_writes.update(shared)
                access.ambiguous_reads.update(active.writes)
                active.ambiguous_reads.update(writes)
            self._active.add(access)
            return access

    def _finish_access(
        self, access: _Access, writes: list[PreparedWrite], error: BaseException | None = None
    ) -> dict[str, int | None]:
        with self._lock:
            try:
                for prepared in writes:
                    effect: Effect
                    reason: str | None
                    if error is not None:
                        effect, reason = "unknown", "batch_exception"
                    elif access.writes[prepared.key] > 1:
                        effect, reason = "unknown", "repeated_key_writes"
                    elif prepared.key in access.ambiguous_writes:
                        effect, reason = "unknown", "overlapping_write"
                    else:
                        effect, reason = "accepted", None
                    self.finish_write(
                        prepared,
                        effect=effect,
                        reason=reason,
                        error=error,
                        quiescent=error is None,
                    )
            finally:
                self._active.remove(access)
            versions = dict(access.versions)
            for key in access.ambiguous_reads:
                versions[key] = None
            return versions

    def _describe(
        self,
        span: Span,
        key: str,
        version: int | None,
        store: str | None,
        record: str | None,
        seq: int | None,
        op: str | None,
    ) -> None:
        if seq is None:
            with self._lock:
                self.seq += 1
                seq = self.seq
        span.set_attribute(Attr.MEMORY_KEY, key)
        if version is not None:
            span.set_attribute(Attr.MEMORY_VERSION, version)
        span.set_attribute(Attr.SEQ, seq)
        if op is not None:
            span.set_attribute(Attr.OP, op)
        if store is not None:
            span.set_attribute(GenAI.MEMORY_STORE_ID, store)
        if record is not None:
            span.set_attribute(GenAI.MEMORY_RECORD_ID, record)

"""The LangGraph store seam, preserving native batching and uncertain effects."""

from __future__ import annotations

from collections import Counter
from contextlib import nullcontext
from typing import TYPE_CHECKING

from langgraph.store.base import BaseStore, GetOp, Item, PutOp, SearchOp

from emersight.instrument.context import current_agent

if TYPE_CHECKING:
    from collections.abc import Iterable

    from langgraph.store.base import Op, Result

    from emersight.instrument.memory import MemoryTracer, PreparedWrite
    from emersight.replay import Scheduler


def memory_key(namespace: tuple[str, ...], key: str) -> str:
    """Return an injective component path, preserving ordinary slash-free keys.

    Percent signs and slashes inside each namespace component or record key are
    escaped before joining. This distinguishes a component containing a slash
    from two components, and distinguishes namespace boundaries from key text.
    """
    return _path((*namespace, key))


def _path(parts: tuple[str, ...]) -> str:
    return "/".join(part.replace("%", "%25").replace("/", "%2F") for part in parts)


class TracedStore(BaseStore):
    """Trace one native backing call per batch without imposing an internal order.

    Successful singleton writes establish versions after acknowledgment. Reads
    mixed with same-key writes, repeated writes and overlapping accesses retain
    their actual values but cannot invent a read-from identity. A batch exception
    leaves attempted mutation effects unknown, because partial application is
    possible or still running after an exception. Such keys remain fenced for
    the lifetime of the shared tracer. All accesses must use that tracer's
    logical keyspace. Known versions require value preservation and completed
    reads/searches that observe the current acknowledged store state; an
    eventual or stale cache needs authoritative per-result backend versions.

    A synchronous scheduler serializes batches, not operations inside a batch.
    The asynchronous path does not claim support for that thread-based scheduler.
    """

    def __init__(
        self, inner: BaseStore, memory: MemoryTracer, scheduler: Scheduler | None = None
    ) -> None:
        self._inner = inner
        self.memory = memory
        self._scheduler = scheduler

    def batch(self, ops: Iterable[Op]) -> list[Result]:
        """Execute the original batch once and observe its acknowledged outcome."""
        scheduler = self._scheduler
        agent = current_agent()
        admitting = (
            nullcontext(None)
            if scheduler is None
            else scheduler.admit(
                scheduler.op_id(agent.id if agent else None, "memory"), exclusive=True
            )
        )
        with admitting as adm:
            seq = None if adm is None else adm.seq
            ident = None if adm is None else adm.op
            prepared, writes = self._prepare(list(ops), seq, ident)
            access = self.memory._begin_access(dict(Counter(write.key for write in writes)))
            try:
                results = self._inner.batch(prepared)
                self._validate_results(prepared, results)
            except BaseException as error:
                self.memory._finish_access(access, writes, error)
                raise
            versions = self.memory._finish_access(access, writes)
            self._after(prepared, results, versions, access.ambiguous_reads, seq, ident)
        return results

    async def abatch(self, ops: Iterable[Op]) -> list[Result]:
        """Observe one asynchronous batch, including cancellation after invocation."""
        prepared, writes = self._prepare(list(ops), None, None)
        access = self.memory._begin_access(dict(Counter(write.key for write in writes)))
        try:
            results = await self._inner.abatch(prepared)
            self._validate_results(prepared, results)
        except BaseException as error:
            self.memory._finish_access(access, writes, error)
            raise
        versions = self.memory._finish_access(access, writes)
        self._after(prepared, results, versions, access.ambiguous_reads, None, None)
        return results

    def _prepare(
        self, ops: list[Op], seq: int | None, ident: str | None
    ) -> tuple[list[Op], list[PreparedWrite]]:
        prepared: list[Op] = []
        writes: list[PreparedWrite] = []
        try:
            for op in ops:
                if isinstance(op, PutOp):
                    write = self.memory.prepare_write(
                        memory_key(op.namespace, op.key),
                        op.value,
                        store=_path(op.namespace),
                        record=op.key,
                        seq=seq,
                        op=ident,
                    )
                    writes.append(write)
                    prepared.append(op._replace(value=write.value))
                else:
                    prepared.append(op)
        except BaseException as error:
            for write in writes:
                self.memory.finish_write(
                    write, effect="not_applied", reason="preparation_failed", error=error
                )
            raise
        return prepared, writes

    @staticmethod
    def _validate_results(ops: list[Op], results: list[Result]) -> None:
        for op, result in zip(ops, results, strict=True):
            if isinstance(op, PutOp) and result is not None:
                raise TypeError("store put result must be None")
            if isinstance(op, GetOp) and result is not None and not isinstance(result, Item):
                raise TypeError("store get result is neither an item nor absent")
            if isinstance(op, SearchOp) and (
                not isinstance(result, list) or any(not isinstance(hit, Item) for hit in result)
            ):
                raise TypeError("store search result is not an item list")

    def _after(
        self,
        ops: list[Op],
        results: list[Result],
        versions: dict[str, int | None],
        ambiguous: set[str],
        seq: int | None,
        ident: str | None,
    ) -> None:
        writes = {memory_key(op.namespace, op.key) for op in ops if isinstance(op, PutOp)}
        for op, result in zip(ops, results, strict=True):
            hits: list[tuple[tuple[str, ...], str, Item | None]] = []
            if isinstance(op, GetOp):
                hits = [(op.namespace, op.key, result if isinstance(result, Item) else None)]
            elif isinstance(op, SearchOp) and isinstance(result, list):
                hits = [(hit.namespace, hit.key, hit) for hit in result if isinstance(hit, Item)]
            for namespace, record, item in hits:
                key = memory_key(namespace, record)
                reason = (
                    "same_key_read_write_batch"
                    if key in writes
                    else "overlapping_write"
                    if key in ambiguous
                    else None
                )
                self.memory.read(
                    key,
                    found=item is not None,
                    value=None if item is None else item.value,
                    store=_path(namespace),
                    record=record,
                    seq=seq,
                    op=ident,
                    observed_version=versions.get(key, 0),
                    reason=reason,
                )

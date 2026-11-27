"""Store-effect witnesses independent of the tracer's version assignment."""

from __future__ import annotations

import asyncio
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from typing import Any, cast

import pytest
from langgraph.store.base import GetOp, Item, Op, PutOp, Result, SearchOp
from langgraph.store.memory import InMemoryStore

from emersight.collect import InMemoryCollector, Recording
from emersight.graph import CausalGraph, EdgeKind, IncrementalGraph
from emersight.instrument import MemoryTracer
from emersight.instrument.langgraph import TracedStore
from emersight.model import Attr, SpanKind, SpanRecord, digest
from emersight.replay import Scheduler, schedule_of

NAMESPACE = ("notes",)
KEY = "notes/k"
A = {"claim": "A"}
B = {"claim": "B"}


class WitnessStore(InMemoryStore):
    def __init__(self, *, sequential: bool = False) -> None:
        super().__init__()
        self.sequential = sequential
        self.fail_writes = False
        self.apply_before_failure = False
        self.batches: list[list[Op]] = []

    def batch(self, ops: Iterable[Op]) -> list[Result]:
        values = list(ops)
        self.batches.append(values)
        mutations = [op for op in values if isinstance(op, PutOp)]
        if mutations and self.fail_writes:
            if self.apply_before_failure:
                super().batch([mutations[0]])
            raise RuntimeError("backing batch failed")
        if self.sequential:
            return [super(WitnessStore, self).batch([op])[0] for op in values]
        return super().batch(values)


def spans(collector: InMemoryCollector, kind: SpanKind) -> list[SpanRecord]:
    return [row for row in collector.records if row.kind == kind]


def value(result: Result) -> dict[str, Any] | None:
    return result.value if isinstance(result, Item) else None


@pytest.mark.parametrize("partial_effect", [False, True])
@pytest.mark.parametrize("initial_write", [False, True])
def test_failed_batch_preserves_actual_effects_but_does_not_invent_writer(
    partial_effect: bool, initial_write: bool
) -> None:
    collector = InMemoryCollector()
    with (
        Recording(collector) as recording,
        recording.tracer.start_as_current_span(SpanKind.SYSTEM_RUN),
    ):
        memory = MemoryTracer(recording.tracer)
        inner = WitnessStore()
        store = TracedStore(inner, memory)
        if initial_write:
            store.put(NAMESPACE, "k", A)
        inner.fail_writes, inner.apply_before_failure = True, partial_effect
        with pytest.raises(RuntimeError, match="backing batch failed"):
            store.put(NAMESPACE, "k", B)
        item = store.get(NAMESPACE, "k")
        assert value(item) == (B if partial_effect else A if initial_write else None)
        assert memory.version(KEY) is None
        read = spans(collector, SpanKind.MEMORY_READ)[-1]
        assert Attr.MEMORY_VERSION not in read.attributes
        write = spans(collector, SpanKind.MEMORY_WRITE)[-1]
        assert write.status == "error"
        assert write.attributes[Attr.MEMORY_EFFECT] == "unknown"
        assert Attr.MEMORY_VERSION not in write.attributes
        assert Attr.DIGEST not in write.attributes
        assert write.attributes[Attr.DIGEST_IN] == digest(B)
        assert not CausalGraph(collector.records).edges(EdgeKind.DATA)
        inner.fail_writes = False
        store.put(NAMESPACE, "k", {"claim": "restored"})
        store.get(NAMESPACE, "k")
        assert memory.version(KEY) is None
        assert (
            spans(collector, SpanKind.MEMORY_WRITE)[-1].attributes[Attr.MEMORY_PROVENANCE_REASON]
            == "unresolved_prior_batch"
        )
    assert not CausalGraph(collector.records).edges(EdgeKind.DATA)


@pytest.mark.parametrize("sequential", [False, True])
@pytest.mark.parametrize("scheduled", [False, True])
def test_mixed_batch_preserves_native_values_and_withholds_same_batch_edges(
    sequential: bool, scheduled: bool
) -> None:
    collector = InMemoryCollector()
    scheduler = Scheduler() if scheduled else None
    with (
        Recording(collector) as recording,
        recording.tracer.start_as_current_span(SpanKind.SYSTEM_RUN),
    ):
        memory = MemoryTracer(recording.tracer)
        inner = WitnessStore(sequential=sequential)
        store = TracedStore(inner, memory, scheduler)
        store.put(NAMESPACE, "k", A)
        ops: list[Op] = [GetOp(NAMESPACE, "k"), PutOp(NAMESPACE, "k", B), GetOp(NAMESPACE, "k")]
        result = store.batch(ops)
        assert [value(result[0]), value(result[2])] == [A, B if sequential else A]
        assert len(inner.batches) == 2
        assert inner.batches[-1] == ops
        assert memory.version(KEY) == 2
        reads = spans(collector, SpanKind.MEMORY_READ)
        assert len(reads) == 2
        assert all(Attr.MEMORY_VERSION not in row.attributes for row in reads)
        assert all(
            row.attributes[Attr.MEMORY_PROVENANCE_REASON] == "same_key_read_write_batch"
            for row in reads
        )
        assert value(store.get(NAMESPACE, "k")) == B
    graph = CausalGraph(collector.records)
    assert len(graph.edges(EdgeKind.DATA)) == 1
    incremental = IncrementalGraph()
    for row in reversed(collector.records):
        incremental.add(row)
    assert incremental.snapshot().edges(EdgeKind.DATA) == graph.edges(EdgeKind.DATA)
    assert incremental.pending["data"] == 0
    assert all(read.span_id in incremental.unsupported for read in reads)
    if scheduler:
        assert schedule_of(collector.records) == scheduler.log
        assert len(scheduler.log) == 3


def test_repeated_writes_stay_unknown_while_unrelated_key_keeps_its_version() -> None:
    collector = InMemoryCollector()
    with (
        Recording(collector) as recording,
        recording.tracer.start_as_current_span(SpanKind.SYSTEM_RUN),
    ):
        memory = MemoryTracer(recording.tracer)
        store = TracedStore(InMemoryStore(), memory)
        store.put(NAMESPACE, "other", A)
        results = store.batch(
            [PutOp(NAMESPACE, "k", B), PutOp(NAMESPACE, "k", B), GetOp(NAMESPACE, "other")]
        )
        assert value(results[-1]) == A
        assert memory.version(KEY) is None
        writes = spans(collector, SpanKind.MEMORY_WRITE)[1:]
        assert len(writes) == 2
        assert all(row.attributes[Attr.MEMORY_EFFECT] == "unknown" for row in writes)
        assert all(Attr.MEMORY_VERSION not in row.attributes for row in writes)
        assert value(store.get(NAMESPACE, "k")) == B
        assert Attr.MEMORY_VERSION not in spans(collector, SpanKind.MEMORY_READ)[-1].attributes
    assert len(CausalGraph(collector.records).edges(EdgeKind.DATA)) == 1


def test_successful_delete_observes_absence_without_a_data_value_edge() -> None:
    collector = InMemoryCollector()
    with (
        Recording(collector) as recording,
        recording.tracer.start_as_current_span(SpanKind.SYSTEM_RUN),
    ):
        memory = MemoryTracer(recording.tracer)
        store = TracedStore(InMemoryStore(), memory)
        assert store.get(NAMESPACE, "k") is None
        assert spans(collector, SpanKind.MEMORY_READ)[-1].attributes[Attr.MEMORY_VERSION] == 0
        store.put(NAMESPACE, "k", A)
        store.delete(NAMESPACE, "k")
        assert memory.version(KEY) == 2
        assert store.get(NAMESPACE, "k") is None
    read = spans(collector, SpanKind.MEMORY_READ)[-1]
    assert Attr.MEMORY_VERSION not in read.attributes
    assert read.attributes[Attr.MEMORY_PROVENANCE_REASON] == "absent_value"
    assert not CausalGraph(collector.records).edges(EdgeKind.DATA)


def test_preparation_failure_closes_all_attempts_without_calling_store() -> None:
    def hook(agent: str | None, key: str, item: dict[str, Any]) -> None:
        if key.endswith("fail"):
            raise ValueError("hook failure")

    collector = InMemoryCollector()
    with (
        Recording(collector) as recording,
        recording.tracer.start_as_current_span(SpanKind.SYSTEM_RUN),
    ):
        memory = MemoryTracer(recording.tracer, hook)
        inner = WitnessStore()
        store = TracedStore(inner, memory)
        store.put(NAMESPACE, "k", A)
        with pytest.raises(ValueError, match="hook failure"):
            store.batch([PutOp(NAMESPACE, "k", B), PutOp(NAMESPACE, "fail", B)])
        assert len(inner.batches) == 1
        assert memory.version(KEY) == 1
        assert value(store.get(NAMESPACE, "k")) == A
    rejected = [row for row in spans(collector, SpanKind.MEMORY_WRITE) if row.status == "error"]
    assert len(rejected) == 2
    assert all(row.attributes[Attr.MEMORY_EFFECT] == "not_applied" for row in rejected)
    assert all(Attr.MEMORY_VERSION not in row.attributes for row in rejected)


def test_prepared_write_does_not_advance_until_acknowledged_and_cannot_finish_twice() -> None:
    collector = InMemoryCollector()
    with (
        Recording(collector) as recording,
        recording.tracer.start_as_current_span(SpanKind.SYSTEM_RUN),
    ):
        memory = MemoryTracer(recording.tracer)
        prepared = memory.prepare_write(KEY, A)
        assert memory.version(KEY) == 0
        assert not collector.records
        assert memory.finish_write(prepared, effect="accepted") == 1
        with pytest.raises(ValueError, match="already finished"):
            memory.finish_write(prepared, effect="accepted")
        assert memory.read(KEY, True, A, observed_version=None) is None
    assert Attr.MEMORY_VERSION not in spans(collector, SpanKind.MEMORY_READ)[-1].attributes


def test_overlapping_write_effects_do_not_follow_reversed_return_order() -> None:
    applied, release = Event(), Event()

    class Gated(InMemoryStore):
        def batch(self, ops: Iterable[Op]) -> list[Result]:
            values = list(ops)
            result = super().batch(values)
            if any(isinstance(op, PutOp) and op.value == A for op in values):
                applied.set()
                assert release.wait(3)
            return result

    collector = InMemoryCollector()
    with Recording(collector) as recording, ThreadPoolExecutor(max_workers=2) as workers:
        memory = MemoryTracer(recording.tracer)
        inner = Gated()
        first, second = TracedStore(inner, memory), TracedStore(inner, memory)
        future = workers.submit(first.put, NAMESPACE, "k", A)
        try:
            assert applied.wait(3)
            workers.submit(second.put, NAMESPACE, "k", B).result(timeout=3)
            assert value(second.get(NAMESPACE, "k")) == B
        finally:
            release.set()
        future.result(timeout=3)
        assert memory.version(KEY) is None
        assert value(first.get(NAMESPACE, "k")) == B
    writes = spans(collector, SpanKind.MEMORY_WRITE)
    assert len(writes) == 2
    assert all(row.attributes[Attr.MEMORY_EFFECT] == "unknown" for row in writes)
    assert not CausalGraph(collector.records).edges(EdgeKind.DATA)


@pytest.mark.parametrize("search", [False, True])
def test_read_overlapping_a_write_keeps_value_but_not_read_from_identity(search: bool) -> None:
    observed, release = Event(), Event()

    class Gated(InMemoryStore):
        def batch(self, ops: Iterable[Op]) -> list[Result]:
            values = list(ops)
            result = super().batch(values)
            if any(isinstance(op, (GetOp, SearchOp)) for op in values):
                observed.set()
                assert release.wait(3)
            return result

    collector = InMemoryCollector()
    with Recording(collector) as recording, ThreadPoolExecutor(max_workers=2) as workers:
        memory = MemoryTracer(recording.tracer)
        store = TracedStore(Gated(), memory)
        store.put(NAMESPACE, "k", A)
        ops: list[Op] = [SearchOp(NAMESPACE)] if search else [GetOp(NAMESPACE, "k")]
        future = workers.submit(store.batch, ops)
        try:
            assert observed.wait(3)
            workers.submit(store.put, NAMESPACE, "k", B).result(timeout=3)
        finally:
            release.set()
        results = future.result(timeout=3)
        hit = results[0]
        observed_value: dict[str, Any] | None
        if isinstance(hit, list):
            first_hit = hit[0]
            assert isinstance(first_hit, Item)
            observed_value = first_hit.value
        else:
            observed_value = value(hit)
        assert observed_value == A
        assert memory.version(KEY) == 2
    read = spans(collector, SpanKind.MEMORY_READ)[-1]
    assert read.attributes[Attr.DIGEST] == digest(A)
    assert Attr.MEMORY_VERSION not in read.attributes
    assert not CausalGraph(collector.records).edges(EdgeKind.DATA)


def test_cancelled_async_batch_keeps_partial_effect_unknown_and_releases_tracking() -> None:
    async def run() -> list[SpanRecord]:
        applied = asyncio.Event()

        class Gated(InMemoryStore):
            async def abatch(self, ops: Iterable[Op]) -> list[Result]:
                self.batch(ops)
                applied.set()
                await asyncio.Event().wait()
                raise AssertionError("unreachable")

        collector = InMemoryCollector()
        with (
            Recording(collector) as recording,
            recording.tracer.start_as_current_span(SpanKind.SYSTEM_RUN),
        ):
            memory = MemoryTracer(recording.tracer)
            inner = Gated()
            store = TracedStore(inner, memory)
            task = asyncio.create_task(store.aput(NAMESPACE, "k", A))
            await applied.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert value(store.get(NAMESPACE, "k")) == A
            assert memory.version(KEY) is None
            store.put(NAMESPACE, "k", B)
            assert memory.version(KEY) is None
        return collector.records

    records = asyncio.run(run())
    failed = next(row for row in records if row.kind == SpanKind.MEMORY_WRITE)
    assert failed.status == "error"
    assert failed.attributes[Attr.MEMORY_EFFECT] == "unknown"


def test_scheduled_mixed_batch_replays_one_admission_per_batch() -> None:
    def run(order: list[str] | None = None) -> tuple[list[SpanRecord], list[Result], list[str]]:
        collector = InMemoryCollector()
        scheduler = Scheduler(order)
        with (
            Recording(collector) as recording,
            recording.tracer.start_as_current_span(SpanKind.SYSTEM_RUN),
        ):
            store = TracedStore(InMemoryStore(), MemoryTracer(recording.tracer), scheduler)
            store.put(NAMESPACE, "k", A)
            result = store.batch(
                [GetOp(NAMESPACE, "k"), PutOp(NAMESPACE, "k", B), GetOp(NAMESPACE, "k")]
            )
        return collector.records, result, scheduler.log

    records, result, log = run()
    assert len([row for row in records if Attr.OP in row.attributes]) == 4
    assert schedule_of(records) == log
    replayed, replay_result, replay_log = run(schedule_of(records))
    assert [value(row) for row in result] == [value(row) for row in replay_result]
    assert schedule_of(replayed) == replay_log == log


def test_successful_native_async_mixed_batch_keeps_ambiguous_reads_unknown() -> None:
    async def run() -> list[SpanRecord]:
        collector = InMemoryCollector()
        with (
            Recording(collector) as recording,
            recording.tracer.start_as_current_span(SpanKind.SYSTEM_RUN),
        ):
            memory = MemoryTracer(recording.tracer)
            store = TracedStore(InMemoryStore(), memory)
            await store.aput(NAMESPACE, "k", A)
            result = await store.abatch(
                [GetOp(NAMESPACE, "k"), PutOp(NAMESPACE, "k", B), GetOp(NAMESPACE, "k")]
            )
            assert [value(result[0]), value(result[2])] == [A, A]
            assert memory.version(KEY) == 2
            assert value(await store.aget(NAMESPACE, "k")) == B
        return collector.records

    records = asyncio.run(run())
    reads = [row for row in records if row.kind == SpanKind.MEMORY_READ]
    assert all(Attr.MEMORY_VERSION not in row.attributes for row in reads[:2])
    assert reads[-1].attributes[Attr.MEMORY_VERSION] == 2
    assert len(CausalGraph(records).edges(EdgeKind.DATA)) == 1


def test_invalid_result_vector_does_not_acknowledge_individual_effects() -> None:
    class InvalidResult(InMemoryStore):
        def batch(self, ops: Iterable[Op]) -> list[Result]:
            super().batch(ops)
            return []

    collector = InMemoryCollector()
    with Recording(collector) as recording:
        memory = MemoryTracer(recording.tracer)
        store = TracedStore(InvalidResult(), memory)
        with pytest.raises(ValueError, match="shorter"):
            store.batch([PutOp(NAMESPACE, "k", A), PutOp(NAMESPACE, "other", B)])
        assert memory.version(KEY) is None
        assert memory.version("notes/other") is None
    assert len(collector.records) == 2
    assert all(row.status == "error" for row in collector.records)
    assert all(row.attributes[Attr.MEMORY_EFFECT] == "unknown" for row in collector.records)


def test_ambiguous_key_does_not_suppress_an_independent_acknowledged_write() -> None:
    collector = InMemoryCollector()
    with Recording(collector) as recording:
        memory = MemoryTracer(recording.tracer)
        store = TracedStore(InMemoryStore(), memory)
        store.batch(
            [PutOp(NAMESPACE, "k", A), PutOp(NAMESPACE, "k", B), PutOp(NAMESPACE, "other", A)]
        )
        assert memory.version(KEY) is None
        assert memory.version("notes/other") == 1
        assert value(store.get(NAMESPACE, "other")) == A
    writes = spans(collector, SpanKind.MEMORY_WRITE)
    assert [row.attributes[Attr.MEMORY_EFFECT] for row in writes] == [
        "unknown",
        "unknown",
        "accepted",
    ]
    assert len(CausalGraph(collector.records).edges(EdgeKind.DATA)) == 1


def test_cancelled_executor_write_cannot_later_overwrite_a_new_known_version() -> None:
    async def run() -> tuple[list[SpanRecord], dict[str, Any]]:
        entered, release, applied = Event(), Event(), Event()

        class Deferred(InMemoryStore):
            def delayed(self, ops: list[Op]) -> list[Result]:
                entered.set()
                assert release.wait(3)
                result = super().batch(ops)
                applied.set()
                return result

            async def abatch(self, ops: Iterable[Op]) -> list[Result]:
                values = list(ops)
                if any(isinstance(op, PutOp) and op.value == A for op in values):
                    return await asyncio.to_thread(self.delayed, values)
                return super().batch(values)

        collector = InMemoryCollector()
        with (
            Recording(collector) as recording,
            recording.tracer.start_as_current_span(SpanKind.SYSTEM_RUN),
        ):
            memory = MemoryTracer(recording.tracer)
            store = TracedStore(Deferred(), memory)
            store.put(NAMESPACE, "k", {"claim": "initial"})
            task = asyncio.create_task(store.aput(NAMESPACE, "k", A))
            try:
                assert await asyncio.to_thread(entered.wait, 3)
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
                assert memory.version(KEY) is None
                await store.aput(NAMESPACE, "k", B)
                assert memory.version(KEY) is None
                release.set()
                assert await asyncio.to_thread(applied.wait, 3)
                actual = await store.aget(NAMESPACE, "k")
                assert actual is not None
            finally:
                release.set()
        return collector.records, actual.value

    records, actual = asyncio.run(run())
    assert actual == A
    reads = [row for row in records if row.kind == SpanKind.MEMORY_READ]
    assert Attr.MEMORY_VERSION not in reads[-1].attributes
    assert not CausalGraph(records).edges(EdgeKind.DATA)


def test_quiescent_repeated_write_ambiguity_can_recover_without_an_exception() -> None:
    collector = InMemoryCollector()
    with Recording(collector) as recording:
        memory = MemoryTracer(recording.tracer)
        store = TracedStore(InMemoryStore(), memory)
        store.batch([PutOp(NAMESPACE, "k", A), PutOp(NAMESPACE, "k", B)])
        assert memory.version(KEY) is None
        store.put(NAMESPACE, "k", A)
        assert memory.version(KEY) == 1
        store.get(NAMESPACE, "k")
    assert len(CausalGraph(collector.records).edges(EdgeKind.DATA)) == 1


@pytest.mark.parametrize("with_exception", [False, True])
def test_direct_emitter_cannot_lift_an_unresolved_backing_effect(with_exception: bool) -> None:
    collector = InMemoryCollector()
    with Recording(collector) as recording:
        memory = MemoryTracer(recording.tracer)
        token = memory.prepare_write(KEY, A)
        memory.finish_write(
            token, effect="unknown", error=TimeoutError() if with_exception else None
        )
        with pytest.raises(ValueError, match="provenance remains unresolved"):
            memory.write(KEY, B)
        assert memory.version(KEY) is None
    assert all(row.attributes[Attr.MEMORY_EFFECT] == "unknown" for row in collector.records)


@pytest.mark.parametrize(
    ("first_namespace", "first_key", "second_namespace", "second_key"),
    [
        (("a/b",), "c", ("a", "b"), "c"),
        (("a",), "b/c", ("a", "b"), "c"),
        (("a%2Fb",), "c", ("a/b",), "c"),
    ],
)
def test_namespace_and_key_components_cannot_alias_in_data_edges(
    first_namespace: tuple[str, ...],
    first_key: str,
    second_namespace: tuple[str, ...],
    second_key: str,
) -> None:
    collector = InMemoryCollector()
    with (
        Recording(collector) as recording,
        recording.tracer.start_as_current_span(SpanKind.SYSTEM_RUN),
    ):
        memory = MemoryTracer(recording.tracer)
        store = TracedStore(InMemoryStore(), memory)
        store.put(first_namespace, first_key, A)
        store.put(second_namespace, second_key, B)
        assert value(store.get(first_namespace, first_key)) == A
        assert value(store.get(second_namespace, second_key)) == B
    graph = CausalGraph(collector.records)
    edges = graph.edges(EdgeKind.DATA)
    assert len(edges) == 2
    assert all(
        graph.records[a].attributes[Attr.DIGEST] == graph.records[b].attributes[Attr.DIGEST]
        for a, b in edges
    )
    assert (
        len({row.attributes[Attr.MEMORY_KEY] for row in spans(collector, SpanKind.MEMORY_WRITE)})
        == 2
    )


def test_non_none_put_result_cannot_attest_to_an_accepted_write() -> None:
    class RejectedResult(InMemoryStore):
        reject = False

        def batch(self, ops: Iterable[Op]) -> list[Result]:
            values = list(ops)
            if self.reject and any(isinstance(op, PutOp) for op in values):
                # Deliberately violate the native contract with a rejection flag.
                return cast("list[Result]", [False for _ in values])
            return super().batch(values)

    collector = InMemoryCollector()
    with Recording(collector) as recording:
        memory = MemoryTracer(recording.tracer)
        inner = RejectedResult()
        store = TracedStore(inner, memory)
        store.put(NAMESPACE, "k", A)
        inner.reject = True
        with pytest.raises(TypeError, match="put result must be None"):
            store.put(NAMESPACE, "k", B)
        assert value(store.get(NAMESPACE, "k")) == A
        assert memory.version(KEY) is None
        inner.reject = False
        store.put(NAMESPACE, "k", B)
        assert memory.version(KEY) is None
    writes = spans(collector, SpanKind.MEMORY_WRITE)
    assert writes[1].status == "error"
    assert writes[1].attributes[Attr.MEMORY_EFFECT] == "unknown"
    assert writes[2].attributes[Attr.MEMORY_PROVENANCE_REASON] == "unresolved_prior_batch"
    assert not CausalGraph(collector.records).edges(EdgeKind.DATA)


def test_explicit_quiescence_allows_order_ambiguity_but_never_clears_a_fence() -> None:
    collector = InMemoryCollector()
    with Recording(collector) as recording:
        memory = MemoryTracer(recording.tracer)
        completed = memory.prepare_write(KEY, A)
        memory.finish_write(completed, effect="unknown", quiescent=True)
        assert memory.write(KEY, B)[1] == 1
        unresolved = memory.prepare_write(KEY, A)
        memory.finish_write(unresolved, effect="unknown")
        later = memory.prepare_write(KEY, B)
        memory.finish_write(later, effect="unknown", quiescent=True)
        with pytest.raises(ValueError, match="provenance remains unresolved"):
            memory.write(KEY, B)
        assert memory.version(KEY) is None

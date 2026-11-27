"""Concurrent task-board workers with independent store effects and replay."""

from __future__ import annotations

import copy
import json
import operator
import random
import threading
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass
from typing import Annotated, Any, Literal, TypedDict

from emersight.collect import InMemoryCollector, PayloadStore, Recording
from emersight.instrument.langgraph import LangGraphAdapter
from emersight.instrument.model import TracedModel
from emersight.model import SpanRecord
from emersight.replay import ChatModel, Message, ModelCallError, Params, Scheduler
from langchain_core.messages import AIMessage, BaseMessage
from langgraph.graph import END, START, StateGraph
from langgraph.store.base import BaseStore, Op, Result
from pydantic import ValidationError

from workloads.research import LedgerStore, MemoryEvent
from workloads.software_tasks import Artifact, SoftwareCase

Condition = Literal["serial", "overlap", "revalidate", "disjoint", "same_value_refresh"]
CONDITIONS: tuple[Condition, ...] = (
    "serial",
    "overlap",
    "revalidate",
    "disjoint",
    "same_value_refresh",
)
NAMESPACE = ("software",)
INSTRUCTIONS = """Implement one available task on the supplied shared board.
Choose a task that has no artifact in the snapshot. Return exactly one JSON
object: {"task":"task identifier","steps":[{"op":"add","value":2}]}.
An artifact is a list-processing program of one to four operations, applied
in sequence. Allowed operations: add and multiply (integer value -10 to 10),
keep_even, keep_odd, sort (ascending), and reverse (no value field).
The program must satisfy the chosen task's requirement for every integer list.
Do not write executable code, explanations, or additional JSON fields.
"""


class State(TypedDict):
    """Framework messages are merged in node order at the fan-in boundary."""

    messages: Annotated[list[BaseMessage], operator.add]


class ConcurrentLedger(LedgerStore):
    """Independently serialize store effects, even without a tracing scheduler."""

    def __init__(self, actor: Callable[[], str | None]) -> None:
        super().__init__(actor)
        self._lock = threading.Lock()

    def batch(self, ops: Iterable[Op]) -> list[Result]:
        """Keep actual value, version and writer changes in one critical section."""
        with self._lock:
            return super().batch(ops)

    def last(self, actor: str) -> MemoryEvent:
        """Return the latest completed effect of an application-owned identity."""
        with self._lock:
            return next(event for event in reversed(self.events) if event.agent == actor)


class PhaseOrder:
    """Admit whole application phases in a seeded order, without timing sleeps."""

    def __init__(self, order: list[str], timeout: float) -> None:
        self._order = order
        self._index = 0
        self._failed = False
        self._timeout = timeout
        self._condition = threading.Condition()

    def abort(self) -> None:
        """Wake peer workers when execution cannot reach their next phase."""
        with self._condition:
            self._failed = True
            self._condition.notify_all()

    @contextmanager
    def turn(self, actor: str) -> Iterator[None]:
        """Hold a phase until it finishes, then admit the next named worker."""
        with self._condition:
            ready = self._condition.wait_for(
                lambda: (
                    self._failed
                    or (self._index < len(self._order) and self._order[self._index] == actor)
                ),
                timeout=self._timeout,
            )
            if not ready or self._failed:
                self.abort()
                raise RuntimeError("the application phase order cannot advance")
        try:
            yield
        except BaseException:
            self.abort()
            raise
        else:
            with self._condition:
                self._index += 1
                self._condition.notify_all()


@dataclass(frozen=True)
class Commit:
    """An accepted application proposal linked to independent store receipts."""

    actor: str
    proposal: int
    read: int
    write: int


@dataclass(frozen=True)
class SoftwareRun:
    """Effects and observations of one bounded concurrent invocation."""

    case: str
    condition: Condition
    worker_order: tuple[str, ...]
    proposals: dict[str, list[dict[str, Any]]]
    commits: tuple[Commit, ...]
    memory: tuple[MemoryEvent, ...]
    final: dict[str, dict[str, Any]]
    schedule: tuple[str, ...]
    spans: tuple[SpanRecord, ...]

    def effects(self) -> dict[str, object]:
        """Exclude timestamps and trace identifiers from replay comparisons."""
        return {
            "case": self.case,
            "condition": self.condition,
            "worker_order": list(self.worker_order),
            "proposals": self.proposals,
            "commits": [asdict(commit) for commit in self.commits],
            "memory": [asdict(event) for event in self.memory],
            "final": self.final,
            "schedule": list(self.schedule),
        }


def run_software(
    case: SoftwareCase,
    models: Mapping[str, ChatModel],
    *,
    seed: int,
    condition: Condition,
    replay_order: list[str] | None = None,
    payloads: PayloadStore | None = None,
    timeout: float = 600,
) -> SoftwareRun:
    """Execute two to four workers with controlled reads and commit phases.

    Models are bound to application worker names, so each worker can have its
    own immutable call journal namespace. Every worker makes one proposal;
    revalidation can replace it with at most one fresh proposal. Known model
    and action failures are retained and still reach synchronization phases.
    """
    workers = sorted(models)
    if (
        seed < 0
        or condition not in CONDITIONS
        or len(workers) not in {2, 3, 4}
        or len(case.tasks) != len(workers)
        or len({task.id for task in case.tasks}) != len(case.tasks)
        or workers != [f"worker-{i}" for i in range(len(workers))]
    ):
        raise ValueError("invalid software case, workers or condition")
    order = workers.copy()
    random.Random(seed).shuffle(order)
    actor: ContextVar[str | None] = ContextVar("software_application_actor", default=None)
    ledger = ConcurrentLedger(actor.get)
    scheduler = Scheduler(replay_order, timeout=timeout)
    reads = PhaseOrder(order, timeout)
    commits = PhaseOrder(order, timeout)
    participants = [*workers, "refresher"] if condition == "same_value_refresh" else workers
    barrier = threading.Barrier(len(participants), timeout=timeout)
    collector = InMemoryCollector()
    proposals: dict[str, list[dict[str, Any]]] = {worker: [] for worker in workers}
    accepted: list[Commit] = []
    final: dict[str, dict[str, Any]] = {}
    keys = {worker: worker if condition == "disjoint" else "board" for worker in workers}
    tasks = {
        worker: [case.tasks[index]] if condition == "disjoint" else list(case.tasks)
        for index, worker in enumerate(workers)
    }

    @contextmanager
    def identity(name: str) -> Iterator[None]:
        token = actor.set(name)
        try:
            yield
        finally:
            actor.reset(token)

    with Recording(collector) as recording:
        adapter = LangGraphAdapter(
            recording.tracer, workflow="software-board", scheduler=scheduler, payloads=payloads
        )
        traced = {
            name: TracedModel(model, recording.tracer, scheduler=scheduler, payloads=payloads)
            for name, model in models.items()
        }

        def initialize(state: State, store: BaseStore) -> dict[str, Any]:
            with identity("coordinator"):
                for key in sorted(set(keys.values())):
                    store.put(NAMESPACE, key, {"artifacts": {}})
            return {"messages": [AIMessage(content="Implement the available tasks.")]}

        def snapshot(worker: str, store: BaseStore) -> tuple[dict[str, Any], int]:
            item = store.get(NAMESPACE, keys[worker])
            if item is None:
                raise RuntimeError("initialized board is absent")
            return copy.deepcopy(item.value), ledger.last(worker).index

        def propose(worker: str, board: dict[str, Any], read: int) -> Artifact | None:
            visible = {
                "worker": worker,
                "tasks": [asdict(task) for task in tasks[worker]],
                "snapshot": board,
            }
            entry: dict[str, Any] = {"read": read, "input": visible}
            proposals[worker].append(entry)
            try:
                completion = traced[worker].complete(
                    [
                        Message(role="system", content=INSTRUCTIONS),
                        Message(role="user", content=json.dumps(visible, sort_keys=True)),
                    ],
                    Params(seed=42, max_tokens=1024),
                )
                entry["output"] = completion.text
                entry["finish_reason"] = completion.finish_reason
                if completion.finish_reason == "length":
                    raise ValueError("completion reached the output token limit")
                artifact = Artifact.model_validate_json(completion.text)
                if artifact.task not in {task.id for task in tasks[worker]}:
                    raise ValueError("selected task is unavailable to this worker")
                if artifact.task in board["artifacts"]:
                    raise ValueError("selected task already has an artifact in this snapshot")
                entry["artifact"] = artifact.model_dump()
                return artifact
            except (ModelCallError, ValidationError, ValueError) as error:
                entry["error"] = type(error).__name__ + ": " + str(error)
                return None

        def apply(
            worker: str,
            store: BaseStore,
            board: dict[str, Any],
            read: int,
            artifact: Artifact | None,
        ) -> None:
            if artifact is None:
                return
            changed = copy.deepcopy(board)
            changed["artifacts"][artifact.task] = {"worker": worker, **artifact.model_dump()}
            store.put(NAMESPACE, keys[worker], changed)
            accepted.append(
                Commit(worker, len(proposals[worker]) - 1, read, ledger.last(worker).index)
            )

        def node(worker: str) -> Callable[..., dict[str, Any]]:
            def run(state: State, store: BaseStore) -> dict[str, Any]:
                with identity(worker):
                    try:
                        if condition == "serial":
                            with commits.turn(worker):
                                board, read = snapshot(worker, store)
                                apply(worker, store, board, read, propose(worker, board, read))
                        else:
                            with reads.turn(worker):
                                board, read = snapshot(worker, store)
                            barrier.wait()
                            artifact = propose(worker, board, read)
                            barrier.wait()
                            with commits.turn(worker):
                                if condition == "revalidate":
                                    current, current_read = snapshot(worker, store)
                                    if current != board:
                                        artifact = propose(worker, current, current_read)
                                    board, read = current, current_read
                                apply(worker, store, board, read, artifact)
                    except BaseException:
                        reads.abort()
                        commits.abort()
                        barrier.abort()
                        raise
                return {"messages": [AIMessage(content=f"{worker} completed its bounded attempt.")]}

            return run

        def refresh(state: State, store: BaseStore) -> dict[str, Any]:
            with identity("refresher"):
                try:
                    barrier.wait()
                    item = store.get(NAMESPACE, "board")
                    if item is None:
                        raise RuntimeError("initialized board is absent during refresh")
                    store.put(NAMESPACE, "board", copy.deepcopy(item.value))
                    barrier.wait()
                except BaseException:
                    reads.abort()
                    commits.abort()
                    barrier.abort()
                    raise
            return {"messages": []}

        def inspect(state: State, store: BaseStore) -> dict[str, Any]:
            with identity("inspector"):
                for key in sorted(set(keys.values())):
                    item = store.get(NAMESPACE, key)
                    if item is None:
                        raise RuntimeError("final board is absent")
                    final[key] = copy.deepcopy(item.value)
            return {"messages": []}

        graph = StateGraph(State)
        graph.add_node("coordinator", adapter.node("coordinator", initialize))
        graph.add_node("inspector", adapter.node("inspector", inspect))
        graph.add_edge(START, "coordinator")
        for worker in workers:
            graph.add_node(worker, adapter.node(worker, node(worker)))
            graph.add_edge("coordinator", worker)
        if condition == "same_value_refresh":
            graph.add_node("refresher", adapter.node("refresher", refresh))
            graph.add_edge("coordinator", "refresher")
        graph.add_edge(participants, "inspector")
        graph.add_edge("inspector", END)
        app = graph.compile(store=adapter.store(ledger))
        with adapter.run():
            app.invoke({"messages": []}, {"max_concurrency": len(participants)})
    if replay_order is not None and scheduler.log != replay_order:
        raise RuntimeError("software replay did not consume its complete schedule")
    return SoftwareRun(
        case.id,
        condition,
        tuple(order),
        proposals,
        tuple(accepted),
        tuple(ledger.events),
        final,
        tuple(scheduler.log),
        tuple(collector.records),
    )

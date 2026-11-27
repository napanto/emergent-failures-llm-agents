"""Record and replay of the interleaving of concurrent agents.

Under concurrency, what an agent reads depends on timing, so its prompts
differ between runs and the model-call cache alone does not reproduce a
run. The scheduler closes that gap at the seams the substrate already
controls. Every seam operation (a store batch, a model call, a tool call)
is admitted through it and receives an identity (agent id, per-agent
counter and kind) and a sequence number, its position in the schedule;
both go on the span, so the recorded trace is the schedule. In replay the
scheduler admits each event only when it is the next one of the recorded
order. Memory operations are exclusive: the store operation runs inside
the admission, so the order of effects is the order of admissions. Model
and tool calls are admitted in issue order and run concurrently; their
completion is a second scheduled event, so the point at which an agent
resumes with a result is replayed as well.

A run is therefore deterministic given its seed, the model-call cache and
its own trace, under one contract: between two seam operations an agent's
code is a pure function of the results it received, so time, randomness
and unlogged input must either go through a seam or be seeded. A replayed
run that reaches an event the record does not expect, or in which every
live agent waits for an event that cannot come, fails with
:class:`ScheduleDivergenceError`, like a cache miss in replay-only mode,
instead of silently producing a different run.

Limits: the scheduler blocks the calling thread, so it serves LangGraph's
synchronous execution, where parallel nodes run in a thread pool, and not
its asyncio path; operation identities assume one activation of an agent
at a time; tool calls are re-executed on replay, so tools with external
effects need their own record.
"""

from __future__ import annotations

import threading
import time
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING

from emersight.model import Attr

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Sequence

    from emersight.model import SpanRecord

SYSTEM = "system"
"""Agent id used for operations issued outside any agent's activation."""

END = "/end"
"""Suffix of the completion event of a non-exclusive operation."""


class ScheduleDivergenceError(RuntimeError):
    """A replayed run issued an operation the recorded schedule does not expect."""


@dataclass
class Admission:
    """What the scheduler hands to an admitted operation."""

    op: str
    seq: int
    seq_end: int | None = None


def schedule_of(records: Iterable[SpanRecord]) -> list[str]:
    """The admission order recorded in a span stream.

    Args:
        records: Spans of one run.

    Returns:
        Operation identities in sequence order; spans without an operation
        identity are ignored. Identical stamps shared by one batch are
        deduplicated; contradictory operation/sequence stamps raise ValueError.
    """
    stamped: dict[int, str] = {}
    identities: dict[str, int] = {}

    def add(sequence: int, operation: str) -> None:
        if (
            stamped.get(sequence, operation) != operation
            or identities.get(operation, sequence) != sequence
        ):
            raise ValueError("contradictory operation/sequence stamps")
        stamped[sequence] = operation
        identities[operation] = sequence

    for record in records:
        op = record.attributes.get(Attr.OP)
        seq = record.attributes.get(Attr.SEQ)
        end = record.attributes.get(Attr.SEQ_END)
        if not isinstance(op, str) or type(seq) is not int:
            continue
        add(seq, op)
        if type(end) is int:
            add(end, op + END)
    return [op for _, op in sorted(stamped.items())]


class Scheduler:
    """Admits seam operations, recording their order or enforcing a recorded one.

    Without an ``order`` the scheduler records: exclusive operations are
    serialised, everything else is admitted as it arrives. With an ``order``
    it replays: an event waits until it is the next of the order, or fails
    if it cannot be. A deadlock is declared when every live agent has been
    waiting for longer than ``grace`` while the expected event belongs to
    none of them; the grace period covers the moment in which the framework
    is still starting another agent's thread. ``timeout`` is the backstop.
    """

    def __init__(
        self, order: Sequence[str] | None = None, *, timeout: float = 30.0, grace: float = 1.0
    ) -> None:
        self._order = None if order is None else list(order)
        self._remaining: Counter[str] = Counter(self._order or [])
        self._timeout = timeout
        self._grace = grace
        self._cond = threading.Condition()
        self._counters: Counter[str] = Counter()
        self._exclusive_held = False
        self._live: Counter[str] = Counter()
        self._waiting: Counter[str] = Counter()
        self._failure: str | None = None
        self.log: list[str] = []

    @property
    def replaying(self) -> bool:
        """Whether a recorded order is being enforced."""
        return self._order is not None

    def op_id(self, agent: str | None, kind: str) -> str:
        """The identity of the next operation of an agent.

        Args:
            agent: The executing agent, or ``None`` outside any activation.
            kind: The seam: ``memory``, ``model`` or ``tool``.

        Returns:
            ``agent:n:kind`` with ``n`` counting that agent's operations from
            one.
        """
        name = agent or SYSTEM
        with self._cond:
            self._counters[name] += 1
            return f"{name}:{self._counters[name]}:{kind}"

    def enter_agent(self, agent: str) -> None:
        """Note that an agent's activation started; used to detect deadlock."""
        with self._cond:
            self._live[agent] += 1

    def leave_agent(self, agent: str) -> None:
        """Note that an agent's activation ended."""
        with self._cond:
            self._live[agent] -= 1
            self._cond.notify_all()

    @contextmanager
    def admit(self, op: str, *, exclusive: bool) -> Iterator[Admission]:
        """Admit an operation for the duration of the block.

        Args:
            op: The operation identity from :meth:`op_id`.
            exclusive: Hold the block against other exclusive operations, so
                that its effects take place in admission order.

        Yields:
            The admission, with the sequence number assigned.

        Raises:
            ScheduleDivergenceError: In replay, when the event is not in the
                remaining schedule, when every live agent waits for an event
                that cannot come, or when its turn does not come in time.
        """
        admission = self._enter(op, exclusive)
        try:
            yield admission
        finally:
            if exclusive:
                with self._cond:
                    self._exclusive_held = False
                    self._cond.notify_all()

    def complete(self, admission: Admission) -> int:
        """Schedule the completion event of a non-exclusive operation.

        In replay the caller blocks until the recorded completion order says
        the agent may resume with its result.

        Args:
            admission: The operation's admission.

        Returns:
            The sequence number of the completion event.
        """
        admission.seq_end = self._enter(admission.op + END, False).seq
        return admission.seq_end

    def _enter(self, op: str, exclusive: bool) -> Admission:
        with self._cond:
            if self._order is not None:
                self._replay_wait(op, exclusive)
            elif exclusive:
                self._cond.wait_for(lambda: not self._exclusive_held)
            if exclusive:
                self._exclusive_held = True
            self.log.append(op)
            self._cond.notify_all()
            return Admission(op=op, seq=len(self.log))

    def _replay_wait(self, op: str, exclusive: bool) -> None:
        assert self._order is not None
        if self._remaining[op] == 0:
            self._fail(f"{op} is not in the remaining schedule")
        self._waiting[op] += 1
        try:
            self._cond.notify_all()
            deadline = time.monotonic() + self._timeout
            while True:
                arrived = self._cond.wait_for(
                    lambda: (
                        self._failure is not None or self._stuck() or self._is_turn(op, exclusive)
                    ),
                    max(0.0, deadline - time.monotonic()),
                )
                if self._failure is not None:
                    raise ScheduleDivergenceError(self._failure)
                if self._is_turn(op, exclusive):
                    break
                if not arrived:
                    self._fail(f"{op} waited for its turn; the schedule expects {self._expected()}")
                # Every live agent waits. The framework may still be starting
                # another agent's thread, so give it the grace period first.
                settled = self._cond.wait_for(
                    lambda: (
                        self._failure is not None
                        or not self._stuck()
                        or self._is_turn(op, exclusive)
                    ),
                    self._grace,
                )
                if not settled:
                    self._fail(f"every live agent waits; the schedule expects {self._expected()}")
        finally:
            self._waiting[op] -= 1
        self._remaining[op] -= 1

    def _fail(self, message: str) -> None:
        self._failure = message
        self._cond.notify_all()
        raise ScheduleDivergenceError(message)

    def _expected(self) -> str | None:
        assert self._order is not None
        return self._order[len(self.log)] if len(self.log) < len(self._order) else None

    def _is_turn(self, op: str, exclusive: bool) -> bool:
        return self._expected() == op and not (exclusive and self._exclusive_held)

    def _stuck(self) -> bool:
        live = sum(self._live.values())
        waiting = sum(self._waiting.values())
        expected = self._expected()
        if live == 0 or waiting < live:
            return False
        return expected is None or self._waiting[expected] == 0

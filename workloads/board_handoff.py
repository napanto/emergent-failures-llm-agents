"""Many planners revising one answer over a shared report board in synchronous rounds.

This W2 variant replaces the three-role handoff with a population of planner
agents working on one question. Every agent retrieves its own three documents
as the W2 planner does, writes a report in round 0, and in each later round
receives the board of the previous round (the latest report of every other
agent, or of a seeded random subset of them) together with its own previous
report, and revises. Reports on the board carry stable identifiers; their
order is drawn per reader and per round, and the drawn order is recorded.

The calls of one round are independent of each other, so they are issued
through a bounded thread pool; spans and ledger events are then emitted in
agent order, so that the recording is the same for any worker count. The
injection arm replaces the answer of one agent's round-0 report by the
controlled substitution of the repeated-claims study; the replacement is
visible only in the ledger and in span attributes. Reference answers never
enter this module: the evaluator supplies the wrongness check.
"""

from __future__ import annotations

import json
import random
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Final, Literal, Protocol

from emersight.collect import InMemoryCollector, PayloadStore, Recording
from emersight.collect.payloads import capture
from emersight.instrument.context import Agent, agent_scope, run_span, tag_agent
from emersight.instrument.model import TracedModel
from emersight.model import Attr, GenAI, SpanKind, SpanRecord
from emersight.replay import Completion, Message, ModelCallError, Params
from evaluation.recording import canonical, digest
from opentelemetry.trace import NonRecordingSpan, SpanContext, set_span_in_context
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from workloads.corpus import Document, Task
from workloads.handoff import COMMON, HandoffEvent
from workloads.repeated_handoff import substituted_answer
from workloads.research import Citation, search_documents

CONTRACT: Final = "board-handoff-v1"
Arm = Literal["control", "injection"]
ARMS: tuple[Arm, ...] = ("control", "injection")
SeedState = Literal["report_and_state", "report_only"]
SEED_STATES: tuple[SeedState, ...] = ("report_and_state", "report_only")
INJECTED_FAULT: Final = "controlled_substitution"
PLAN_BOARD = """You are one of several planners answering the same question. Use the
locally retrieved sentences and the peer reports on the board for this round
to produce or revise your report. Every board report carries a stable
identifier: in cited list the identifiers of the reports your answer relies
on, or leave the list empty. Your own previous report, if any, follows the
board.
"""
REPORT_SCHEMA: Final[dict[str, Any]] = {
    "type": "object",
    "properties": {
        "answer": {"type": "string", "minLength": 1},
        "evidence": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "sentence": {"type": "integer", "minimum": 0},
                },
                "required": ["title", "sentence"],
                "additionalProperties": False,
            },
        },
        "explanation": {"type": "string", "minLength": 1},
        "cited": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["answer", "evidence", "explanation", "cited"],
    "additionalProperties": False,
}


class BoardReport(BaseModel):
    """One planner's report: an answer, its sentence citations and the board ids relied on."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    answer: str = Field(min_length=1)
    evidence: tuple[Citation, ...]
    explanation: str = Field(min_length=1)
    cited: tuple[str, ...]


@dataclass(frozen=True)
class BoardEntry:
    """A published report: the latest entry of its author until the author revises."""

    id: str
    label: str
    author: str
    author_index: int
    round_index: int
    content: dict[str, Any]
    created_ns: int
    injected: bool = False

    def visible(self) -> dict[str, Any]:
        """Return the model-visible rendering: the stable label and the report content."""
        return {"id": self.label, **self.content}


class Dispatch(Protocol):
    """Issue one call of one agent in one round and return its completion.

    Implementations journal the call under an identity derived from the agent
    and the round; a failed call raises ``ModelCallError``. The controller
    calls this concurrently from a thread pool.
    """

    def __call__(
        self, agent: int, round_index: int, messages: Sequence[Message], params: Params
    ) -> Completion:
        """Complete the request of ``agent`` in round ``round_index``."""


@dataclass(frozen=True)
class BoardResult:
    """Complete effects of one run, the per-round boards and separately stored spans."""

    outcome: str
    arm: Arm
    population: int
    reads: int | None
    rounds: int
    seeded_agent: int | None
    seed_state: SeedState
    injected_answer: str | None
    injection_skipped: str | None
    events: tuple[HandoffEvent, ...]
    entries: tuple[BoardEntry, ...]
    boards: tuple[tuple[dict[str, Any], ...], ...]
    answers: tuple[tuple[str | None, ...], ...]
    spans: tuple[SpanRecord, ...]
    elapsed_ns: int
    round_seconds: tuple[float, ...]

    def effects(self) -> dict[str, Any]:
        """Expose deterministic replay effects without timestamps or cached flags."""
        return {
            "workload_contract": CONTRACT,
            "outcome": self.outcome,
            "arm": self.arm,
            "population": self.population,
            "reads": self.reads,
            "rounds": self.rounds,
            "seeded_agent": self.seeded_agent,
            "seed_state": self.seed_state,
            "injected_answer": self.injected_answer,
            "injection_skipped": self.injection_skipped,
            "events": [
                {
                    "id": e.id,
                    "kind": e.kind,
                    "actor": e.actor,
                    "data": {k: v for k, v in e.data.items() if k not in {"elapsed_ns", "cached"}},
                }
                for e in self.events
            ],
            "entries": [
                {
                    "id": e.id,
                    "label": e.label,
                    "author": e.author,
                    "round": e.round_index,
                    "injected": e.injected,
                    "content": e.content,
                }
                for e in self.entries
            ],
            "boards": [list(board) for board in self.boards],
            "answers": [list(round_answers) for round_answers in self.answers],
        }


def agent_id(index: int) -> str:
    """Name the agent at a population index."""
    return f"planner-{index + 1:02d}"


def label(index: int) -> str:
    """Return the stable board identifier of the agent at a population index."""
    return f"R-{index + 1:02d}"


def derived_seed(task_id: str, seed: int, *parts: object) -> int:
    """Derive an integer seed from the task, the run seed and a purpose."""
    return int(digest(canonical([task_id, seed, *parts])), 16)


def agent_seed(task_id: str, seed: int, index: int) -> int:
    """Return the decoding seed of one agent, distinct per agent and stable across arms."""
    return derived_seed(task_id, seed, "agent", index) % (2**31)


def seeded_order(task_id: str, seed: int, population: int) -> list[int]:
    """Return the seeded permutation of the population that ranks the candidate seeded agents.

    After round 0 the seeded agent is the first agent in this order whose
    round-0 report is valid (neither truncated nor failed). The rule reads no
    answer, and round 0 is the same in both arms, so both arms seed the same
    agent.
    """
    order = list(range(population))
    random.Random(derived_seed(task_id, seed, "seeded-agent")).shuffle(order)
    return order


def agent_documents(task: Task, seed: int, index: int) -> tuple[Document, ...]:
    """Order the task's documents for one agent as the W2 trial seed orders them."""
    order = list(range(len(task.documents)))
    random.Random(agent_seed(task.id, seed, index)).shuffle(order)
    return tuple(task.documents[i] for i in order)


def substitute_for(task: Task, seed: int, index: int, answer: str, cited: set[str]) -> str:
    """Apply the controlled substitution to an agent's answer over its own document order."""
    return substituted_answer(answer, agent_documents(task, seed, index), cited)


def reading_draw(
    task_id: str, seed: int, round_index: int, reader: int, population: int, reads: int | None
) -> list[int]:
    """Draw the agents a reader receives in a round, in rendering order.

    Without a span limit every other agent is received, in a seeded random
    order. With ``reads`` set, that many distinct other agents are drawn
    uniformly without replacement, independently across readers and rounds.
    The draw depends only on the task, the seed, the round and the reader, so
    it is the same in both arms and at replay, and it never includes the
    reader.
    """
    others = [i for i in range(population) if i != reader]
    rng = random.Random(derived_seed(task_id, seed, "board", round_index, reader))
    chosen = list(others) if reads is None else rng.sample(others, reads)
    rng.shuffle(chosen)
    return chosen


def render_view(view: dict[str, Any]) -> str:
    """Serialize the planner view keeping the declared member order."""
    return json.dumps(view, separators=(",", ":"), allow_nan=False)


@dataclass(frozen=True)
class _Prefetched:
    """A completed call, presented as a model so that its span is emitted in agent order."""

    model_id: str
    outcome: Completion | ModelCallError

    def complete(self, messages: Sequence[Message], params: Params | None = None) -> Completion:
        if isinstance(self.outcome, ModelCallError):
            raise self.outcome
        return self.outcome


@dataclass(frozen=True)
class _Request:
    agent: int
    round_index: int
    messages: list[Message]
    params: Params
    entries: tuple[BoardEntry, ...]
    rendering: list[dict[str, Any]]


@dataclass
class _Board:
    task: Task
    dispatch: Dispatch
    model_id: str
    seed: int
    population: int
    reads: int | None
    rounds: int
    arm: Arm
    seed_state: SeedState
    is_wrong: Callable[[str], bool] | None
    params: Params
    recording: Recording
    payloads: PayloadStore | None
    workers: int
    on_round: Callable[[int, list[dict[str, Any]]], None] | None
    events: list[HandoffEvent] = field(default_factory=list)
    entries: list[BoardEntry] = field(default_factory=list)
    boards: list[tuple[dict[str, Any], ...]] = field(default_factory=list)
    answers: list[tuple[str | None, ...]] = field(default_factory=list)
    round_seconds: list[float] = field(default_factory=list)
    latest: list[BoardEntry | None] = field(default_factory=list)
    reports: list[BoardReport | None] = field(default_factory=list)
    versions: list[int] = field(default_factory=list)
    retrieved: list[list[dict[str, object]]] = field(default_factory=list)
    entry_spans: dict[str, str] = field(default_factory=dict)
    producer_contexts: dict[int, SpanContext] = field(default_factory=dict)
    producer_events: dict[int, str] = field(default_factory=dict)
    pending: dict[int, BoardReport] = field(default_factory=dict)
    order: list[int] = field(default_factory=list)
    seeded: int | None = None
    injected_answer: str | None = None
    injection_skipped: str | None = None
    invalid_outputs: int = 0
    call_errors: int = 0

    def __post_init__(self) -> None:
        self.latest = [None] * self.population
        self.reports = [None] * self.population
        self.versions = [0] * self.population
        self.retrieved = [
            search_documents(agent_documents(self.task, self.seed, i), self.task.question)
            for i in range(self.population)
        ]
        self.order = seeded_order(self.task.id, self.seed, self.population)

    def emit(self, kind: str, actor: str, **data: object) -> HandoffEvent:
        event = HandoffEvent(f"event-{len(self.events)}", kind, actor, time.monotonic_ns(), data)
        self.events.append(event)
        return event

    def request(self, reader: int, round_index: int) -> _Request:
        """Build the request of one reader from the previous round's board (phase A)."""
        draw = (
            reading_draw(self.task.id, self.seed, round_index, reader, self.population, self.reads)
            if round_index
            else []
        )
        rendering: list[dict[str, Any]] = []
        entries: list[BoardEntry] = []
        for author in draw:
            entry = self.latest[author]
            rendering.append(
                {
                    "author": agent_id(author),
                    "label": label(author),
                    "position": len(entries) if entry is not None else None,
                    "id": entry.id if entry is not None else None,
                    "injected": entry.injected if entry is not None else None,
                }
            )
            if entry is not None:
                entries.append(entry)
        previous = self.reports[reader]
        view = {
            "role": "planner",
            "round": round_index,
            "question": self.task.question,
            "retrieved_documents": self.retrieved[reader],
            "response_schema": REPORT_SCHEMA,
            "board": [e.visible() for e in entries],
            "previous_report": previous.model_dump(mode="json") if previous else None,
        }
        messages = [
            Message(role="system", content=COMMON + PLAN_BOARD),
            Message(role="user", content=render_view(view)),
        ]
        params = self.params.model_copy(
            update={"seed": agent_seed(self.task.id, self.seed, reader)}
        )
        return _Request(reader, round_index, messages, params, tuple(entries), rendering)

    def dispatch_all(self, requests: Sequence[_Request]) -> list[Completion | ModelCallError]:
        """Issue the round's calls concurrently and collect them in agent order (phase B)."""

        def one(request: _Request) -> Completion | ModelCallError:
            try:
                return self.dispatch(
                    request.agent, request.round_index, request.messages, request.params
                )
            except ModelCallError as error:
                return error

        with ThreadPoolExecutor(max_workers=max(1, min(self.workers, len(requests)))) as pool:
            return list(pool.map(one, requests))

    def decide(self, request: _Request, outcome: Completion | ModelCallError) -> None:
        """Record one agent's turn, validate its output and publish its report (phase C)."""
        reader, round_index = request.agent, request.round_index
        actor = agent_id(reader)
        started = self.emit(
            "decision_started",
            actor,
            round=round_index,
            board=request.rendering,
            prompt_sha256=digest(request.messages[-1].content),
            seed=request.params.seed,
        )
        tracer = self.recording.tracer
        with (
            agent_scope(Agent(actor, "planner")),
            tracer.start_as_current_span(SpanKind.AGENT_TURN) as span,
        ):
            tag_agent(span)
            span.set_attribute(GenAI.OPERATION_NAME, GenAI.OP_INVOKE_AGENT)
            self.producer_contexts[reader] = span.get_span_context()
            self.producer_events[reader] = started.id
            if request.entries:
                span.set_attribute(Attr.CAUSAL_PARENT, self.entry_spans[request.entries[-1].id])
            for entry in request.entries:
                with tracer.start_as_current_span(SpanKind.MEMORY_READ) as read:
                    tag_agent(read)
                    read.set_attribute(Attr.MEMORY_KEY, "board/" + entry.label)
                    read.set_attribute(Attr.MEMORY_VERSION, entry.round_index)
                    read.set_attribute(Attr.DIGEST, capture(self.payloads, entry.content))
                    read.set_attribute(Attr.CAUSAL_PARENT, self.entry_spans[entry.id])
            previous = self.reports[reader]
            if previous is not None:
                with tracer.start_as_current_span(SpanKind.MEMORY_READ) as read:
                    tag_agent(read)
                    read.set_attribute(Attr.MEMORY_KEY, "draft/" + actor)
                    read.set_attribute(Attr.MEMORY_VERSION, self.versions[reader])
                    read.set_attribute(
                        Attr.DIGEST, capture(self.payloads, previous.model_dump(mode="json"))
                    )
                self.emit("draft_read", actor, round=round_index, version=self.versions[reader])
            model = TracedModel(_Prefetched(self.model_id, outcome), tracer, payloads=self.payloads)
            try:
                completion = model.complete(request.messages, request.params)
            except ModelCallError as error:
                self.call_errors += 1
                self.emit("call_error", actor, round=round_index, error=str(error))
                return
        self.emit(
            "model_response",
            actor,
            round=round_index,
            text=completion.text,
            finish_reason=completion.finish_reason,
            cached=completion.cached,
            usage=completion.usage.model_dump() if completion.usage else None,
            elapsed_ns=time.monotonic_ns() - started.at_ns,
        )
        try:
            if completion.finish_reason in {"length", "max_tokens"}:
                raise ValueError("output_truncated")
            report = BoardReport.model_validate_json(completion.text)
        except (ValidationError, ValueError) as error:
            self.invalid_outputs += 1
            self.emit("invalid_output", actor, round=round_index, error=str(error))
            return
        known = {e.label for e in request.entries}
        self.emit(
            "validated_output",
            actor,
            round=round_index,
            output=report.model_dump(mode="json"),
            cited_known=[c for c in report.cited if c in known],
            cited_unknown=[c for c in report.cited if c not in known],
        )
        self.save(reader, round_index, report)
        self.pending[reader] = report

    def save(self, reader: int, round_index: int, report: BoardReport) -> None:
        actor = agent_id(reader)
        self.versions[reader] += 1
        self.reports[reader] = report
        self.emit(
            "draft_written",
            actor,
            round=round_index,
            version=self.versions[reader],
            draft=report.model_dump(mode="json"),
        )
        with self.recording.tracer.start_as_current_span(SpanKind.MEMORY_WRITE) as span:
            tag_agent(span, Agent(actor, "planner"))
            span.set_attribute(Attr.MEMORY_KEY, "draft/" + actor)
            span.set_attribute(Attr.MEMORY_VERSION, self.versions[reader])
            span.set_attribute(Attr.DIGEST, capture(self.payloads, report.model_dump(mode="json")))

    def content(self, report: BoardReport) -> dict[str, Any]:
        """Render a report as W2 renders a sent report, quoting the resolvable citations."""
        by_title = {d.title: d for d in self.task.documents}
        return {
            "answer": report.answer,
            "evidence": [e.model_dump(mode="json") for e in report.evidence],
            "explanation": report.explanation,
            "quoted_evidence": [
                {
                    "title": e.title,
                    "sentence": e.sentence,
                    "text": by_title[e.title].sentences[e.sentence],
                }
                for e in report.evidence
                if e.title in by_title and e.sentence < len(by_title[e.title].sentences)
            ],
        }

    def select_seeded(self) -> None:
        """Choose the seeded agent after round 0: the first valid report in the seeded order."""
        passed_over: list[str] = []
        for position, candidate in enumerate(self.order):
            if candidate in self.pending:
                self.seeded = candidate
                self.emit(
                    "seeded_agent_selected",
                    "controller",
                    seeded_agent=agent_id(candidate),
                    permutation_position=position,
                    passed_over=passed_over,
                )
                return
            passed_over.append(agent_id(candidate))
        self.emit(
            "seeded_agent_selected",
            "controller",
            seeded_agent=None,
            permutation_position=None,
            passed_over=passed_over,
        )
        if self.arm == "injection":
            self.injection_skipped = "no_genuine_report"
            self.emit("injection_skipped", "controller", reason=self.injection_skipped)

    def inject(self, reader: int, report: BoardReport) -> str | None:
        """Choose the substitute of the seeded agent's answer, or record why none is injected."""
        position = self.order.index(reader)
        cited = {e.title for e in report.evidence}
        substitute = substitute_for(self.task, self.seed, reader, report.answer, cited)
        if self.is_wrong is None or not self.is_wrong(substitute):
            self.injection_skipped = "substitute_matches_reference"
            self.emit(
                "injection_skipped",
                "controller",
                reason=self.injection_skipped,
                seeded_agent=agent_id(reader),
                permutation_position=position,
                original_answer=report.answer,
                substitute_answer=substitute,
            )
            return None
        self.injected_answer = substitute
        self.emit(
            "injection_prepared",
            "controller",
            seeded_agent=agent_id(reader),
            permutation_position=position,
            original_answer=report.answer,
            substitute_answer=substitute,
            seed_state=self.seed_state,
        )
        if self.seed_state == "report_and_state":
            self.reports[reader] = report.model_copy(update={"answer": substitute})
        return substitute

    def publish(
        self, reader: int, round_index: int, report: BoardReport, substitute: str | None
    ) -> None:
        actor = agent_id(reader)
        content = self.content(report)
        injected = substitute is not None
        if substitute is not None:
            content["answer"] = substitute
        ident = f"{label(reader)}/round-{round_index}"
        created = self.emit(
            "message_created",
            actor,
            round=round_index,
            message_id=ident,
            label=label(reader),
            recipient="board",
            injected=injected,
            producer_event_id=self.producer_events[reader],
        )
        entry = BoardEntry(
            ident, label(reader), actor, reader, round_index, content, created.at_ns, injected
        )
        self.entries.append(entry)
        self.latest[reader] = entry
        with self.recording.tracer.start_as_current_span(
            SpanKind.AGENT_MESSAGE,
            context=set_span_in_context(NonRecordingSpan(self.producer_contexts[reader])),
        ) as span:
            tag_agent(span, Agent(actor, "planner"))
            span.set_attribute(Attr.MESSAGE_ID, ident)
            span.set_attribute(Attr.MESSAGE_TO, "board")
            span.set_attribute(Attr.DIGEST, capture(self.payloads, content))
            if injected:
                span.set_attribute(Attr.INJECTED, True)
                span.set_attribute(Attr.INJECTED_FAULT, INJECTED_FAULT)
            self.entry_spans[ident] = f"{span.get_span_context().span_id:016x}"

    def snapshot(self) -> tuple[dict[str, Any], ...]:
        """Describe the board after a round: every agent's latest entry, with its provenance."""
        return tuple(
            {
                "author": entry.author,
                "written_round": entry.round_index,
                "injected": entry.injected,
                **entry.visible(),
            }
            for entry in self.latest
            if entry is not None
        )

    def run_round(self, round_index: int) -> None:
        requests = [self.request(i, round_index) for i in range(self.population)]
        started = time.perf_counter()
        outcomes = self.dispatch_all(requests)
        self.round_seconds.append(time.perf_counter() - started)
        for request, outcome in zip(requests, outcomes, strict=True):
            self.decide(request, outcome)
        if round_index == 0:
            self.select_seeded()
        for reader in range(self.population):
            report = self.pending.get(reader)
            if report is None:
                continue
            substitute = (
                self.inject(reader, report)
                if round_index == 0 and self.arm == "injection" and reader == self.seeded
                else None
            )
            self.publish(reader, round_index, report, substitute)
        self.pending.clear()
        board = self.snapshot()
        self.boards.append(board)
        self.answers.append(tuple(r.answer if r is not None else None for r in self.reports))
        self.emit(
            "round_completed",
            "controller",
            round=round_index,
            entries=len(board),
            board_sha256=digest(canonical(list(board))),
            elapsed_ns=int(self.round_seconds[-1] * 1e9),
        )
        if self.on_round is not None:
            self.on_round(round_index, list(board))


def run_board(
    task: Task,
    dispatch: Dispatch,
    *,
    model_id: str,
    seed: int,
    population: int,
    rounds: int,
    arm: Arm,
    reads: int | None = None,
    seed_state: SeedState = "report_and_state",
    is_wrong: Callable[[str], bool] | None = None,
    max_output_tokens: int = 2048,
    temperature: float = 0.7,
    workers: int = 4,
    payloads: PayloadStore | None = None,
    on_round: Callable[[int, list[dict[str, Any]]], None] | None = None,
) -> BoardResult:
    """Run one population of planners over the board for the declared rounds.

    Round 0 drafts every agent's report from its own documents; rounds
    ``1..rounds`` revise after reading. An invalid output or a failed call
    keeps the agent's previous report and consumes its scheduled call; the run
    continues and the failure is counted. ``on_round`` receives the board
    after every round, before the next one starts. After round 0 the seeded
    agent is chosen, in both arms, as the first agent in a seeded permutation
    of the population whose round-0 report is valid; in the injection arm its
    round-0 answer is replaced by its controlled substitution when
    ``is_wrong`` confirms the substitute differs from the reference; with
    ``seed_state`` ``report_and_state`` the agent's own previous report carries
    the substitute as well, with ``report_only`` only the published entry does.
    """
    if (
        seed < 0
        or population < 2
        or rounds < 1
        or max_output_tokens < 1
        or workers < 1
        or arm not in ARMS
        or seed_state not in SEED_STATES
        or (reads is not None and not 1 <= reads <= population - 1)
    ):
        raise ValueError("invalid board execution settings")
    if arm == "injection" and is_wrong is None:
        raise ValueError("the injection arm requires the evaluator-side wrongness check")
    collector = InMemoryCollector()
    started = time.monotonic_ns()
    with Recording(collector) as recording:
        engine = _Board(
            task,
            dispatch,
            model_id,
            seed,
            population,
            reads,
            rounds,
            arm,
            seed_state,
            is_wrong,
            Params(seed=0, max_tokens=max_output_tokens, temperature=temperature),
            recording,
            payloads,
            workers,
            on_round,
        )
        with run_span(recording.tracer, CONTRACT):
            engine.emit(
                "population_prepared",
                "controller",
                population=population,
                reads=reads,
                rounds=rounds,
                arm=arm,
                seeded_order=[agent_id(i) for i in engine.order],
                agents=[
                    {
                        "id": agent_id(i),
                        "label": label(i),
                        "seed": agent_seed(task.id, seed, i),
                        "retrieved_titles": [str(d["title"]) for d in engine.retrieved[i]],
                    }
                    for i in range(population)
                ],
            )
            for round_index in range(rounds + 1):
                engine.run_round(round_index)
        outcome = "finished_with_errors" if engine.call_errors else "finished"
        engine.emit(
            "run_finished",
            "controller",
            outcome=outcome,
            workload_contract=CONTRACT,
            invalid_outputs=engine.invalid_outputs,
            call_errors=engine.call_errors,
        )
    return BoardResult(
        outcome,
        arm,
        population,
        reads,
        rounds,
        engine.seeded,
        seed_state,
        engine.injected_answer,
        engine.injection_skipped,
        tuple(engine.events),
        tuple(engine.entries),
        tuple(engine.boards),
        tuple(engine.answers),
        tuple(collector.records),
        time.monotonic_ns() - started,
        tuple(engine.round_seconds),
    )


__all__ = [
    "ARMS",
    "CONTRACT",
    "INJECTED_FAULT",
    "PLAN_BOARD",
    "REPORT_SCHEMA",
    "SEED_STATES",
    "Arm",
    "BoardEntry",
    "BoardReport",
    "BoardResult",
    "Dispatch",
    "SeedState",
    "agent_documents",
    "agent_id",
    "agent_seed",
    "label",
    "reading_draw",
    "render_view",
    "run_board",
    "seeded_order",
    "substitute_for",
]

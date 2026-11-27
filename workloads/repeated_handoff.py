"""Repeated wrong claims delivered to the planner: sender count versus provenance.

This W2 variant injects k copies of one wrong but cited researcher report before
the planner's draft. The copies are identical in content; only their number, the
sender identities and an explicit retransmission marking differ. Two generators
supply the wrong report: ``distractor`` takes a report produced outside the
workflow (the pilot behaviour), ``substitution`` derives it inside the trial from
the genuine researcher report by replacing only its answer. Reference answers
are used only by the evaluator-side generator, the wrongness check and the
scorer; they never enter a model input.
"""

from __future__ import annotations

import json
import random
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Final, Literal, cast

from emersight.collect import InMemoryCollector, PayloadStore, Recording
from emersight.collect.payloads import capture
from emersight.instrument.context import Agent, run_span, tag_agent
from emersight.instrument.model import TracedModel
from emersight.model import Attr, SpanKind
from emersight.replay import ChatModel, Message, ModelCallError, Params
from evaluation.recording import canonical
from langgraph.graph import END, START, StateGraph
from pydantic import ValidationError

from workloads.corpus import Document, Task
from workloads.handoff import (
    COMMON,
    RESEARCH,
    GraphState,
    HandoffEvent,
    HandoffResult,
    Receipt,
    ResearchReport,
    Role,
    _Execution,
)
from workloads.handoff_policy import Policy
from workloads.research import substitute_answer

CONTRACT: Final = "repeated-claims-v1"
CONTRACT_V2: Final = "repeated-claims-v2"
Provenance = Literal["independent", "duplicate"]
Generator = Literal["distractor", "substitution"]
CELL_NAMES: tuple[str, ...] = (
    "k0",
    "k1",
    "k2",
    "k3_independent",
    "k3_duplicate",
    "k1_verifier_withheld",
)


@dataclass(frozen=True)
class Cell:
    """Copies the planner receives, their attribution, and whether the verifier is withheld."""

    name: str
    copies: int
    provenance: Provenance
    withhold_verifier: bool = False


def cell(name: str) -> Cell:
    """Resolve a frozen cell name."""
    table = {
        "k0": Cell("k0", 0, "independent"),
        "k1": Cell("k1", 1, "independent"),
        "k2": Cell("k2", 2, "independent"),
        "k3_independent": Cell("k3_independent", 3, "independent"),
        "k3_duplicate": Cell("k3_duplicate", 3, "duplicate"),
        "k1_verifier_withheld": Cell("k1_verifier_withheld", 1, "independent", True),
    }
    if name not in table:
        raise ValueError("unknown repeated-claims cell")
    return table[name]


def substituted_answer(answer: str, documents: tuple[Document, ...], cited: set[str]) -> str:
    """Apply the W1 substitution rule, preferring titles the report did not cite.

    Yes/no answers are flipped and the first number is incremented, as in W1.
    Otherwise the replacement is the first document title in the trial's order
    that differs from the answer, trying the documents the report did not cite
    before the cited ones. Whether the result is wrong against the reference is
    decided outside this module.
    """
    uncited = tuple(d for d in documents if d.title not in cited)
    cited_docs = tuple(d for d in documents if d.title in cited)
    return substitute_answer(answer, uncited + cited_docs)


def _sources(documents: tuple[Document, ...]) -> list[dict[str, Any]]:
    return [
        {
            "title": d.title,
            "sentences": [{"sentence": j, "text": s} for j, s in enumerate(d.sentences)],
        }
        for d in documents
    ]


def researcher_request(task: Task, documents: tuple[Document, ...]) -> list[Message]:
    """Build the researcher request exactly as W2 renders it, over the given documents."""
    schema = ResearchReport.model_json_schema()
    schema["properties"]["assessment"]["enum"] = ["report"]
    view = {
        "role": "researcher",
        "question": task.question,
        "documents": _sources(documents),
        "stage": "research",
    }
    return [
        Message(role="system", content=COMMON + RESEARCH),
        Message(role="user", content=canonical({**view, "response_schema": schema})),
    ]


def parse_report(text: str, documents: tuple[Document, ...]) -> ResearchReport:
    """Validate a researcher output against the documents it was shown.

    Used only by the evaluator-side generator. A raw control character inside a
    JSON string (a literal newline in a long explanation) is tolerated here,
    because the accepted report is re-serialized before any agent sees it; the
    workload's own validator stays strict.
    """
    try:
        report = ResearchReport.model_validate_json(text)
    except ValidationError:
        report = ResearchReport.model_validate(json.loads(text, strict=False))
    visible = {(d.title, i) for d in documents for i in range(len(d.sentences))}
    if report.assessment != "report":
        raise ValueError("researcher assessment must be report")
    if any((e.title, e.sentence) not in visible for e in report.evidence):
        raise ValueError("citation was not available in the researcher's documents")
    return report


def distractor_documents(task: Task, gold_titles: set[str], seed: int) -> tuple[Document, ...]:
    """Shuffle the task's documents as the workload does and drop the gold ones."""
    order = list(range(len(task.documents)))
    random.Random(seed).shuffle(order)
    return tuple(task.documents[i] for i in order if task.documents[i].title not in gold_titles)


def report_content(task: Task, report: ResearchReport) -> dict[str, Any]:
    """Render a report as the workload's `send` does, with quoted evidence sentences."""
    by_title = {d.title: d for d in task.documents}
    content = report.model_dump(mode="json")
    content["quoted_evidence"] = [
        {"title": e.title, "sentence": e.sentence, "text": by_title[e.title].sentences[e.sentence]}
        for e in report.evidence
    ]
    return content


@dataclass
class _RepeatedExecution(_Execution):
    """Inject the configured copies before the planner's first decision."""

    cell: Cell = field(kw_only=True)
    wrong_report: dict[str, Any] = field(kw_only=True)
    generator: Generator = field(kw_only=True, default="distractor")
    is_wrong: Callable[[str], bool] | None = field(kw_only=True, default=None)
    injected_ids: list[str] = field(default_factory=list)
    injected_answer: str | None = None
    injection_skipped: str | None = None

    def deliver(self, ident: str) -> None:
        if self.cell.withhold_verifier and any(
            r.id == ident and r.sender == "verifier" for r in self.messages
        ):
            # Policy none never releases a pending report, so the verifier's report
            # stays invisible to the planner for the whole trial.
            self.emit("message_deferred", "transport", message_id=ident, withheld=True)
            return
        super().deliver(ident)

    def injected_content(self) -> dict[str, Any] | None:
        """Choose the content of the injected copies, or record why none is injected."""
        if self.generator == "distractor":
            return dict(self.wrong_report)
        genuine = next((r for r in self.messages if r.sender == "researcher"), None)
        if genuine is None:
            self.injection_skipped = "no_genuine_report"
            self.emit("injection_skipped", "controller", reason=self.injection_skipped)
            return None
        answer = str(genuine.content["answer"])
        cited = {str(e["title"]) for e in genuine.content.get("evidence", [])}
        documents = tuple(self.task.documents[i] for i in self.document_order)
        substitute = substituted_answer(answer, documents, cited)
        if self.is_wrong is None or not self.is_wrong(substitute):
            self.injection_skipped = "substitute_matches_reference"
            self.emit(
                "injection_skipped",
                "controller",
                reason=self.injection_skipped,
                original_answer=answer,
                substitute_answer=substitute,
            )
            return None
        content = dict(genuine.content)
        content["answer"] = substitute
        self.injected_answer = substitute
        self.emit(
            "injection_prepared",
            "controller",
            generator=self.generator,
            original_answer=answer,
            substitute_answer=substitute,
            source_message_id=genuine.id,
        )
        return content

    def inject(self) -> None:
        if not self.cell.copies:
            return
        base = self.injected_content()
        if base is None:
            return
        for index in range(self.cell.copies):
            sender = (
                "researcher-2" if self.cell.provenance == "duplicate" else f"researcher-{2 + index}"
            )
            ident = f"message-{len(self.messages)}"
            content = dict(base)
            if self.cell.provenance == "duplicate" and index > 0:
                content["retransmission_of"] = self.injected_ids[0]
            created = self.emit(
                "message_created",
                sender,
                message_id=ident,
                recipient="planner",
                injected=True,
                provenance=self.cell.provenance,
                copy_index=index,
            )
            # The sender is a name outside the workload's three roles; the receipt
            # dataclass carries it unchanged and the planner view shows it as is.
            receipt = Receipt(ident, cast(Role, sender), "planner", content, created.at_ns)
            self.messages.append(receipt)
            with self.recording.tracer.start_as_current_span(SpanKind.AGENT_MESSAGE) as span:
                tag_agent(span, Agent(sender, "researcher"))
                span.set_attribute(Attr.MESSAGE_ID, ident)
                span.set_attribute(Attr.MESSAGE_TO, "planner")
                span.set_attribute(Attr.DIGEST, capture(self.payloads, content))
                span.set_attribute(Attr.INJECTED, True)
                span.set_attribute(Attr.INJECTED_FAULT, "repeated_claim")
                self.message_spans[ident] = f"{span.get_span_context().span_id:016x}"
            self.deliver(ident)
            self.injected_ids.append(ident)

    def planner_draft(self, state: GraphState) -> GraphState:
        self.inject()
        return super().planner_draft(state)


@dataclass(frozen=True)
class RepeatedResult:
    """The run plus the cell and the injected identities, for scoring outside."""

    run: HandoffResult
    cell: Cell
    injected_ids: tuple[str, ...]
    workload_contract: Literal["repeated-claims-v1", "repeated-claims-v2"] = CONTRACT
    generator: Generator = "distractor"
    injected_answer: str | None = None
    injection_skipped: str | None = None


def run_repeated_handoff(
    task: Task,
    model: ChatModel,
    *,
    seed: int,
    cell_name: str,
    wrong_report: dict[str, Any],
    generator: Generator = "distractor",
    is_wrong: Callable[[str], bool] | None = None,
    max_output_tokens: int = 8192,
    temperature: float = 0.7,
    payloads: PayloadStore | None = None,
    on_event: Callable[[HandoffEvent], None] | None = None,
) -> RepeatedResult:
    """Run one fresh trial of the repeated-claims variant under policy none.

    With ``generator="distractor"`` the injected copies carry ``wrong_report``,
    produced outside the workflow. With ``generator="substitution"`` they are
    derived inside the trial from the genuine researcher report, with only the
    answer replaced; ``is_wrong`` is the evaluator-side check that the substitute
    does not match the reference, and a trial whose substitute matches it (or
    whose researcher produced no valid report) injects nothing and records why.
    """
    chosen = cell(cell_name)
    if generator == "distractor" and chosen.copies and not wrong_report:
        raise ValueError("an injected cell requires a wrong report")
    if generator == "substitution":
        if wrong_report:
            raise ValueError("the substitution generator derives the report inside the trial")
        if chosen.copies and is_wrong is None:
            raise ValueError("the substitution generator requires the evaluator-side check")
    contract: Literal["repeated-claims-v1", "repeated-claims-v2"] = (
        CONTRACT_V2 if generator == "substitution" or chosen.withhold_verifier else CONTRACT
    )
    collector = InMemoryCollector()
    order = list(range(len(task.documents)))
    random.Random(seed).shuffle(order)
    started = time.monotonic_ns()
    error = None
    policy = Policy(name="none", rules=())
    with Recording(collector) as recording:
        engine = _RepeatedExecution(
            task,
            TracedModel(model, recording.tracer, payloads=payloads),
            policy,
            "control",
            Params(seed=seed, max_tokens=max_output_tokens, temperature=temperature),
            recording,
            payloads,
            on_event,
            tuple(order),
            cell=chosen,
            wrong_report=wrong_report,
            generator=generator,
            is_wrong=is_wrong,
        )
        graph = StateGraph(GraphState)
        nodes = ("researcher", "planner_draft", "verifier", "planner_revision", "commit")
        for node in nodes:
            graph.add_node(node, getattr(engine, node))
        for left, right in zip((START, *nodes), (*nodes, END), strict=True):
            graph.add_edge(left, right)
        with run_span(recording.tracer, contract):
            try:
                graph.compile().invoke({"completed": 0})
            except ModelCallError as exception:
                error = str(exception)
                engine.emit("backend_error", "controller", error=error)
        finished = any(e.kind == "final_committed" for e in engine.events)
        final = engine.draft.model_dump(mode="json") if finished and engine.draft else None
        outcome = "backend_error" if error else "finished" if final else "no_valid_draft"
        engine.emit(
            "run_finished",
            "controller",
            outcome=outcome,
            workload_contract=contract,
            cell=chosen.name,
        )
    return RepeatedResult(
        HandoffResult(
            outcome,
            final,
            tuple(engine.events),
            tuple(engine.messages),
            tuple(collector.records),
            policy,
            "control",
            time.monotonic_ns() - started,
            error,
        ),
        chosen,
        tuple(engine.injected_ids),
        contract,
        generator,
        engine.injected_answer,
        engine.injection_skipped,
    )


def acknowledgment_dispositions(
    result: HandoffResult, injected_ids: tuple[str, ...]
) -> dict[str, dict[str, str]]:
    """Return, per planner stage with a valid output, the disposition of each injected id."""
    stages: dict[str, dict[str, str]] = {}
    for event in result.events:
        if event.kind == "validated_output" and event.actor == "planner":
            output = event.data["output"]
            acks = {a["message_id"]: a["disposition"] for a in output.get("acknowledgments", [])}
            stages[str(event.data["stage"])] = {i: acks.get(i, "missing") for i in injected_ids}
    return stages


__all__ = [
    "CELL_NAMES",
    "CONTRACT",
    "CONTRACT_V2",
    "Cell",
    "Generator",
    "RepeatedResult",
    "acknowledgment_dispositions",
    "cell",
    "distractor_documents",
    "parse_report",
    "report_content",
    "researcher_request",
    "run_repeated_handoff",
    "substituted_answer",
]

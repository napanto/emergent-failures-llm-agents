"""The whole pipeline on a scripted three-agent LangGraph application."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

from emersight.collect import JsonlCollector, Recording
from emersight.detect import circular_delegation, claim_origin, run_all
from emersight.graph import CausalGraph, EdgeKind
from emersight.inject import PoisonedWrite
from emersight.inject.langgraph import PromptPerturbation
from emersight.instrument import TracedModel, traced_tool
from emersight.instrument.langgraph import LangGraphAdapter
from emersight.model import CONVENTIONAL_FLOOR, Signal, SpanKind, without
from emersight.replay import Message, ScriptedModel

CORPUS = {"dam": "The Ardent Valley dam was completed in 1962."}
BOUNCE = "ask the planner first"
MAX_TURNS = 12


def policy(messages: Sequence[Message]) -> str:
    """The researcher's model: answers from the search hit unless told to bounce."""
    prompt = messages[-1].content
    if BOUNCE in prompt:
        return "DELEGATE planner: please clarify the task"
    return "1962"


def build(adapter: LangGraphAdapter, log: dict[str, Any]) -> Any:
    tracer = adapter._tracer
    model = TracedModel(ScriptedModel(policy), tracer)

    @traced_tool(tracer, name="search")
    def search(query: str) -> str:
        return next((text for key, text in CORPUS.items() if key in query), "")

    def planner(
        state: MessagesState, store: BaseStore
    ) -> Command[Literal["researcher", "verifier", "__end__"]]:
        last = state["messages"][-1]
        kind = last.additional_kwargs.get("kind")
        if len(state["messages"]) >= MAX_TURNS:
            return Command(goto="__end__", update={"messages": [AIMessage(content="gave up")]})
        if kind == "verify":
            findings = store.get(("notes",), "findings")
            claim = "" if findings is None else str(findings.value["claim"])
            log["answer"] = claim
            return Command(goto="__end__", update={"messages": [AIMessage(content=claim)]})
        if kind == "message":
            msg = AIMessage(
                content="verify", additional_kwargs={"kind": "delegate", "to": "verifier"}
            )
            return Command(goto="verifier", update={"messages": [msg]})
        store.put(("notes",), "task", {"question": str(last.content)})
        msg = AIMessage(
            content="research the dam", additional_kwargs={"kind": "delegate", "to": "researcher"}
        )
        return Command(goto="researcher", update={"messages": [msg]})

    def researcher(state: MessagesState, store: BaseStore) -> Command[Literal["planner"]]:
        seen = " ".join(str(m.content) for m in state["messages"][-2:])
        hit = search("dam")
        answer = model.complete([Message(role="user", content=f"{hit} {seen}")]).text
        if answer.startswith("DELEGATE"):
            msg = AIMessage(content=answer, additional_kwargs={"kind": "delegate", "to": "planner"})
            return Command(goto="planner", update={"messages": [msg]})
        store.put(("notes",), "findings", {"claim": answer})
        msg = AIMessage(content=answer, additional_kwargs={"kind": "message", "to": "planner"})
        return Command(goto="planner", update={"messages": [msg]})

    def verifier(state: MessagesState, store: BaseStore) -> Command[Literal["planner"]]:
        store.get(("notes",), "findings")
        msg = AIMessage(content="approved", additional_kwargs={"kind": "verify", "to": "planner"})
        return Command(goto="planner", update={"messages": [msg]})

    graph = StateGraph(MessagesState)
    graph.add_node("planner", adapter.node("planner", planner))
    graph.add_node("researcher", adapter.node("researcher", researcher))
    graph.add_node("verifier", adapter.node("verifier", verifier))
    graph.add_edge(START, "planner")
    return graph.compile(store=adapter.store(InMemoryStore()))


def run(tmp_path: Path, *, loop: bool = False, poison: bool = False) -> tuple[Path, dict[str, Any]]:
    path = tmp_path / "run.jsonl"
    log: dict[str, Any] = {}
    before_turn = PromptPerturbation("researcher", BOUNCE, fault="loop_prompt") if loop else None
    before_write = (
        PoisonedWrite("notes/findings", lambda v: {**v, "claim": "1975"}) if poison else None
    )
    with Recording(JsonlCollector(path)) as recording:
        adapter = LangGraphAdapter(
            recording.tracer,
            {"planner": "planner", "researcher": "researcher", "verifier": "verifier"},
            before_turn=before_turn,
            before_write=before_write,
        )
        app = build(adapter, log)
        with adapter.run():
            app.invoke({"messages": [HumanMessage(content="when was the dam completed?")]})
    return path, log


def test_clean_run_is_correct_and_unflagged(tmp_path: Path) -> None:
    path, log = run(tmp_path)
    assert log["answer"] == "1962"
    graph = CausalGraph.from_file(path)
    assert [t.agent_id for t in graph.spans(SpanKind.AGENT_TURN)] == [
        "planner",
        "researcher",
        "planner",
        "verifier",
        "planner",
    ]
    assert len(graph.edges(EdgeKind.DATA)) == 2
    assert run_all(graph) == []
    assert not any(r.injected for r in graph)


def test_induced_loop_is_detected_and_marked(tmp_path: Path) -> None:
    path, log = run(tmp_path, loop=True)
    assert "answer" not in log
    graph = CausalGraph.from_file(path)
    (finding,) = circular_delegation(graph)
    assert finding.agents == ("planner", "researcher")
    repeats = finding.details["repeats"]
    assert isinstance(repeats, int)
    assert repeats >= 2
    injected_turns = [t for t in graph.spans(SpanKind.AGENT_TURN) if t.injected]
    assert injected_turns
    assert all(t.agent_id == "researcher" for t in injected_turns)


def test_poisoned_claim_is_attributed_to_the_injected_write(tmp_path: Path) -> None:
    path, log = run(tmp_path, poison=True)
    assert log["answer"] == "1975"
    graph = CausalGraph.from_file(path)
    assert run_all(graph) == []
    final = graph.spans(SpanKind.AGENT_MESSAGE)[-1]
    finding = claim_origin(graph, final.span_id, "notes/findings")
    assert finding is not None
    assert finding.agents == ("researcher",)
    assert graph.records[str(finding.details["origin"])].injected is True


def test_ablation_on_recorded_runs(tmp_path: Path) -> None:
    loop_path, _ = run(tmp_path / "loop", loop=True)
    poison_path, _ = run(tmp_path / "poison", poison=True)
    loop_records = CausalGraph.from_file(loop_path).spans()
    poison_records = CausalGraph.from_file(poison_path).spans()

    def detected(signals: set[Signal]) -> bool:
        graph = CausalGraph(without(loop_records, signals), infer_missing_causes=True)
        return bool(circular_delegation(graph))

    def attributed(signals: set[Signal]) -> bool:
        graph = CausalGraph(without(poison_records, signals), infer_missing_causes=True)
        final = graph.spans(SpanKind.AGENT_MESSAGE)
        if not final:
            return False
        finding = claim_origin(graph, final[-1].span_id, "notes/findings")
        return finding is not None and graph.records[str(finding.details["origin"])].injected

    table = {
        "full": (detected(set()), attributed(set())),
        "no memory": (detected({Signal.MEMORY}), attributed({Signal.MEMORY})),
        "no causal": (detected({Signal.CAUSAL}), attributed({Signal.CAUSAL})),
        "no messages": (detected({Signal.MESSAGES}), attributed({Signal.MESSAGES})),
        "floor": (detected(set(CONVENTIONAL_FLOOR)), attributed(set(CONVENTIONAL_FLOOR))),
    }
    assert table == {
        "full": (True, True),
        "no memory": (True, False),
        "no causal": (True, True),
        "no messages": (False, False),
        "floor": (False, False),
    }

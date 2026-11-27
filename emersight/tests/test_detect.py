from emersight.detect import Finding, circular_delegation, claim_origin, delegation_chains, run_all
from emersight.graph import CausalGraph
from emersight.model import CONVENTIONAL_FLOOR, Attr, Signal, SpanKind, without
from support import Stream, research_team


def test_clean_run_has_no_cycle() -> None:
    graph = CausalGraph(research_team())
    chains = delegation_chains(graph)
    assert [[t.agent_id for t in c] for c in chains] == [
        ["planner", "researcher"],
        ["planner", "verifier"],
    ]
    assert circular_delegation(graph) == []
    assert run_all(graph) == []


def test_looping_run_is_flagged_once_with_the_cycle() -> None:
    graph = CausalGraph(research_team(loop=True))
    (finding,) = circular_delegation(graph)
    assert isinstance(finding, Finding)
    assert finding.detector == "circular_delegation"
    assert finding.agents == ("planner", "researcher")
    assert finding.details["repeats"] == 3
    assert finding.details["chain_length"] == 6
    turns = {t.span_id: t for t in graph.spans(SpanKind.AGENT_TURN)}
    assert [turns[s].agent_id for s in finding.spans] == [
        "planner",
        "researcher",
        "planner",
        "researcher",
        "planner",
        "researcher",
    ]
    assert "planner -> researcher -> planner" in finding.summary


def test_longer_cycles_and_min_length() -> None:
    s = Stream()
    a = s.turn("a")
    d1 = s.message(a, SpanKind.AGENT_DELEGATE, "b")
    b = s.turn("b", cause=d1)
    d2 = s.message(b, SpanKind.AGENT_DELEGATE, "c")
    c = s.turn("c", cause=d2)
    d3 = s.message(c, SpanKind.AGENT_DELEGATE, "a")
    s.turn("a", cause=d3)
    graph = CausalGraph(s.records)
    (finding,) = circular_delegation(graph)
    assert finding.agents == ("a", "b", "c")
    assert finding.details["repeats"] == 1
    assert circular_delegation(graph, min_length=4) == []


def test_replies_break_delegation_chains() -> None:
    s = Stream()
    a = s.turn("a")
    d1 = s.message(a, SpanKind.AGENT_DELEGATE, "b")
    b = s.turn("b", cause=d1)
    reply = s.message(b, SpanKind.AGENT_MESSAGE, "a")
    a2 = s.turn("a", cause=reply)
    d2 = s.message(a2, SpanKind.AGENT_DELEGATE, "b")
    s.turn("b", cause=d2)
    graph = CausalGraph(s.records)
    assert [[t.agent_id for t in c] for c in delegation_chains(graph)] == [["a", "b"], ["a", "b"]]
    assert circular_delegation(graph) == []


def test_claim_origin_attributes_the_final_answer_to_the_researchers_write() -> None:
    graph = CausalGraph(research_team(poison=True))
    final = graph.spans(SpanKind.AGENT_MESSAGE)[-1]
    finding = claim_origin(graph, final.span_id, "notes/findings")
    assert finding is not None
    assert finding.agents == ("researcher",)
    origin = graph.records[str(finding.details["origin"])]
    assert origin.injected is True
    assert finding.details["version"] == 1
    assert claim_origin(graph, final.span_id, "notes/absent") is None


def test_claim_origin_picks_the_lowest_version_read_on_the_way() -> None:
    s = Stream()
    w = s.turn("writer")
    s.write(w, "k", 1)
    first = s.message(w, SpanKind.AGENT_MESSAGE, "reader")
    r = s.turn("reader", cause=first)
    s.read(r, "k", 1)
    s.write(r, "k", 2)
    second = s.message(r, SpanKind.AGENT_MESSAGE, "final")
    f = s.turn("final", cause=second)
    s.read(f, "k", 2)
    out = s.message(f, SpanKind.AGENT_MESSAGE, "user")
    finding = claim_origin(CausalGraph(s.records), out.span_id, "k")
    assert finding is not None
    assert finding.agents == ("writer",)
    assert len(finding.spans) == 2


def test_without_removes_kinds_attributes_and_descendants() -> None:
    records = research_team()
    no_memory = without(records, [Signal.MEMORY])
    assert not any(r.kind in {SpanKind.MEMORY_READ, SpanKind.MEMORY_WRITE} for r in no_memory)
    assert len(no_memory) == len(records) - 4
    no_causal = without(records, [Signal.CAUSAL])
    assert len(no_causal) == len(records)
    assert not any(Attr.CAUSAL_PARENT in r.attributes for r in no_causal)
    assert not any(Attr.MESSAGE_TO in r.attributes for r in no_causal)
    assert all(Attr.AGENT_ID in r.attributes for r in no_causal if r.agent_id)
    assert [r.span_id for r in no_causal] == [r.span_id for r in records]
    s = Stream()
    t = s.turn("a")
    m = s.message(t, SpanKind.AGENT_MESSAGE, "b")
    s.add(SpanKind.TOOL_EXECUTE, "a", parent=m.span_id)
    assert [r.kind for r in without(s.records, [Signal.MESSAGES])] == [SpanKind.AGENT_TURN]


def test_ablation_removes_descendants_from_child_first_export_order() -> None:
    stream = Stream()
    turn = stream.turn("a")
    message = stream.message(turn, SpanKind.AGENT_MESSAGE, "b")
    tool = stream.add(SpanKind.TOOL_EXECUTE, "a", parent=message.span_id)
    stream.add(SpanKind.MODEL_COMPLETE, "a", parent=tool.span_id)
    reversed_records = list(reversed(stream.records))
    reduced = without(iter(reversed_records), [Signal.MESSAGES])
    assert reduced == [turn]


def test_ablation_of_the_hand_built_run() -> None:
    records = research_team(loop=True, poison=True)

    def detect(stream: list) -> tuple[int, bool]:  # type: ignore[type-arg]
        graph = CausalGraph(stream, infer_missing_causes=True)
        final = graph.spans(SpanKind.AGENT_MESSAGE)
        attributed = False
        if final:
            finding = claim_origin(graph, final[-1].span_id, "notes/findings")
            attributed = (
                finding is not None and graph.records[str(finding.details["origin"])].injected
            )
        return len(circular_delegation(graph)), attributed

    assert detect(records) == (1, True)
    assert detect(without(records, [Signal.MEMORY])) == (1, False)
    assert detect(without(records, [Signal.CAUSAL])) == (1, True)
    assert detect(without(records, [Signal.MESSAGES])) == (0, False)
    assert detect(without(records, CONVENTIONAL_FLOOR)) == (0, False)

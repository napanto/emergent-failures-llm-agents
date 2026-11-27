from emersight.graph import CausalGraph, EdgeKind
from emersight.model import Attr, SpanKind
from support import Stream, research_team


def _by_kind(graph: CausalGraph, kind: SpanKind) -> list[str]:
    return [r.span_id for r in graph.spans(kind)]


def test_edges_of_a_clean_run() -> None:
    graph = CausalGraph(research_team())
    turns = graph.spans(SpanKind.AGENT_TURN)
    assert [t.agent_id for t in turns] == [
        "planner",
        "researcher",
        "planner",
        "verifier",
        "planner",
    ]
    control = graph.edges(EdgeKind.CONTROL)
    communication = graph.edges(EdgeKind.COMMUNICATION)
    data = graph.edges(EdgeKind.DATA)
    assert len(control) == 2
    assert len(communication) == 2
    assert len(data) == 2
    delegates = _by_kind(graph, SpanKind.AGENT_DELEGATE)
    assert control == [(delegates[0], turns[1].span_id), (delegates[1], turns[3].span_id)]
    writes = graph.spans(SpanKind.MEMORY_WRITE)
    reads = graph.spans(SpanKind.MEMORY_READ)
    assert data == [(writes[0].span_id, reads[0].span_id), (writes[1].span_id, reads[1].span_id)]
    run = graph.spans(SpanKind.SYSTEM_RUN)[0]
    assert all(graph.edge_kind(run.span_id, t.span_id) is EdgeKind.CONTAINS for t in turns)
    assert all(graph.cause(t.span_id) is not None for t in turns[1:])
    assert graph.cause(turns[0].span_id) is None
    assert graph.turn_of(writes[1].span_id) == turns[1]
    assert graph.turn_of(run.span_id) is None


def test_reads_of_unwritten_versions_have_no_data_edge() -> None:
    s = Stream()
    t = s.turn("a")
    s.read(t, "k", 0)
    s.read(t, "k", 7)
    assert CausalGraph(s.records).edges(EdgeKind.DATA) == []


def test_dangling_causal_parents_are_ignored() -> None:
    s = Stream()
    s.add(SpanKind.AGENT_TURN, "a", attributes={Attr.CAUSAL_PARENT: "f" * 16})
    graph = CausalGraph(s.records)
    assert graph.edges(EdgeKind.CONTROL) == graph.edges(EdgeKind.COMMUNICATION) == []


def test_inference_recovers_causes_from_ordering_when_the_signal_is_absent() -> None:
    records = research_team()
    stripped = [
        r.model_copy(
            update={
                "attributes": {k: v for k, v in r.attributes.items() if k != Attr.CAUSAL_PARENT}
            }
        )
        for r in records
    ]
    explicit = CausalGraph(records)
    without = CausalGraph(stripped)
    inferred = CausalGraph(stripped, infer_missing_causes=True)
    assert without.edges(EdgeKind.CONTROL) == []
    assert sorted(inferred.edges(EdgeKind.CONTROL)) == sorted(explicit.edges(EdgeKind.CONTROL))
    assert sorted(inferred.edges(EdgeKind.COMMUNICATION)) == sorted(
        explicit.edges(EdgeKind.COMMUNICATION)
    )
    assert all(
        data.get("inferred")
        for _, _, data in inferred.graph.edges(data=True)
        if data["kind"] in (EdgeKind.CONTROL, EdgeKind.COMMUNICATION)
    )


def test_provenance_follows_content_across_agents() -> None:
    graph = CausalGraph(research_team())
    final = graph.spans(SpanKind.AGENT_MESSAGE)[-1]
    closure = graph.provenance(final.span_id)
    kinds = [r.kind for r in closure]
    assert final not in closure
    assert kinds.count(SpanKind.AGENT_TURN) == 5
    assert kinds.count(SpanKind.MEMORY_WRITE) == 2
    assert kinds.count(SpanKind.MEMORY_READ) == 2
    assert SpanKind.TOOL_EXECUTE in kinds
    assert SpanKind.SYSTEM_RUN not in kinds
    assert closure == sorted(closure, key=lambda r: r.start_ns)
    first_delegate = graph.spans(SpanKind.AGENT_DELEGATE)[0]
    assert graph.provenance(first_delegate.span_id) == [graph.spans(SpanKind.AGENT_TURN)[0]]


def test_agent_projection_counts_relations() -> None:
    graph = CausalGraph(research_team())
    agents = graph.agent_graph()
    assert set(agents.nodes) == {"planner", "researcher", "verifier"}
    assert agents["planner"]["researcher"]["count"] == 2
    assert agents["researcher"]["planner"]["count"] == 1
    assert agents["planner"]["verifier"]["count"] == 1
    assert agents["verifier"]["planner"]["count"] == 1
    control_only = graph.agent_graph([EdgeKind.CONTROL])
    assert list(control_only.edges) == [("planner", "researcher"), ("planner", "verifier")]

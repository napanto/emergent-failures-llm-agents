from emersight.detect import claim_versions, replica_conflicts, run_all
from emersight.graph import CausalGraph
from emersight.model import Attr, AttributeValue, SpanKind, SpanRecord
from support import Stream


def publish(s: Stream, turn: SpanRecord, claims: list[tuple[str, str]], content: str) -> SpanRecord:
    agent = turn.agent_id
    assert agent is not None
    attributes: dict[str, AttributeValue] = {
        Attr.MESSAGE_ID: content,
        Attr.MESSAGE_TO: "board",
        Attr.DIGEST: content,
        Attr.CLAIM_IDS: [c for c, _ in claims],
        Attr.CLAIM_DIGESTS: [d for _, d in claims],
    }
    return s.add(SpanKind.AGENT_MESSAGE, agent, parent=turn.span_id, attributes=attributes)


def read_entry(s: Stream, turn: SpanRecord, entry: SpanRecord, *, by_digest: bool) -> SpanRecord:
    agent = turn.agent_id
    assert agent is not None
    attributes: dict[str, AttributeValue] = {Attr.MEMORY_KEY: "board/" + entry.span_id}
    if by_digest:
        attributes[Attr.DIGEST] = str(entry.attributes[Attr.DIGEST])
    else:
        attributes[Attr.CAUSAL_PARENT] = entry.span_id
    return s.add(SpanKind.MEMORY_READ, agent, parent=turn.span_id, attributes=attributes)


def board_run() -> tuple[Stream, dict[str, SpanRecord]]:
    """Two holders and one corrupted holder of f1 publish; two readers relay one version each."""
    s = Stream()
    run = s.add(SpanKind.SYSTEM_RUN, duration=10_000)
    spans: dict[str, SpanRecord] = {}
    for agent, claims in (
        ("h1", [("f1", "d1")]),
        ("h2", [("f1", "d1"), ("f3", "d3")]),
        ("x", [("f1", "d2")]),
        ("n", [("f9", "d9")]),
    ):
        turn = s.turn(agent, run=run)
        spans[agent] = publish(s, turn, claims, content=agent + "-0")
    r = s.turn("r", run=run)
    read_entry(s, r, spans["h2"], by_digest=False)
    spans["r"] = publish(s, r, [("f1", "d1")], content="r-1")
    q = s.turn("q", run=run)
    read_entry(s, q, spans["x"], by_digest=True)
    spans["q"] = publish(s, q, [("f1", "d2"), ("f9", "d9")], content="q-1")
    return s, spans


def test_versions_separate_holders_from_relayers_by_recorded_reads() -> None:
    s, spans = board_run()
    versions = claim_versions(CausalGraph(s.records))
    assert set(versions) == {"f1", "f3", "f9"}
    first, second = versions["f1"]
    assert (first.digest, second.digest) == ("d1", "d2")
    assert first.first_ns == spans["h1"].start_ns
    assert second.first_ns == spans["x"].start_ns
    assert first.holders == ("h1", "h2")
    assert first.relayers == ("r",)
    assert second.holders == ("x",)
    assert second.relayers == ("q",)
    assert first.publications == tuple(spans[a].span_id for a in ("h1", "h2", "r"))
    (only,) = versions["f9"]
    assert only.holders == ("n", "q"), "a publication without a recorded read counts as held"


def test_conflicts_are_reported_once_per_claim_with_the_second_version_time() -> None:
    s, spans = board_run()
    graph = CausalGraph(s.records)
    (finding,) = replica_conflicts(graph)
    assert finding.detector == "replica_conflict"
    assert finding.pathology == "conflicting_claim_versions"
    assert finding.agents == ("h1", "h2", "r", "x", "q")
    assert finding.details["claim"] == "f1"
    assert finding.details["versions"] == 2
    assert finding.details["first_conflict_ns"] == spans["x"].start_ns
    assert finding.details["digests"] == ["d1", "d2"]
    assert finding.details["holders"] == ["d1:h1", "d1:h2", "d2:x"]
    assert finding.details["relayers"] == ["d1:r", "d2:q"]
    assert set(finding.spans) == {spans[a].span_id for a in ("h1", "h2", "r", "x", "q")}
    assert "f1" in finding.summary
    assert run_all(graph) == [finding]


def test_spans_without_claims_or_with_mismatched_lists_carry_no_version() -> None:
    s = Stream()
    turn = s.turn("a")
    s.add(
        SpanKind.AGENT_MESSAGE,
        "a",
        parent=turn.span_id,
        attributes={Attr.CLAIM_IDS: ["f1", "f2"], Attr.CLAIM_DIGESTS: ["d1"]},
    )
    s.message(turn, SpanKind.AGENT_MESSAGE, "board")
    graph = CausalGraph(s.records)
    assert claim_versions(graph) == {}
    assert replica_conflicts(graph) == []

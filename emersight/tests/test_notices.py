import pytest

from emersight.detect import ConflictNotice, NoticeVersion, claim_versions, conflict_notices
from emersight.graph import CausalGraph
from emersight.model import Attr, SpanKind
from support import Stream
from test_replica import board_run, publish, read_entry


def test_notice_counts_origins_and_relays_once_and_contains_no_payload() -> None:
    stream, spans = board_run()
    publish(stream, stream.turn("r"), [("f1", "d1")], "r-2")
    read_entry(stream, stream.turn("h1"), spans["h2"], by_digest=False)
    assert conflict_notices(CausalGraph(stream.records)) == [
        ConflictNotice("f1", (NoticeVersion("d1", 2, 1), NoticeVersion("d2", 1, 1)))
    ]


def test_cutoff_is_exclusive_and_applies_to_counts_as_well_as_versions() -> None:
    stream, spans = board_run()
    graph = CausalGraph(stream.records)
    assert conflict_notices(graph, until_ns=spans["x"].start_ns) == []
    assert conflict_notices(graph, until_ns=spans["x"].start_ns + 1) == [
        ConflictNotice("f1", (NoticeVersion("d1", 2, 0), NoticeVersion("d2", 1, 0)))
    ]
    assert conflict_notices(graph, until_ns=spans["q"].start_ns) == [
        ConflictNotice("f1", (NoticeVersion("d1", 2, 1), NoticeVersion("d2", 1, 0)))
    ]
    assert conflict_notices(graph, until_ns=0) == []


def test_single_version_and_empty_graph_produce_no_notice() -> None:
    stream = Stream()
    publish(stream, stream.turn("a"), [("f", "d")], "a-0")
    publish(stream, stream.turn("b"), [("f", "d")], "b-0")
    assert conflict_notices(CausalGraph(stream.records)) == []
    assert conflict_notices(CausalGraph(())) == []


def test_ties_use_digest_and_claim_order_without_inventing_a_prior_read() -> None:
    stream = Stream()
    first = publish(stream, stream.turn("a"), [("z", "z"), ("a", "z")], "a")
    second = publish(stream, stream.turn("b"), [("z", "a"), ("a", "a")], "b")
    tied = [r.model_copy(update={"start_ns": 100, "end_ns": 101}) for r in (first, second)]
    assert conflict_notices(CausalGraph(reversed(tied))) == [
        ConflictNotice(c, (NoticeVersion("a", 1, 0), NoticeVersion("z", 1, 0))) for c in ("a", "z")
    ]


@pytest.mark.parametrize("by_digest", [False, True])
def test_notice_reads_are_exposures_without_adding_observer_support(by_digest: bool) -> None:
    stream, _ = board_run()
    notice = stream.add(
        SpanKind.AGENT_VERIFY,
        "observer",
        attributes={
            Attr.CLAIM_IDS: ["f1", "f1", "unpublished"],
            Attr.CLAIM_DIGESTS: ["d1", "d2", "d9"],
            Attr.DIGEST: "notice",
        },
    )
    turn = stream.turn("notice-reader")
    read_entry(stream, turn, notice, by_digest=by_digest)
    publish(stream, turn, [("f1", "d1"), ("f1", "d2")], "notice-relay")
    versions = claim_versions(CausalGraph(stream.records))
    assert "unpublished" not in versions
    assert "observer" not in versions["f1"][0].holders
    assert conflict_notices(CausalGraph(stream.records)) == [
        ConflictNotice("f1", (NoticeVersion("d1", 2, 2), NoticeVersion("d2", 1, 2)))
    ]


@pytest.mark.parametrize("by_digest", [False, True])
def test_a_read_before_its_source_or_at_the_first_publication_is_not_provenance(
    by_digest: bool,
) -> None:
    stream = Stream()
    source = publish(stream, stream.turn("a"), [("f", "d")], "source")
    turn = stream.turn("b")
    read = read_entry(stream, turn, source, by_digest=by_digest)
    second = publish(stream, turn, [("f", "d")], "second")
    for timestamp in (source.start_ns - 1, second.start_ns):
        records = [
            r.model_copy(update={"start_ns": timestamp, "end_ns": timestamp + 1})
            if r == read
            else r
            for r in stream.records
        ]
        assert claim_versions(CausalGraph(records))["f"][0].holders == ("a", "b")

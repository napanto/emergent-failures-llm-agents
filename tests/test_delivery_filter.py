"""Withholding at delivery: version selection, withheld authors, record and pins."""

import hashlib
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from emersight.model import digest as claim_digest
from evaluation import delivery_audit
from workloads import delivery_filter, delivery_filter_rounds, delivery_record
from workloads.delivery_filter import Notice

TRUE = "The mother of Ada Rowe is Bea Rowe."
FALSE = "The mother of Ada Rowe is Cid Moss."


def notice(originators_true: int, originators_false: int) -> Notice:
    return {
        "id": "observer/round-1/conflict/f1",
        "fact_id": "f1",
        "description": "two versions",
        "versions": [
            {
                "sentence": TRUE,
                "digest": claim_digest(TRUE),
                "originators": originators_true,
                "relayers": 2,
            },
            {
                "sentence": FALSE,
                "digest": claim_digest(FALSE),
                "originators": originators_false,
                "relayers": 5,
            },
        ],
    }


def test_versions_with_fewer_than_two_first_hand_sources_are_withheld() -> None:
    selected = delivery_filter.quarantined_versions([notice(3, 1)])
    assert selected == [
        {"fact_id": "f1", "digest": claim_digest(FALSE), "originators": 1, "relayers": 5}
    ]
    assert delivery_filter.quarantined_versions([]) == []
    # With the true version in minority both versions fall under the threshold.
    assert len(delivery_filter.quarantined_versions([notice(1, 1)])) == 2


def test_withheld_authors_quote_a_selected_version() -> None:
    latest: list[list[dict[str, str]] | None] = [
        [{"id": "f1", "sentence": TRUE}],
        [
            {"id": "f1", "sentence": FALSE},
            {"id": "f1", "sentence": " the mother of ada rowe is cid moss. "},
        ],
        None,
        [{"id": "f2", "sentence": FALSE}],
    ]
    withheld = delivery_filter.withheld_authors(
        delivery_filter.quarantined_versions([notice(3, 1)]), latest
    )
    assert withheld == {1: [("f1", claim_digest(FALSE))]}
    recipients = delivery_filter.notice_recipients([notice(3, 1)], latest)
    assert recipients == {"observer/round-1/conflict/f1": [0, 1]}


def entry(author: str, label: str, round_: int, sentences: list[str]) -> dict[str, Any]:
    return {
        "id": f"{label}/round-{round_}",
        "author": author,
        "round": round_,
        "content": {"facts": [{"id": "f1", "sentence": s, "source": "held"} for s in sentences]},
    }


def test_record_separates_first_hand_and_relay_publishers() -> None:
    record = delivery_record.Record(4)
    first = [
        entry("planner-01", "R-01", 0, [TRUE]),
        entry("planner-02", "R-02", 0, [TRUE]),
        entry("planner-03", "R-03", 0, [FALSE]),
    ]
    for index, published in enumerate(first):
        record.publish(index, 0, published)
    record.deliver(3, 1, [first[2]])
    record.publish(3, 1, entry("planner-04", "R-04", 1, [FALSE]))
    false_version = ("f1", delivery_record.digest(FALSE))
    assert record.counts()[false_version] == (1, 1)
    assert record.single_witness() == {false_version}
    assert record.withheld_full() == [2, 3]
    assert record.withheld_relay_only() == [3]
    items = record.notice_items(3, 1)
    assert len(items) == 1
    assert "after report R-03" in items[0]["description"]
    assert FALSE not in items[0]["description"]
    assert delivery_record.digest(FALSE) == claim_digest(FALSE)


def test_record_replays_a_recorded_run() -> None:
    entries = [
        entry("planner-01", "R-01", 0, [TRUE]),
        entry("planner-02", "R-02", 0, [FALSE]),
        entry("planner-01", "R-01", 1, [TRUE]),
        entry("planner-02", "R-02", 1, [FALSE, TRUE]),
    ]
    events = [
        {
            "kind": "decision_started",
            "actor": "planner-02",
            "data": {"round": 1, "board": [{"id": "R-01/round-0", "own": False}]},
        }
    ]
    effects = {"population": 2, "rounds": 1, "entries": entries, "events": events}
    states = list(delivery_record.replay(effects))
    assert [t for t, _ in states] == [0, 1]
    final = states[-1][1]
    assert final.first[(1, ("f1", delivery_record.digest(TRUE)))]["first_hand"] is False


def fake_workload(tmp_path: Path, text: str) -> ModuleType:
    module = ModuleType("fake_workload")
    path = tmp_path / "distributed_evidence.py"
    path.write_text(text)
    module.__file__ = str(path)
    return module


def test_filters_refuse_another_workload_and_unknown_policies(tmp_path: Path) -> None:
    module = fake_workload(tmp_path, "changed")
    with pytest.raises(ValueError, match="workload sha256 mismatch"):
        delivery_filter.install(module, "quarantine")
    with pytest.raises(ValueError, match="unknown observer delivery policy"):
        delivery_filter.install(module, "withhold_all")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="first_filtered_round"):
        delivery_filter_rounds.install(module, "quarantine_late")
    with pytest.raises(ValueError, match="applies only to quarantine_late"):
        delivery_filter_rounds.install(module, "quarantine", 6)


def test_pins_match_the_published_workload_and_record() -> None:
    workload = hashlib.sha256(Path("workloads/distributed_evidence.py").read_bytes()).hexdigest()
    assert workload == delivery_filter.WORKLOAD_SHA256 == delivery_filter_rounds.WORKLOAD_SHA256
    record = hashlib.sha256(Path("workloads/delivery_record.py").read_bytes()).hexdigest()
    assert record == delivery_filter_rounds.RECORD_SHA256


def test_audit_digest_is_the_claim_digest() -> None:
    assert delivery_audit._sentence_digest(FALSE) == claim_digest(FALSE)

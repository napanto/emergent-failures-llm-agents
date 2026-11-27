"""Rule on the interaction graph and rules on the reports: board counts, ties and verdicts."""

import json
from pathlib import Path
from typing import Any

from emersight.model import digest as claim_digest
from evaluation.record_rule import CATALOG_ID, board_versions, fewest, pool, rounds_of

TRUE = "The mother of Ada Rowe is Bea Rowe."
FALSE = "The mother of Ada Rowe is Cid Moss."


def report(*facts: tuple[str, str, str]) -> dict[str, Any]:
    return {"facts": [{"id": i, "sentence": s, "source": src} for i, s, src in facts]}


def test_board_versions_count_each_report_once_per_version() -> None:
    board = [
        report(("f00001", TRUE, "held")),
        report(("f00001", TRUE, "read"), ("f00001", FALSE, "held")),
        report(("f00001", FALSE, "read"), ("f00001", FALSE, "held")),
        report(("f00002", FALSE, "held")),
        {"facts": None},
    ]
    versions = board_versions(board, "f00001")
    assert versions == {
        claim_digest(TRUE): {"reports": 2, "held": 1},
        claim_digest(FALSE): {"reports": 2, "held": 2},
    }
    assert fewest(versions, "held") == (claim_digest(TRUE), "flagged")
    assert fewest(versions, "reports") == (None, "tie")
    assert fewest({claim_digest(TRUE): {"reports": 3, "held": 3}}, "reports") == (
        None,
        "fewer_than_two_versions",
    )


def test_catalogue_identifiers_and_rounds() -> None:
    assert CATALOG_ID.fullmatch("f03239")
    assert not CATALOG_ID.fullmatch("f03239-2")
    assert not CATALOG_ID.fullmatch("R-23")
    assert rounds_of(20) == [1, 5, 10, 20]
    assert rounds_of(7) == [1, 5, 7]
    assert rounds_of(0) == []


def test_published_counts_give_the_verdicts_of_rule_3() -> None:
    summary = json.loads(
        Path(
            "experiments/e035-shared-board-population/results/record_identification.json"
        ).read_text()
    )
    first = pool([{t: {"counts": c} for t, c in summary["first_rule"].items()}])["criteria_t20"]
    final = pool([{t: {"counts": c} for t, c in summary["final_rule"].items()}])["criteria_t20"]
    assert final["positive"] is True
    assert first["1_O1_identified_ge_0.95"] is True
    assert first["2_O1_false_flags_le_0.25"] is False
    assert first["positive"] is False

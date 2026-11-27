"""Unseen board allocation and isolated configurable concurrent recording."""

from collections import Counter
from pathlib import Path
from typing import Any

from evaluation.research_pilot import encoded
from evaluation.research_recording import CallJournal
from evaluation.software_main import allocation, board_identity, main_seeds
from evaluation.software_pilot import CollectionPlan, collect

from tests.test_software_pilot import backend


def test_main_boards_are_new_requirements_and_balanced_across_units() -> None:
    seeds = main_seeds()
    assert len(set(seeds)) == 50
    assert not set(seeds) & set(range(12))
    for count in (2, 4):
        pilot = {board_identity(seed, count) for seed in range(12)}
        selected = {board_identity(seed, count) for seed in seeds}
        assert len(selected) == 50
        assert not pilot & selected
    plan = allocation()
    assert Counter(b.unit for b in plan.blocks) == {"unit-1": 50, "unit-2": 50}
    assert len(plan.blocks) == 100
    assert plan.quality_seed == seeds[0]


def test_nondefault_collection_plan_replays_every_condition_and_fresh_check(tmp_path: Path) -> None:
    full = allocation()
    plan = CollectionPlan(tmp_path / "custom", "separate-study", full.blocks[:4], full.quality_seed)
    seen: list[dict[str, Any]] = []
    first, second = backend(seen), backend(seen)
    journal = CallJournal(tmp_path / "calls.sqlite")
    try:
        rows, checks = collect(journal, {"unit-1": first, "unit-2": second}, plan)
    finally:
        first.close()
        second.close()
    assert len(rows) == 20
    assert len(checks) == 4
    assert all(c["effects_identical"] and c["graphs_identical"] for c in checks)
    with journal.connect() as db:
        names = [r[0] for r in db.execute("SELECT DISTINCT run FROM calls")]
    assert names
    assert all(name.startswith("separate-study/") for name in names)
    again, repeated = collect(journal, {"unit-1": None, "unit-2": None}, plan)
    assert encoded(rows) == encoded(again)
    assert encoded(checks) == encoded(repeated)
    assert {row["board_seed"] for row in rows} == {12, 13}
    assert (plan.root / "quality/workers-4/unit-2/record.json").exists()

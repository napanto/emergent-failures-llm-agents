"""Complete pilot bookkeeping, paired dispatch and immutable offline reproduction."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
from evaluation import research_pilot
from evaluation.research_pilot import select_blocks
from evaluation.research_recording import CallJournal
from evaluation.research_results import summarize
from workloads.corpus import Corpus, CorpusCase, Evidence, Reference

from tests.test_research_recording import TASK, backend


def test_selection_excludes_development_and_duplicate_question_texts() -> None:
    cases = [
        CorpusCase(
            replace(TASK, id=f"case-{i}", question=f"Question {i}"),
            Reference("10", (Evidence("Alpha", 0),)),
            "bridge" if i < 8 else "comparison",
        )
        for i in range(16)
    ]
    cases.append(replace(cases[0], task=replace(cases[0].task, id="5ade48795542992fa25da729")))
    blocks = select_blocks(Corpus(tuple(cases), (), "fixture", len(cases)))
    assert len(blocks) == 12
    assert len({b.case.task.question for b in blocks}) == 12
    assert all(b.case.task.question != "Question 0" for b in blocks)
    assert [b.seed for b in blocks] == list(range(12))
    for unit in ("unit-1", "unit-2"):
        assert sum(b.unit == unit for b in blocks) == 6
        assert sum(b.unit == unit and b.case.kind == "bridge" for b in blocks) == 3


def test_complete_pilot_replays_exact_results_and_does_not_add_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cases = [
        CorpusCase(
            replace(TASK, id=f"case-{i}", question=f"How many units in case {i}?"),
            Reference("10", (Evidence("Alpha", 0),)),
            "bridge" if i < 6 else "comparison",
        )
        for i in range(12)
    ]
    blocks = select_blocks(Corpus(tuple(cases), (), "fixture", 12))
    monkeypatch.setattr(research_pilot, "ARTIFACTS", tmp_path / "artifacts")
    monkeypatch.setattr(research_pilot, "EXPERIMENT", tmp_path / "experiment")
    monkeypatch.setattr(research_pilot, "summarize", lambda rows: summarize(rows, samples=20))
    first, second = backend([]), backend([])
    journal = CallJournal(tmp_path / "calls.sqlite")
    research_pilot.run_pilot(blocks, journal, {"unit-1": first, "unit-2": second})
    root = tmp_path / "experiment/results/pilot-v1"
    files = sorted(root.glob("*.json"))
    original = {p.name: p.read_bytes() for p in files}
    rows = json.loads((root / "runs.json").read_text())
    assert len(rows) == 48
    assert all(r["prefix"]["matched"] for r in rows if r["condition"] != "control")
    checks = json.loads((root / "quality-checks.json").read_text())
    assert len(checks) == 2
    assert all(c["effects_identical"] for c in checks)
    assert all(c["graph_identical"] for c in checks)
    assert all(c["passed"] for c in checks)
    with journal.connect() as db:
        count = db.execute("SELECT COUNT(*) FROM calls").fetchone()[0]
    first.close()
    second.close()
    research_pilot.run_pilot(blocks, journal, {"unit-1": None, "unit-2": None})
    assert {p.name: p.read_bytes() for p in files} == original
    with journal.connect() as db:
        assert db.execute("SELECT COUNT(*) FROM calls").fetchone()[0] == count

"""Main-study separation, paired multi-seed collection and grouped analysis."""

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from evaluation import research_main
from evaluation.main_analysis import analyze, export
from evaluation.research_main import select_main
from evaluation.research_pilot import Block, Study
from evaluation.research_recording import CallJournal
from workloads.corpus import Corpus, CorpusCase, Evidence, Reference

from tests.test_research_recording import TASK, backend
from tests.test_research_review import reviewed_policy


class NoNativeFindings:
    def detect(self, spans: list[dict[str, Any]]) -> list[Any]:
        return []


def test_main_selection_preserves_question_groups_and_balances_each_seed() -> None:
    cases = [
        CorpusCase(
            replace(TASK, id=f"q-{i}", question=f"Question {i}"),
            Reference("10", (Evidence("Alpha", 0),)),
            "bridge" if i < 4 else "comparison",
        )
        for i in range(8)
    ]
    cases.append(replace(cases[0], task=replace(cases[0].task, id="duplicate")))
    blocks = select_main(Corpus(tuple(cases), (), "fixture", len(cases)), {"q-0"}, per_type=2)
    assert len(blocks) == 48
    assert len({b.case.task.id for b in blocks}) == 4
    assert not {b.case.task.id for b in blocks} & {"q-0", "duplicate"}
    for case_id in {b.case.task.id for b in blocks}:
        selected = [b for b in blocks if b.case.task.id == case_id]
        assert len(selected) == 12
        assert sum(b.unit == "unit-1" for b in selected) == 6
    for seed in range(12):
        selected = [b for b in blocks if b.seed == seed]
        assert sum(b.unit == "unit-1" for b in selected) == 2


def test_main_collection_recomputes_operational_scores_on_replay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cases = [
        CorpusCase(
            replace(TASK, id=f"q-{i}", question=f"How many units for case {i}?"),
            Reference("10", (Evidence("Alpha", 0),)),
            "bridge" if i == 0 else "comparison",
        )
        for i in range(2)
    ]
    blocks = [
        Block(case, seed, f"unit-{1 + (i + seed) % 2}")
        for i, case in enumerate(cases)
        for seed in range(2)
    ]
    root = tmp_path / "main"
    monkeypatch.setattr(research_main, "ROOT", root)
    monkeypatch.setattr(
        research_main, "STUDY", Study(root, tmp_path / "results", "main-fixture", 4, True)
    )
    one, two = backend([], choose=reviewed_policy), backend([], choose=reviewed_policy)
    journal = CallJournal(root / "calls.sqlite")
    first = research_main.collect(
        blocks, journal, {"unit-1": one, "unit-2": two}, NoNativeFindings()
    )
    one.close()
    two.close()
    assert len(first) == 16
    for row in first:
        score = row["operational"]["write_contract"]["trace_and_payload"]
        assert score["fp"] == 0
        assert score["fn"] == 0
        assert score["tp"] == int(row["condition"] == "value_substitution")
    replay = research_main.collect(
        blocks, journal, {"unit-1": None, "unit-2": None}, NoNativeFindings()
    )
    assert first == replay
    original_export, replay_export = tmp_path / "original-export", tmp_path / "replay-export"
    export(first, original_export)
    export(replay, replay_export)
    for path in original_export.iterdir():
        assert path.read_bytes() == (replay_export / path.name).read_bytes()
    report = analyze(first, bootstrap_samples=20)
    assert report["question_groups"] == 2
    assert report["seeds_per_question"] == 2
    effect = next(
        r
        for r in report["paired_task_effects"]
        if r["condition"] == "value_substitution" and r["metric"] == "answer_em"
    )
    assert effect["difference"] == -1
    assert effect["degenerate_interval"]

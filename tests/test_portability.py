"""Recorded-response conformance and repeatable native execution artifacts."""

from pathlib import Path

import pytest
from evaluation.portability import FRAMEWORKS, evaluate, summarize
from evaluation.research_pilot import CONDITIONS, encoded
from evaluation.research_recording import CallJournal, PairedModel
from workloads.corpus import CorpusCase, Evidence, Reference
from workloads.research import run_task

from tests.test_research_recording import TASK, backend
from tests.test_research_review import reviewed_policy


def test_native_recorded_comparison_reproduces_without_new_calls(tmp_path: Path) -> None:
    local = backend([], choose=reviewed_policy)
    journal = CallJournal(tmp_path / "source.sqlite")
    model = PairedModel(journal, "source", local)
    original = run_task(TASK, model, seed=0, version=4, exact_titles=True)
    local.close()
    case = CorpusCase(TASK, Reference("10", (Evidence("Alpha", 0),)), "bridge")
    calls = journal.rows("source")
    for framework in FRAMEWORKS:
        destination = tmp_path / framework
        first = evaluate(case, 0, "control", framework, calls, original, destination=destination)
        assert first["conformant"]
        before = (destination / "spans.jsonl").read_bytes()
        again = evaluate(case, 0, "control", framework, calls, original, destination=destination)
        assert encoded(first) == encoded(again)
        assert (destination / "spans.jsonl").read_bytes() == before


def test_question_group_accounting_does_not_treat_conditions_as_independent() -> None:
    rows = []
    for case in range(12):
        for condition in CONDITIONS:
            for framework in FRAMEWORKS:
                row = {
                    "case": str(case),
                    "condition": condition,
                    "framework": framework,
                    "conformant": True,
                }
                row.update(
                    dict.fromkeys(
                        (
                            "requests_match",
                            "effects_match",
                            "graph_topology_match",
                            "graph_scores_match",
                            "task_scores_match",
                        ),
                        True,
                    )
                )
                rows.append(row)
    result = summarize(rows)
    assert result["executions"] == 96
    assert result["question_groups"] == 12
    for framework in result["frameworks"]:
        assert framework["fully_conformant_question_groups"] == 12
        assert 0.75 < framework["question_group_wilson_95"][0] < 0.76
    rows[1]["conformant"] = False
    result = summarize(rows)
    assert result["frameworks"][1]["fully_conformant_question_groups"] == 11
    with pytest.raises(ValueError, match="complete paired grid"):
        summarize(rows[:-1])

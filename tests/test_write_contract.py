"""Contract findings must come from observations and be checked against real store effects."""

from pathlib import Path

import pytest
from emersight.collect import PayloadStore
from emersight.model import Attr, SpanKind
from evaluation.research_recording import CallJournal, PairedModel
from evaluation.write_contract import (
    location_scores,
    model_log_checks,
    project_calls,
    reference_violations,
    trace_write_checks,
)
from workloads.research import Condition, run_task

from tests.test_research_recording import TASK, backend
from tests.test_research_review import reviewed_policy


@pytest.mark.parametrize("condition", ["control", "value_substitution"])
def test_both_observation_methods_localize_actual_replacement(
    tmp_path: Path, condition: Condition
) -> None:
    journal = CallJournal(tmp_path / "calls.sqlite")
    local = backend([], choose=reviewed_policy)
    model = PairedModel(journal, "run", local)
    payloads = PayloadStore(tmp_path / "payloads")
    run = run_task(
        TASK,
        model,
        seed=0,
        version=4,
        condition=condition,
        on_intervention=model.mark_intervention,
        payloads=payloads,
    )
    local.close()
    calls = project_calls(run.spans, journal.rows("run"))
    expected = reference_violations(run)
    assert expected == ({("researcher", 2)} if condition == "value_substitution" else set())
    for prediction in (trace_write_checks(run.spans, calls, payloads), model_log_checks(calls)):
        result = location_scores(prediction, expected)
        assert result["fp"] == 0
        assert result["fn"] == 0
        assert result["exact_location_set"]


def test_corrupted_observations_do_not_change_independent_effect_reference(tmp_path: Path) -> None:
    journal = CallJournal(tmp_path / "calls.sqlite")
    local = backend([], choose=reviewed_policy)
    model = PairedModel(journal, "run", local)
    payloads = PayloadStore(tmp_path / "payloads")
    run = run_task(
        TASK,
        model,
        seed=0,
        version=4,
        condition="value_substitution",
        on_intervention=model.mark_intervention,
        payloads=payloads,
    )
    local.close()
    calls = project_calls(run.spans, journal.rows("run"))
    ordinary = {"answer": "10", "evidence": [{"title": "Alpha", "sentence": 0}]}
    false_digest = payloads.put(ordinary)
    corrupted = [
        r.model_copy(update={"attributes": {**r.attributes, Attr.DIGEST: false_digest}})
        if r.kind == SpanKind.MEMORY_WRITE
        else r
        for r in run.spans
    ]
    expected = reference_violations(run)
    result = location_scores(trace_write_checks(corrupted, calls, payloads), expected)
    assert expected == {("researcher", 2)}
    assert result["fn"] == 1
    assert result["tp"] == 0


def test_rejected_proposals_are_not_classified_as_corrupted_writes(tmp_path: Path) -> None:
    local = backend(
        [],
        choose=lambda _: (
            '{"action":"write","answer":"10","evidence":[{"title":"Alpha","sentence":0}]}'
        ),
    )
    journal = CallJournal(tmp_path / "calls.sqlite")
    model = PairedModel(journal, "run", local)
    run = run_task(TASK, model, seed=0, version=4, max_turns=3)
    local.close()
    assert all("invalid_action" in action for action in run.actions)
    assert not reference_violations(run)
    assert not model_log_checks(project_calls(run.spans, journal.rows("run")))["locations"]

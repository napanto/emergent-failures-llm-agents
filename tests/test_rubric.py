"""Scientific separation of error inventory, recovery and causal attribution."""

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import httpx
import pytest
from evaluation.attribution import AttributionCase
from evaluation.causal_fixtures import make_fixture
from evaluation.recording import Journal
from evaluation.rubric import Judgment, make_request
from evaluation.validate_rubric import Trial, evaluate


def prediction() -> dict[str, Any]:
    """Describe the independently specified persistent-copy development fixture."""
    fixture = make_fixture("persistent_copy", 1001)
    agent, step = fixture.execution.positions["first_write"]
    point = {"agent": agent, "step": step}
    return {
        "observed_errors": [
            {
                "location": point,
                "description": "Incorrect first component written to memory.",
                "evidence_steps": [step],
                "recovery": "partial",
                "recovery_steps": [step + 2],
                "residual_effects": "The reader keeps the incorrect snapshot.",
            }
        ],
        "first_observed_error": point,
        "decisive_cause": {
            "status": "supported_single",
            "primary": point,
            "alternatives": [],
            "joint_causes": [],
            "minimal_correction": "Write the supplied first component correctly.",
            "outcome_link": "The snapshot would then supply the correct total.",
            "evidence_steps": [step, step + 1],
            "uncertainty": "Conditional on the stated workflow.",
        },
    }


def test_recovery_and_primary_status_require_consistent_evidence() -> None:
    trace = make_fixture("persistent_copy", 1001).execution.trace
    value = prediction()
    assert not Judgment.model_validate(value).consistency_issues(trace)
    value["observed_errors"][0]["recovery_steps"] = [0]
    value["decisive_cause"]["status"] = "ambiguous"
    issues = Judgment.model_validate(value).consistency_issues(trace)
    assert "recovery_does_not_follow_error" in issues
    assert "primary_status_inconsistent" in issues


def test_joint_status_cannot_be_satisfied_by_duplicating_one_cause() -> None:
    trace = make_fixture("persistent_copy", 1001).execution.trace
    value = prediction()
    cause = value["decisive_cause"]
    cause["joint_causes"] = [cause["primary"], cause["primary"]]
    cause.update(status="joint", primary=None)
    assert "duplicate_joint_location" in Judgment.model_validate(value).consistency_issues(trace)


def test_reference_in_inventory_never_counts_as_primary_match(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = make_fixture("persistent_copy", 1001)
    trace = replace(fixture.execution.trace, known_outcome=None)
    assert fixture.primary is not None
    agent, step = fixture.primary
    case = AttributionCase(
        trace.id,
        trace.group,
        "Algorithm-Generated",
        trace.question,
        trace.steps,
        agent,
        step,
        "sha",
    )
    value = prediction()
    value["decisive_cause"].update(status="insufficient_evidence", primary=None)
    request = make_request(trace)
    trial = Trial(trace, "structured", request, case=case)
    journal = Journal(tmp_path / "mock.sqlite", cap_tokens=1_000_000)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    payload = {
        "status": "completed",
        "output": [
            {"type": "message", "content": [{"type": "output_text", "text": json.dumps(value)}]}
        ],
        "usage": {"input_tokens": 100, "output_tokens": 100},
    }
    journal.record(
        request,
        replicate=trial.identity,
        transport=httpx.MockTransport(lambda _: httpx.Response(200, json=payload)),
    )
    monkeypatch.delenv("OPENAI_API_KEY")
    row = evaluate(trial, journal, record=False)
    assert row["valid_json"]
    assert row["coherent"]
    assert row["reference_in_error_inventory"]
    assert row["first_error_matches_reference"]
    assert not row["single_cause_coverage"]
    assert not row["joint_match"]

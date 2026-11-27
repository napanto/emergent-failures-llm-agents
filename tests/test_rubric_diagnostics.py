"""A single action can contain different errors with different recovery states."""

from evaluation.attribution import Step
from evaluation.rubric import DecisiveCause, Judgment, Location, ObservedError, TraceInput
from evaluation.rubric_diagnostics import inventory_consistency_issues


def test_two_errors_in_one_step_need_not_have_the_same_recovery_state() -> None:
    trace = TraceInput(
        "example",
        "example",
        "contract",
        "Sum two supplied numbers.",
        (
            Step("worker", "worker", "Call undefined reader, then add an incorrect constant."),
            Step("worker", "worker", "Import the reader; keep the incorrect constant."),
            Step("environment", "environment", "Execution succeeds; the total is incorrect."),
        ),
    )
    location = Location(agent="worker", step=0)
    judgment = Judgment(
        observed_errors=[
            ObservedError(
                location=location,
                description="Missing reader import.",
                evidence_steps=[0],
                recovery="recovered",
                recovery_steps=[1, 2],
                residual_effects="None shown.",
            ),
            ObservedError(
                location=location,
                description="Incorrect arithmetic constant.",
                evidence_steps=[0, 2],
                recovery="not_recovered",
                recovery_steps=[],
                residual_effects="Incorrect total.",
            ),
        ],
        first_observed_error=location,
        decisive_cause=DecisiveCause(
            status="supported_single",
            primary=location,
            alternatives=[],
            joint_causes=[],
            minimal_correction="Use the supplied second number in the arithmetic.",
            outcome_link="The reader is subsequently repaired and the total would be correct.",
            evidence_steps=[0, 1, 2],
            uncertainty="Conditional on this recorded workflow.",
        ),
    )
    assert judgment.consistency_issues(trace) == ["duplicate_error_location"]
    assert inventory_consistency_issues(judgment, trace) == []

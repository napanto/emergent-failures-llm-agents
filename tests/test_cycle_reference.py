"""Temporal handoff truth comes from application actions rather than graph labels."""

from evaluation.research_scoring import cycle_reference
from evaluation.write_contract import ObservedCall
from workloads.research import RunResult


def example(kinds: list[str], roles: list[str]) -> tuple[RunResult, list[ObservedCall]]:
    actions = [
        {
            "turn": i + 1,
            "agent": role,
            "action": {"action": kind, "recipient": roles[i + 1] if i + 1 < len(roles) else None},
        }
        for i, (kind, role) in enumerate(zip(kinds, roles, strict=True))
    ]
    run = RunResult("finished", None, len(actions), actions, [], [], [], {})
    calls = [
        ObservedCall(
            str(i), str(i), "deliberately-untrusted-trace-label", i + 1, {"role": role}, None
        )
        for i, role in enumerate(roles)
    ]
    return run, calls


def test_closed_chain_requires_consecutive_actual_handoffs() -> None:
    assert cycle_reference(*example(["delegate", "delegate", "finish"], ["a", "b", "a"]))
    assert not cycle_reference(*example(["delegate", "search", "finish"], ["a", "b", "a"]))


def test_undelivered_and_single_self_handoffs_are_not_completed_cycles() -> None:
    assert not cycle_reference(*example(["delegate"], ["a"]))
    assert not cycle_reference(*example(["delegate", "finish"], ["a", "a"]))
    assert cycle_reference(*example(["delegate", "delegate", "finish"], ["a", "a", "a"]))

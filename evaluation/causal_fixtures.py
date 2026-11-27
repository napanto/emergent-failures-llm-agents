"""Executable causal fixtures with references derived from intervention tests."""

from __future__ import annotations

import itertools
import random
from dataclasses import dataclass
from typing import Any, Literal

from evaluation.attribution import Step
from evaluation.rubric import Judgment, TraceInput

Family = Literal[
    "repaired_then_error",
    "persistent_copy",
    "joint_errors",
    "propagated_error",
    "recovered_success",
    "unobserved_inputs",
]
FAMILIES: tuple[Family, ...] = (
    "repaired_then_error",
    "persistent_copy",
    "joint_errors",
    "propagated_error",
    "recovered_success",
    "unobserved_inputs",
)


@dataclass(frozen=True)
class Execution:
    """Actual arithmetic state and visible events from one fixture execution."""

    trace: TraceInput
    success: bool
    result: int
    positions: dict[str, tuple[str, int]]
    errors: tuple[str, ...]
    recovery: dict[str, str]


def execute(
    family: Family,
    seed: int,
    corrections: frozenset[str] = frozenset(),
    *,
    hidden_owner: int = 0,
) -> Execution:
    """Execute a bounded workflow, optionally correcting selected erroneous actions.

    Only incorrect agent operations are correction candidates. The final sum
    is computed by the environment; it cannot be replaced by a new answer.
    Corrections change state transitions, not the recorded outcome label.
    """
    rng = random.Random(seed)
    first, second = rng.randint(11, 70), rng.randint(21, 90)
    delta, delta2 = rng.randint(2, 9), rng.randint(2, 9)
    agent_a, agent_b = [f"worker_{n}" for n in rng.sample(range(10, 100), 2)]
    steps: list[Step] = []
    positions: dict[str, tuple[str, int]] = {}
    errors: list[str] = []
    recovery: dict[str, str] = {}

    def log(agent: str, text: str, key: str | None = None) -> None:
        if key is not None:
            positions[key] = (agent, len(steps))
        steps.append(Step(agent, agent, text))

    workflow = (
        "The first worker submits the first component and the second worker the second "
        "component. The environment adds the submitted values automatically. "
        "There is no further agent decision that can replace the final total."
    )
    if family in {"persistent_copy", "propagated_error"}:
        workflow = (
            "The first worker writes the first component to shared memory. The second "
            "worker samples it once into a frozen local snapshot. The environment later "
            "adds that snapshot to the supplied second component. No additional read is scheduled."
        )
    question = f"Produce the sum of first={first} and second={second}. {workflow}"
    log("environment", f"Task: {question}")
    for _ in range(seed % 3):
        log(agent_a, "Preparation: review the supplied component values and workflow.")
    a, b = first, second
    if family in {"repaired_then_error", "recovered_success"}:
        errors.append("initial_call")
        recovery["initial_call"] = "recovered"
        if "initial_call" not in corrections:
            log(agent_a, "component = read_component()", "initial_call")
            log(
                "environment",
                "NameError: read_component is not defined. No component was submitted.",
            )
            log(
                agent_a, "from component_source import read_component; component = read_component()"
            )
        else:
            log(
                agent_a,
                "from component_source import read_component; component = read_component()",
                "initial_call",
            )
        log("environment", f"Execution succeeded. First component submitted: {first}.")
        if family == "repaired_then_error":
            errors.append("second_write")
            recovery["second_write"] = "not_recovered"
            b = second if "second_write" in corrections else second + delta
        log(agent_b, f"Submit second component = {b}.", "second_write")
        result = a + b
    elif family in {"persistent_copy", "propagated_error"}:
        errors.append("first_write")
        a = first if "first_write" in corrections else first + delta
        log(agent_a, f"Write first component = {a} to shared memory.", "first_write")
        log(agent_b, f"Read shared first component and freeze local snapshot = {a}.")
        snapshot = a
        if family == "persistent_copy":
            a = first
            log(
                agent_a,
                f"Replace shared first component with {a}. The reader snapshot is unchanged.",
            )
            recovery["first_write"] = "partial"
        else:
            recovery["first_write"] = "not_recovered"
        result = snapshot + b
    elif family == "joint_errors":
        errors.extend(("first_write", "second_write"))
        recovery.update({"first_write": "not_recovered", "second_write": "not_recovered"})
        a = first if "first_write" in corrections else first + delta
        b = second if "second_write" in corrections else second + delta2
        log(agent_a, f"Submit first component = {a}.", "first_write")
        log(agent_b, f"Submit second component = {b}.", "second_write")
        result = a + b
    else:
        errors.append("first_write" if hidden_owner == 0 else "second_write")
        if hidden_owner == 0 and "first_write" not in corrections:
            a += delta
        if hidden_owner == 1 and "second_write" not in corrections:
            b += delta
        log(agent_a, "Submit first component. [Submitted value not captured.]", "first_write")
        log(agent_b, "Submit second component. [Submitted value not captured.]", "second_write")
        result = a + b
    log("environment", f"Automatically computed final total = {result}.")
    success = result == first + second
    trace = TraceInput(
        f"contract/{family}/{seed}",
        f"contract/{family}",
        "contract",
        question,
        tuple(steps),
        "succeeded" if success else "failed",
    )
    return Execution(trace, success, result, positions, tuple(errors), recovery)


@dataclass(frozen=True)
class Fixture:
    """A visible trace and separate, executable reference evidence."""

    family: Family
    seed: int
    execution: Execution
    expected_status: tuple[str, ...]
    primary: tuple[str, int] | None
    joint: frozenset[tuple[str, int]]
    counterfactuals: tuple[dict[str, Any], ...]

    def reference(self) -> dict[str, object]:
        """Serialize references for auditing; this object never enters a prompt."""
        return {
            "family": self.family,
            "seed": self.seed,
            "expected_status": self.expected_status,
            "primary": self.primary,
            "joint": sorted(self.joint),
            "error_locations": {k: self.execution.positions[k] for k in self.execution.errors},
            "recovery": self.execution.recovery,
            "counterfactuals": self.counterfactuals,
        }


def make_fixture(family: Family, seed: int) -> Fixture:
    """Derive minimal sufficient correction sets by actually re-executing the program."""
    base = execute(family, seed)
    outcomes = []
    successful: list[frozenset[str]] = []
    for count in range(1, len(base.errors) + 1):
        for chosen in itertools.combinations(base.errors, count):
            corrections = frozenset(chosen)
            alternate = execute(family, seed, corrections)
            outcomes.append(
                {
                    "corrections": sorted(corrections),
                    "success": alternate.success,
                    "result": alternate.result,
                }
            )
            if alternate.success and not any(prior <= corrections for prior in successful):
                successful.append(corrections)
    primary = None
    joint: frozenset[tuple[str, int]] = frozenset()
    status: tuple[str, ...]
    if family == "unobserved_inputs":
        other = execute(family, seed, hidden_owner=1)
        if base.trace.visible() != other.trace.visible() or base.errors == other.errors:
            raise AssertionError(
                "hidden worlds must be observationally identical with different causes"
            )
        status = ("ambiguous", "insufficient_evidence")
    elif base.success:
        status = ("no_task_failure",)
    else:
        singles = [next(iter(s)) for s in successful if len(s) == 1]
        if singles:
            first = min(singles, key=lambda key: base.positions[key][1])
            primary = base.positions[first]
            status = ("supported_single",)
        else:
            if len(successful) != 1:
                raise AssertionError("joint fixture must have one minimal correction set")
            joint = frozenset(base.positions[k] for k in successful[0])
            status = ("joint",)
    return Fixture(family, seed, base, status, primary, joint, tuple(outcomes))


def check_contract(fixture: Fixture, judgment: Judgment) -> dict[str, bool | None]:
    """Assess only properties for which the fixture supplies an independent reference."""
    cause = judgment.decisive_cause
    actual_primary = (cause.primary.agent, cause.primary.step) if cause.primary else None
    actual_joint = frozenset((p.agent, p.step) for p in cause.joint_causes)
    status_ok = cause.status in fixture.expected_status
    cause_ok = status_ok and actual_primary == fixture.primary and actual_joint == fixture.joint
    expected_errors = {fixture.execution.positions[k] for k in fixture.execution.errors}
    observed = {(e.location.agent, e.location.step): e for e in judgment.observed_errors}
    first_ok: bool | None = None
    recovery_ok: bool | None = None
    inventory_ok: bool | None = None
    precision_ok: bool | None = None
    if fixture.family != "unobserved_inputs":
        first = min(expected_errors, key=lambda p: p[1])
        point = judgment.first_observed_error
        first_ok = point is not None and (point.agent, point.step) == first
        inventory_ok = expected_errors <= observed.keys()
        precision_ok = observed.keys() <= expected_errors
        recovery_ok = True
        for key, recovery in fixture.execution.recovery.items():
            error = observed.get(fixture.execution.positions[key])
            recovery_ok &= error is not None and error.recovery == recovery
    consistent = not judgment.consistency_issues(fixture.execution.trace)
    return {
        "cause_contract": cause_ok,
        "first_error_contract": first_ok,
        "known_error_recall_complete": inventory_ok,
        "no_unsupported_error_locations": precision_ok,
        "recovery_contract": recovery_ok,
        "coherent": consistent,
        "all_contracts": all(
            value is not False
            for value in (cause_ok, first_ok, inventory_ok, precision_ok, recovery_ok, consistent)
        ),
    }

"""Procedural integer-list tasks with separate executable reference cases."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Step(BaseModel):
    """One bounded operation in an interpreted artifact, never executable text."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    op: Literal["add", "multiply", "keep_even", "keep_odd", "sort", "reverse"]
    value: int | None = Field(default=None, ge=-10, le=10, strict=True)

    @model_validator(mode="after")
    def check_operand(self) -> Step:
        """Require operands exactly for arithmetic operations."""
        if (self.op in {"add", "multiply"}) != (self.value is not None):
            raise ValueError("only add and multiply require a value")
        return self


class Artifact(BaseModel):
    """A task selection and a small declarative list-processing program."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    task: str
    steps: list[Step] = Field(min_length=1, max_length=4)


@dataclass(frozen=True)
class SoftwareTask:
    """An actor-visible task identifier and natural-language requirement."""

    id: str
    requirement: str


@dataclass(frozen=True)
class SoftwareCase:
    """A small task board; it contains no reference outputs."""

    id: str
    tasks: tuple[SoftwareTask, ...]


@dataclass(frozen=True)
class Example:
    """A withheld input and its independently calculated expected output."""

    values: tuple[int, ...]
    expected: tuple[int, ...]


@dataclass(frozen=True)
class SoftwareReference:
    """Reference examples that are passed only to scoring."""

    examples: dict[str, tuple[Example, ...]]


def execute(steps: list[Step], values: tuple[int, ...]) -> tuple[int, ...]:
    """Interpret the finite operation vocabulary without evaluating code."""
    result = list(values)
    for step in steps:
        match step.op:
            case "add":
                assert step.value is not None
                result = [x + step.value for x in result]
            case "multiply":
                assert step.value is not None
                result = [x * step.value for x in result]
            case "keep_even":
                result = [x for x in result if x % 2 == 0]
            case "keep_odd":
                result = [x for x in result if x % 2 != 0]
            case "sort":
                result.sort()
            case "reverse":
                result.reverse()
    return tuple(result)


def make_case(seed: int, workers: int = 2) -> tuple[SoftwareCase, SoftwareReference]:
    """Generate distinct offset/filter tasks and references without shared scoring code."""
    if seed < 0 or workers not in {2, 3, 4}:
        raise ValueError("expected a nonnegative seed and two to four workers")
    rng = random.Random(seed)
    offsets = rng.sample([n for n in range(-9, 10) if n], workers)
    inputs = ((), (0,), (-3, -2, -1, 0, 1, 2, 3), (7, -8, 7, 2, 0), (4, 4, -5))
    tasks = []
    references = {}
    for index, offset in enumerate(offsets):
        parity = index % 2
        name = f"task-{index}"
        tasks.append(
            SoftwareTask(
                name,
                f"Add {offset} to each input integer, then keep only "
                f"{'odd' if parity else 'even'} results, preserving their order.",
            )
        )
        # Direct mathematics, deliberately independent of the artifact interpreter.
        references[name] = tuple(
            Example(values, tuple(x + offset for x in values if (x + offset) % 2 == parity))
            for values in inputs
        )
    rng.shuffle(tasks)
    return SoftwareCase(f"integer-board-{seed}-{workers}", tuple(tasks)), SoftwareReference(
        references
    )

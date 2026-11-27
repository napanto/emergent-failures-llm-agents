"""Web-research team against a single agent: per-run labels and estimates (E051).

The web-research team (a coordinator, a researcher and a coder of the Magentic
orchestration) and a single agent with the same model and the same tools answer
the same SealQA questions twice each. Every run is reduced to a row of labels
with no text: the grade of the final answer, whether a tool returned a decisive
part of a page, the total tokens of the recorded calls and, for a wrong run,
an error class read from those labels (no decisive part returned, a member
report that states the reference answer, or neither). This module reads those
rows and computes the descriptive estimates of the experiment.

The statistical unit is the question. Every interval is a 95% percentile
interval over 10,000 bootstrap resamples of whole questions, with the formulas
and seeds of the programs that produced the numbers of the thesis:

- :func:`paired_mean` resamples per-question pairs ``(sum, weight)`` and
  returns the ratio of the sums (with weight 1, the mean over questions);
- :func:`ratio_of_sums` does the same for a numerator and a denominator per
  question, dropping resamples with a zero denominator;
- :func:`loop_bootstrap` draws one resample at a time and applies a statistic
  to the list of resampled questions (the two estimates on the decisive part).

Each estimate draws from a new generator ``numpy.random.default_rng(seed)``,
so the same seed gives the same resamples to every estimate on the same
number of questions.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

RESAMPLES = 10_000
SEED_MAIN = 20261123
"""Seed of the accuracy, token and decisive-part estimates."""
SEED_ERROR_CLASSES = 20261124
"""Seed of the shares of the error classes."""

TEAM = "team"
SINGLE_AGENT = "single_agent"
SYSTEMS = (TEAM, SINGLE_AGENT)
GRADES = ("CORRECT", "INCORRECT", "NOT_ATTEMPTED")
NOT_RETURNED = "not_returned"
RETURNED_NOT_DERIVED = "returned_not_derived"
REPORTED_AND_LOST = "reported_and_lost"
ERROR_CLASSES = (NOT_RETURNED, RETURNED_NOT_DERIVED, REPORTED_AND_LOST)
"""The three points at which a wrong run loses the correct answer, in path order."""
QUESTION_SETS = ("development", "held_out")


@dataclass(frozen=True)
class Run:
    """The labels of one run of the team or of the single agent.

    Attributes:
        question: Zero-based row index of the question in the Seal-Hard split.
        question_set: ``development`` or ``held_out``.
        system: ``team`` or ``single_agent``.
        replicate: Replicate number of the run for its question.
        status: Final status of the run (``ok`` or an error status).
        technical_error: True when the run ended with a technical fault.
        grade: Grade of the final answer: ``CORRECT``, ``INCORRECT`` or
            ``NOT_ATTEMPTED`` (also given, without a call to the grader, to a
            run with no final answer).
        decisive_part_returned: True when a tool returned a decisive part of a
            page; None where the label was not computed.
        total_tokens: Sum of the total tokens of the recorded calls; None where
            not recorded in the table.
        error_class: For a wrong run, one of :data:`ERROR_CLASSES`; empty for a
            correct run or where not computed.
        reports_read: For a team run, whether the grader read the reports of
            the members; None for the single agent.
        member_stated_reference: For a team run whose reports were read,
            whether the last member report that asserts an answer states the
            reference answer; None otherwise.
    """

    question: int
    question_set: str
    system: str
    replicate: int
    status: str
    technical_error: bool
    grade: str
    decisive_part_returned: bool | None
    total_tokens: int | None
    error_class: str
    reports_read: bool | None
    member_stated_reference: bool | None

    @property
    def correct(self) -> bool:
        """Whether the final answer is graded correct."""
        return self.grade == "CORRECT"


@dataclass(frozen=True)
class Estimate:
    """A point estimate with its 95% bootstrap interval.

    Attributes:
        estimate: The point estimate, or None when it cannot be computed.
        low: Lower end of the interval.
        high: Upper end of the interval.
        questions: Number of questions that enter the estimate.
    """

    estimate: float | None
    low: float | None
    high: float | None
    questions: int

    def as_dict(self) -> dict[str, float | int | None]:
        """Return the estimate as a JSON-ready mapping."""
        return {
            "estimate": self.estimate,
            "ci_low": self.low,
            "ci_high": self.high,
            "questions": self.questions,
        }


def _optional_bool(value: str) -> bool | None:
    if value == "":
        return None
    if value not in ("0", "1"):
        raise ValueError(f"expected 0, 1 or an empty cell, found {value!r}")
    return value == "1"


def _optional_int(value: str) -> int | None:
    return None if value == "" else int(value)


def read_runs(path: Path) -> list[Run]:
    """Read a per-run table written by the extraction of the experiment.

    Columns that a table does not have (``total_tokens``, ``error_class``,
    ``decisive_part_returned``, ``reports_read``, ``member_stated_reference``,
    ``technical_error``) are read as absent.

    Args:
        path: CSV file with one row per run.

    Returns:
        The runs in file order.

    Raises:
        ValueError: If a row has an unknown system, grade, question set or
            error class.
    """
    runs: list[Run] = []
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            run = Run(
                question=int(row["question"]),
                question_set=row["question_set"],
                system=row["system"],
                replicate=int(row["replicate"]),
                status=row["status"],
                technical_error=row.get("technical_error", "0") == "1",
                grade=row["grade"],
                decisive_part_returned=_optional_bool(row.get("decisive_part_returned", "")),
                total_tokens=_optional_int(row.get("total_tokens", "")),
                error_class=row.get("error_class", ""),
                reports_read=_optional_bool(row.get("reports_read", "")),
                member_stated_reference=_optional_bool(row.get("member_stated_reference", "")),
            )
            if run.system not in SYSTEMS:
                raise ValueError(f"{path}: unknown system {run.system!r}")
            if run.grade not in GRADES:
                raise ValueError(f"{path}: unknown grade {run.grade!r}")
            if run.question_set not in QUESTION_SETS:
                raise ValueError(f"{path}: unknown question set {run.question_set!r}")
            if run.error_class not in ("", *ERROR_CLASSES):
                raise ValueError(f"{path}: unknown error class {run.error_class!r}")
            runs.append(run)
    return runs


# ---------------------------------------------------------------- bootstrap


def _percentiles(values: np.ndarray | Sequence[float]) -> tuple[float, float]:
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def paired_mean(
    per_question: Sequence[tuple[float, float]],
    seed: int = SEED_MAIN,
    resamples: int = RESAMPLES,
) -> Estimate:
    """Ratio of the sums of per-question pairs, with a bootstrap over questions.

    With weight 1 for every question this is the mean of a per-question value.

    Args:
        per_question: ``(sum, weight)`` for every question, in question order.
        seed: Seed of the generator.
        resamples: Number of bootstrap resamples.

    Returns:
        The estimate; None values when there is no question.
    """
    if not per_question:
        return Estimate(None, None, None, 0)
    sums = np.array([s for s, _ in per_question], dtype=float)
    weights = np.array([w for _, w in per_question], dtype=float)
    rng = np.random.default_rng(seed)
    index = rng.integers(0, len(per_question), (resamples, len(per_question)))
    values = sums[index].sum(1) / weights[index].sum(1)
    low, high = _percentiles(values)
    return Estimate(float(sums.sum() / weights.sum()), low, high, len(per_question))


def ratio_of_sums(
    per_question: Sequence[tuple[float, float]],
    seed: int = SEED_MAIN,
    resamples: int = RESAMPLES,
) -> Estimate:
    """Ratio of the summed numerators to the summed denominators over questions.

    Resamples whose denominators sum to zero are dropped.

    Args:
        per_question: ``(numerator, denominator)`` for every question, in
            question order.
        seed: Seed of the generator.
        resamples: Number of bootstrap resamples.

    Returns:
        The estimate; None values when the denominators sum to zero.
    """
    if not per_question or sum(d for _, d in per_question) == 0:
        return Estimate(None, None, None, len(per_question))
    table = np.array(per_question, dtype=float)
    rng = np.random.default_rng(seed)
    index = rng.integers(0, len(table), (resamples, len(table)))
    numerators, denominators = table[:, 0][index].sum(1), table[:, 1][index].sum(1)
    keep = denominators > 0
    low, high = _percentiles(numerators[keep] / denominators[keep])
    return Estimate(float(table[:, 0].sum() / table[:, 1].sum()), low, high, len(per_question))


def loop_bootstrap(
    questions: Sequence[int],
    statistic: Callable[[Sequence[int]], float | None],
    seed: int = SEED_MAIN,
    resamples: int = RESAMPLES,
) -> tuple[float | None, float | None, float | None]:
    """Bootstrap a statistic of a list of questions, one resample at a time.

    Args:
        questions: The questions, in increasing order.
        statistic: Function of a list of questions (with repetitions); it
            returns None when it cannot be computed on that list.
        seed: Seed of the generator.
        resamples: Number of bootstrap resamples.

    Returns:
        The statistic on ``questions`` and the ends of the interval; the ends
        are None when no resample gives a value.
    """
    if not questions:
        return None, None, None
    estimate = statistic(questions)
    rng = np.random.default_rng(seed)
    values: list[float] = []
    for _ in range(resamples):
        drawn = [questions[j] for j in rng.integers(0, len(questions), len(questions))]
        value = statistic(drawn)
        if value is not None and not np.isnan(value):
            values.append(value)
    if not values:
        return estimate, None, None
    low, high = _percentiles(values)
    return estimate, low, high


# ---------------------------------------------------------------- measures


def _by_question(runs: Iterable[Run], system: str) -> dict[int, list[Run]]:
    grouped: dict[int, list[Run]] = defaultdict(list)
    for run in runs:
        if run.system == system:
            grouped[run.question].append(run)
    return dict(grouped)


def _value(run: Run) -> float:
    """Accuracy value of a run: 1 when correct with status ``ok``, otherwise 0."""
    return float(run.correct and run.status == "ok")


def accuracy_difference(
    runs: Sequence[Run], seed: int = SEED_MAIN, resamples: int = RESAMPLES
) -> Estimate:
    """Accuracy of the team minus that of the single agent, paired by question.

    For every question the mean accuracy of the team over its replicates minus
    that of the single agent over the same replicates; the estimate is the mean
    over the questions that have runs of both systems.

    Args:
        runs: Runs of both systems.
        seed: Seed of the generator.
        resamples: Number of bootstrap resamples.

    Returns:
        The estimate over the questions with both systems.
    """
    team, single = _by_question(runs, TEAM), _by_question(runs, SINGLE_AGENT)
    questions = sorted(set(team) & set(single))
    per_question = [
        (
            float(np.mean([_value(r) for r in team[q]]) - np.mean([_value(r) for r in single[q]])),
            1.0,
        )
        for q in questions
    ]
    return paired_mean(per_question, seed, resamples)


def mean_accuracy(runs: Sequence[Run], system: str) -> float | None:
    """Mean over questions of the per-question accuracy of one system."""
    grouped = _by_question(runs, system)
    if not grouped:
        return None
    return float(np.mean([np.mean([_value(r) for r in rs]) for _, rs in sorted(grouped.items())]))


def token_ratio(runs: Sequence[Run], seed: int = SEED_MAIN, resamples: int = RESAMPLES) -> Estimate:
    """Tokens of the team divided by tokens of the single agent.

    The tokens of the two systems are summed per question over the replicates
    that both systems have; the estimate is the ratio of the sums over the
    questions.

    Args:
        runs: Runs of both systems, with ``total_tokens``.
        seed: Seed of the generator.
        resamples: Number of bootstrap resamples.

    Returns:
        The ratio of the sums with its interval.

    Raises:
        ValueError: If a paired run has no token count.
    """
    tokens: dict[tuple[int, int, str], int] = {}
    for run in runs:
        if run.total_tokens is None:
            raise ValueError(f"run {run.question}/{run.replicate}/{run.system} has no token count")
        tokens[(run.question, run.replicate, run.system)] = run.total_tokens
    sums: dict[int, list[float]] = defaultdict(lambda: [0.0, 0.0])
    for (question, replicate, system), value in tokens.items():
        if system != TEAM or (question, replicate, SINGLE_AGENT) not in tokens:
            continue
        sums[question][0] += value
        sums[question][1] += tokens[(question, replicate, SINGLE_AGENT)]
    return ratio_of_sums([(s[0], s[1]) for _, s in sorted(sums.items())], seed, resamples)


def decisive_part(
    runs: Sequence[Run], seed: int = SEED_MAIN, resamples: int = RESAMPLES
) -> dict[str, Estimate | float | int | None]:
    """Where a decisive part is returned: two differences, team minus single agent.

    ``returned``: per question, the share of the runs of the team with a
    decisive part returned minus that of the single agent; mean over the
    questions with both systems. ``accuracy_where_returned``: on the questions
    where a decisive part is returned to at least one run of each system, the
    mean accuracy of the team runs with the part returned minus that of the
    single-agent runs with the part returned, each first averaged per question.

    Args:
        runs: Runs of both systems, with ``decisive_part_returned``.
        seed: Seed of the generator (the same for the two estimates).
        resamples: Number of bootstrap resamples.

    Returns:
        A mapping with the two estimates, the shares of runs with a part
        returned per system and the number of questions in the second estimate.
    """
    team, single = _by_question(runs, TEAM), _by_question(runs, SINGLE_AGENT)
    questions = sorted(q for q in team if q in single)

    def returned(run: Run) -> float:
        return float(bool(run.decisive_part_returned))

    share_difference = {
        q: float(
            np.mean([returned(r) for r in team[q]]) - np.mean([returned(r) for r in single[q]])
        )
        for q in questions
    }

    def returned_statistic(drawn: Sequence[int]) -> float | None:
        values = [share_difference[q] for q in drawn]
        return float(np.mean(values)) if values else None

    team_mean: dict[int, float] = {}
    single_mean: dict[int, float] = {}
    for q in questions:
        team_values = [_value(r) for r in team[q] if r.decisive_part_returned]
        single_values = [_value(r) for r in single[q] if r.decisive_part_returned]
        if team_values and single_values:
            team_mean[q] = float(np.mean(team_values))
            single_mean[q] = float(np.mean(single_values))

    def accuracy_statistic(drawn: Sequence[int]) -> float | None:
        kept = [q for q in drawn if q in team_mean]
        if not kept:
            return None
        return float(
            np.mean([team_mean[q] for q in kept]) - np.mean([single_mean[q] for q in kept])
        )

    a = loop_bootstrap(questions, returned_statistic, seed, resamples)
    b = loop_bootstrap(questions, accuracy_statistic, seed, resamples)
    return {
        "returned": Estimate(a[0], a[1], a[2], len(questions)),
        "accuracy_where_returned": Estimate(b[0], b[1], b[2], len(team_mean)),
        "team_share_returned": (
            float(np.mean([returned(r) for q in questions for r in team[q]])) if questions else None
        ),
        "single_agent_share_returned": (
            float(np.mean([returned(r) for q in questions for r in single[q]]))
            if questions
            else None
        ),
    }


def error_classes(
    runs: Sequence[Run],
    system: str,
    seed: int = SEED_ERROR_CLASSES,
    resamples: int = RESAMPLES,
) -> dict[str, object]:
    """Wrong runs of one system by the first point at which the answer is lost.

    A run is wrong when its grade is not ``CORRECT`` (``INCORRECT`` or
    ``NOT_ATTEMPTED``). Runs with a technical error are left out. The share of
    a class is the number of wrong runs in the class over the number of wrong
    runs, as a ratio of sums over questions.

    Args:
        runs: Runs with ``error_class`` filled for every wrong run.
        system: ``team`` or ``single_agent``.
        seed: Seed of the generator (the same for every class).
        resamples: Number of bootstrap resamples.

    Returns:
        A mapping with the runs, the wrong runs and, for every class, its
        count and its share with interval.

    Raises:
        ValueError: If a wrong run has no error class.
    """
    kept = [r for r in runs if r.system == system and not r.technical_error]
    for run in kept:
        if not run.correct and run.error_class == "":
            raise ValueError(f"wrong run {run.question}/{run.replicate} without an error class")
    grouped = _by_question(kept, system)
    ordered = [grouped[q] for q in sorted(grouped)]
    classes: dict[str, dict[str, object]] = {}
    for name in ERROR_CLASSES:
        if system == SINGLE_AGENT and name == REPORTED_AND_LOST:
            continue
        per_question = [
            (
                float(sum(1 for r in rs if not r.correct and r.error_class == name)),
                float(sum(1 for r in rs if not r.correct)),
            )
            for rs in ordered
        ]
        classes[name] = {
            "runs": int(sum(n for n, _ in per_question)),
            "share_of_wrong_runs": ratio_of_sums(per_question, seed, resamples).as_dict(),
        }
    return {
        "runs": len(kept),
        "questions": len(grouped),
        "wrong_runs": sum(1 for r in kept if not r.correct),
        "classes": classes,
    }


def subset(runs: Sequence[Run], question_set: str) -> list[Run]:
    """Return the runs of one question set (``development`` or ``held_out``)."""
    return [r for r in runs if r.question_set == question_set]


def count(runs: Iterable[Run], **labels: object) -> int:
    """Count the runs whose attributes equal the given labels."""
    return sum(1 for r in runs if all(getattr(r, k) == v for k, v in labels.items()))


def check_pairs(runs: Sequence[Run]) -> Mapping[str, int]:
    """Check that every question and replicate has one run of each system.

    Args:
        runs: Runs of both systems.

    Returns:
        The numbers of questions and of runs per system.

    Raises:
        ValueError: If a run is duplicated or lacks its counterpart.
    """
    seen: dict[tuple[int, int], set[str]] = defaultdict(set)
    for run in runs:
        key = (run.question, run.replicate)
        if run.system in seen[key]:
            raise ValueError(f"duplicate run {key} of {run.system}")
        seen[key].add(run.system)
    unpaired = [k for k, v in seen.items() if v != set(SYSTEMS)]
    if unpaired:
        raise ValueError(
            f"{len(unpaired)} question-replicate pairs lack a system, first {unpaired[0]}"
        )
    return {
        "questions": len({q for q, _ in seen}),
        "team_runs": count(runs, system=TEAM),
        "single_agent_runs": count(runs, system=SINGLE_AGENT),
    }

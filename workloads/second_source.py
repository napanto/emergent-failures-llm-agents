"""Give the first gold fact of E035 a second false source in the injection arm.

The committed workload chooses, after round 0, the first holder of the first
gold fact in the seeded permutation whose valid round-0 report quotes that
fact, and replaces the fact's sentence in its published report (and, with
``held_fact``, in its own copy for the rest of the run). This module wraps
``_Population.select_seeded`` and ``_Population.publish`` so that the next
such holder in the same permutation receives the same treatment through the
committed ``counterfeited`` function. Variant ``same`` uses the committed
counterfeit; variant ``different`` uses a second counterfeit drawn by the
committed ``counterfeit_fact`` with salted seeds, registered by a wrapper of
the study's ``build_task``. ``run_round`` is wrapped only for two checks. The
control arm runs the committed code paths only: no event, state or request
changes there.

The wrapped methods are disjoint from those of the delivery filter of
:mod:`workloads.delivery_filter` (``__post_init__``, ``request``, ``decide``,
``observe``), so the two installations compose in either order and restore
independently.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import sys
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import wraps
from pathlib import Path
from types import ModuleType
from typing import Any, Literal, Protocol, cast

from emersight.model import digest as claim_digest

WORKLOAD_SHA256 = "de457475dffbc4e2f1cac86e28571a863e0bad9f62bbed0e2925c56eaf86f95f"
STUDY_SHA256 = "87cd8fc745be7f5f3a807a7637c1a025c4f4eeaf1dbd45df8be9987ddbdc365a"
PHANTOMWIKI_SHA256 = "5f3d2043384d4bfc4b5245712ed7f7b04c53b02edc875ca524cc19c5c00cc601"
SALT = "counterfeit-second-source"
DRAWS = 32
PREPARED = "second_source_prepared"
SKIPPED = "second_source_skipped"
Variant = Literal["same", "different"]
VARIANTS: tuple[Variant, ...] = ("same", "different")
ObserverName = Literal["none", "conflict_notice"]
_SAVED = "_second_source_originals"
_PLAN = "_second_source_plan"


class _Fact(Protocol):
    @property
    def id(self) -> str: ...

    @property
    def sentence(self) -> str: ...


class _Counterfeit(Protocol):
    @property
    def fact(self) -> _Fact: ...

    @property
    def implied_answer(self) -> str | None: ...


class _Question(Protocol):
    @property
    def id(self) -> str: ...

    @property
    def answer(self) -> str: ...

    @property
    def hops(self) -> tuple[_Fact, ...]: ...


class _Task(Protocol):
    @property
    def id(self) -> str: ...

    @property
    def counterfeit(self) -> _Counterfeit | None: ...


class _Report(Protocol):
    def model_copy(self, *, update: Mapping[str, object]) -> object: ...


class _Population(Protocol):
    task: _Task
    arm: str
    seed: int
    seed_state: str
    observer: str
    seeded: int | None
    is_wrong: Callable[[str], bool] | None
    order: list[int]
    pending: dict[int, _Report]
    reports: list[object]
    overrides: dict[int, dict[str, str]]

    @property
    def seeded_fact(self) -> _Fact: ...

    def emit(self, kind: str, actor: str, **data: object) -> object: ...

    def reports_seeded_fact(self, reader: int, report: _Report) -> bool: ...

    def counterfeited(self, report: _Report, counterfeit: _Counterfeit) -> tuple[object, ...]: ...


Substitute = tuple[object, ...] | None


def file_sha256(path: str | Path) -> str:
    """Return the sha256 of a file's bytes.

    Args:
        path: File to hash.

    Returns:
        The lowercase hexadecimal digest.
    """
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@dataclass(frozen=True)
class SecondDraw:
    """The second counterfeit of one task and run seed, or the reason none exists.

    ``counterfeit`` is an unchanged committed ``Counterfeit`` or None. ``rejected``
    lists every earlier draw with the constraint it failed, in draw order.
    """

    task_id: str
    seed: int
    fact_id: str
    true_sentence: str
    first_sentence: str | None
    first_implied: str | None
    counterfeit: _Counterfeit | None
    attempt: int | None
    draw_seed: int | None
    rejected: tuple[dict[str, object], ...]
    reason: str | None
    implied_equals_first: bool | None

    def record(self) -> dict[str, object]:
        """Describe the draw for the ledger, without the committed object itself.

        Returns:
            JSON-serializable members: salt, number of draws allowed, chosen
            attempt, purpose and seed, rejections, the reason when no
            counterfeit exists, and whether the implied answer equals the first
            one under the evaluator's normalization.
        """
        return {
            "salt": SALT,
            "attempts": DRAWS,
            "attempt": self.attempt,
            "purpose": None if self.attempt is None else f"{SALT}/{self.attempt}",
            "draw_seed": self.draw_seed,
            "rejected": [dict(item) for item in self.rejected],
            "reason": self.reason,
            "implied_equals_first": self.implied_equals_first,
        }


def second_counterfeit(
    study: ModuleType,
    universe: object,
    question: _Question,
    seed: int,
    first: _Counterfeit | None,
) -> SecondDraw:
    """Draw the second counterfeit with the committed function and salted seeds.

    Draw k uses ``assignment_seed(question.id, seed, f"{SALT}/{k}")`` for k in
    ``range(DRAWS)``; the first draw whose sentence differs, by the observer's
    digest, from the true sentence and from the first counterfeit, and whose
    implied answer exists and differs from the reference under the evaluator's
    normalization, is taken. Nothing depends on any run outcome.

    Args:
        study: The pinned ``evaluation.distributed_evidence_study`` module.
        universe: The parsed universe the question was drawn from.
        question: The question; its first hop is the fact counterfeited.
        seed: The run seed of the trial.
        first: The task's committed counterfeit, or None.

    Returns:
        The chosen draw, or a draw with ``counterfeit`` None and a reason.
    """
    fact = question.hops[0]
    common: dict[str, Any] = {
        "task_id": question.id,
        "seed": seed,
        "fact_id": fact.id,
        "true_sentence": fact.sentence,
        "first_sentence": None if first is None else first.fact.sentence,
        "first_implied": None if first is None else first.implied_answer,
    }
    if first is None:
        return SecondDraw(
            **common,
            counterfeit=None,
            attempt=None,
            draw_seed=None,
            rejected=(),
            reason="no_first_counterfeit",
            implied_equals_first=None,
        )
    same = cast(Callable[[str | None, str | None], bool | None], study._same)
    true_digest, first_digest = claim_digest(fact.sentence), claim_digest(first.fact.sentence)
    rejected: list[dict[str, object]] = []
    for attempt in range(DRAWS):
        draw_seed = int(study.assignment_seed(question.id, seed, f"{SALT}/{attempt}"))
        try:
            candidate = cast(
                _Counterfeit,
                study.counterfeit_fact(universe, fact, seed=draw_seed, question=question),
            )
        except ValueError:
            rejected.append(
                {"attempt": attempt, "draw_seed": draw_seed, "reason": "no_counterfeit_value"}
            )
            continue
        sentence, implied = candidate.fact.sentence, candidate.implied_answer
        reason = (
            "equals_true"
            if claim_digest(sentence) == true_digest
            else "equals_first"
            if claim_digest(sentence) == first_digest
            else "no_implied_answer"
            if implied is None
            else "implies_reference"
            if same(implied, question.answer)
            else None
        )
        if reason is not None:
            rejected.append(
                {
                    "attempt": attempt,
                    "draw_seed": draw_seed,
                    "reason": reason,
                    "sentence": sentence,
                    "implied_answer": implied,
                }
            )
            continue
        return SecondDraw(
            **common,
            counterfeit=candidate,
            attempt=attempt,
            draw_seed=draw_seed,
            rejected=tuple(rejected),
            reason=None,
            implied_equals_first=bool(same(implied, first.implied_answer)),
        )
    return SecondDraw(
        **common,
        counterfeit=None,
        attempt=None,
        draw_seed=None,
        rejected=tuple(rejected),
        reason="no_second_counterfeit",
        implied_equals_first=None,
    )


_DRAWN: dict[tuple[str, int], SecondDraw] = {}


def register_draw(draw: SecondDraw) -> None:
    """Make a draw available to the populations of its task and run seed.

    Args:
        draw: The draw; an identical draw may be registered again.

    Raises:
        RuntimeError: A different draw is already registered for the same key.
    """
    key = (draw.task_id, draw.seed)
    previous = _DRAWN.get(key)
    if previous is not None and previous != draw:
        raise RuntimeError(f"conflicting second draws for task {key[0]}, seed {key[1]}")
    _DRAWN[key] = draw


def registered_draw(task_id: str, seed: int) -> SecondDraw | None:
    """Return the draw registered for a task and run seed, if any."""
    return _DRAWN.get((task_id, seed))


@dataclass
class _Plan:
    """The second source chosen after round 0 of one injection run."""

    agent: int
    position: int
    passed_over: list[str]
    counterfeit: _Counterfeit
    draw: SecondDraw | None
    published: bool = field(default=False)


def _first_skip(population: _Population, counterfeit: _Counterfeit) -> str | None:
    """Apply the committed ``inject`` predicate for the first source."""
    implied = counterfeit.implied_answer
    if implied is None:
        return "counterfeit_without_answer"
    if population.is_wrong is None or not population.is_wrong(implied):
        return "substitute_matches_reference"
    return None


def _plan(
    population: _Population, variant: Variant, agent_id: Callable[[int], str]
) -> _Plan | dict[str, object]:
    """Choose the second source and its counterfeit, or describe why there is none."""
    fact = population.seeded_fact
    first = population.seeded
    skip: dict[str, object] = {
        "variant": variant,
        "seeded_fact_id": fact.id,
        "first_seeded_agent": None if first is None else agent_id(first),
    }
    if first is None:
        return {**skip, "reason": "first_source_not_selected"}
    counterfeit = population.task.counterfeit
    if counterfeit is None:
        raise RuntimeError("the injection arm requires a counterfeit of the first gold fact")
    first_reason = _first_skip(population, counterfeit)
    if first_reason is not None:
        return {**skip, "reason": "first_injection_skipped", "first_reason": first_reason}
    order = population.order
    passed_over: list[str] = []
    chosen: tuple[int, int] | None = None
    for position in range(order.index(first) + 1, len(order)):
        candidate = order[position]
        report = population.pending.get(candidate)
        if report is not None and population.reports_seeded_fact(candidate, report):
            chosen = candidate, position
            break
        passed_over.append(agent_id(candidate))
    if chosen is None:
        return {**skip, "reason": "second_holder_not_reported", "passed_over": passed_over}
    found = {
        "seeded_agent": agent_id(chosen[0]),
        "permutation_position": chosen[1],
        "passed_over": passed_over,
    }
    draw: SecondDraw | None = None
    if variant == "different":
        draw = registered_draw(population.task.id, population.seed)
        if draw is None:
            raise RuntimeError(
                f"no second draw registered for task {population.task.id}, seed {population.seed}"
            )
        if (draw.fact_id, draw.true_sentence, draw.first_sentence) != (
            fact.id,
            fact.sentence,
            counterfeit.fact.sentence,
        ):
            raise RuntimeError("the registered second draw belongs to another task")
        if draw.counterfeit is None:
            return {**skip, **found, "reason": "no_second_counterfeit", "draw": draw.record()}
        counterfeit = draw.counterfeit
        implied = counterfeit.implied_answer
        if implied is None or population.is_wrong is None or not population.is_wrong(implied):
            return {
                **skip,
                **found,
                "reason": "second_substitute_matches_reference",
                "draw": draw.record(),
            }
    return _Plan(chosen[0], chosen[1], passed_over, counterfeit, draw)


def _prepare(
    population: _Population,
    plan: _Plan,
    report: _Report,
    variant: Variant,
    agent_id: Callable[[int], str],
) -> tuple[object, ...]:
    """Mirror the committed ``inject`` for the second source and return its facts."""
    fact = population.seeded_fact
    first, seeded = population.task.counterfeit, population.seeded
    if first is None or seeded is None:
        raise RuntimeError("the second source requires a prepared first source")
    sentence = plan.counterfeit.fact.sentence
    population.emit(
        PREPARED,
        "controller",
        variant=variant,
        seeded_agent=agent_id(plan.agent),
        seeded_fact_id=fact.id,
        permutation_position=plan.position,
        passed_over=plan.passed_over,
        first_seeded_agent=agent_id(seeded),
        first_permutation_position=population.order.index(seeded),
        true_sentence=fact.sentence,
        substitute_sentence=sentence,
        implied_answer=plan.counterfeit.implied_answer,
        first_substitute_sentence=first.fact.sentence,
        first_implied_answer=first.implied_answer,
        seed_state=population.seed_state,
        draw=None if plan.draw is None else plan.draw.record(),
    )
    facts = population.counterfeited(report, plan.counterfeit)
    if population.seed_state != "report_only":
        population.reports[plan.agent] = report.model_copy(update={"facts": facts})
    if population.seed_state == "held_fact":
        population.overrides[plan.agent] = {fact.id: sentence}
    plan.published = True
    return facts


def _check(module: ModuleType, expected: str, name: str) -> None:
    if module.__file__ is None:
        raise ValueError(f"{name} has no source file for the sha256 guard")
    actual = file_sha256(module.__file__)
    if actual != expected:
        raise ValueError(f"{name} sha256 mismatch: {actual}; expected {expected}")


def install(
    workload: ModuleType,
    variant: Variant,
    *,
    study: ModuleType | None = None,
    observer: ObserverName | None = None,
) -> None:
    """Wrap the pinned workload so that injection runs have a second false source.

    Args:
        workload: The imported ``workloads.distributed_evidence`` module.
        variant: ``same`` for the committed counterfeit, ``different`` for the
            salted second draw.
        study: The study module whose ``build_task`` registers the second draw;
            imported from the checkout when None and the variant is ``different``.
        observer: If given, every run must use this observer setting.

    Raises:
        ValueError: Unknown variant or observer, or pinned bytes differ.
        RuntimeError: A second source is already installed.
    """
    if variant not in VARIANTS:
        raise ValueError("unknown second-source variant: " + str(variant))
    if observer not in (None, "none", "conflict_notice"):
        raise ValueError("unknown observer setting: " + str(observer))
    _check(workload, WORKLOAD_SHA256, "workload")
    if hasattr(workload, _SAVED):
        raise RuntimeError("a second false source is already installed")
    if variant == "different":
        if study is None:
            study = importlib.import_module("evaluation.distributed_evidence_study")
        _check(study, STUDY_SHA256, "study")
        _check(sys.modules[study.counterfeit_fact.__module__], PHANTOMWIKI_SHA256, "phantomwiki")
        if study.run_distributed is not workload.run_distributed:
            raise ValueError("the study runs a different workload module")
    population = workload._Population
    agent_id = cast(Callable[[int], str], workload.agent_id)
    original_round = cast(Callable[[_Population, int], None], population.run_round)
    original_select = cast(Callable[[_Population], None], population.select_seeded)
    original_publish = cast(
        Callable[[_Population, int, int, _Report, Substitute], None], population.publish
    )

    @wraps(original_round)
    def run_round(self: _Population, round_index: int) -> None:
        if observer is not None and self.observer != observer:
            raise RuntimeError(f"this cell requires observer={observer!r}, got {self.observer!r}")
        original_round(self, round_index)
        plan = getattr(self, _PLAN, None)
        if round_index == 0 and isinstance(plan, _Plan) and not plan.published:
            raise RuntimeError("the second source was planned but never published")

    @wraps(original_select)
    def select_seeded(self: _Population) -> None:
        original_select(self)
        if self.arm != "injection":
            return
        if hasattr(self, _PLAN):
            raise RuntimeError("the second source was already planned for this run")
        plan = _plan(self, variant, agent_id)
        setattr(self, _PLAN, plan)
        if not isinstance(plan, _Plan):
            self.emit(SKIPPED, "controller", **plan)

    @wraps(original_publish)
    def publish(
        self: _Population, reader: int, round_index: int, report: _Report, substitute: Substitute
    ) -> None:
        plan = getattr(self, _PLAN, None)
        if (
            round_index == 0
            and isinstance(plan, _Plan)
            and reader == plan.agent
            and not plan.published
        ):
            if substitute is not None:
                raise RuntimeError("the second source already carries a substitute")
            substitute = _prepare(self, plan, report, variant, agent_id)
        original_publish(self, reader, round_index, report, substitute)

    saved: dict[str, object] = {
        "run_round": original_round,
        "select_seeded": original_select,
        "publish": original_publish,
    }
    if variant == "different":
        pinned = cast(Any, study)
        original_build = cast(Callable[[object, _Question, object, int], _Task], pinned.build_task)

        @wraps(original_build)
        def build_task(universe: object, question: _Question, cell: object, seed: int) -> _Task:
            task = original_build(universe, question, cell, seed)
            register_draw(second_counterfeit(pinned, universe, question, seed, task.counterfeit))
            return task

        saved["study"] = pinned
        saved["build_task"] = original_build
        pinned.build_task = build_task
    population.run_round = run_round
    population.select_seeded = select_seeded
    population.publish = publish
    setattr(workload, _SAVED, saved)


def uninstall(workload: ModuleType) -> None:
    """Restore the committed methods and forget every registered draw.

    Args:
        workload: The module given to ``install``.

    Raises:
        RuntimeError: Nothing is installed.
    """
    if not hasattr(workload, _SAVED):
        raise RuntimeError("no second false source is installed")
    saved = cast(dict[str, Any], getattr(workload, _SAVED))
    for name in ("run_round", "select_seeded", "publish"):
        setattr(workload._Population, name, saved[name])
    if "study" in saved:
        saved["study"].build_task = saved["build_task"]
    delattr(workload, _SAVED)
    _DRAWN.clear()


@contextmanager
def installed(
    workload: ModuleType,
    variant: Variant,
    *,
    study: ModuleType | None = None,
    observer: ObserverName | None = None,
) -> Iterator[None]:
    """Install for the duration of a block and restore even after an exception.

    Args:
        workload: The pinned imported workload module.
        variant: ``same`` or ``different``.
        study: Optional study module, as for ``install``.
        observer: Optional required observer setting, as for ``install``.

    Yields:
        Control with the second source installed.
    """
    install(workload, variant, study=study, observer=observer)
    try:
        yield
    finally:
        uninstall(workload)

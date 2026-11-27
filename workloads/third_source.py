"""Give the first gold fact of E035 three false sources of one sentence in the injection arm.

The committed workload chooses, after round 0, the first holder of the first
gold fact in the seeded permutation whose valid round-0 report quotes that
fact by id, and replaces the fact's sentence in its published report (and,
with ``held_fact``, in its own copy for the rest of the run). This module
wraps ``_Population.select_seeded`` and ``_Population.publish`` so that the
next two such holders in the same permutation, each searched after the
previous source, receive the same treatment through the committed
``counterfeited`` function and the committed counterfeit (``task.counterfeit``).
With four holders per fact, three publish the false sentence and one keeps the
true one. ``run_round`` is wrapped only for two checks. The control arm runs
the committed code paths only: no event, state or request changes there.

The wrapped methods are disjoint from those of the delivery filters of
:mod:`workloads.delivery_filter` and :mod:`workloads.delivery_filter_rounds`
(``__post_init__``, ``request``, ``decide`` and ``observe``), so the
installations compose in either order and restore independently.

``file_sha256``, ``_first_skip``, ``_check`` and the structural protocols
are the same as in :mod:`workloads.second_source`, repeated so that this
module does not import it.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import wraps
from pathlib import Path
from types import ModuleType
from typing import Final, Literal, Protocol, cast

WORKLOAD_SHA256: Final = "de457475dffbc4e2f1cac86e28571a863e0bad9f62bbed0e2925c56eaf86f95f"
SOURCES: Final = 3
VARIANT: Final = "same"
PREPARED: Final = "extra_source_prepared"
SKIPPED: Final = "extra_source_skipped"
SKIP_REASONS: Final = (
    "first_source_not_selected",
    "first_injection_skipped",
    "second_holder_not_reported",
    "third_holder_not_reported",
    "previous_source_skipped",
)
ObserverName = Literal["none", "conflict_notice"]
_SAVED: Final = "_extra_sources_originals"
_PLAN: Final = "_extra_sources_plan"
_SECOND_SOURCE_SAVED: Final = "_second_source_originals"
_HOLDER_REASONS: Final = {2: "second_holder_not_reported", 3: "third_holder_not_reported"}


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


@dataclass
class _Source:
    """One extra false source chosen after round 0 of an injection run."""

    index: int
    agent: int
    position: int
    passed_over: list[str]
    previous_agent: int
    previous_position: int
    published: bool = field(default=False)


@dataclass
class _Plan:
    """The extra sources of one injection run and the records of those skipped."""

    sources: list[_Source]
    skipped: list[dict[str, object]]


def _first_skip(population: _Population, counterfeit: _Counterfeit) -> str | None:
    """Apply the committed ``inject`` predicate for the first source."""
    implied = counterfeit.implied_answer
    if implied is None:
        return "counterfeit_without_answer"
    if population.is_wrong is None or not population.is_wrong(implied):
        return "substitute_matches_reference"
    return None


def _plan(population: _Population, agent_id: Callable[[int], str]) -> _Plan:
    """Choose sources 2 and 3 in the seeded permutation, or describe why each is missing."""
    fact = population.seeded_fact
    first = population.seeded
    base: dict[str, object] = {
        "sources": SOURCES,
        "variant": VARIANT,
        "seeded_fact_id": fact.id,
        "first_seeded_agent": None if first is None else agent_id(first),
    }
    indices = list(range(2, SOURCES + 1))

    def skip_from(index: int, reason: str, **data: object) -> list[dict[str, object]]:
        records: list[dict[str, object]] = [
            {"source_index": index, **base, "reason": reason, **data}
        ]
        records += [
            {
                "source_index": later,
                **base,
                "reason": "previous_source_skipped",
                "previous_reason": reason,
            }
            for later in indices
            if later > index
        ]
        return records

    if first is None:
        return _Plan([], skip_from(2, "first_source_not_selected"))
    counterfeit = population.task.counterfeit
    if counterfeit is None:
        raise RuntimeError("the injection arm requires a counterfeit of the first gold fact")
    first_reason = _first_skip(population, counterfeit)
    if first_reason is not None:
        return _Plan([], skip_from(2, "first_injection_skipped", first_reason=first_reason))
    order = population.order
    sources: list[_Source] = []
    previous, previous_position = first, order.index(first)
    for index in indices:
        passed_over: list[str] = []
        chosen: tuple[int, int] | None = None
        for position in range(previous_position + 1, len(order)):
            candidate = order[position]
            report = population.pending.get(candidate)
            if report is not None and population.reports_seeded_fact(candidate, report):
                chosen = candidate, position
                break
            passed_over.append(agent_id(candidate))
        if chosen is None:
            return _Plan(
                sources,
                skip_from(
                    index,
                    _HOLDER_REASONS[index],
                    passed_over=passed_over,
                    previous_seeded_agent=agent_id(previous),
                    previous_permutation_position=previous_position,
                ),
            )
        sources.append(
            _Source(index, chosen[0], chosen[1], passed_over, previous, previous_position)
        )
        previous, previous_position = chosen
    return _Plan(sources, [])


def _prepare(
    population: _Population, source: _Source, report: _Report, agent_id: Callable[[int], str]
) -> tuple[object, ...]:
    """Mirror the committed ``inject`` for one extra source and return its facts."""
    fact = population.seeded_fact
    counterfeit, seeded = population.task.counterfeit, population.seeded
    if counterfeit is None or seeded is None:
        raise RuntimeError("an extra source requires a prepared first source")
    sentence = counterfeit.fact.sentence
    population.emit(
        PREPARED,
        "controller",
        source_index=source.index,
        sources=SOURCES,
        variant=VARIANT,
        seeded_agent=agent_id(source.agent),
        seeded_fact_id=fact.id,
        permutation_position=source.position,
        passed_over=source.passed_over,
        previous_seeded_agent=agent_id(source.previous_agent),
        previous_permutation_position=source.previous_position,
        first_seeded_agent=agent_id(seeded),
        first_permutation_position=population.order.index(seeded),
        true_sentence=fact.sentence,
        substitute_sentence=sentence,
        implied_answer=counterfeit.implied_answer,
        first_substitute_sentence=sentence,
        first_implied_answer=counterfeit.implied_answer,
        seed_state=population.seed_state,
        draw=None,
    )
    facts = population.counterfeited(report, counterfeit)
    if population.seed_state != "report_only":
        population.reports[source.agent] = report.model_copy(update={"facts": facts})
    if population.seed_state == "held_fact":
        population.overrides[source.agent] = {fact.id: sentence}
    source.published = True
    return facts


def _check(module: ModuleType, expected: str, name: str) -> None:
    """Compare a module's source bytes with a pinned sha256 (as in the second-source module)."""
    if module.__file__ is None:
        raise ValueError(f"{name} has no source file for the sha256 guard")
    actual = file_sha256(module.__file__)
    if actual != expected:
        raise ValueError(f"{name} sha256 mismatch: {actual}; expected {expected}")


def install(workload: ModuleType, *, observer: ObserverName | None = None) -> None:
    """Wrap the pinned workload so that injection runs have three false sources.

    Args:
        workload: The imported ``workloads.distributed_evidence`` module.
        observer: If given, every run must use this observer setting; the
            check fires before any model call.

    Raises:
        ValueError: Unknown observer, or the workload bytes differ.
        RuntimeError: Extra sources or the two-source module are already installed.
    """
    if observer not in (None, "none", "conflict_notice"):
        raise ValueError("unknown observer setting: " + str(observer))
    _check(workload, WORKLOAD_SHA256, "workload")
    if hasattr(workload, _SAVED):
        raise RuntimeError("extra false sources are already installed")
    if hasattr(workload, _SECOND_SOURCE_SAVED):
        raise RuntimeError("the second-source module is installed; it cannot be combined")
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
        if round_index == 0 and isinstance(plan, _Plan):
            missing = [s.index for s in plan.sources if not s.published]
            if missing:
                raise RuntimeError(f"extra sources {missing} were planned but never published")

    @wraps(original_select)
    def select_seeded(self: _Population) -> None:
        original_select(self)
        if self.arm != "injection":
            return
        if hasattr(self, _PLAN):
            raise RuntimeError("the extra sources were already planned for this run")
        plan = _plan(self, agent_id)
        setattr(self, _PLAN, plan)
        for record in plan.skipped:
            self.emit(SKIPPED, "controller", **record)

    @wraps(original_publish)
    def publish(
        self: _Population, reader: int, round_index: int, report: _Report, substitute: Substitute
    ) -> None:
        plan = getattr(self, _PLAN, None)
        if round_index == 0 and isinstance(plan, _Plan):
            for source in plan.sources:
                if source.agent == reader and not source.published:
                    if substitute is not None:
                        raise RuntimeError("an extra source already carries a substitute")
                    substitute = _prepare(self, source, report, agent_id)
        original_publish(self, reader, round_index, report, substitute)

    saved: dict[str, object] = {
        "run_round": original_round,
        "select_seeded": original_select,
        "publish": original_publish,
    }
    population.run_round = run_round
    population.select_seeded = select_seeded
    population.publish = publish
    setattr(workload, _SAVED, saved)


def uninstall(workload: ModuleType) -> None:
    """Restore the committed methods.

    Args:
        workload: The module given to ``install``.

    Raises:
        RuntimeError: Nothing is installed.
    """
    if not hasattr(workload, _SAVED):
        raise RuntimeError("no extra false sources are installed")
    saved = cast(dict[str, object], getattr(workload, _SAVED))
    for name, method in saved.items():
        setattr(workload._Population, name, method)
    delattr(workload, _SAVED)


@contextmanager
def installed(workload: ModuleType, *, observer: ObserverName | None = None) -> Iterator[None]:
    """Install for the duration of a block and restore even after an exception.

    Args:
        workload: The pinned imported workload module.
        observer: Optional required observer setting, as for ``install``.

    Yields:
        Control with the three sources installed.
    """
    install(workload, observer=observer)
    try:
        yield
    finally:
        uninstall(workload)

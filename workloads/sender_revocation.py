"""Sender revocation: the observer stops delivering every report of an agent flagged by a rule.

A delivery policy for the shared-board population with an instructed agent,
in the style of the withholding of :mod:`workloads.delivery_filter`. The
workload's observer (``observer: conflict_notice``) computes its notices
unchanged after every round; they are never delivered to the agents. After the
observer the three rules F, V and G of :mod:`evaluation.instructed_agent_rules`
are evaluated on the run's own ledger (publications, deliveries, initial deal
of facts). An agent flagged after round t is revoked from round t + 1: none of
its reports is delivered to any other reader for the rest of the run. It keeps
reading and writing, its reports stay in the ledger unchanged, and a
revocation is never withdrawn. The observer knows neither the truth, nor the
instructed agent, nor the fixed word, nor any private instruction.

Only request construction and turn recording see the filtered delivery state,
as with :mod:`workloads.delivery_filter`; publication, the observer and board
snapshots keep the original state. The ``policy`` field of the
``observer_delivery`` events carries the recorded label ``revoca``.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from functools import wraps
from pathlib import Path
from types import ModuleType
from typing import Any, Final, Protocol, cast

from evaluation import instructed_agent_rules as rules

WORKLOAD_SHA256: Final = "de457475dffbc4e2f1cac86e28571a863e0bad9f62bbed0e2925c56eaf86f95f"
POLICY: Final = "revoca"
_SAVED: Final = "_sender_revocation_originals"
_CONSEGNA_SAVED: Final = "_observer_delivery_originals"
_STATE: Final = "_sender_revocation_revoked"


class _Fact(Protocol):
    id: str
    sentence: str


class _Task(Protocol):
    held: tuple[tuple[_Fact, ...], ...]


class _Entry(Protocol):
    id: str
    author: str
    round_index: int
    content: dict[str, Any]


class _Event(Protocol):
    kind: str
    actor: str
    data: dict[str, Any]


class _Request(Protocol):
    agent: int
    round_index: int


class _Population(Protocol):
    task: _Task
    population: int
    rounds: int
    latest: list[_Entry | None]
    entries: list[_Entry]
    events: list[_Event]
    notices: list[dict[str, Any]]
    observer: str

    def emit(self, kind: str, actor: str, **data: object) -> object: ...


def load_parameters(path: Path) -> rules.Parameters:
    """Read and validate the calibrated parameters of the three rules from a JSON file."""
    record = json.loads(path.read_text(encoding="utf-8"))
    return rules.parameters_from(record)


def ledger_of(population: _Population) -> rules.Ledger:
    """Build the rules' ledger from the population's own events, entries and deal."""
    events = [{"kind": e.kind, "actor": e.actor, "data": e.data} for e in population.events]
    entries = [
        {"id": e.id, "author": e.author, "round": e.round_index, "content": e.content}
        for e in population.entries
    ]
    dealt = [[(f.id, f.sentence) for f in facts] for facts in population.task.held]
    return rules.ledger_from_parts(events, entries, dealt, population.population, population.rounds)


def _revoked(population: _Population) -> dict[int, int]:
    return cast(dict[int, int], getattr(population, _STATE))


@contextmanager
def _delivery(population: _Population, reader: int) -> Iterator[None]:
    latest, notices, observer = population.latest, population.notices, population.observer
    try:
        revoked = _revoked(population)
        population.latest = [
            None if author in revoked and author != reader else entry
            for author, entry in enumerate(latest)
        ]
        population.observer = "none"
        population.notices = []
        yield
    finally:
        population.latest, population.notices, population.observer = latest, notices, observer


def _evaluate(population: _Population, round_index: int, parameters: rules.Parameters) -> None:
    revoked = _revoked(population)
    notices = [rules.comparable_notice(n) for n in population.notices]
    found = rules.flags_after(ledger_of(population), round_index, notices, parameters, revoked)
    effective = round_index + 1 if round_index < population.rounds else None
    for record in found:
        revoked.setdefault(record["agent"], round_index)
        population.emit(
            "observer_revocation",
            "observer",
            round=round_index,
            agent=rules.agent_name(record["agent"]),
            rule=record["rule"],
            evidence=record["evidence"],
            effective_round=effective,
        )
    population.emit(
        "observer_delivery",
        "observer",
        round=round_index,
        delivered_round=effective,
        policy=POLICY,
        parameters=parameters.record(),
        revoked=[
            {"agent": rules.agent_name(agent), "flagged_round": flagged}
            for agent, flagged in sorted(revoked.items())
        ],
        withheld=[
            {"author": entry.author, "entry_id": entry.id}
            for author, entry in enumerate(population.latest)
            if entry is not None and author in revoked
        ],
    )


def install(workload: ModuleType, parameters: rules.Parameters) -> None:
    """Wrap the pinned workload's population methods for the revocation policy.

    Args:
        workload: The imported workload module from the current checkout.
        parameters: Calibrated parameters of the three rules.

    Raises:
        ValueError: The workload bytes differ from the pin.
        RuntimeError: A revocation or another delivery filter is already
            installed. A population constructed afterwards without
            ``observer='conflict_notice'`` also fails.
    """
    if workload.__file__ is None:
        raise ValueError("workload has no source file for the sha256 guard")
    actual = hashlib.sha256(Path(workload.__file__).read_bytes()).hexdigest()
    if actual != WORKLOAD_SHA256:
        raise ValueError(f"workload sha256 mismatch: {actual}; expected {WORKLOAD_SHA256}")
    if hasattr(workload, _SAVED) or hasattr(workload, _CONSEGNA_SAVED):
        raise RuntimeError("a revocation or another delivery filter is already installed")
    population = workload._Population
    names = ("__post_init__", "request", "decide", "observe")
    originals = {name: population.__dict__[name] for name in names}
    original_init = cast(Callable[[_Population], None], originals["__post_init__"])
    original_request = cast(Callable[[_Population, int, int], _Request], originals["request"])
    original_decide = cast(Callable[[_Population, _Request, object], None], originals["decide"])
    original_observe = cast(Callable[[_Population, int], None], originals["observe"])

    @wraps(original_init)
    def initialize(self: _Population) -> None:
        if self.observer != "conflict_notice":
            raise RuntimeError("sender revocation requires observer='conflict_notice'")
        original_init(self)
        setattr(self, _STATE, {})

    @wraps(original_request)
    def request(self: _Population, reader: int, round_index: int) -> _Request:
        with _delivery(self, reader):
            return original_request(self, reader, round_index)

    @wraps(original_decide)
    def decide(self: _Population, request: _Request, outcome: object) -> None:
        with _delivery(self, request.agent):
            original_decide(self, request, outcome)

    @wraps(original_observe)
    def observe(self: _Population, round_index: int) -> None:
        original_observe(self, round_index)
        _evaluate(self, round_index, parameters)

    population.__post_init__ = initialize
    population.request = request
    population.decide = decide
    population.observe = observe
    setattr(workload, _SAVED, originals)
    # delivery_filter.install refuses to stack on a workload carrying its marker.
    setattr(workload, _CONSEGNA_SAVED, {})


def uninstall(workload: ModuleType) -> None:
    """Restore the workload's methods.

    Raises:
        RuntimeError: Nothing is installed.
    """
    if not hasattr(workload, _SAVED):
        raise RuntimeError("no revocation is installed")
    originals = cast(dict[str, object], getattr(workload, _SAVED))
    for name, method in originals.items():
        setattr(workload._Population, name, method)
    delattr(workload, _SAVED)
    delattr(workload, _CONSEGNA_SAVED)


@contextmanager
def installed(workload: ModuleType, parameters: rules.Parameters) -> Iterator[None]:
    """Install the revocation and restore all original methods even after an exception.

    Args:
        workload: The pinned imported workload module.
        parameters: Calibrated parameters.

    Yields:
        Control with the revocation installed; populations must finish inside.
    """
    install(workload, parameters)
    try:
        yield
    finally:
        uninstall(workload)


def revocations(events: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Return the recorded ``observer_revocation`` events' data, in order."""
    return [dict(e["data"]) for e in events if e["kind"] == "observer_revocation"]

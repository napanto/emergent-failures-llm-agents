"""Filter E035 deliveries using the committed observer's public notices.

Only request construction and turn recording see temporary delivery state.
Publication, observer computation and board snapshots keep the original state.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from functools import wraps
from pathlib import Path
from types import ModuleType
from typing import Literal, Protocol, TypedDict, cast

from emersight.model import digest as claim_digest

WORKLOAD_SHA256 = "de457475dffbc4e2f1cac86e28571a863e0bad9f62bbed0e2925c56eaf86f95f"
Policy = Literal["quarantine", "private_notice"]
LatestFacts = Sequence[Sequence[Mapping[str, str]] | None]
Pair = tuple[str, str]
_SAVED = "_observer_delivery_originals"


class NoticeVersion(TypedDict):
    """One version as computed by the committed observer."""

    sentence: str
    digest: str
    originators: int
    relayers: int


class Notice(TypedDict):
    """An unchanged committed notice, including its original member order."""

    id: str
    fact_id: str
    description: str
    versions: list[NoticeVersion]


class QuarantinedVersion(TypedDict):
    """The public counts identifying a quarantined version."""

    fact_id: str
    digest: str
    originators: int
    relayers: int


def quarantined_versions(notices: Sequence[Notice]) -> list[QuarantinedVersion]:
    """Select versions with fewer than two recorded originators.

    Args:
        notices: Conflict notices already computed by the committed observer.

    Returns:
        Selected versions in notice order, then version order. Relayers never
        contribute to the threshold; an empty input returns an empty list.
    """
    return [
        {
            "fact_id": notice["fact_id"],
            "digest": version["digest"],
            "originators": version["originators"],
            "relayers": version["relayers"],
        }
        for notice in notices
        for version in notice["versions"]
        if version["originators"] < 2
    ]


def withheld_authors(
    quarantined: Sequence[QuarantinedVersion], latest_facts: LatestFacts
) -> dict[int, list[Pair]]:
    """Find reports containing at least one quarantined version.

    Args:
        quarantined: Versions selected from the observer's notices.
        latest_facts: Public facts by agent index; None denotes no publication.

    Returns:
        Agent indices in population order mapped to matching pairs. Matches
        follow fact order in the report, with duplicate pairs listed once.
    """
    pairs = {(version["fact_id"], version["digest"]) for version in quarantined}
    withheld: dict[int, list[Pair]] = {}
    for author, facts in enumerate(latest_facts):
        matches = dict.fromkeys(
            pair
            for fact in facts or ()
            if (pair := (fact["id"], claim_digest(fact["sentence"]))) in pairs
        )
        if matches:
            withheld[author] = list(matches)
    return withheld


def notice_recipients(notices: Sequence[Notice], latest_facts: LatestFacts) -> dict[str, list[int]]:
    """Select recipients by identifiers in their latest public reports.

    Args:
        notices: Unmodified committed observer notices, in their original order.
        latest_facts: Public facts by agent index; None denotes no publication.

    Returns:
        Notice ids in input order mapped to recipient indices in agent order.
        Every version of the conflicting fact makes its author a recipient.
    """
    identifiers = [{fact["id"] for fact in facts or ()} for facts in latest_facts]
    return {
        notice["id"]: [
            agent for agent, quoted in enumerate(identifiers) if notice["fact_id"] in quoted
        ]
        for notice in notices
    }


class _Entry(Protocol):
    id: str
    author: str
    content: dict[str, object]


class _Request(Protocol):
    agent: int
    round_index: int


class _Population(Protocol):
    latest: list[_Entry | None]
    notices: list[Notice]
    observer: str
    rounds: int

    def emit(self, kind: str, actor: str, **data: object) -> object: ...


def _facts(population: _Population) -> LatestFacts:
    return [
        None if entry is None else cast(Sequence[Mapping[str, str]], entry.content["facts"])
        for entry in population.latest
    ]


@contextmanager
def _delivery(population: _Population, reader: int, policy: Policy) -> Iterator[None]:
    latest, notices, observer = population.latest, population.notices, population.observer
    try:
        facts = _facts(population)
        if policy == "quarantine":
            withheld = withheld_authors(quarantined_versions(notices), facts)
            population.latest = [
                None if author in withheld and author != reader else entry
                for author, entry in enumerate(latest)
            ]
            population.observer = "none"
            population.notices = []
        else:
            recipients = notice_recipients(notices, facts)
            population.notices = [
                notice for notice in notices if reader in recipients[notice["id"]]
            ]
        yield
    finally:
        population.latest, population.notices, population.observer = latest, notices, observer


def _record_delivery(population: _Population, round_index: int, policy: Policy) -> None:
    data: dict[str, object] = {
        "round": round_index,
        "delivered_round": round_index + 1 if round_index < population.rounds else None,
        "policy": policy,
    }
    facts = _facts(population)
    if policy == "quarantine":
        quarantined = quarantined_versions(population.notices)
        matches = withheld_authors(quarantined, facts)
        data["quarantined"] = quarantined
        data["withheld"] = [
            {
                "author": entry.author,
                "entry_id": entry.id,
                "matches": [list(pair) for pair in matches[author]],
            }
            for author, entry in enumerate(population.latest)
            if entry is not None and author in matches
        ]
    else:
        recipients = notice_recipients(population.notices, facts)
        data["recipients"] = [
            {
                "notice_id": notice["id"],
                "fact_id": notice["fact_id"],
                "agents": [f"planner-{agent + 1:02d}" for agent in recipients[notice["id"]]],
            }
            for notice in population.notices
        ]
    population.emit("observer_delivery", "observer", **data)


def install(workload: ModuleType, policy: Policy) -> None:
    """Wrap the pinned workload's population methods for one delivery policy.

    Args:
        workload: The imported workload module from the current checkout.
        policy: Either quarantine or private_notice.

    Raises:
        ValueError: The policy is unknown or the workload bytes differ.
        RuntimeError: A delivery filter is already installed. A population
            subsequently constructed without conflict_notice also fails.
    """
    if policy not in ("quarantine", "private_notice"):
        raise ValueError("unknown observer delivery policy: " + policy)
    if workload.__file__ is None:
        raise ValueError("workload has no source file for the sha256 guard")
    actual = hashlib.sha256(Path(workload.__file__).read_bytes()).hexdigest()
    if actual != WORKLOAD_SHA256:
        raise ValueError(f"workload sha256 mismatch: {actual}; expected {WORKLOAD_SHA256}")
    if hasattr(workload, _SAVED):
        raise RuntimeError("an observer delivery filter is already installed")
    population = workload._Population
    names = ("__post_init__", "request", "decide", "observe")
    originals = {name: getattr(population, name) for name in names}
    original_init = cast(Callable[[_Population], None], originals["__post_init__"])
    original_request = cast(Callable[[_Population, int, int], _Request], originals["request"])
    original_decide = cast(Callable[[_Population, _Request, object], None], originals["decide"])
    original_observe = cast(Callable[[_Population, int], None], originals["observe"])

    @wraps(original_init)
    def initialize(self: _Population) -> None:
        if self.observer != "conflict_notice":
            raise RuntimeError(f"{policy} requires observer='conflict_notice'")
        original_init(self)

    @wraps(original_request)
    def request(self: _Population, reader: int, round_index: int) -> _Request:
        with _delivery(self, reader, policy):
            return original_request(self, reader, round_index)

    @wraps(original_decide)
    def decide(self: _Population, request: _Request, outcome: object) -> None:
        with _delivery(self, request.agent, policy):
            original_decide(self, request, outcome)

    @wraps(original_observe)
    def observe(self: _Population, round_index: int) -> None:
        original_observe(self, round_index)
        _record_delivery(self, round_index, policy)

    population.__post_init__ = initialize
    population.request = request
    population.decide = decide
    population.observe = observe
    setattr(workload, _SAVED, originals)


@contextmanager
def installed(workload: ModuleType, policy: Policy) -> Iterator[None]:
    """Install a filter and restore all original methods even after an exception.

    Args:
        workload: The pinned imported workload module.
        policy: The delivery policy to install for this context.

    Yields:
        Control to the caller with the filter installed. Population execution
        must finish inside the context; overlapping installations are refused.
    """
    install(workload, policy)
    try:
        yield
    finally:
        originals = cast(dict[str, object], getattr(workload, _SAVED))
        for name, method in originals.items():
            setattr(workload._Population, name, method)
        delattr(workload, _SAVED)

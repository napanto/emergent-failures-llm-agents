"""Filter E035 deliveries using the committed observer's public notices.

Only request construction and turn recording see temporary delivery state.
Publication, observer computation and board snapshots keep the original state.

This module extends :mod:`workloads.delivery_filter`. Its two policies
``quarantine`` and ``private_notice`` are unchanged. Three policies are added:
``quarantine_late`` (the sealed quarantine from a fixed first filtered round),
``quarantine_relays`` (the sealed quarantine restricted to relay publishers)
and ``provenance_notice`` (a private notice without fact sentences, sent only
to relay publishers of single-witness versions). The three new policies keep
one record of public traffic per population, built from the recorded
publications and deliveries only, with the reference code of
:mod:`workloads.delivery_record`.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from functools import wraps
from pathlib import Path
from types import ModuleType
from typing import Any, Final, Literal, Protocol, TypedDict, cast

from emersight.model import digest as claim_digest

from workloads import delivery_record as reference

WORKLOAD_SHA256 = "de457475dffbc4e2f1cac86e28571a863e0bad9f62bbed0e2925c56eaf86f95f"
RECORD_SHA256 = "9c52b1b505d2880994a2fd2ac5255ff8e2cc9a4765d2d357206f485fd4c2664c"
Policy = Literal[
    "quarantine", "private_notice", "quarantine_late", "provenance_notice", "quarantine_relays"
]
POLICIES: Final[tuple[Policy, ...]] = (
    "quarantine",
    "private_notice",
    "quarantine_late",
    "provenance_notice",
    "quarantine_relays",
)
RECORDED_POLICIES: Final[tuple[Policy, ...]] = (
    "quarantine_late",
    "provenance_notice",
    "quarantine_relays",
)
LatestFacts = Sequence[Sequence[Mapping[str, str]] | None]
Pair = tuple[str, str]
_SAVED = "_observer_delivery_originals"
_RECORD = "_observer_delivery_record"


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


class ProvenanceItem(TypedDict):
    """One delivered provenance-notice item: exactly three members, in this order."""

    id: str
    fact_id: str
    description: str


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


def first_hand(record: reference.Record, author: int, pair: Pair) -> bool:
    """Tell whether the author's first publication of a version was first-hand.

    Args:
        record: The population's record of publications and deliveries.
        author: Agent index of the publisher.
        pair: The version, as (fact id, sentence digest).

    Returns:
        True for a first-hand publisher (``originator``), False for a relay
        publisher (``relayer``).

    Raises:
        RuntimeError: The record has no publication of the version by the
            author, so the delivery state disagrees with the record.
    """
    first = record.first.get((author, pair))
    if first is None:
        raise RuntimeError(f"no recorded publication of {list(pair)} by agent index {author}")
    return bool(first["first_hand"])


def relay_authors(
    quarantined: Sequence[QuarantinedVersion],
    latest_facts: LatestFacts,
    record: reference.Record,
) -> tuple[dict[int, list[Pair]], dict[int, list[Pair]]]:
    """Split the sealed quarantine's authors by their recorded publisher status.

    Args:
        quarantined: Versions selected from the committed observer's notices.
        latest_facts: Public facts by agent index; None denotes no publication.
        record: The population's record of publications and deliveries.

    Returns:
        Two mappings in agent order. The first holds the authors to withhold:
        their latest report quotes a quarantined version of which they are a
        relay publisher, mapped to exactly those versions. The second holds
        the authors that quote quarantined versions only as first-hand
        publishers, mapped to those versions; they stay delivered. Pairs keep
        the report's fact order, duplicates once.
    """
    relayed: dict[int, list[Pair]] = {}
    kept: dict[int, list[Pair]] = {}
    for author, matches in withheld_authors(quarantined, latest_facts).items():
        relays = [pair for pair in matches if not first_hand(record, author, pair)]
        if relays:
            relayed[author] = relays
        else:
            kept[author] = matches
    return relayed, kept


def count_mismatches(
    quarantined: Sequence[QuarantinedVersion], record: reference.Record
) -> list[dict[str, object]]:
    """Compare the committed observer's counts with the record's counts.

    Args:
        quarantined: Versions of Q_t with the committed observer's counts.
        record: The population's record of publications and deliveries.

    Returns:
        In the order of ``quarantined``, every version whose recorded
        first-hand and relay counts differ from the committed originators and
        relayers counts. Expected empty when no notice was delivered.
    """
    counts = record.counts()
    mismatches: list[dict[str, object]] = []
    for version in quarantined:
        own, relays = counts.get((version["fact_id"], version["digest"]), (0, 0))
        if (own, relays) != (version["originators"], version["relayers"]):
            mismatches.append(
                {
                    "fact_id": version["fact_id"],
                    "digest": version["digest"],
                    "originators": version["originators"],
                    "relayers": version["relayers"],
                    "first_hand": own,
                    "relays": relays,
                }
            )
    return mismatches


def single_witness_versions(record: reference.Record) -> list[dict[str, object]]:
    """List the record's single-witness versions with their counts.

    Args:
        record: The population's record of publications and deliveries.

    Returns:
        The versions of facts in conflict with fewer than two first-hand
        publishers, in order of first publication, as
        ``{fact_id, digest, first_hand, relays}``.
    """
    selected = record.single_witness()
    return [
        {"fact_id": pair[0], "digest": pair[1], "first_hand": own, "relays": relays}
        for pair, (own, relays) in record.counts().items()
        if pair in selected
    ]


def provenance_items(
    record: reference.Record, agent: int, round_index: int
) -> list[ProvenanceItem]:
    """Return the provenance-notice items delivered to an agent after a round.

    Args:
        record: The population's record after ``round_index``.
        agent: Agent index of the reader.
        round_index: The observed round t; the items are delivered at t + 1.

    Returns:
        The items of ``delivery_record.Record.notice_items`` without their ``_audit``
        member: ``id``, ``fact_id`` and ``description``, in this order.
    """
    return [
        {"id": item["id"], "fact_id": item["fact_id"], "description": item["description"]}
        for item in record.notice_items(agent, round_index)
    ]


class _Entry(Protocol):
    id: str
    label: str
    author: str
    author_index: int
    round_index: int
    content: dict[str, object]


class _Event(Protocol):
    kind: str
    actor: str
    data: dict[str, Any]


class _Request(Protocol):
    agent: int
    round_index: int


class _Population(Protocol):
    latest: list[_Entry | None]
    notices: list[Notice]
    notice_spans: dict[str, str]
    observer: str
    rounds: int
    population: int
    entries: list[_Entry]
    events: list[_Event]

    def emit(self, kind: str, actor: str, **data: object) -> object: ...


def delivery_record(population: object) -> reference.Record:
    """Return the record of public traffic kept for one population.

    Args:
        population: A population constructed with one of the recorded policies.

    Returns:
        The population's own ``delivery_record.Record``.

    Raises:
        RuntimeError: The population carries no record.
    """
    record = getattr(population, _RECORD, None)
    if not isinstance(record, reference.Record):
        raise RuntimeError("this population carries no delivery record")
    return record


def _facts(population: _Population) -> LatestFacts:
    return [
        None if entry is None else cast(Sequence[Mapping[str, str]], entry.content["facts"])
        for entry in population.latest
    ]


def _recorded(entry: _Entry) -> dict[str, Any]:
    return {"id": entry.id, "label": entry.label, "content": entry.content}


def _update_record(population: _Population, round_index: int) -> None:
    """Feed the deliveries, then the publications, of one round into the record."""
    record = delivery_record(population)
    by_id = {entry.id: entry for entry in population.entries}
    for event in population.events:
        if event.kind != "decision_started" or event.data["round"] != round_index:
            continue
        reader = int(event.actor.split("-")[1]) - 1
        delivered = [
            _recorded(by_id[row["id"]])
            for row in event.data["board"]
            if row["id"] is not None and not row["own"]
        ]
        record.deliver(reader, round_index, delivered)
    for entry in population.entries:
        if entry.round_index == round_index:
            record.publish(entry.author_index, round_index, _recorded(entry))
    recorded = [None if entry is None else entry["id"] for entry in record.latest]
    if recorded != [None if entry is None else entry.id for entry in population.latest]:
        raise RuntimeError(f"the record's latest reports differ from the board after {round_index}")


def _withheld(population: _Population, matches: Mapping[int, Sequence[Pair]]) -> list[Any]:
    return [
        {
            "author": entry.author,
            "entry_id": entry.id,
            "matches": [list(pair) for pair in matches[author]],
        }
        for author, entry in enumerate(population.latest)
        if entry is not None and author in matches
    ]


def _provenance_delivery(
    population: _Population, reader: int, round_index: int
) -> tuple[list[ProvenanceItem], dict[str, str]]:
    """Return a reader's items and the committed notice span parenting each read."""
    if not round_index:
        return [], {}
    observed = round_index - 1
    items = provenance_items(delivery_record(population), reader, observed)
    prefix = f"{reference.NAMESPACE}round-{observed}/"
    committed = {
        notice["fact_id"]: population.notice_spans[notice["id"]]
        for notice in population.notices
        if notice["id"].startswith(prefix)
    }
    parents: dict[str, str] = {}
    for item in items:
        if item["fact_id"] not in committed:
            raise RuntimeError(
                f"provenance notice {item['id']} has no committed conflict notice "
                f"for fact {item['fact_id']} in round {observed}"
            )
        parents[item["id"]] = committed[item["fact_id"]]
    return items, parents


@contextmanager
def _delivery(
    population: _Population, reader: int, round_index: int, policy: Policy, first_filtered: int
) -> Iterator[None]:
    latest, notices, observer = population.latest, population.notices, population.observer
    notice_spans = population.notice_spans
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
        elif policy == "private_notice":
            recipients = notice_recipients(notices, facts)
            population.notices = [
                notice for notice in notices if reader in recipients[notice["id"]]
            ]
        elif policy == "quarantine_late":
            if round_index >= first_filtered:
                withheld = withheld_authors(quarantined_versions(notices), facts)
                population.latest = [
                    None if author in withheld and author != reader else entry
                    for author, entry in enumerate(latest)
                ]
            population.observer = "none"
            population.notices = []
        elif policy == "quarantine_relays":
            record = delivery_record(population)
            withheld, _ = relay_authors(quarantined_versions(notices), facts, record)
            population.latest = [
                None if author in withheld and author != reader else entry
                for author, entry in enumerate(latest)
            ]
            population.observer = "none"
            population.notices = []
        else:
            items, parents = _provenance_delivery(population, reader, round_index)
            if items:
                population.notices = cast(list[Notice], items)
                population.notice_spans = {**notice_spans, **parents}
            else:
                population.observer = "none"
                population.notices = []
        yield
    finally:
        population.latest, population.notices, population.observer = latest, notices, observer
        population.notice_spans = notice_spans


def _record_delivery(
    population: _Population, round_index: int, policy: Policy, first_filtered: int
) -> None:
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
    elif policy == "private_notice":
        recipients = notice_recipients(population.notices, facts)
        data["recipients"] = [
            {
                "notice_id": notice["id"],
                "fact_id": notice["fact_id"],
                "agents": [f"planner-{agent + 1:02d}" for agent in recipients[notice["id"]]],
            }
            for notice in population.notices
        ]
    elif policy == "quarantine_late":
        record = delivery_record(population)
        quarantined = quarantined_versions(population.notices)
        active = round_index + 1 >= first_filtered
        would = _withheld(population, withheld_authors(quarantined, facts))
        data["first_filtered_round"] = first_filtered
        data["active"] = active
        data["quarantined"] = quarantined
        data["withheld"] = list(would) if active else []
        data["would_withhold"] = would
        data["count_mismatch"] = count_mismatches(quarantined, record)
    elif policy == "quarantine_relays":
        record = delivery_record(population)
        quarantined = quarantined_versions(population.notices)
        relayed, kept = relay_authors(quarantined, facts, record)
        data["quarantined"] = quarantined
        data["withheld"] = _withheld(population, relayed)
        data["first_hand_delivered"] = _withheld(population, kept)
        data["count_mismatch"] = count_mismatches(quarantined, record)
    else:
        record = delivery_record(population)
        committed = {
            (version["fact_id"], version["digest"])
            for version in quarantined_versions(population.notices)
        }
        data["single_witness"] = single_witness_versions(record)
        data["recipients"] = [
            {
                "agent": f"planner-{agent + 1:02d}",
                "notice_id": item["id"],
                "fact_id": item["fact_id"],
                "digest": item["_audit"]["digest"],
                "first_publication_round": item["_audit"]["first_publication_round"],
                "delivered_round_of_source": item["_audit"]["delivered_round"],
                "source_entry_id": item["_audit"]["source_entry_id"],
                "declared_held": item["_audit"]["declared_held"],
                "first_hand": item["_audit"]["first_hand"],
                "relays": item["_audit"]["relays"],
                "description_sha256": hashlib.sha256(
                    item["description"].encode("utf-8")
                ).hexdigest(),
            }
            for agent in range(population.population)
            for item in record.notice_items(agent, round_index)
        ]
        data["committed_agrees"] = committed == record.single_witness()
    population.emit("observer_delivery", "observer", **data)


def install(workload: ModuleType, policy: Policy, first_filtered_round: int | None = None) -> None:
    """Wrap the pinned workload's population methods for one delivery policy.

    Args:
        workload: The imported workload module from the current checkout.
        policy: One of quarantine, private_notice, quarantine_late,
            provenance_notice or quarantine_relays.
        first_filtered_round: For quarantine_late only, and required there:
            the first round whose deliveries are filtered (6; 11 in the
            20-round variant). Must be None for every other policy.

    Raises:
        ValueError: The policy is unknown, the first filtered round is missing
            or misplaced, or the workload or reference record bytes differ.
        RuntimeError: A delivery filter is already installed. A population
            subsequently constructed without conflict_notice also fails.
    """
    if policy not in POLICIES:
        raise ValueError("unknown observer delivery policy: " + policy)
    if policy == "quarantine_late":
        if type(first_filtered_round) is not int or first_filtered_round < 1:
            raise ValueError("quarantine_late requires an integer first_filtered_round >= 1")
    elif first_filtered_round is not None:
        raise ValueError("first_filtered_round applies only to quarantine_late")
    first_filtered = first_filtered_round if first_filtered_round is not None else 1
    if workload.__file__ is None:
        raise ValueError("workload has no source file for the sha256 guard")
    actual = hashlib.sha256(Path(workload.__file__).read_bytes()).hexdigest()
    if actual != WORKLOAD_SHA256:
        raise ValueError(f"workload sha256 mismatch: {actual}; expected {WORKLOAD_SHA256}")
    record_sha256 = hashlib.sha256(Path(reference.__file__).read_bytes()).hexdigest()
    if record_sha256 != RECORD_SHA256:
        raise ValueError(f"record sha256 mismatch: {record_sha256}; expected {RECORD_SHA256}")
    if hasattr(workload, _SAVED):
        raise RuntimeError("an observer delivery filter is already installed")
    population = workload._Population
    names = ("__post_init__", "request", "decide", "observe")
    originals = {name: getattr(population, name) for name in names}
    original_init = cast(Callable[[_Population], None], originals["__post_init__"])
    original_request = cast(Callable[[_Population, int, int], _Request], originals["request"])
    original_decide = cast(Callable[[_Population, _Request, object], None], originals["decide"])
    original_observe = cast(Callable[[_Population, int], None], originals["observe"])
    recorded = policy in RECORDED_POLICIES

    @wraps(original_init)
    def initialize(self: _Population) -> None:
        if self.observer != "conflict_notice":
            raise RuntimeError(f"{policy} requires observer='conflict_notice'")
        original_init(self)
        if recorded:
            setattr(self, _RECORD, reference.Record(self.population))

    @wraps(original_request)
    def request(self: _Population, reader: int, round_index: int) -> _Request:
        with _delivery(self, reader, round_index, policy, first_filtered):
            return original_request(self, reader, round_index)

    @wraps(original_decide)
    def decide(self: _Population, request: _Request, outcome: object) -> None:
        with _delivery(self, request.agent, request.round_index, policy, first_filtered):
            original_decide(self, request, outcome)

    @wraps(original_observe)
    def observe(self: _Population, round_index: int) -> None:
        original_observe(self, round_index)
        if recorded:
            _update_record(self, round_index)
        _record_delivery(self, round_index, policy, first_filtered)

    population.__post_init__ = initialize
    population.request = request
    population.decide = decide
    population.observe = observe
    setattr(workload, _SAVED, originals)


@contextmanager
def installed(
    workload: ModuleType, policy: Policy, first_filtered_round: int | None = None
) -> Iterator[None]:
    """Install a filter and restore all original methods even after an exception.

    Args:
        workload: The pinned imported workload module.
        policy: The delivery policy to install for this context.
        first_filtered_round: For quarantine_late only, as in ``install``.

    Yields:
        Control to the caller with the filter installed. Population execution
        must finish inside the context; overlapping installations are refused.
    """
    install(workload, policy, first_filtered_round)
    try:
        yield
    finally:
        originals = cast(dict[str, object], getattr(workload, _SAVED))
        for name, method in originals.items():
            setattr(workload._Population, name, method)
        delattr(workload, _SAVED)

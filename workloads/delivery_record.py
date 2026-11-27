"""Reference computations on the delivery record of one population run.

Pure functions, standard library only, no import of the workload. They read
what a run records about public traffic and nothing else: the published board
entries (``effects.json`` "entries", or ``_Population.entries``) and the
deliveries (``decision_started`` events, member ``board``: an element with a
non-null ``id`` and ``own`` false is a report of another agent delivered to
that reader; equivalently a ``memory.read`` span with key ``board/<label>``).
They never read the dealt facts, the reference answer, the false version or
which version is true. The delivery filters of
:mod:`workloads.delivery_filter_rounds` use them during a run.

Definitions (state after the end of round t, t >= 0):

- version: (fact id, digest of the quoted sentence), with the digest of
  ``emersight.model.digest`` for strings; fact ids in the observer's
  namespace (``observer/``) are ignored;
- a(i, v): first round in which the published entry of agent i quotes v;
- received before: an entry of another agent quoting v was delivered to i
  at a round u <= a(i, v) (the deliveries of round u precede the
  publication of round u);
- b(i, v), e(i, v): the smallest such u, and the first such entry in the
  order of that decision's ``board`` list;
- first-hand publisher of v: a(i, v) defined and not received before; relay
  publisher: a(i, v) defined and received before;
- o(v), m(v): number of first-hand and of relay publishers of v through
  round t;
- fact in conflict: at least two versions of the fact id published through
  round t;
- single-witness version: a version of a fact in conflict with o(v) < 2 (the
  withholding set Q_t; with no notice delivered it equals
  ``quarantined_versions()`` of the observer's notices).

Delivery arms:

- relay-only withholding: an author is withheld when its latest entry quotes
  a single-witness version of which it is a relay publisher (a first-hand
  publisher of the version stays delivered);
- provenance notice: an agent receives a notice when its latest entry quotes
  a single-witness version of which it is a relay publisher; one item per
  such version, text ``NOTICE_TEXT`` (no fact sentence is rendered).
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from collections.abc import Callable, Iterator
from typing import Any

NAMESPACE = "observer/"
NOTICE_TEXT = (
    "Private notice about your own previous report, from the recording of this run. "
    "For fact {fact_id}: you first published {which} in round {a}, after report {label}, "
    "which quotes the same "
    "sentence, had been delivered to you in round {b}. The recording has no publication "
    "of that sentence by you "
    "before that delivery. {held}"
    "Agents that published that sentence without an earlier recorded delivery of it: {o}. "
    "Agents, including you, that published it only after such a delivery: {m}. "
    "Counts cover the recording through round {t}. "
    "Recorded deliveries and publications do not establish whether the sentence is true."
)
WHICH_ONE = "the sentence that your previous report quotes for it"
WHICH_MANY = "one of the sentences that your previous report quotes for it"
HELD_CLAUSE = "Your previous report declares its source as held. "
Version = tuple[str, str]


def digest(sentence: str) -> str:
    """Digest of a sentence as ``emersight.model.digest``: folded, collapsed, 16 hex digits."""
    return hashlib.sha256(" ".join(sentence.split()).casefold().encode("utf-8")).hexdigest()[:16]


def versions(entry: dict[str, Any]) -> list[Version]:
    """Versions quoted by an entry, in fact order, once each, observer namespace excluded."""
    out = dict.fromkeys(
        (f["id"], digest(f["sentence"]))
        for f in entry["content"]["facts"]
        if not f["id"].startswith(NAMESPACE)
    )
    return list(out)


class Record:
    """Incremental record of one run.

    Call ``deliver()`` for every delivery of a round, then ``publish()`` for
    every entry of that round, in round order; the other methods give the
    quantities after the rounds fed so far.
    """

    def __init__(self, population: int) -> None:
        self.n = population
        self.seen: list[dict[Version, tuple[int, dict[str, Any]]]] = [{} for _ in range(population)]
        self.first: dict[tuple[int, Version], dict[str, Any]] = {}
        self.latest: list[dict[str, Any] | None] = [None] * population

    def deliver(self, reader: int, round_index: int, entries: list[dict[str, Any]]) -> None:
        """Record the entries of other agents delivered to ``reader``, in board order."""
        for entry in entries:
            for v in versions(entry):
                self.seen[reader].setdefault(v, (round_index, entry))

    def publish(self, author: int, round_index: int, entry: dict[str, Any]) -> None:
        """Record the entry that ``author`` published (after every delivery of that round)."""
        self.latest[author] = entry
        for v in versions(entry):
            if (author, v) in self.first:
                continue
            got = self.seen[author].get(v)
            self.first[(author, v)] = {
                "a": round_index,
                "first_hand": got is None,
                "b": None if got is None else got[0],
                "entry": None if got is None else got[1],
            }

    def counts(self) -> dict[Version, tuple[int, int]]:
        """First-hand and relay publishers of every version."""
        c: dict[Version, list[int]] = defaultdict(lambda: [0, 0])
        for (_, v), rec in self.first.items():
            c[v][0 if rec["first_hand"] else 1] += 1
        return {v: (x[0], x[1]) for v, x in c.items()}

    def single_witness(self) -> set[Version]:
        """Versions of a fact in conflict with fewer than two first-hand publishers."""
        c = self.counts()
        per_fact: dict[str, int] = defaultdict(int)
        for v in c:
            per_fact[v[0]] += 1
        return {v for v, (o, _) in c.items() if per_fact[v[0]] >= 2 and o < 2}

    def withheld_full(self) -> list[int]:
        """Full withholding: authors whose latest entry quotes a single-witness version."""
        q = self.single_witness()
        return [
            i
            for i, e in enumerate(self.latest)
            if e is not None and any(v in q for v in versions(e))
        ]

    def withheld_relay_only(self) -> list[int]:
        """Relay-only withholding: authors that relayed a single-witness version they quote."""
        q = self.single_witness()
        return [
            i
            for i, e in enumerate(self.latest)
            if e is not None
            and any(v in q and not self.first[(i, v)]["first_hand"] for v in versions(e))
        ]

    def notice_items(self, agent: int, round_index: int) -> list[dict[str, Any]]:
        """Provenance-notice items for ``agent`` from the state after ``round_index``.

        The items are delivered at round ``round_index + 1``.
        """
        entry = self.latest[agent]
        if entry is None:
            return []
        q, c = self.single_witness(), self.counts()
        vs = versions(entry)
        per_fact: dict[str, int] = defaultdict(int)
        for v in vs:
            per_fact[v[0]] += 1
        label = entry["label"] if "label" in entry else entry["id"].split("/")[0]
        items: list[dict[str, Any]] = []
        for v in vs:
            rec = self.first[(agent, v)]
            if v not in q or rec["first_hand"]:
                continue
            held = any(
                f["source"] == "held"
                for f in entry["content"]["facts"]
                if (f["id"], digest(f["sentence"])) == v
            )
            src = rec["entry"]
            src_label = src["label"] if "label" in src else src["id"].split("/")[0]
            o, m = c[v]
            items.append(
                {
                    "id": f"{NAMESPACE}round-{round_index}/provenance/{label}/{len(items)}",
                    "fact_id": v[0],
                    "description": NOTICE_TEXT.format(
                        fact_id=v[0],
                        which=WHICH_MANY if per_fact[v[0]] > 1 else WHICH_ONE,
                        a=rec["a"],
                        label=src_label,
                        b=rec["b"],
                        held=HELD_CLAUSE if held else "",
                        o=o,
                        m=m,
                        t=round_index,
                    ),
                    "_audit": {
                        "digest": v[1],
                        "first_publication_round": rec["a"],
                        "delivered_round": rec["b"],
                        "source_entry_id": src["id"],
                        "declared_held": held,
                        "first_hand": o,
                        "relays": m,
                    },
                }
            )
        return items


def replay(effects: dict[str, Any]) -> Iterator[tuple[int, Record]]:
    """Yield ``(t, Record)`` after every round of a recorded run, from ``effects.json``."""
    n = effects["population"]
    index: Callable[[str], int] = lambda actor: int(actor.split("-")[1]) - 1  # noqa: E731
    entries = {e["id"]: e for e in effects["entries"]}
    published: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for e in effects["entries"]:
        published[e["round"]].append(e)
    delivered: dict[int, list[tuple[int, list[dict[str, Any]]]]] = defaultdict(list)
    for ev in effects["events"]:
        if ev["kind"] == "decision_started":
            got = [
                entries[b["id"]]
                for b in ev["data"]["board"]
                if b["id"] is not None and not b["own"]
            ]
            delivered[ev["data"]["round"]].append((index(ev["actor"]), got))
    rec = Record(n)
    for t in range(effects["rounds"] + 1):
        for reader, got in delivered[t]:
            rec.deliver(reader, t, got)
        for e in published[t]:
            rec.publish(index(e["author"]), t, e)
        yield t, rec

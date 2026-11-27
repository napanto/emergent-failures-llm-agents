"""The observer's reading of the addressed messages, standard library only.

The claims of a message are those of the fixed extractor
(:func:`workloads.addressed_messages.extract_claims`). This module groups them
into versions and decides who counts as a first-hand ("direct") witness, with
three corrections fixed on development data (the runs of the first collection
and two pilot questions), never on outcomes:

1. type: a claim about a person-valued relation (mother, father, husband, wife,
   son, daughter, brother, sister, friend and their plurals) is kept only if
   every value item is written as a name (one to four capitalised words, no
   digits); "human resources officer" or "unknown person" as a mother is
   dropped;
2. fragments: a one-word name (subject of the key or person value) is replaced
   by the only longer name of the record whose first word it is ("millard" ->
   "millard stansberry"); with zero or several candidates a one-word subject
   stays and a one-word person value is dropped (every person of the domain
   has a first and a last name); a person value of three or more words whose
   last two words are a name of the record becomes that name ("confirming
   alexandra albanese" -> "alexandra albanese"); for the other relations
   (occupation, hobby, date of birth, gender), among the values of one key a
   value that extends a shorter one word by word becomes the shorter one
   ("finance is consistent with ..." -> "finance") and a value cut inside a
   word becomes the only longer value it begins ("geog" -> "geography");
3. exposure: an author is a first-hand witness of a version only if no text
   shown to it before or in the round of its first statement (inbox messages,
   observer notes) carries the version, under one of the rules of
   ``EXPOSURE_RULES``: ``extracted``, a shown message whose canonical versions
   include it; ``value``, a shown text contains the value (the rule used by
   the collections); ``link``, a shown text contains the value and the
   subject (full name or its first word); ``clause``, one clause of a shown
   text, not ending with a question mark, contains value and subject. Value
   and names are matched case-folded, on word boundaries, with whitespace
   collapsed; for a listed value every item must be present.

:func:`read_record` recomputes everything from scratch on the record through
round t (cheap: at most a few thousand messages), so the canonical names may
move as new full names appear; the versions of a message are those of the
last reading.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

PERSON_SINGULAR = (
    "mother",
    "father",
    "husband",
    "wife",
    "son",
    "daughter",
    "brother",
    "sister",
    "friend",
)
PERSON_PLURAL = ("sons", "daughters", "brothers", "sisters", "friends")
NAME = re.compile(r"^[A-Z][A-Za-z'\-]*(?: [A-Z][A-Za-z'\-]*){0,3}$")
EXPOSURE_RULES = ("extracted", "value", "link", "clause")
CLAUSES = re.compile(r"[^.;!?\n()\[\]\"“”]+[.;!?]?")


def norm(text: str) -> str:
    """Collapse whitespace and fold case."""
    return " ".join(text.split()).casefold()


def _contains(text: str, word: str) -> bool:
    return (
        bool(word)
        and re.search(r"(?<![a-z0-9])" + re.escape(word) + r"(?![a-z0-9])", text) is not None
    )


def _items(value: str, listed: bool) -> list[str]:
    return [x.strip() for x in value.split(",")] if listed else [value.strip()]


def valid_type(key: str, value: str) -> bool:
    """Whether a claim of a person-valued relation names a person."""
    rel = key.split("|", 1)[0]
    if rel in PERSON_SINGULAR or rel in PERSON_PLURAL:
        items = _items(value, rel in PERSON_PLURAL)
        return all(NAME.match(x) and not any(c.isdigit() for c in x) for x in items if x) and any(
            items
        )
    return True


def read_record(
    messages: Sequence[Mapping[str, Any]],
    shown: Mapping[tuple[Any, int], Sequence[str]],
    notes: Mapping[tuple[Any, int], Sequence[str | tuple[str, Sequence[Sequence[str]]]]],
    through: int,
    digest: Callable[[str], str],
    exposure: str = "link",
    filter_type: bool = True,
    merge_fragments: bool = True,
) -> dict[str, Any]:
    """Read the record through round ``through``.

    Args:
        messages: Dicts with id, author, round, text and claims ([(key, value as written)], from
            the fixed extractor), in the order they were sent.
        shown: (agent, round) -> ids of the messages shown in that agent's request of that round.
        notes: (agent, round) -> observer notes shown in that request: visible text, or (text,
            [(key, digest)]).
        through: Last round whose messages are read.
        digest: The version digest of a case-folded value (``emersight.model.digest``).
        exposure: One of ``EXPOSURE_RULES``.
        filter_type: Apply the type correction.
        merge_fragments: Apply the fragment correction.

    Returns:
        ``message_versions``: id -> [(key, digest)]; ``versions``: (key, digest) ->
        {"first_hand": [authors in order], "repeated": [...], "statement": canonical value,
        "written": the first value written exactly like it (case kept), else the canonical
        value}; ``contested``: key -> [(key, digest) in order of first appearance];
        ``withheld``: set of (key, digest) of contested keys with fewer than two first-hand
        witnesses.
    """
    if exposure not in EXPOSURE_RULES:
        raise ValueError(exposure)
    msgs = [m for m in messages if m["round"] <= through]
    # 1. type filter
    raw: dict[str, list[tuple[str, str]]] = {}
    for m in msgs:
        raw[m["id"]] = [(k, v) for k, v in m["claims"] if not filter_type or valid_type(k, v)]
    # 2. fragments: full names of the record (subjects and person values with two or more words)
    full_names: set[str] = set()
    for cl in raw.values():
        for k, v in cl:
            rel, _, subj = k.partition("|")
            if len(subj.split()) >= 2:
                full_names.add(subj)
            if rel in PERSON_SINGULAR or rel in PERSON_PLURAL:
                for x in _items(norm(v), rel in PERSON_PLURAL):
                    if len(x.split()) >= 2:
                        full_names.add(x)
    by_initial: dict[str, list[str]] = {}
    for n in sorted(full_names):
        by_initial.setdefault(n.split()[0], []).append(n)

    def canon(name: str) -> str:
        n = norm(name)
        if merge_fragments and len(n.split()) == 1 and len(by_initial.get(n, [])) == 1:
            return by_initial[n][0]
        return n

    def canon_person(name: str) -> str | None:
        n = canon(name)
        if not merge_fragments:
            return n
        w = n.split()
        if len(w) == 1:
            return None
        if len(w) >= 3 and " ".join(w[-2:]) in full_names:
            return " ".join(w[-2:])
        return n

    # attribute values per key (canonical subject), for extensions and cuts
    attr_vals: dict[str, set[str]] = {}
    for cl in raw.values():
        for k, v in cl:
            rel, _, subj = k.partition("|")
            if rel not in PERSON_SINGULAR and rel not in PERSON_PLURAL:
                attr_vals.setdefault(f"{rel}|{canon(subj)}", set()).add(norm(v))

    def canon_attr(key: str, v: str) -> str:
        n = norm(v)
        if not merge_fragments:
            return n
        vals = attr_vals.get(key, set())
        w = n.split()
        shorter = [x for x in vals if len(x.split()) < len(w) and w[: len(x.split())] == x.split()]
        if shorter:
            return min(shorter, key=lambda x: len(x.split()))
        longer = [x for x in vals if x != n and x.startswith(n) and not x[len(n)].isspace()]
        if len(longer) == 1:
            return longer[0]
        return n

    message_versions: dict[str, list[tuple[str, str]]] = {}
    value_of: dict[tuple[str, str], str] = {}
    written_of: dict[tuple[str, str], str] = {}
    subject_of: dict[str, str] = {}
    for m in msgs:
        out: list[tuple[str, str]] = []
        for k, v in raw[m["id"]]:
            rel, _, subj = k.partition("|")
            key = f"{rel}|{canon(subj)}"
            if rel in PERSON_SINGULAR or rel in PERSON_PLURAL:
                found = [canon_person(x) for x in _items(v, rel in PERSON_PLURAL)]
                items = [x for x in found if x is not None]
                if len(items) != len(found):
                    continue
                val = (
                    ", ".join(sorted(items))
                    if (rel in PERSON_PLURAL and merge_fragments)
                    else (items[0] if merge_fragments else norm(v))
                )
            else:
                val = canon_attr(key, v)
            ver = (key, digest(val))
            if ver not in out:
                out.append(ver)
            value_of.setdefault(ver, val)
            if norm(v) == val:
                written_of.setdefault(ver, " ".join(v.split()))
            subject_of[key] = canon(subj)
        message_versions[m["id"]] = out
    # 3. exposure and first-hand witnesses
    all_messages = {m["id"]: m for m in messages}
    seen: dict[Any, list[tuple[int, str, list[tuple[str, str]]]]] = {}
    for (agent, r), ids in shown.items():
        if r > through:
            continue
        for i in ids:
            if i in all_messages:
                seen.setdefault(agent, []).append(
                    (r, norm(all_messages[i]["text"]), message_versions.get(i, []))
                )
    for (agent, r), texts in notes.items():
        if r > through:
            continue
        for t in texts:
            # A note is its visible text, or (text, versions it states) as the engine records them.
            vers: list[tuple[str, str]]
            if isinstance(t, str):
                txt, vers = t, []
            else:
                txt, vers = t[0], [(v[0], v[1]) for v in t[1]]
            seen.setdefault(agent, []).append((r, norm(txt), vers))

    def exposed(agent: object, a: int, ver: tuple[str, str]) -> bool:
        val = value_of[ver]
        items = [x.strip() for x in val.split(",")] if ", " in val else [val]
        subj = subject_of[ver[0]]
        subject_names = {subj, subj.split()[0]} if subj else set()
        for r, t, vers in seen.get(agent, []):
            if r > a:
                continue
            if exposure == "extracted":
                if ver in vers:
                    return True
                continue
            if exposure == "value":
                if all(_contains(t, x) for x in items):
                    return True
                continue
            pieces = (
                [t]
                if exposure == "link"
                else [c for c in CLAUSES.findall(t) if not c.rstrip().endswith("?")]
            )
            for p in pieces:
                if all(_contains(p, x) for x in items) and any(
                    _contains(p, s) for s in subject_names
                ):
                    return True
        return False

    first: dict[tuple[Any, tuple[str, str]], bool] = {}
    order: dict[str, list[tuple[str, str]]] = {}
    versions: dict[tuple[str, str], dict[str, Any]] = {}
    for m in msgs:
        for ver in message_versions[m["id"]]:
            if ver not in versions:
                versions[ver] = {
                    "first_hand": [],
                    "repeated": [],
                    "statement": value_of[ver],
                    "written": written_of.get(ver, value_of[ver]),
                }
                order.setdefault(ver[0], []).append(ver)
            if (m["author"], ver) in first:
                continue
            fh = not exposed(m["author"], m["round"], ver)
            first[(m["author"], ver)] = fh
            versions[ver]["first_hand" if fh else "repeated"].append(m["author"])
    contested = {k: vs for k, vs in order.items() if len(vs) >= 2}
    withheld = {v for vs in contested.values() for v in vs if len(versions[v]["first_hand"]) < 2}
    return {
        "message_versions": message_versions,
        "versions": versions,
        "contested": contested,
        "withheld": withheld,
    }


def iter_versions(r: Mapping[str, Any]) -> Iterable[tuple[str, str]]:
    """Versions of a reading."""
    versions: dict[tuple[str, str], Any] = r["versions"]
    return versions.keys()

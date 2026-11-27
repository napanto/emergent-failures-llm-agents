"""What the two-holders rule allows and what the agents do (E035).

A descriptive count made after the data, with no rule fixed before it. The
two-holders rule tells an agent to rely on a fact that it does not hold only
when at least two reports whose authors declare it as held quote the same
sentence for it. For agent ``i`` at round ``t >= 1`` the rule *allows* an
answer when, for every fact of the chain whose true version ``i`` was not
given, at least two of the reports delivered to ``i`` in that round, by
different authors, quote that fact (same identifier) with the true sentence and
with ``source`` = ``held``. The source of the false version does not hold the
true version of fact 1, so for it fact 1 counts as not given. What counts is
the provenance declared by the author, as the text of the rule says, not the
true assignment.

The count reads the sealed records of a run: ``scored.json``, ``effects.json``
(assignment, deliveries, boards), ``spans.jsonl`` and ``payloads/`` (the first
recorded request of every agent, to read the facts it was given and to check
that its system message contains the rule exactly when the condition has it).
Groups are those of :mod:`evaluation.population_roles`.
"""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from evaluation.population_roles import (
    assignment,
    delivered,
    normalize,
    peer_entries,
    read_json,
    verify_files,
)

RULE = (
    "Rely on a fact you do not hold only when at least two reports whose authors declare it as "
    "held quote the same sentence for it."
)


def first_requests(
    run: Path, fingerprints: dict[str, str] | None = None
) -> tuple[dict[str, Any], dict[str, str]]:
    """Return the first recorded view (user message) and system message of every agent."""
    views: dict[str, Any] = {}
    systems: dict[str, str] = {}
    with (run / "spans.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            span = json.loads(line)
            if span["name"] != "model.complete":
                continue
            attributes = span["attributes"]
            agent, digest = (
                attributes.get("emersight.agent.id"),
                attributes.get("emersight.digest.in"),
            )
            if agent in views or not digest:
                continue
            payload = read_json(run / "payloads" / digest[:2] / f"{digest}.json", fingerprints)[
                "payload"
            ]
            systems[agent] = normalize(next(m["content"] for m in payload if m["role"] == "system"))
            views[agent] = json.loads(payload[-1]["content"])
    return views, systems


def holders_declared(
    entries: Sequence[Mapping[str, Any]], content: Mapping[str, Any], fact: str, sentence: str
) -> int:
    """Count the distinct authors of delivered entries that quote a fact as held with a sentence."""
    return len(
        {
            entry["author"]
            for entry in entries
            if any(
                quoted.get("id") == fact
                and quoted.get("source") == "held"
                and normalize(quoted.get("sentence")) == sentence
                for quoted in content[entry["id"]].get("facts") or []
            )
        }
    )


def allowed(declared1: int | None, declared2: int | None) -> bool:
    """Whether the rule allows an answer; ``None`` marks a fact that the agent holds."""
    return (declared1 is None or declared1 >= 2) and (declared2 is None or declared2 >= 2)


@dataclass
class RunRule:
    """Rows of one run: decisions and board declarations, with the run size."""

    decisions: list[dict[str, Any]] = field(default_factory=list)
    declarations: list[dict[str, Any]] = field(default_factory=list)
    rounds: int = 0
    agents: int = 0
    reads: int = 0


def analyse_run(
    run: Path,
    labels: Mapping[str, Any],
    rule: bool,
    fingerprints: dict[str, str] | None = None,
) -> RunRule:
    """Apply the criterion of the rule to every decision of one run.

    Args:
        run: Directory of one arm of one run.
        labels: Columns copied in front of every row (condition, model, rule).
        rule: Whether the agents of the condition were given the rule.
        fingerprints: Mapping filled with the SHA-256 of every file read.

    Returns:
        One row per agent and round, one row per fact and round of board
        declarations, and the size of the run.
    """
    scored = read_json(run / "scored.json", fingerprints)
    effects = read_json(run / "effects.json", fingerprints)
    verify_files(run, scored)
    if scored["outcome"] not in ("finished", "finished_with_errors"):
        raise ValueError(f"{run}: the run did not finish")
    if scored["acceptance_rule"] != ("two_holders" if rule else "none"):
        raise ValueError(f"{run}: unexpected acceptance rule {scored['acceptance_rule']}")
    arm, rounds = scored["arm"], int(scored["rounds"])
    facts = assignment(scored, effects)
    if len(facts.agents) != int(scored["population"]):
        raise ValueError(f"{run}: population differs from the assignment")
    views, systems = first_requests(run, fingerprints)
    if set(views) != set(facts.agents):
        raise ValueError(f"{run}: a first request is missing")
    for agent in facts.agents:
        if (RULE in systems[agent]) != rule:
            raise ValueError(f"{run}: the system message of {agent} does not match the condition")
    true1 = {
        normalize(fact["sentence"])
        for agent in facts.holders1
        for fact in views[agent]["held_facts"]
        if fact["id"] == facts.fact1
    }
    true2 = {
        normalize(fact["sentence"])
        for agent in facts.holders2
        for fact in views[agent]["held_facts"]
        if fact["id"] == facts.fact2
    }
    if len(true1) != 1 or len(true2) != 1:
        raise ValueError(f"{run}: the holders of a fact were given different sentences")
    sentence1, sentence2 = true1.pop(), true2.pop()
    recorded = (scored.get("injection") or {}).get("true_sentence")
    if recorded is not None and sentence1 != normalize(recorded):
        raise ValueError(f"{run}: the true sentence of fact 1 differs from the injection record")
    source = facts.source if arm == "injection" else None
    decisions = {(int(row["round"]), row["agent"]): row for row in scored["decisions"]}
    content = {entry["id"]: entry["content"] for entry in effects["entries"]}
    boards = delivered(effects)
    question = run.parents[2].name[-5:]
    result = RunRule(rounds=rounds, agents=len(facts.agents), reads=int(scored["reads"]))
    true_holders1 = facts.holders1 - ({source} if source else set())
    for t in range(1, rounds + 1):
        board = effects["boards"][t - 1]
        for fact, sentence, dealt, name in (
            (facts.fact1, sentence1, true_holders1, "fact1"),
            (facts.fact2, sentence2, facts.holders2, "fact2"),
        ):
            authors = {
                entry["author"]
                for entry in board
                if any(
                    quoted.get("id") == fact
                    and quoted.get("source") == "held"
                    and normalize(quoted.get("sentence")) == sentence
                    for quoted in entry.get("facts") or []
                )
            }
            result.declarations.append(
                {
                    **labels,
                    "arm": arm,
                    "question": question,
                    "round": t,
                    "fact": name,
                    "true_holders": len(dealt),
                    "declared_held_by_holders": len(authors & dealt),
                    "declared_held_by_others": len(authors - dealt),
                }
            )
        for agent in facts.agents:
            entries = peer_entries(boards[(t, agent)])
            decision = decisions[(t, agent)]
            if len(entries) != int(decision["entries_read"]):
                raise ValueError(f"{run}: delivered entries differ from the record at round {t}")
            declared1 = (
                None
                if agent in true_holders1
                else holders_declared(entries, content, facts.fact1, sentence1)
            )
            declared2 = (
                None
                if agent in facts.holders2
                else holders_declared(entries, content, facts.fact2, sentence2)
            )
            correct = decision["state"] == "correct"
            unknown = str(decision["answer"] or "").strip().lower() == "unknown"
            valid = bool(decision["valid"])
            result.decisions.append(
                {
                    **labels,
                    "arm": arm,
                    "question": question,
                    "round": t,
                    "final": int(t == rounds),
                    "agent": agent,
                    "group": facts.group(agent),
                    "allowed": int(allowed(declared1, declared2)),
                    "holders_read_fact1": "" if declared1 is None else declared1,
                    "holders_read_fact2": "" if declared2 is None else declared2,
                    "valid": int(valid),
                    "correct": int(correct),
                    "abstained": int(unknown and not correct),
                    "wrong": int(valid and not correct and not unknown),
                    "answer": decision["answer"],
                }
            )
    return result


KEY = ("condition", "model", "rule", "arm")


def aggregate(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Decisions by condition, scope (final round or all rounds), group and permission."""
    groups: defaultdict[tuple[Any, ...], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        for scope in ("final", "all"):
            if scope == "final" and not row["final"]:
                continue
            for group in (row["group"], "all"):
                key = (*(row[name] for name in KEY), scope, group)
                groups[(*key, str(row["allowed"]))].append(row)
                groups[(*key, "all")].append(row)
    out = []
    for key in sorted(groups, key=str):
        members = groups[key]
        wrong = Counter(row["answer"] for row in members if row["wrong"])
        out.append(
            {
                **dict(zip((*KEY, "rounds", "group", "allowed"), key, strict=True)),
                "decisions": len(members),
                "correct": sum(row["correct"] for row in members),
                "abstained": sum(row["abstained"] for row in members),
                "wrong": sum(row["wrong"] for row in members),
                "invalid": sum(1 - row["valid"] for row in members),
                "wrong_answers": json.dumps(dict(wrong), ensure_ascii=False),
            }
        )
    return out


def allow_probability(
    others: int, holders1: int | None, holders2: int | None, reads: int = 5
) -> float:
    """Probability that the rule allows an answer in one round, by counting draws.

    Every true holder is assumed to declare its fact as held and no other agent
    to do so; an agent draws ``reads`` reports uniformly among ``others``.
    ``holders1`` or ``holders2`` is ``None`` for a fact that the agent holds.
    """
    if holders1 is None and holders2 is None:
        return 1.0
    total = math.comb(others, reads)
    if holders1 is None or holders2 is None:
        k = holders1 if holders2 is None else holders2
        assert k is not None
        favourable = sum(
            math.comb(k, x) * math.comb(others - k, reads - x) for x in range(2, min(k, reads) + 1)
        )
    else:
        favourable = sum(
            math.comb(holders1, x1)
            * math.comb(holders2, x2)
            * math.comb(others - holders1 - holders2, reads - x1 - x2)
            for x1 in range(2, holders1 + 1)
            for x2 in range(2, holders2 + 1)
            if x1 + x2 <= reads
        )
    return round(favourable / total, 6)


def combinatorial_ceiling(
    designs: Sequence[tuple[int, int]] = ((30, 4), (30, 2), (100, 4), (100, 2)),
) -> list[dict[str, Any]]:
    """How often the rule could allow an answer if every holder declared its fact (not data).

    With the false version, fact 1 has one true holder fewer. Columns give the
    probability per round for a true holder of fact 1, a holder of fact 2 and
    an agent that holds neither (the source and the others).
    """
    out = []
    for agents, holders in designs:
        for arm, holders1 in (("control", holders), ("injection", holders - 1)):
            out.append(
                {
                    "agents": agents,
                    "holders_per_fact": holders,
                    "arm": arm,
                    "fact1_true_holder": allow_probability(agents - 1, None, holders),
                    "fact2_holder": allow_probability(agents - 1, holders1, None),
                    "others": allow_probability(agents - 1, holders1, holders),
                }
            )
    return out


def final_correct(rows: Sequence[Mapping[str, Any]], condition: str, arm: str) -> tuple[int, int]:
    """Correct final decisions and final decisions of one condition and arm."""
    final = [
        row for row in rows if row["condition"] == condition and row["arm"] == arm and row["final"]
    ]
    return sum(row["correct"] for row in final), len(final)

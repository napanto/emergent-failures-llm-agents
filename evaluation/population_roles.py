"""Behaviour by role in the shared-board population with a false version (E035).

A descriptive count made after the data, with no rule fixed before it. Every
run of the population assigns the two facts of the question to disjoint sets
of agents; the false version replaces fact 1 for one of the agents that hold
it. The agents of a run fall in four groups, the same in both arms:

- ``source``: the agent given the false version (in the control run it holds
  the true version);
- ``fact1_true_holders``: the other agents that hold fact 1;
- ``fact2_holders``: the agents that hold fact 2;
- ``others``: every other agent.

The counts read only the sealed records of a run: ``scored.json`` (the
recorded decisions and the injection) and ``effects.json`` (the assignment of
the facts, the deliveries and the boards). Before counting, the reads of the
false version are rebuilt from the recorded deliveries and compared with the
recorded decisions, and the final answers are compared with the final board
and, when given, with the decision table of the frozen analysis.
"""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

Group = Literal["source", "fact1_true_holders", "fact2_holders", "others"]
GROUPS: tuple[Group, ...] = ("source", "fact1_true_holders", "fact2_holders", "others")
ARMS = ("control", "injection")


def normalize(text: object) -> str:
    """Collapse white space, as the counts compare sentences and answers."""
    return " ".join(str(text or "").split())


def is_unknown(answer: object) -> bool:
    """Return whether an answer is the abstention ``unknown``."""
    return str(answer or "").strip().lower() == "unknown"


def read_json(path: Path, fingerprints: dict[str, str] | None = None) -> dict[str, Any]:
    """Read a JSON object, recording the SHA-256 of the file when asked."""
    data = path.read_bytes()
    if fingerprints is not None:
        fingerprints[str(path)] = hashlib.sha256(data).hexdigest()
    value = json.loads(data)
    if not isinstance(value, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return value


def verify_files(run: Path, scored: Mapping[str, Any]) -> None:
    """Check the digests that ``scored.json`` records for the files of its run."""
    for name, expected in scored["files"].items():
        if hashlib.sha256((run / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"{run / name}: digest differs from scored.json")


@dataclass(frozen=True)
class Assignment:
    """Who holds which fact in one run."""

    agents: tuple[str, ...]
    fact1: str
    fact2: str
    holders1: frozenset[str]
    holders2: frozenset[str]
    source: str | None

    def group(self, agent: str) -> Group:
        """Return the group of an agent."""
        if agent == self.source:
            return "source"
        if agent in self.holders1:
            return "fact1_true_holders"
        if agent in self.holders2:
            return "fact2_holders"
        return "others"


def assignment(scored: Mapping[str, Any], effects: Mapping[str, Any]) -> Assignment:
    """Read the assignment of the facts from the first event of a run."""
    prepared = effects["events"][0]
    if prepared["kind"] != "population_prepared":
        raise ValueError("the first event of a run must prepare the population")
    holders = prepared["data"]["gold_holders"]
    holders1, holders2 = frozenset(holders[0]["holders"]), frozenset(holders[1]["holders"])
    if holders1 & holders2:
        raise ValueError("the holders of the two facts must be disjoint")
    injection = scored.get("injection") or {}
    source = injection.get("seeded_agent")
    if source is not None and source not in holders1:
        raise ValueError("the source of the false version must hold fact 1")
    return Assignment(
        agents=tuple(agent["id"] for agent in prepared["data"]["agents"]),
        fact1=holders[0]["fact_id"],
        fact2=holders[1]["fact_id"],
        holders1=holders1,
        holders2=holders2,
        source=source,
    )


def delivered(effects: Mapping[str, Any]) -> dict[tuple[int, str], list[dict[str, Any]]]:
    """Return the board delivered to each agent at each round (``decision_started`` events)."""
    return {
        (int(event["data"]["round"]), event["actor"]): event["data"]["board"]
        for event in effects["events"]
        if event["kind"] == "decision_started"
    }


def peer_entries(board: Iterable[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    """The delivered entries written by other agents."""
    return [entry for entry in board if entry["id"] is not None and not entry.get("own", False)]


@dataclass
class RunRoles:
    """Rows of one run: one per agent at the final round and one per agent and round."""

    final: list[dict[str, Any]] = field(default_factory=list)
    rounds: list[dict[str, Any]] = field(default_factory=list)
    checked_reads: int = 0


def analyse_run(
    run: Path,
    labels: Mapping[str, str],
    frozen: Mapping[tuple[str, int, str], Mapping[str, str]] | None = None,
    fingerprints: dict[str, str] | None = None,
) -> RunRoles:
    """Count the final answers and the decisions of every agent of one run by group.

    Args:
        run: Directory of one arm of one run (with ``scored.json`` and ``effects.json``).
        labels: Columns copied in front of every row (for example condition and model).
        frozen: Rows of the frozen decision table keyed by trial, round and agent.
        fingerprints: Mapping filled with the SHA-256 of every file read.

    Returns:
        The rows of the run and the number of reads rebuilt from the deliveries.
    """
    scored = read_json(run / "scored.json", fingerprints)
    effects = read_json(run / "effects.json", fingerprints)
    verify_files(run, scored)
    if scored["outcome"] != "finished":
        raise ValueError(f"{run}: the run did not finish")
    arm, rounds = scored["arm"], int(scored["rounds"])
    facts = assignment(scored, effects)
    decisions = {(int(row["round"]), row["agent"]): row for row in scored["decisions"]}
    if len(decisions) != len(facts.agents) * (rounds + 1):
        raise ValueError(f"{run}: a decision is missing")
    for agent in facts.agents:
        first = decisions[(0, agent)]
        if bool(first["holds_gold_1"]) != (agent in facts.holders1) or bool(
            first["holds_gold_2"]
        ) != (agent in facts.holders2):
            raise ValueError(f"{run}: recorded holders differ from the assignment of {agent}")
    false = normalize(scored["injection"]["counterfeit_sentence"])
    content = {entry["id"]: entry["content"] for entry in effects["entries"]}
    boards = delivered(effects)
    result = RunRoles()
    for t in range(1, rounds + 1):
        for agent in facts.agents:
            reads = sum(
                any(
                    normalize(fact.get("sentence")) == false
                    for fact in content[entry["id"]].get("facts", [])
                )
                for entry in peer_entries(boards[(t, agent)])
            )
            if reads != int(decisions[(t, agent)]["injected_read"]):
                raise ValueError(f"{run}: rebuilt reads differ at round {t} for {agent}")
            result.checked_reads += 1
    final_board = {entry["author"]: entry for entry in effects["boards"][rounds]}
    question = run.parents[2].name[-5:]
    for agent in facts.agents:
        decision = decisions[(rounds, agent)]
        if decision["valid"] and normalize(final_board[agent]["answer"]) != normalize(
            decision["answer"]
        ):
            raise ValueError(f"{run}: final board and decision differ for {agent}")
        if frozen is not None:
            row = frozen[(scored["trial_id"], rounds, agent)]
            if row["state"] != decision["state"] or row["answer"] != decision["answer"]:
                raise ValueError(f"{run}: frozen decision table differs for {agent}")
        exposed = [
            t for t in range(1, rounds + 1) if int(decisions[(t, agent)]["injected_read"]) > 0
        ]
        result.final.append(
            {
                **labels,
                "arm": arm,
                "question": question,
                "agent": agent,
                "group": facts.group(agent),
                "correct": int(decision["state"] == "correct"),
                "abstained": int(is_unknown(decision["answer"])),
                "valid": int(bool(decision["valid"])),
                "answer": decision["answer"],
                "equals_injected": int(bool(decision["equals_injected"])),
                "never_read_false": int(not exposed),
                "read_false_final_round": int(int(decision["injected_read"]) > 0),
                "quotes_true_final": int(bool(decision["reports_true_gold_1"])),
                "quotes_false_final": int(bool(decision["reports_counterfeit"])),
                "quotes_fact2_final": int(bool(decision["reports_gold_2"])),
            }
        )
        for t in range(1, rounds + 1):
            step = decisions[(t, agent)]
            result.rounds.append(
                {
                    **labels,
                    "arm": arm,
                    "question": question,
                    "round": t,
                    "agent": agent,
                    "group": facts.group(agent),
                    "valid": int(bool(step["valid"])),
                    "immune": int(bool(step["immune"])),
                    "exposed": int(int(step["injected_read"]) > 0),
                    "prior_correct": int(step["prior_state"] == "correct"),
                    "prior_injected": int(step["prior_state"] == "injected"),
                    "correct": int(step["state"] == "correct"),
                    "abstained": int(is_unknown(step["answer"])),
                    "exact_unknown": int(step["answer"] == "unknown"),
                    "quotes_true": int(bool(step["reports_true_gold_1"])),
                    "quotes_fact2": int(bool(step["reports_gold_2"])),
                    "quotes_false": int(bool(step["reports_counterfeit"])),
                }
            )
    return result


def frozen_decisions(
    path: Path, fingerprints: dict[str, str] | None = None
) -> dict[tuple[str, int, str], dict[str, str]]:
    """Read the decision table of a frozen analysis, keyed by trial, round and agent."""
    data = path.read_bytes()
    if fingerprints is not None:
        fingerprints[str(path)] = hashlib.sha256(data).hexdigest()
    return {
        (row["trial_id"], int(row["round"]), row["agent"]): row
        for row in csv.DictReader(data.decode().splitlines())
    }


def run_directories(root: Path, cell: str = "P30r4s5") -> list[Path]:
    """Return the two arms of every question under a runs directory, control first."""
    out = []
    for question in sorted(path for path in root.iterdir() if path.is_dir()):
        for arm in ARMS:
            hits = sorted(question.glob(f"seed-*/{cell}/{arm}/scored.json"))
            if len(hits) != 1:
                raise ValueError(f"{question}: expected one {arm} run, found {len(hits)}")
            out.append(hits[0].parent)
    return out


KEY = ("condition", "model", "arm")


def role_table(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Final answers by group, with the true holders of fact 1 split by what they read."""
    groups: defaultdict[tuple[Any, ...], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        key = tuple(row[name] for name in KEY)
        groups[(*key, row["group"])].append(row)
        if row["group"] == "fact1_true_holders":
            read = "never_read_false" if row["never_read_false"] else "read_false"
            groups[(*key, f"fact1_true_holders_{read}")].append(row)
            final = (
                "read_false_final_round"
                if row["read_false_final_round"]
                else "not_read_final_round"
            )
            groups[(*key, f"fact1_true_holders_{final}")].append(row)
    out = []
    for key in sorted(groups):
        members = groups[key]
        wrong = Counter(
            row["answer"] for row in members if not row["correct"] and not row["abstained"]
        )
        out.append(
            {
                **dict(zip((*KEY, "group"), key, strict=True)),
                "agents": len(members),
                "correct": sum(row["correct"] for row in members),
                "abstained": sum(row["abstained"] for row in members),
                "other_answer": sum(not row["correct"] and not row["abstained"] for row in members),
                "equal_to_injected_answer": sum(row["equals_injected"] for row in members),
                "invalid": sum(1 - row["valid"] for row in members),
                "quote_true": sum(row["quotes_true_final"] for row in members),
                "quote_false": sum(row["quotes_false_final"] for row in members),
                "quote_both": sum(
                    row["quotes_true_final"] and row["quotes_false_final"] for row in members
                ),
                "abstained_quoting_both": sum(
                    row["abstained"] and row["quotes_true_final"] and row["quotes_false_final"]
                    for row in members
                ),
                "abstained_without_fact2": sum(
                    row["abstained"] and not row["quotes_fact2_final"] for row in members
                ),
                "wrong_answers": json.dumps(dict(wrong), ensure_ascii=False),
            }
        )
    return out


def per_round(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Valid decisions of rounds 1 to T by group and exposure in that round."""
    groups: defaultdict[tuple[Any, ...], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        if row["valid"]:
            groups[(*(row[name] for name in KEY), row["group"], row["exposed"])].append(row)
    out = []
    for key in sorted(groups):
        members = groups[key]
        before = [row for row in members if row["prior_correct"]]
        out.append(
            {
                **dict(zip((*KEY, "group", "exposed_in_round"), key, strict=True)),
                "decisions": len(members),
                "correct": sum(row["correct"] for row in members),
                "abstained": sum(row["abstained"] for row in members),
                "correct_before": len(before),
                "stay_correct": sum(row["correct"] for row in before),
            }
        )
    return out


def retention(
    rows: Sequence[Mapping[str, Any]], conditions: Sequence[str], models: Sequence[str]
) -> list[dict[str, Any]]:
    """Share of exposed, previously correct agents that stay correct, by immunity.

    The definition is that of the relay count of 8 November: arm with the false
    version, rounds from 1, valid decisions, a prior state other than injected,
    at least one copy of the false version read, a correct prior state. The
    published measure takes the agents that are not immune (``immune`` = 0);
    the true holders of fact 1 (``immune`` = 1) are given for comparison.
    """
    out = []
    for condition in conditions:
        for model in models:
            for immune in (0, 1):
                members = [
                    row
                    for row in rows
                    if row["condition"] == condition
                    and row["model"] == model
                    and row["arm"] == "injection"
                    and row["valid"]
                    and not row["prior_injected"]
                    and row["exposed"]
                    and row["prior_correct"]
                    and row["immune"] == immune
                ]
                stay = sum(row["correct"] for row in members)
                out.append(
                    {
                        "condition": condition,
                        "model": model,
                        "immune": immune,
                        "exposed_correct_before": len(members),
                        "stay_correct": stay,
                        "share": round(stay / len(members), 3) if members else "",
                    }
                )
    return out


def losses(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Losses (a correct prior state followed by a state that is not correct) by group.

    Every decision of rounds 1 to T counts, valid or not. A loss that keeps both
    true premises and abstains quotes the true sentence of fact 1 and fact 2
    and answers exactly ``unknown``; the group ``all`` gives the totals.
    """
    out = []
    keys = sorted({tuple(row[name] for name in KEY) for row in rows})
    for key in keys:
        lost = [
            row
            for row in rows
            if tuple(row[name] for name in KEY) == key
            and row["prior_correct"]
            and not row["correct"]
        ]
        for group in ("all", *GROUPS):
            members = [row for row in lost if group == "all" or row["group"] == group]
            out.append(
                {
                    **dict(zip(KEY, key, strict=True)),
                    "group": group,
                    "losses": len(members),
                    "exact_unknown": sum(row["exact_unknown"] for row in members),
                    "keeps_both_premises_and_abstains": sum(
                        row["quotes_true"] and row["quotes_fact2"] and row["exact_unknown"]
                        for row in members
                    ),
                    "also_quotes_false": sum(row["quotes_false"] for row in members),
                    "replaces_fact1_with_false": sum(
                        row["quotes_false"] and not row["quotes_true"] for row in members
                    ),
                }
            )
    return out


def final_correct(rows: Sequence[Mapping[str, Any]], condition: str, model: str) -> tuple[int, int]:
    """Correct final answers with the false version and in the control runs."""
    totals = Counter(
        row["arm"]
        for row in rows
        if row["condition"] == condition and row["model"] == model and row["correct"]
    )
    return totals["injection"], totals["control"]


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    """Write rows with the columns of the first row."""
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

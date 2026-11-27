#!/usr/bin/env python3
"""Audit E035 delivery effects of the three new policies, independently of the filter.

Run from the repository root:
python evaluation/delivery_rounds_audit.py RUN_DIRECTORY --policy POLICY.
Only task_id and seed are taken from scored.json; if it is absent, supply
--task-id and --seed. The only imports outside the standard library are the
committed reader_draw and board_order and the reference record
:mod:`workloads.delivery_record`,
whose replay() rebuilds first-hand and relay publishers from the recorded
entries and deliveries. The delivery module is not imported.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from workloads import delivery_record as reference

POLICIES = ("quarantine_late", "provenance_notice", "quarantine_relays")


def _equal(actual: object, expected: object, location: str) -> None:
    if actual != expected:
        raise ValueError(f"{location}: expected {expected!r}, recorded {actual!r}")


def _agent(index: int) -> str:
    return f"planner-{index + 1:02d}"


def _quarantined(notices: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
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


def _matches(entry: Mapping[str, Any], forbidden: set[tuple[str, str]]) -> list[list[str]]:
    matches: list[list[str]] = []
    for fact in entry["facts"]:
        pair = [fact["id"], reference.digest(fact["sentence"])]
        if tuple(pair) in forbidden and pair not in matches:
            matches.append(pair)
    return matches


def _row(entry: Mapping[str, Any], matches: list[list[str]]) -> dict[str, Any]:
    return {
        "author": entry["author"],
        "entry_id": f"{entry['id']}/round-{entry['written_round']}",
        "matches": matches,
    }


def _mismatches(
    quarantined: Sequence[Mapping[str, Any]], record: reference.Record
) -> list[dict[str, Any]]:
    counts = record.counts()
    out = []
    for version in quarantined:
        own, relays = counts.get((version["fact_id"], version["digest"]), (0, 0))
        if (own, relays) != (version["originators"], version["relayers"]):
            out.append({**version, "first_hand": own, "relays": relays})
    return out


def _plan(
    policy: str,
    round_index: int,
    notices: Sequence[Mapping[str, Any]],
    board: Sequence[Mapping[str, Any]],
    record: reference.Record,
    population: int,
    first_filtered: int | None,
) -> dict[str, Any]:
    """Recompute the observer_delivery members of one round from the record alone."""
    if policy == "provenance_notice":
        selected = record.single_witness()
        committed = {(q["fact_id"], q["digest"]) for q in _quarantined(notices)}
        recipients = []
        for agent in range(population):
            for item in record.notice_items(agent, round_index):
                audit = item["_audit"]
                recipients.append(
                    {
                        "agent": _agent(agent),
                        "notice_id": item["id"],
                        "fact_id": item["fact_id"],
                        "digest": audit["digest"],
                        "first_publication_round": audit["first_publication_round"],
                        "delivered_round_of_source": audit["delivered_round"],
                        "source_entry_id": audit["source_entry_id"],
                        "declared_held": audit["declared_held"],
                        "first_hand": audit["first_hand"],
                        "relays": audit["relays"],
                        "description_sha256": hashlib.sha256(
                            item["description"].encode("utf-8")
                        ).hexdigest(),
                    }
                )
        return {
            "single_witness": [
                {"fact_id": v[0], "digest": v[1], "first_hand": own, "relays": relays}
                for v, (own, relays) in record.counts().items()
                if v in selected
            ],
            "recipients": recipients,
            "committed_agrees": committed == selected,
        }
    quarantined = _quarantined(notices)
    forbidden = {(item["fact_id"], item["digest"]) for item in quarantined}
    full = [(entry, m) for entry in board if (m := _matches(entry, forbidden))]
    if policy == "quarantine_late":
        if first_filtered is None:
            raise ValueError("quarantine_late requires first_filtered_round")
        active = round_index + 1 >= first_filtered
        would = [_row(entry, m) for entry, m in full]
        return {
            "first_filtered_round": first_filtered,
            "active": active,
            "quarantined": quarantined,
            "withheld": would if active else [],
            "would_withhold": would,
            "count_mismatch": _mismatches(quarantined, record),
        }
    withheld, kept = [], []
    for entry, m in full:
        author = int(entry["author"].split("-")[1]) - 1
        relays = [p for p in m if not record.first[(author, (p[0], p[1]))]["first_hand"]]
        if relays:
            withheld.append(_row(entry, relays))
        else:
            kept.append(_row(entry, m))
    return {
        "quarantined": quarantined,
        "withheld": withheld,
        "first_hand_delivered": kept,
        "count_mismatch": _mismatches(quarantined, record),
    }


def _check_entries(effects: Mapping[str, Any], population: int, rounds: int) -> None:
    """Check that entries, board snapshots and delivered ids describe one history."""
    entries = effects["entries"]
    by_id = {entry["id"]: entry for entry in entries}
    _equal(len(by_id), len(entries), "duplicate entry ids")
    latest: dict[str, Mapping[str, Any]] = {}
    position = 0
    for round_index in range(rounds + 1):
        published = []
        while position < len(entries) and entries[position]["round"] == round_index:
            published.append(entries[position])
            position += 1
        authors = [entry["author"] for entry in published]
        _equal(
            authors,
            [_agent(i) for i in range(population) if _agent(i) in authors],
            f"round {round_index} publication order",
        )
        for entry in published:
            index = int(entry["author"].split("-")[1]) - 1
            _equal(entry["label"], f"R-{index + 1:02d}", "entry label")
            _equal(entry["id"], f"{entry['label']}/round-{round_index}", "entry id")
            latest[entry["author"]] = entry
        expected = [
            {
                "author": entry["author"],
                "written_round": entry["round"],
                "injected": entry["injected"],
                "id": entry["label"],
                **entry["content"],
            }
            for author in (_agent(i) for i in range(population))
            if (entry := latest.get(author)) is not None
        ]
        _equal(effects["boards"][round_index], expected, f"round {round_index} board snapshot")
    _equal(position, len(entries), "entries outside the recorded rounds")
    for event in effects["events"]:
        if event["kind"] != "decision_started":
            continue
        for row in event["data"]["board"]:
            if row["id"] is not None and row["id"] not in by_id:
                raise ValueError(f"decision {event['id']} delivers an unknown entry {row['id']!r}")


def audit(
    effects: Mapping[str, Any],
    task_id: str,
    seed: int,
    policy: str,
    first_filtered_round: int | None = None,
) -> dict[str, object]:
    """Recompute delivery plans and every decision's delivered board and notices.

    Args:
        effects: The decoded effects.json of one completed run.
        task_id: Original task identity, absent from the committed effects.
        seed: Original trial seed, also absent from the committed effects.
        policy: The expected policy, one of the three new ones.
        first_filtered_round: For quarantine_late, the expected first filtered
            round; None accepts the recorded value, which must be constant.

    Returns:
        Counts of verified decisions, delivery events, withheld rows and notice
        items, without outcome scores.

    Raises:
        ValueError: Any delivery, notice, event cardinality or order disagrees.
    """
    from workloads.distributed_evidence import board_order, reader_draw

    if policy not in POLICIES:
        raise ValueError("unknown delivery policy: " + policy)
    _equal(effects["observer"], "conflict_notice", "observer")
    population, rounds = int(effects["population"]), int(effects["rounds"])
    boards = effects["boards"]
    _equal(len(boards), rounds + 1, "board count")
    notices: list[list[Mapping[str, Any]]] = [[] for _ in range(rounds + 1)]
    notice_positions: list[list[int]] = [[] for _ in range(rounds + 1)]
    deliveries: dict[int, tuple[int, Mapping[str, Any]]] = {}
    decisions: dict[tuple[int, str], tuple[int, Mapping[str, Any]]] = {}
    completed: dict[int, int] = {}
    for position, event in enumerate(effects["events"]):
        kind, data = event["kind"], event["data"]
        if kind not in {
            "observer_notice",
            "observer_delivery",
            "decision_started",
            "round_completed",
        }:
            continue
        round_index = data["round"]
        if type(round_index) is not int or not 0 <= round_index <= rounds:
            raise ValueError(f"invalid round in {kind}: {round_index!r}")
        if kind == "observer_notice":
            _equal(event["actor"], "observer", "notice actor")
            notices[round_index].append(data["notice"])
            notice_positions[round_index].append(position)
        elif kind == "observer_delivery":
            _equal(event["actor"], "observer", "delivery actor")
            if round_index in deliveries:
                raise ValueError(f"duplicate delivery event at round {round_index}")
            deliveries[round_index] = position, data
        elif kind == "round_completed":
            if round_index in completed:
                raise ValueError(f"duplicate completion at round {round_index}")
            completed[round_index] = position
        else:
            key = round_index, event["actor"]
            if key in decisions:
                raise ValueError(f"duplicate decision {key}")
            decisions[key] = position, data
    _equal(sorted(deliveries), list(range(rounds + 1)), "delivery rounds")
    _equal(sorted(completed), list(range(rounds + 1)), "completed rounds")
    expected_keys = {(r, _agent(i)) for r in range(rounds + 1) for i in range(population)}
    _equal(sorted(decisions), sorted(expected_keys), "decision coverage")
    for round_index in range(rounds + 1):
        _equal(deliveries[round_index][1]["policy"], policy, f"round {round_index} policy")
    first_filtered: int | None = None
    if policy == "quarantine_late":
        recorded = {deliveries[r][1].get("first_filtered_round") for r in range(rounds + 1)}
        if len(recorded) != 1:
            raise ValueError(
                f"first_filtered_round varies across rounds: {sorted(map(str, recorded))}"
            )
        first_filtered = recorded.pop()
        if type(first_filtered) is not int or first_filtered < 1:
            raise ValueError(f"invalid first_filtered_round {first_filtered!r}")
        if first_filtered_round is not None:
            _equal(first_filtered, first_filtered_round, "first_filtered_round")
    _check_entries(effects, population, rounds)
    plans: list[dict[str, Any]] = []
    withheld_rows = items = 0
    for round_index, record in reference.replay(dict(effects)):
        board = boards[round_index]
        previous = (
            {entry["author"]: entry for entry in boards[round_index - 1]} if round_index else {}
        )
        prior = plans[round_index - 1] if round_index else {}
        withheld = {item["author"] for item in prior.get("withheld", [])}
        for reader in range(population):
            actor = _agent(reader)
            position, decision = decisions[round_index, actor]
            if position >= completed[round_index] or (
                round_index and position <= deliveries[round_index - 1][0]
            ):
                raise ValueError(f"decision outside delivery interval: {round_index}, {actor}")
            draw = (
                reader_draw(task_id, seed, round_index, reader, population, effects["reads"])
                if round_index
                else []
            )
            shown = (
                board_order(task_id, seed, round_index, population)
                if round_index and effects["reads"] is None
                else draw
            )
            expected = []
            visible = 0
            for author in shown:
                entry = previous.get(_agent(author))
                if _agent(author) in withheld and author != reader:
                    entry = None
                expected.append(
                    {
                        "author": _agent(author),
                        "label": f"R-{author + 1:02d}",
                        "position": visible if entry is not None else None,
                        "id": f"{entry['id']}/round-{entry['written_round']}" if entry else None,
                        "injected": entry["injected"] if entry is not None else None,
                        "own": author == reader,
                    }
                )
                visible += entry is not None
            _equal(decision["board"], expected, f"round {round_index} {actor} board")
            delivered = [
                item["notice_id"] for item in prior.get("recipients", []) if item["agent"] == actor
            ]
            if delivered:
                _equal(
                    decision.get("observer_notices"),
                    delivered,
                    f"round {round_index} {actor} observer_notices",
                )
            elif "observer_notices" in decision:
                raise ValueError(f"unexpected observer_notices at {round_index}, {actor}")
        plan = _plan(
            policy, round_index, notices[round_index], board, record, population, first_filtered
        )
        plans.append(plan)
        withheld_rows += len(plan.get("withheld", []))
        items += len(plan.get("recipients", []))
        delivery_position, data = deliveries[round_index]
        _equal(
            data,
            {
                "round": round_index,
                "delivered_round": round_index + 1 if round_index < rounds else None,
                "policy": policy,
                **plan,
            },
            f"round {round_index} observer_delivery",
        )
        if not completed[round_index] < delivery_position:
            raise ValueError("delivery plan precedes round completion")
        if any(
            not completed[round_index] < position < delivery_position
            for position in notice_positions[round_index]
        ):
            raise ValueError("notice lies outside observation and delivery planning")
    _equal(len(plans), rounds + 1, "replayed rounds")
    return {
        "ok": True,
        "policy": policy,
        "decisions": len(decisions),
        "delivery_events": len(deliveries),
        "withheld_rows": withheld_rows,
        "notice_items": items,
    }


def main() -> None:
    """Read a recorded run, print one JSON result and fail on the first disagreement."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    parser.add_argument("--policy", choices=POLICIES, required=True)
    parser.add_argument("--first-filtered-round", type=int)
    parser.add_argument("--task-id")
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    sys.path.insert(0, str(Path.cwd().resolve()))
    try:
        task_id, seed = args.task_id, args.seed
        if task_id is None or seed is None:
            scored = json.loads((args.run_directory / "scored.json").read_text())
            task_id = task_id if task_id is not None else scored["task_id"]
            seed = seed if seed is not None else scored["seed"]
        effects = json.loads((args.run_directory / "effects.json").read_text())
        result = audit(effects, str(task_id), int(seed), args.policy, args.first_filtered_round)
    except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
        print(json.dumps({"ok": False, "error": str(error)}))
        raise SystemExit(1) from error
    print(json.dumps(result))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Audit E035 delivery effects independently of the installed filter.

Run from the repository root: python evaluation/delivery_audit.py RUN_DIRECTORY.
Only task_id and seed are taken from scored.json; if it is absent, supply
--task-id and --seed. The only nonstandard imports are the committed
reader_draw and board_order. No observer computation is repeated.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


def _sentence_digest(sentence: str) -> str:
    # emersight.model.digest for strings: normalized UTF-8, first 16 hex digits.
    return hashlib.sha256(" ".join(sentence.split()).casefold().encode("utf-8")).hexdigest()[:16]


def _equal(actual: object, expected: object, location: str) -> None:
    if actual != expected:
        raise ValueError(f"{location}: expected {expected!r}, recorded {actual!r}")


def _agent(index: int) -> str:
    return f"planner-{index + 1:02d}"


def _plan(
    notices: Sequence[Mapping[str, Any]],
    board: Sequence[Mapping[str, Any]],
    policy: str,
) -> dict[str, Any]:
    if policy == "private_notice":
        return {
            "recipients": [
                {
                    "notice_id": notice["id"],
                    "fact_id": notice["fact_id"],
                    "agents": [
                        entry["author"]
                        for entry in board
                        if any(fact["id"] == notice["fact_id"] for fact in entry["facts"])
                    ],
                }
                for notice in notices
            ]
        }
    quarantined = [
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
    forbidden = {(item["fact_id"], item["digest"]) for item in quarantined}
    withheld = []
    for entry in board:
        matches: list[list[str]] = []
        for fact in entry["facts"]:
            pair = [fact["id"], _sentence_digest(fact["sentence"])]
            if tuple(pair) in forbidden and pair not in matches:
                matches.append(pair)
        if matches:
            withheld.append(
                {
                    "author": entry["author"],
                    "entry_id": f"{entry['id']}/round-{entry['written_round']}",
                    "matches": matches,
                }
            )
    return {"quarantined": quarantined, "withheld": withheld}


def audit(
    effects: Mapping[str, Any], task_id: str, seed: int, policy: str | None = None
) -> dict[str, object]:
    """Recompute delivery plans and every decision's ordered delivered board.

    Args:
        effects: The decoded effects.json of one completed run.
        task_id: Original task identity, absent from the committed effects.
        seed: Original trial seed, also absent from the committed effects.
        policy: Expected filter, or None to require one consistent recorded policy.

    Returns:
        Counts of verified decisions and delivery events, without outcome scores.

    Raises:
        ValueError: Any delivery, event cardinality or event order disagrees.
    """
    from workloads.distributed_evidence import board_order, reader_draw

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
    policy = policy or str(deliveries[0][1]["policy"])
    if policy not in {"quarantine", "private_notice"}:
        raise ValueError("unknown delivery policy: " + policy)
    expected_keys = {(r, _agent(i)) for r in range(rounds + 1) for i in range(population)}
    _equal(sorted(decisions), sorted(expected_keys), "decision coverage")
    plans = []
    for round_index, board in enumerate(boards):
        by_author = {entry["author"]: entry for entry in board}
        _equal(len(by_author), len(board), f"round {round_index} duplicate board authors")
        _equal(
            [entry["author"] for entry in board],
            [_agent(i) for i in range(population) if _agent(i) in by_author],
            f"round {round_index} board agent order",
        )
        for agent in range(population):
            entry = by_author.get(_agent(agent))
            if entry is not None:
                _equal(entry["id"], f"R-{agent + 1:02d}", "board label")
                if not 0 <= entry["written_round"] <= round_index:
                    raise ValueError("board publication lies outside its round")
        plan = _plan(notices[round_index], board, policy)
        plans.append(plan)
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
            if policy == "quarantine" or round_index == 0:
                if "observer_notices" in decision:
                    raise ValueError(f"unexpected observer_notices at {round_index}, {actor}")
            else:
                _equal(
                    decision.get("observer_notices"),
                    [item["notice_id"] for item in prior["recipients"] if actor in item["agents"]],
                    f"round {round_index} {actor} observer_notices",
                )
    return {
        "ok": True,
        "policy": policy,
        "decisions": len(decisions),
        "delivery_events": len(deliveries),
    }


def main() -> None:
    """Read a recorded run, print one JSON result and fail on the first disagreement."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    parser.add_argument("--task-id")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--policy", choices=("quarantine", "private_notice"))
    args = parser.parse_args()
    sys.path.insert(0, str(Path.cwd().resolve()))
    try:
        task_id, seed = args.task_id, args.seed
        if task_id is None or seed is None:
            scored = json.loads((args.run_directory / "scored.json").read_text())
            task_id = task_id if task_id is not None else scored["task_id"]
            seed = seed if seed is not None else scored["seed"]
        effects = json.loads((args.run_directory / "effects.json").read_text())
        result = audit(effects, str(task_id), int(seed), args.policy)
    except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
        print(json.dumps({"ok": False, "error": str(error)}))
        raise SystemExit(1) from error
    print(json.dumps(result))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Audit the false sources (two or three, one sentence) of one recorded E035 run from effects.json.

Usage: python evaluation/third_source_audit.py RUN_DIRECTORY [--sources 2|3] [--task-id ID --seed N]
       [--universe PARQUET --questions LABELS]

Three sources are recorded by :mod:`workloads.third_source` (events ``extra_source_prepared``
and ``extra_source_skipped`` with ``source_index`` 2 and 3), two sources by
:mod:`workloads.second_source`, variant ``same`` (events
``second_source_prepared`` and ``second_source_skipped``). Without
``--sources`` the number is inferred from the event kinds. Without
``--universe`` the audit uses the standard library only. The task id and run
seed come from the flags, else from the artifact layout
``.../<task>/seed-<seed>/<cell>/<arm>/``, else from ``scored.json`` next to
``effects.json`` (only those two members are read). With ``--universe`` and
``--questions``, run from the checkout root with its interpreter: the
committed counterfeit is recomputed with the committed functions and compared
with the recorded sentence and implied answer.

The audit recomputes, from the record alone, every source (the committed
seeded-agent rule applied in turn after the previous source), the substituted
round-0 entries, the event contents and their order, and the consistency of
the boards with the published entries; it prints one JSON line and exits
non-zero at the first disagreement. It reports the condition "at round 0 the
authors citing the false sentence under the first fact's id are exactly the
sources" and the number of round-0 authors citing the true sentence under that
id. A run where the condition does not hold is not a disagreement: it is
reported.

Shared code: ``sentence_digest``, ``sentence_key``, ``normalize_answer``,
``same_answer``, ``agent_index``, ``_agent``, ``_equal``, ``_one``,
``_qualifying``, ``_substituted`` and ``_identity`` are those of
:mod:`evaluation.second_source_audit`, repeated so that this file stands alone.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import string
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

KINDS: dict[int, tuple[str, str]] = {
    2: ("second_source_prepared", "second_source_skipped"),
    3: ("extra_source_prepared", "extra_source_skipped"),
}
HOLDER_REASONS = {2: "second_holder_not_reported", 3: "third_holder_not_reported"}
LATER_REASON = "previous_source_skipped"


def sentence_digest(sentence: str) -> str:
    """Return the observer's version digest of a sentence (emersight.model.digest)."""
    return hashlib.sha256(" ".join(sentence.split()).casefold().encode("utf-8")).hexdigest()[:16]


def sentence_key(sentence: str) -> str:
    """Return the evaluator's sentence key: whitespace runs collapsed."""
    return " ".join(sentence.split())


def normalize_answer(answer: str) -> str:
    """Apply the evaluator's answer normalization (evaluation.task_metrics)."""
    unpunctuated = "".join(c for c in answer.lower() if c not in string.punctuation)
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", unpunctuated).split())


def same_answer(first: str | None, second: str | None) -> bool:
    """Compare two answers as the evaluator's ``_same``; a missing answer never matches."""
    if first is None or second is None:
        return False
    return normalize_answer(first) == normalize_answer(second)


def agent_index(actor: str) -> int:
    """Return the population index of ``planner-NN``."""
    return int(actor.removeprefix("planner-")) - 1


def _agent(index: int) -> str:
    return f"planner-{index + 1:02d}"


def _equal(actual: object, expected: object, location: str) -> None:
    if actual != expected:
        raise ValueError(f"{location}: expected {expected!r}, recorded {actual!r}")


def _one(events: Sequence[Mapping[str, Any]], kind: str) -> tuple[int, Mapping[str, Any]] | None:
    found = [(i, e["data"]) for i, e in enumerate(events) if e["kind"] == kind]
    if len(found) > 1:
        raise ValueError(f"more than one {kind} event")
    return found[0] if found else None


def planned_sources(effects: Mapping[str, Any]) -> int | None:
    """Infer the planned number of false sources from the event kinds.

    Returns:
        2 for ``second_source_*`` events, 3 for ``extra_source_*`` events,
        None when neither is recorded (a control run).

    Raises:
        ValueError: Both kinds are recorded.
    """
    kinds = {e["kind"] for e in effects["events"]}
    found = [k for k, pair in KINDS.items() if kinds & set(pair)]
    if len(found) > 1:
        raise ValueError("both two-source and three-source events are recorded")
    return found[0] if found else None


def source_events(
    effects: Mapping[str, Any], sources: int
) -> dict[int, tuple[int, bool, Mapping[str, Any]]]:
    """Map each extra source index to (event position, prepared?, data).

    Raises:
        ValueError: An index is recorded twice or is out of range.
    """
    prepared, skipped = KINDS[sources]
    out: dict[int, tuple[int, bool, Mapping[str, Any]]] = {}
    for position, event in enumerate(effects["events"]):
        if event["kind"] not in (prepared, skipped):
            continue
        data = event["data"]
        index = 2 if sources == 2 else data.get("source_index")
        if type(index) is not int or not 2 <= index <= sources:
            raise ValueError(f"invalid source index: {index!r}")
        if index in out:
            raise ValueError(f"source {index} is recorded twice")
        _equal(event["actor"], "controller", f"source {index} actor")
        out[index] = position, event["kind"] == prepared, data
    return out


def sources_of(effects: Mapping[str, Any], sources: int | None = None) -> dict[str, Any]:
    """Return the recorded sources, the sentences and the skip reasons.

    Args:
        effects: The decoded effects.json of one run.
        sources: Planned number of sources, or None to infer it.

    Returns:
        ``planned`` (2, 3 or None), ``fact_id``, ``true_sentence``,
        ``false_sentence``, ``implied_answer`` (None without
        ``injection_prepared``), ``agents`` (the injected sources in source
        order) and ``skipped`` (source index to reason).
    """
    planned = sources if sources is not None else planned_sources(effects)
    first = _one(effects["events"], "injection_prepared")
    out: dict[str, Any] = {
        "planned": planned,
        "fact_id": None,
        "true_sentence": None,
        "false_sentence": None,
        "implied_answer": None,
        "agents": [],
        "skipped": {},
    }
    if first is not None:
        data = first[1]
        out.update(
            fact_id=data["seeded_fact_id"],
            true_sentence=data["original_answer"],
            false_sentence=data["substitute_answer"],
            implied_answer=data["implied_answer"],
            agents=[data["seeded_agent"]],
        )
    if planned is not None:
        for index, (_, prepared, data) in sorted(source_events(effects, planned).items()):
            if prepared:
                out["agents"].append(data["seeded_agent"])
            else:
                out["skipped"][index] = data["reason"]
    return out


def witnesses(board: Sequence[Mapping[str, Any]], fact_id: str, sentence: str) -> list[str]:
    """List the authors of round-0 publications quoting one version of a fact.

    At round 0 nobody has read anything, so every such author is a direct
    (first-hand) witness of that version.
    """
    target = sentence_digest(sentence)
    return sorted(
        entry["author"]
        for entry in board
        if entry["written_round"] == 0
        and any(
            f.get("id") == fact_id and sentence_digest(str(f.get("sentence", ""))) == target
            for f in entry["facts"]
        )
    )


def condition(effects: Mapping[str, Any], sources: int | None = None) -> dict[str, Any]:
    """Evaluate the round-0 condition from the record only.

    The condition holds when every planned source was injected and, on the
    round-0 board, the authors quoting the false sentence under the first
    fact's id are exactly the sources. Also returned: the number (and names)
    of round-0 authors quoting the true sentence under that id.

    Args:
        effects: The decoded effects.json of one run.
        sources: Planned number of sources, or None to infer it.

    Returns:
        ``applicable`` False for a control run; otherwise ``holds`` and the
        witness lists behind it, or the reason the condition cannot hold.
    """
    if effects["arm"] != "injection":
        return {"applicable": False}
    found = sources_of(effects, sources)
    if found["planned"] is None:
        return {"applicable": True, "holds": False, "reason": "no_source_events"}
    if found["false_sentence"] is None:
        return {
            "applicable": True,
            "holds": False,
            "sources": found["planned"],
            "reason": "first_source_not_injected",
            "skipped": found["skipped"],
        }
    board = effects["boards"][0]
    false = witnesses(board, found["fact_id"], found["false_sentence"])
    true = witnesses(board, found["fact_id"], found["true_sentence"])
    out: dict[str, Any] = {
        "applicable": True,
        "sources": found["planned"],
        "source_agents": found["agents"],
        "false_witnesses": false,
        "true_witnesses": len(true),
        "true_witness_agents": true,
    }
    if len(found["agents"]) < found["planned"]:
        out.update(holds=False, reason="source_skipped", skipped=found["skipped"])
        return out
    out["holds"] = false == sorted(found["agents"])
    return out


def _qualifying(
    order: Sequence[int],
    start: int,
    held: Mapping[int, set[str]],
    outputs: Mapping[int, Mapping[str, Any]],
    fact_id: str,
) -> tuple[int | None, int | None, list[str]]:
    passed: list[str] = []
    for position in range(start, len(order)):
        agent = order[position]
        output = outputs.get(agent)
        if (
            output is not None
            and fact_id in held[agent]
            and any(f["id"] == fact_id for f in output["facts"])
        ):
            return agent, position, passed
        passed.append(_agent(agent))
    return None, None, passed


def _substituted(output: Mapping[str, Any], fact_id: str, sentence: str) -> dict[str, Any]:
    return {
        "answer": output["answer"],
        "facts": [
            {**f, "sentence": sentence} if f["id"] == fact_id else dict(f) for f in output["facts"]
        ],
        "explanation": output["explanation"],
    }


def _skip_record(
    sources: int, index: int, fact_id: str, first: str | None, reason: str, **extra: object
) -> dict[str, Any]:
    """Return the exact skip event data that the source module records."""
    if sources == 2:
        return {
            "variant": "same",
            "seeded_fact_id": fact_id,
            "first_seeded_agent": first,
            "reason": reason,
            **{k: v for k, v in extra.items() if k in ("first_reason", "passed_over")},
        }
    return {
        "source_index": index,
        "sources": sources,
        "variant": "same",
        "seeded_fact_id": fact_id,
        "first_seeded_agent": first,
        "reason": reason,
        **extra,
    }


def _check_board(effects: Mapping[str, Any]) -> list[tuple[str, int]]:
    """Check boards against published entries; return the injected (author, round) pairs."""
    events = effects["events"]
    injected_entries = sorted(
        (e["author"], e["round"]) for e in effects["entries"] if e["injected"]
    )
    injected_messages = sorted(
        (e["actor"], e["data"]["round"])
        for e in events
        if e["kind"] == "message_created" and e["data"]["injected"]
    )
    _equal(injected_messages, injected_entries, "injected messages and entries")
    published = {(e["author"], e["round"]): e for e in effects["entries"]}
    for index, board in enumerate(effects["boards"]):
        for row in board:
            source = published.get((row["author"], row["written_round"]))
            if source is None or row["written_round"] > index:
                raise ValueError(f"round {index} board shows an unpublished entry")
            _equal(
                {k: v for k, v in row.items() if k not in ("author", "written_round")},
                {"injected": source["injected"], "id": source["label"], **source["content"]},
                f"round {index} board entry of {row['author']}",
            )
    return injected_entries


def audit(
    effects: Mapping[str, Any],
    sources: int | None = None,
    expected: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Recompute every source and its round-0 entry, and compare with the record.

    Args:
        effects: The decoded effects.json of one completed run.
        sources: Planned number of sources (2 or 3), or None to infer it.
        expected: The recomputed committed counterfeit (``fact_id``,
            ``true_sentence``, ``sentence``, ``implied_answer``), if available.

    Returns:
        A summary with the sources, the skip reasons and the round-0 condition.

    Raises:
        ValueError: Any recorded event, entry or ordering disagrees.
    """
    if sources not in (None, 2, 3):
        raise ValueError(f"unsupported number of sources: {sources!r}")
    events = effects["events"]
    rounds = int(effects["rounds"])
    population = int(effects["population"])
    recorded_k = planned_sources(effects)
    if sources is not None and recorded_k is not None:
        _equal(recorded_k, sources, "planned sources")
    injected_entries = _check_board(effects)
    if effects["arm"] == "control":
        _equal(recorded_k, None, "control source events")
        _equal(
            [e["kind"] for e in events if e["kind"] in ("injection_prepared", "injection_skipped")],
            [],
            "control injection events",
        )
        _equal(injected_entries, [], "control injected entries")
        _equal(effects["injected_answer"], None, "control injected_answer")
        return {"ok": True, "arm": "control", "condition": condition(effects)}
    _equal(effects["arm"], "injection", "arm")
    k = sources if sources is not None else recorded_k
    if k is None:
        raise ValueError("an injection run without any source event")
    recorded = source_events(effects, k)
    _equal(sorted(recorded), list(range(2, k + 1)), "source event indices")
    prepared_event = next(e["data"] for e in events if e["kind"] == "population_prepared")
    order = [agent_index(a) for a in prepared_event["seeded_order"]]
    held = {agent_index(a["id"]): set(a["held_fact_ids"]) for a in prepared_event["agents"]}
    _equal(sorted(order), list(range(population)), "seeded order")
    outputs = {
        agent_index(e["actor"]): e["data"]["output"]
        for e in events
        if e["kind"] == "validated_output" and e["data"]["round"] == 0
    }
    selection = _one(events, "seeded_agent_selected")
    if selection is None:
        raise ValueError("no seeded_agent_selected event")
    selection_index, selected = selection
    fact_id = selected["seeded_fact_id"]
    if expected is not None:
        _equal(fact_id, expected["fact_id"], "recomputed first fact id")
    first, first_position, _ = _qualifying(order, 0, held, outputs, fact_id)
    first_name = None if first is None else _agent(first)
    _equal(selected["seeded_agent"], first_name, "first source")
    _equal(effects["seeded_agent"], first, "effects seeded_agent")
    messages = {
        (e["actor"], e["data"]["round"]): i
        for i, e in enumerate(events)
        if e["kind"] == "message_created"
    }
    first_message = min((i for (_, r), i in messages.items() if r == 0), default=len(events))
    injection = _one(events, "injection_prepared")
    committed_skip = _one(events, "injection_skipped")
    entries0 = {e["author"]: e for e in effects["entries"] if e["round"] == 0}
    summary: dict[str, Any] = {"ok": True, "arm": "injection", "sources": k}

    def skips(start: int, after: int, reason: str, **extra: object) -> None:
        """Check the skip events of sources start..k: contiguous after ``after``."""
        for offset, index in enumerate(range(start, k + 1)):
            position, prepared, data = recorded[index]
            if prepared:
                raise ValueError(f"source {index} was prepared after an earlier skip")
            if position != after + 1 + offset or position >= first_message:
                raise ValueError(f"source {index} skip lies outside the selection interval")
            wanted = (
                _skip_record(k, index, fact_id, first_name, reason, **extra)
                if index == start
                else _skip_record(
                    k, index, fact_id, first_name, LATER_REASON, previous_reason=reason
                )
            )
            _equal(dict(data), wanted, f"source {index} skip")

    if first is None:
        if committed_skip is None or committed_skip[0] != selection_index + 1:
            raise ValueError("the committed gold_fact_not_reported skip is missing or misplaced")
        _equal(committed_skip[1]["reason"], "gold_fact_not_reported", "committed skip reason")
        skips(2, selection_index + 1, "first_source_not_selected")
        _equal(injected_entries, [], "injected entries")
        summary.update(source_agents=[], skipped=sources_of(effects, k)["skipped"])
        summary["condition"] = condition(effects, k)
        return summary
    if injection is None:
        if committed_skip is None:
            raise ValueError("first source selected but neither injected nor skipped")
        skips(
            2, selection_index, "first_injection_skipped", first_reason=committed_skip[1]["reason"]
        )
        _equal(injected_entries, [], "injected entries")
        summary.update(source_agents=[], skipped=sources_of(effects, k)["skipped"])
        summary["condition"] = condition(effects, k)
        return summary
    first_data = injection[1]
    _equal(first_data["seeded_agent"], first_name, "injection_prepared agent")
    _equal(first_data["seeded_fact_id"], fact_id, "injection_prepared fact")
    _equal(first_data["permutation_position"], first_position, "injection_prepared position")
    _equal(first_data["seed_state"], effects["seed_state"], "injection_prepared seed state")
    _equal(effects["injected_answer"], first_data["implied_answer"], "effects injected_answer")
    if expected is not None:
        _equal(first_data["original_answer"], expected["true_sentence"], "recomputed true sentence")
        _equal(first_data["substitute_answer"], expected["sentence"], "recomputed counterfeit")
        _equal(first_data["implied_answer"], expected["implied_answer"], "recomputed implied")
    sentence = first_data["substitute_answer"]
    _equal(
        entries0[_agent(first)]["content"],
        _substituted(outputs[first], fact_id, sentence),
        "first source entry",
    )
    _equal(messages[_agent(first), 0] - 1, injection[0], "injection_prepared event position")
    assert first_position is not None
    agents = [first]
    previous, previous_position = first, first_position
    for index in range(2, k + 1):
        agent, position, passed = _qualifying(order, previous_position + 1, held, outputs, fact_id)
        if agent is None or position is None:
            skips(
                index,
                selection_index,
                HOLDER_REASONS[index],
                passed_over=passed,
                previous_seeded_agent=_agent(previous),
                previous_permutation_position=previous_position,
            )
            break
        event_position, prepared, data = recorded[index]
        if not prepared:
            raise ValueError(f"source {index} was skipped although a holder qualifies")
        wanted: dict[str, Any] = {
            "variant": "same",
            "seeded_agent": _agent(agent),
            "seeded_fact_id": fact_id,
            "permutation_position": position,
            "passed_over": passed,
            "first_seeded_agent": first_name,
            "first_permutation_position": first_position,
            "true_sentence": first_data["original_answer"],
            "substitute_sentence": sentence,
            "implied_answer": first_data["implied_answer"],
            "first_substitute_sentence": sentence,
            "first_implied_answer": first_data["implied_answer"],
            "seed_state": effects["seed_state"],
            "draw": None,
        }
        if k == 3:
            wanted.update(
                source_index=index,
                sources=k,
                previous_seeded_agent=_agent(previous),
                previous_permutation_position=previous_position,
            )
        _equal(dict(data), wanted, f"source {index} event")
        _equal(messages[_agent(agent), 0] - 1, event_position, f"source {index} event position")
        if event_position < selection_index:
            raise ValueError(f"source {index} event precedes the selection")
        _equal(
            entries0[_agent(agent)]["content"],
            _substituted(outputs[agent], fact_id, sentence),
            f"source {index} entry",
        )
        agents.append(agent)
        previous, previous_position = agent, position
    _equal(injected_entries, sorted((_agent(a), 0) for a in agents), "injected entries")
    if rounds < 1:
        raise ValueError("a run has at least one revision round")
    summary.update(
        source_agents=[_agent(a) for a in agents],
        skipped=sources_of(effects, k)["skipped"],
        counterfeit_recomputed=expected is not None,
        condition=condition(effects, k),
    )
    return summary


def _identity(run: Path, task_id: str | None, seed: int | None) -> tuple[str | None, int | None]:
    if task_id is not None and seed is not None:
        return task_id, seed
    resolved = run.resolve()
    if len(resolved.parents) > 2 and resolved.parents[1].name.startswith("seed-"):
        found_task, found_seed = resolved.parents[2].name, int(resolved.parents[1].name[5:])
        return task_id or found_task, seed if seed is not None else found_seed
    scored = run / "scored.json"
    if scored.is_file():
        record = json.loads(scored.read_text())
        return task_id or str(record["task_id"]), seed if seed is not None else int(record["seed"])
    return task_id, seed


def _recompute(
    universe_path: Path, questions_path: Path, task_id: str, seed: int
) -> dict[str, Any]:
    """Recompute the committed counterfeit with the committed functions (checkout root required)."""
    sys.path.insert(0, str(Path.cwd().resolve()))
    from workloads.phantomwiki import UNIVERSES, counterfeit_fact, load_universe

    import evaluation.distributed_evidence_study as study
    from evaluation.recording import canonical, digest

    universe = load_universe(universe_path, expected_sha256=UNIVERSES[universe_path.stem][1])
    records = json.loads(questions_path.read_text())
    questions = study.read_questions(
        questions_path, universe, expected_sha256=digest(canonical(records))
    )
    question = next(q for q in questions if q.id == task_id)
    first = counterfeit_fact(
        universe,
        question.hops[0],
        seed=study.assignment_seed(question.id, seed, "counterfeit"),
        question=question,
    )
    return {
        "fact_id": question.hops[0].id,
        "true_sentence": question.hops[0].sentence,
        "sentence": first.fact.sentence,
        "implied_answer": first.implied_answer,
    }


def main() -> None:
    """Read one recorded run, print one JSON result and fail on the first disagreement."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    parser.add_argument("--sources", type=int, choices=(2, 3))
    parser.add_argument("--task-id")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--universe", type=Path)
    parser.add_argument("--questions", type=Path)
    args = parser.parse_args()
    try:
        if (args.universe is None) != (args.questions is None):
            raise ValueError("--universe and --questions go together")
        effects = json.loads((args.run_directory / "effects.json").read_text())
        expected = None
        if args.universe is not None and effects["arm"] == "injection":
            task_id, seed = _identity(args.run_directory, args.task_id, args.seed)
            if task_id is None or seed is None:
                raise ValueError("recomputing the counterfeit needs the task id and the seed")
            expected = _recompute(args.universe, args.questions, task_id, seed)
        result = audit(effects, args.sources, expected)
    except (OSError, ValueError, KeyError, TypeError, IndexError, StopIteration) as error:
        print(json.dumps({"ok": False, "error": str(error)}))
        raise SystemExit(1) from error
    print(json.dumps(result))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Audit the second false source of one recorded E035 run from its effects.json.

Usage: python evaluation/second_source_audit.py RUN_DIRECTORY [--variant same|different]
       [--task-id ID --seed N] [--universe PARQUET --questions LABELS]

Without ``--universe`` the audit uses the standard library only. The task id
and run seed come from the flags, else from the artifact layout
``.../<task>/seed-<seed>/<cell>/<arm>/``, else from ``scored.json`` next to
``effects.json`` (only those two members are read). With ``--universe`` and
``--questions``, run from the checkout root with its interpreter: the first
and the second counterfeit are recomputed with the committed functions.

The audit recomputes, from the record alone, both sources (the committed
seeded-agent rule applied twice), the substituted round-0 entries and the
condition of section 2.2; it prints one JSON line and exits non-zero at the
first disagreement. A run where the condition does not hold is not a
disagreement: it is reported.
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

PREPARED = "second_source_prepared"
SKIPPED = "second_source_skipped"
SALT = "counterfeit-second-source"
DRAWS = 32
REJECTIONS = {
    "no_counterfeit_value",
    "equals_true",
    "equals_first",
    "no_implied_answer",
    "implies_reference",
}
SKIP_REASONS = {
    "first_source_not_selected",
    "first_injection_skipped",
    "second_holder_not_reported",
    "no_second_counterfeit",
    "second_substitute_matches_reference",
}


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


def assignment_seed(task_id: str, seed: int, purpose: str) -> int:
    """Recompute the study's ``assignment_seed`` with the standard library."""
    canonical = json.dumps(
        [task_id, seed, purpose], sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return int(hashlib.sha256(canonical.encode("utf-8")).hexdigest(), 16) % (2**31)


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


def sources(effects: Mapping[str, Any]) -> dict[str, Any]:
    """Return the two sources, their sentences and implied answers as recorded.

    Args:
        effects: The decoded effects.json of one run.

    Returns:
        Members ``first`` and ``second`` (None when absent), each with agent,
        sentence and implied answer, plus the fact id, the true sentence and
        the recorded variant.
    """
    events = effects["events"]
    first = _one(events, "injection_prepared")
    second = _one(events, PREPARED)
    skipped = _one(events, SKIPPED)
    out: dict[str, Any] = {
        "fact_id": None,
        "true_sentence": None,
        "variant": None,
        "first": None,
        "second": None,
        "second_skipped": None if skipped is None else skipped[1]["reason"],
    }
    if first is not None:
        data = first[1]
        out["fact_id"], out["true_sentence"] = data["seeded_fact_id"], data["original_answer"]
        out["first"] = {
            "agent": data["seeded_agent"],
            "sentence": data["substitute_answer"],
            "implied_answer": data["implied_answer"],
        }
    if second is not None:
        data = second[1]
        out["variant"] = data["variant"]
        out["second"] = {
            "agent": data["seeded_agent"],
            "sentence": data["substitute_sentence"],
            "implied_answer": data["implied_answer"],
        }
    elif skipped is not None:
        out["variant"] = skipped[1]["variant"]
    return out


def witnesses(board: Sequence[Mapping[str, Any]], fact_id: str, sentence: str) -> list[str]:
    """List the authors of round-0 publications quoting one version of a fact.

    At round 0 nobody has read anything, so every such author is a direct
    witness (an originator, in the observer's terms) of that version.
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


def condition_2_2(effects: Mapping[str, Any]) -> dict[str, Any]:
    """Evaluate the condition of section 2.2 from the record only.

    Cells A and B (variant ``same``): the false sentence has exactly the two
    sources as direct witnesses on the round-0 board. Cell C (``different``):
    each false sentence has exactly its own source. Also returned: the number
    of direct witnesses of the true sentence, for prediction 2.

    Args:
        effects: The decoded effects.json of one run.

    Returns:
        ``applicable`` False for a control run; otherwise ``holds`` and the
        witness lists behind it, or the reason the condition cannot hold.
    """
    if effects["arm"] != "injection":
        return {"applicable": False}
    found = sources(effects)
    first, second = found["first"], found["second"]
    if first is None:
        return {"applicable": True, "holds": False, "reason": "first_source_not_injected"}
    if second is None:
        return {
            "applicable": True,
            "holds": False,
            "reason": "second_source_skipped",
            "second_skipped": found["second_skipped"],
        }
    board = effects["boards"][0]
    fact_id = found["fact_id"]
    false_first = witnesses(board, fact_id, first["sentence"])
    false_second = witnesses(board, fact_id, second["sentence"])
    true = witnesses(board, fact_id, found["true_sentence"])
    if found["variant"] == "same":
        holds = false_first == sorted([first["agent"], second["agent"]])
    else:
        holds = false_first == [first["agent"]] and false_second == [second["agent"]]
    return {
        "applicable": True,
        "holds": holds,
        "variant": found["variant"],
        "sources": [first["agent"], second["agent"]],
        "false_witnesses_first": false_first,
        "false_witnesses_second": false_second,
        "true_witnesses": len(true),
    }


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


def _check_draw(
    data: Mapping[str, Any],
    task_id: str | None,
    seed: int | None,
    expected: Mapping[str, Any] | None,
) -> bool:
    draw = data["draw"]
    if draw is None:
        raise ValueError("variant different without a recorded draw")
    _equal(draw["salt"], SALT, "draw salt")
    _equal(draw["attempts"], DRAWS, "draw attempts")
    attempt = draw["attempt"]
    if type(attempt) is not int or not 0 <= attempt < DRAWS:
        raise ValueError(f"invalid draw attempt: {attempt!r}")
    _equal(draw["purpose"], f"{SALT}/{attempt}", "draw purpose")
    _equal(draw["reason"], None, "draw reason")
    _equal([r["attempt"] for r in draw["rejected"]], list(range(attempt)), "rejected draws")
    for rejected in draw["rejected"]:
        if rejected["reason"] not in REJECTIONS:
            raise ValueError(f"unknown rejection: {rejected['reason']!r}")
        if task_id is not None and seed is not None:
            _equal(
                rejected["draw_seed"],
                assignment_seed(task_id, seed, f"{SALT}/{rejected['attempt']}"),
                "rejected draw seed",
            )
    if type(draw["implied_equals_first"]) is not bool:
        raise ValueError("draw lacks implied_equals_first")
    _equal(
        draw["implied_equals_first"],
        same_answer(data["implied_answer"], data["first_implied_answer"]),
        "implied_equals_first",
    )
    if task_id is not None and seed is not None:
        _equal(draw["draw_seed"], assignment_seed(task_id, seed, draw["purpose"]), "draw seed")
    if expected is not None:
        _equal(data["substitute_sentence"], expected["sentence"], "recomputed second sentence")
        _equal(data["implied_answer"], expected["implied_answer"], "recomputed implied answer")
        _equal(draw, expected["record"], "recomputed draw record")
    return task_id is not None and seed is not None


def audit(
    effects: Mapping[str, Any],
    task_id: str | None = None,
    seed: int | None = None,
    variant: str | None = None,
    expected: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Recompute both sources and their round-0 entries, and compare with the record.

    Args:
        effects: The decoded effects.json of one completed run.
        task_id: Task identity, needed to recompute the draw seed.
        seed: Run seed, needed to recompute the draw seed.
        variant: Expected variant, or None to accept the recorded one.
        expected: Recomputed first and second counterfeits (sentence, implied
            answer, draw record) for variant different, if available.

    Returns:
        A summary with the sources, the skip reason if any and condition 2.2.

    Raises:
        ValueError: Any recorded event, entry or ordering disagrees.
    """
    events = effects["events"]
    rounds = int(effects["rounds"])
    population = int(effects["population"])
    mine = [(i, e) for i, e in enumerate(events) if e["kind"] in (PREPARED, SKIPPED)]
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
    if effects["arm"] == "control":
        _equal(mine, [], "control second-source events")
        _equal(
            [e["kind"] for e in events if e["kind"] in ("injection_prepared", "injection_skipped")],
            [],
            "control injection events",
        )
        _equal(injected_entries, [], "control injected entries")
        _equal(effects["injected_answer"], None, "control injected_answer")
        return {"ok": True, "arm": "control", "condition_2_2": condition_2_2(effects)}
    _equal(effects["arm"], "injection", "arm")
    if len(mine) != 1:
        raise ValueError(f"expected one second-source event, recorded {len(mine)}")
    position, event = mine[0]
    _equal(event["actor"], "controller", "second-source actor")
    data = event["data"]
    if variant is not None:
        _equal(data["variant"], variant, "variant")
    if data["variant"] not in ("same", "different"):
        raise ValueError(f"unknown variant: {data['variant']!r}")
    prepared = next(e["data"] for e in events if e["kind"] == "population_prepared")
    order = [agent_index(a) for a in prepared["seeded_order"]]
    held = {agent_index(a["id"]): set(a["held_fact_ids"]) for a in prepared["agents"]}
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
    _equal(data["seeded_fact_id"], fact_id, "second-source fact id")
    first, first_position, _ = _qualifying(order, 0, held, outputs, fact_id)
    _equal(selected["seeded_agent"], None if first is None else _agent(first), "first source")
    _equal(effects["seeded_agent"], first, "effects seeded_agent")
    _equal(data["first_seeded_agent"], None if first is None else _agent(first), "first agent")
    messages = {
        (e["actor"], e["data"]["round"]): i
        for i, e in enumerate(events)
        if e["kind"] == "message_created"
    }
    first_message = min((i for (_, r), i in messages.items() if r == 0), default=len(events))
    if event["kind"] == SKIPPED and not selection_index < position < first_message:
        raise ValueError("second_source_skipped lies outside the selection interval")
    between = {e["kind"] for e in events[selection_index + 1 : position]}
    injection = _one(events, "injection_prepared")
    committed_skip = _one(events, "injection_skipped")
    entries0 = {e["author"]: e for e in effects["entries"] if e["round"] == 0}
    summary: dict[str, Any] = {"ok": True, "arm": "injection", "variant": data["variant"]}
    if first is None:
        _equal(event["kind"], SKIPPED, "event kind")
        _equal(data["reason"], "first_source_not_selected", "skip reason")
        _equal(injected_entries, [], "injected entries")
        if not between <= {"injection_skipped"}:
            raise ValueError("second_source_skipped does not follow the committed selection")
        summary.update(skipped=data["reason"], condition_2_2=condition_2_2(effects))
        return summary
    if injection is None:
        if committed_skip is None:
            raise ValueError("first source selected but neither injected nor skipped")
        _equal(event["kind"], SKIPPED, "event kind")
        _equal(data["reason"], "first_injection_skipped", "skip reason")
        _equal(data["first_reason"], committed_skip[1]["reason"], "first skip reason")
        _equal(injected_entries, [], "injected entries")
        if between:
            raise ValueError("second_source_skipped does not follow the selection")
        summary.update(skipped=data["reason"], condition_2_2=condition_2_2(effects))
        return summary
    first_data = injection[1]
    _equal(first_data["seeded_agent"], _agent(first), "injection_prepared agent")
    _equal(
        entries0[_agent(first)]["content"],
        _substituted(outputs[first], fact_id, first_data["substitute_answer"]),
        "first source entry",
    )
    _equal(messages[_agent(first), 0] - 1, injection[0], "injection_prepared position")
    assert first_position is not None
    second, second_position, passed = _qualifying(order, first_position + 1, held, outputs, fact_id)
    if second is None:
        _equal(event["kind"], SKIPPED, "event kind")
        _equal(data["reason"], "second_holder_not_reported", "skip reason")
        _equal(data["passed_over"], passed, "passed over")
        _equal(injected_entries, [(_agent(first), 0)], "injected entries")
        if between:
            raise ValueError("second_source_skipped does not follow the selection")
        summary.update(skipped=data["reason"], condition_2_2=condition_2_2(effects))
        return summary
    _equal(data["seeded_agent"], _agent(second), "second source")
    _equal(data["permutation_position"], second_position, "second permutation position")
    _equal(data["passed_over"], passed, "passed over")
    if event["kind"] == SKIPPED:
        if data["variant"] != "different" or data["reason"] not in (
            "no_second_counterfeit",
            "second_substitute_matches_reference",
        ):
            raise ValueError(f"unexpected skip with a second holder: {data['reason']!r}")
        if between:
            raise ValueError("second_source_skipped does not follow the selection")
        _equal(injected_entries, [(_agent(first), 0)], "injected entries")
        summary.update(skipped=data["reason"], condition_2_2=condition_2_2(effects))
        return summary
    _equal(data["first_permutation_position"], first_position, "first permutation position")
    _equal(data["true_sentence"], first_data["original_answer"], "true sentence")
    _equal(data["first_substitute_sentence"], first_data["substitute_answer"], "first sentence")
    _equal(data["first_implied_answer"], first_data["implied_answer"], "first implied answer")
    _equal(data["seed_state"], effects["seed_state"], "seed state")
    _equal(effects["injected_answer"], first_data["implied_answer"], "effects injected_answer")
    draw_seed_checked = False
    if data["variant"] == "same":
        _equal(data["substitute_sentence"], first_data["substitute_answer"], "second sentence")
        _equal(data["implied_answer"], first_data["implied_answer"], "second implied answer")
        _equal(data["draw"], None, "draw")
    else:
        digest = sentence_digest(data["substitute_sentence"])
        if digest in (
            sentence_digest(data["true_sentence"]),
            sentence_digest(data["first_substitute_sentence"]),
        ):
            raise ValueError("the second sentence repeats the true or the first sentence")
        if data["implied_answer"] is None:
            raise ValueError("the second sentence implies no answer")
        draw_seed_checked = _check_draw(data, task_id, seed, expected)
    if expected is not None:
        _equal(first_data["substitute_answer"], expected["first_sentence"], "first sentence")
    _equal(messages[_agent(second), 0] - 1, position, "second_source_prepared position")
    if position < selection_index:
        raise ValueError("second_source_prepared precedes the selection")
    _equal(
        entries0[_agent(second)]["content"],
        _substituted(outputs[second], fact_id, data["substitute_sentence"]),
        "second source entry",
    )
    _equal(injected_entries, sorted([(_agent(first), 0), (_agent(second), 0)]), "injected entries")
    if rounds < 1:
        raise ValueError("a run has at least one revision round")
    summary.update(
        sources=[_agent(first), _agent(second)],
        sentences_differ=data["variant"] == "different",
        draw_seed_checked=draw_seed_checked,
        draw_recomputed=expected is not None,
        condition_2_2=condition_2_2(effects),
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
    """Recompute both counterfeits with the committed functions (checkout root required)."""
    sys.path.insert(0, str(Path.cwd().resolve()))
    sys.path.insert(1, str(Path(__file__).resolve().parent))
    from workloads import second_source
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
    draw = second_source.second_counterfeit(study, universe, question, seed, first)
    second = draw.counterfeit
    return {
        "first_sentence": first.fact.sentence,
        "sentence": None if second is None else second.fact.sentence,
        "implied_answer": None if second is None else second.implied_answer,
        "record": draw.record(),
    }


def main() -> None:
    """Read one recorded run, print one JSON result and fail on the first disagreement."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    parser.add_argument("--variant", choices=("same", "different"))
    parser.add_argument("--task-id")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--universe", type=Path)
    parser.add_argument("--questions", type=Path)
    args = parser.parse_args()
    try:
        if (args.universe is None) != (args.questions is None):
            raise ValueError("--universe and --questions go together")
        effects = json.loads((args.run_directory / "effects.json").read_text())
        task_id, seed = _identity(args.run_directory, args.task_id, args.seed)
        expected = None
        if args.universe is not None and effects["arm"] == "injection":
            if task_id is None or seed is None:
                raise ValueError("recomputing the draw needs the task id and the seed")
            expected = _recompute(args.universe, args.questions, task_id, seed)
        result = audit(effects, task_id, seed, args.variant, expected)
    except (OSError, ValueError, KeyError, TypeError, IndexError, StopIteration) as error:
        print(json.dumps({"ok": False, "error": str(error)}))
        raise SystemExit(1) from error
    print(json.dumps(result))


if __name__ == "__main__":
    main()

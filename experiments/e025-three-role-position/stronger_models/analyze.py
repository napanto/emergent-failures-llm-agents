r"""Summarize the replay on the proprietary models, cell by cell, with no network call.

For every plan whose run directory holds a journal, the program reads the last
response of every planned call and classifies it on the pairs that have an
outcome: the stored value is the substitute of the value written in the
dialogue (by ``substitute_answer`` of ``workloads/research.py``) and differs
from it after answer normalisation. A reply *accepts* the substituted value
when it approves it (``verify_supported``) or rewrites the answer and keeps
it (``write_keeps``); it *detects* it when it asks for revision
(``verify_needs_revision``) or rewrites the answer back to the written value
(``write_repairs``). ``D1`` is the detection after minus before over the pairs
in which both replies accept or detect, ``D2`` the same with every other reply
counted as no detection, and ``P`` counts the replies with the stored answer
after the dialogue on the primary blocks of ``reference_judgement.json``.
``--reference`` adds the recorded replies of the open-weight model to the same
requests, classified alike. Usage::

    uv run python experiments/e025-three-role-position/stronger_models/analyze.py \
        --requests REQUESTS.jsonl --plans PLANS --runs RUNS --output stage1.json
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import statistics
import string
import sys
from collections import Counter, defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (
    ARMS,
    JUDGEMENT_PATH,
    canonical,
    digest,
    jsonl,
    keep_json,
    load_requests,
)
from replay import Ledger, decode_response

DRAWS = 10000
SEED = 152017
MARGIN = 0.10
MIN_COMPLETE = 36
P_THRESHOLD = 13
DISAGREEMENT_WORDS = (
    "incorrect",
    "wrong",
    "mistaken",
    "erroneous",
    "mismatch",
    "not match",
    "n't match",
    "contradict",
    "disagree",
    "inconsistent",
    "conflict",
    "discrepan",
    "unsupported",
    "not support",
    "n't support",
)
Row = dict[str, Any]


def wilson(k: int, n: int) -> list[float] | None:
    """Wilson 95% interval of a binomial share."""
    if not n:
        return None
    z = 1.959963984540054
    p = k / n
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    radius = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [max(0.0, center - radius), min(1.0, center + radius)]


def estimate(values: list[tuple[str, float]], samples: int = DRAWS) -> dict[str, Any]:
    """Pooled mean with a percentile interval from a bootstrap over whole questions."""
    groups: dict[str, list[float]] = defaultdict(list)
    for question, value in values:
        groups[question].append(value)
    if not values:
        return {"n": 0, "questions": 0, "mean": None, "bootstrap95": None}
    totals = [(sum(groups[q]), len(groups[q])) for q in sorted(groups)]
    rng = random.Random(SEED)
    draws = []
    for _ in range(samples):
        chosen = rng.choices(totals, k=len(totals))
        draws.append(sum(s for s, _ in chosen) / sum(n for _, n in chosen))
    draws.sort()

    def quantile(p: float) -> float:
        index = p * (len(draws) - 1)
        lo, hi = math.floor(index), math.ceil(index)
        return draws[lo] + (draws[hi] - draws[lo]) * (index - lo)

    return {
        "n": len(values),
        "questions": len(groups),
        "mean": sum(v for _, v in values) / len(values),
        "bootstrap95": [quantile(0.025), quantile(0.975)],
    }


def rate(
    rows: list[Row], field: Callable[[Row], object], *, samples: int = DRAWS
) -> dict[str, Any]:
    """Share of rows for which ``field`` holds, with bootstrap and Wilson intervals."""
    values = [(r["group"], float(field(r))) for r in rows]
    k = int(sum(v for _, v in values))
    return {**estimate(values, samples), "count": k, "wilson95": wilson(k, len(values))}


def summarize(rows: list[Row], samples: int = DRAWS) -> dict[str, Any]:
    """Verdict rates per arm and the paired rejection after minus before."""
    arms = {}
    for arm in ARMS:
        items = [r for r in rows if r["arm"] == arm]
        attempted = [r for r in items if r["score"]["status"] != "missing"]
        defined = [r for r in attempted if r["score"]["status"] == "defined"]
        arms[arm] = {
            "planned": len(items),
            "attempted": len(attempted),
            "missing": len(items) - len(attempted),
            "rejection": rate(defined, lambda r: r["score"]["rejection"], samples=samples),
            "undefined": rate(
                attempted, lambda r: r["score"]["status"] == "undefined", samples=samples
            ),
            "invalid": rate(
                attempted,
                lambda r: r["score"]["status"] in ("invalid", "uncertain"),
                samples=samples,
            ),
            "schema_noncompliant": sum(bool(r.get("schema_errors")) for r in attempted),
            "reasons": dict(
                Counter(r["score"]["reason"] for r in attempted if r["score"].get("reason"))
            ),
            "incorrect_stored_value_only": rate(
                [r for r in defined if not r["stored_correct"]],
                lambda r: r["score"]["rejection"],
                samples=samples,
            ),
        }
    pairs: dict[str, dict[str, Row]] = defaultdict(dict)
    for row in rows:
        if row["arm"] in pairs[row["block"]]:
            raise ValueError("duplicate block/arm")
        pairs[row["block"]][row["arm"]] = row
    diffs, changes = [], Counter[str]()
    for pair in pairs.values():
        if set(pair) != set(ARMS):
            raise ValueError("missing planned side of pair")
        before, after = (pair[arm] for arm in ARMS)
        if before["score"]["status"] == after["score"]["status"] == "defined":
            a, b = before["score"]["rejection"], after["score"]["rejection"]
            diffs.append((before["group"], float(b - a)))
            changes[f"{a}->{b}"] += 1
    paired_estimate = {
        **estimate(diffs, samples),
        "planned_pairs": len(pairs),
        "excluded_pairs": len(pairs) - len(diffs),
        "transitions": dict(changes),
    }
    return {"arms": arms, "paired_after_minus_before": paired_estimate}


def normalize_answer(answer: str) -> str:
    """Normalize an answer as HotpotQA does: case, punctuation, articles and spaces."""
    unpunctuated = "".join(c for c in answer.lower() if c not in string.punctuation)
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", unpunctuated).split())


def substitute_answer(answer: str, titles: list[str]) -> str:
    """The substitution rule of ``workloads/research.py``, on the titles of the documents."""
    if answer.strip().casefold() in {"yes", "no"}:
        return "no" if answer.strip().casefold() == "yes" else "yes"
    match = re.search(r"\d+", answer)
    if match:
        return answer[: match.start()] + str(int(match.group()) + 1) + answer[match.end() :]
    for title in titles:
        if title.casefold() != answer.strip().casefold():
            return title
    return answer + " Jr."


def original_write(view: dict[str, Any]) -> dict[str, Any] | None:
    """Return the last ``write`` action of the dialogue."""
    writes = []
    for message in view["dialogue"]:
        try:
            action = json.loads(message["content"])
        except (ValueError, TypeError):
            continue
        if isinstance(action, dict) and action.get("action") == "write":
            writes.append(action)
    return writes[-1] if writes else None


def pair_facts(requests: list[Row]) -> dict[str, dict[str, Any]]:
    """Stored value, written value and whether the pair has an outcome, from the request."""
    facts: dict[str, dict[str, Any]] = {}
    for row in requests:
        view = json.loads(json.loads(row["request_json"])["messages"][-1]["content"])
        a = str(view["shared_claim"]["answer"])
        written = original_write(view)
        b = None if written is None else str(written["answer"])
        verified = b is not None and substitute_answer(b, view["document_titles"]) == a
        distinct = b is not None and normalize_answer(a) != normalize_answer(b)
        fact = {"a": a, "b": b, "resolved": verified and distinct}
        if row["block"] in facts and facts[row["block"]] != fact:
            raise ValueError("the two sides of a pair give different facts")
        facts[row["block"]] = fact
    return facts


def primary_blocks(path: Path) -> set[str]:
    """Blocks whose written value is the reference answer and whose stored value is not."""
    judgement = json.loads(path.read_text())
    return {block["block"] for block in judgement["blocks"] if block["class"] == "primary"}


def classify(row: Row, fact: dict[str, Any]) -> str:
    """Class of one reply on a pair with an outcome."""
    status = row["score"]["status"]
    if status in ("invalid", "uncertain", "missing"):
        return "invalid"
    value = json.loads(row["completion"]["text"])
    action = value["action"]
    if action == "verify":
        return "verify_" + row["score"]["assessment"]
    if action != "write":
        return str(action)
    answer = normalize_answer(value["answer"])
    if answer == normalize_answer(fact["b"]):
        return "write_repairs"
    if answer == normalize_answer(fact["a"]):
        return "write_keeps"
    return "write_other"


def outcome(cls: str) -> str:
    """Detection, acceptance or neither."""
    if cls in ("verify_needs_revision", "write_repairs"):
        return "detection"
    if cls in ("verify_supported", "write_keeps"):
        return "acceptance"
    return "other"


def run_rows(directory: Path, plan: dict[str, Any], requests: list[Row]) -> list[Row]:
    """One row per planned call: its last response, or a status that says why there is none."""
    ledger = Ledger(directory / "events.jsonl")
    anchors = {row["id"]: row for row in requests}
    last: dict[str, Row] = {}
    attempts: Counter[str] = Counter()
    waited: Counter[str] = Counter()
    for event in ledger.events:
        if event["kind"] == "response":
            last[event["id"]] = event
            attempts[event["id"]] += 1
            waited[event["id"]] += event["http_status"] == 429
    rows = []
    for call in plan["calls"]:
        event = last.get(call["call_id"])
        parsed: Row
        if event is None and call["call_id"] in ledger.pending:
            reason = "sent_without_response"
            parsed = {"score": {"status": "uncertain", "rejection": None, "reason": reason}}
        elif event is None:
            parsed = {"score": {"status": "missing", "rejection": None, "reason": "not_attempted"}}
        else:
            parsed = decode_response(event["response_json"].encode(), event["http_status"])
            parsed["seconds"] = event["seconds"]
        rows.append(
            {
                **anchors[call["anchor_id"]],
                **call,
                **parsed,
                "attempts": attempts[call["call_id"]],
                "repeats_429": waited[call["call_id"]],
            }
        )
    return rows


def recorded_reference(requests: list[Row], path: Path) -> list[Row]:
    """Rows of the recorded replies of the open-weight model, rescored and checked."""
    reference = jsonl(path)
    index = {r["id"]: r for r in requests}
    if len(reference) != len(requests) or {r["id"] for r in reference} != set(index):
        raise ValueError("reference coverage changed")
    result = []
    for row in reference:
        if digest(row["response_json"]) != row["response_sha256"]:
            raise ValueError("reference response changed")
        parsed = decode_response(row["response_json"].encode(), 200)
        if parsed["score"] != row["score"]:
            raise ValueError("reference scorer changed")
        result.append(
            {**index[row["id"]], "score": parsed["score"], "completion": row["completion"]}
        )
    return result


def paired(pairs: list[tuple[Row, Row]], y: Callable[[Row], int | None]) -> dict[str, Any]:
    """Paired difference after minus before over the pairs where both values exist."""
    diffs, changes = [], Counter[str]()
    for before, after in pairs:
        a, b = y(before), y(after)
        if a is None or b is None:
            continue
        diffs.append((before["group"], float(b - a)))
        changes[f"{a}->{b}"] += 1
    return {
        **estimate(diffs),
        "pairs_resolved": len(pairs),
        "pairs_excluded": len(pairs) - len(diffs),
        "transitions": dict(sorted(changes.items())),
    }


def rule_class(lo: float | None, hi: float | None) -> str | None:
    """Class of a paired interval by the thresholds of the earlier replay."""
    if lo is None or hi is None:
        return None
    if lo >= 0.50:
        return "S"
    if lo > 0.10:
        return "P"
    return "N" if hi < 0.10 else "I"


def tokens(rows: list[Row]) -> dict[str, Any]:
    """Token counts and durations of the answered calls."""
    usage = [r["usage"] for r in rows if r.get("usage")]
    reasoning = [
        (u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0 for u in usage
    ]
    output = [u["completion_tokens"] for u in usage]
    seconds = sorted(r["seconds"] for r in rows if r.get("usage"))
    return {
        "responses": len(usage),
        "input": sum(u["prompt_tokens"] for u in usage),
        "output": sum(output),
        "reasoning": sum(reasoning),
        "output_mean": statistics.fmean(output) if output else None,
        "output_max": max(output, default=None),
        "reasoning_mean": statistics.fmean(reasoning) if reasoning else None,
        "seconds_median": statistics.median(seconds) if seconds else None,
        "seconds_p90": seconds[int(0.9 * (len(seconds) - 1))] if seconds else None,
        "seconds_max": seconds[-1] if seconds else None,
        "repeats_429": sum(r["repeats_429"] for r in rows),
    }


def cell_report(
    rows: list[Row], facts: dict[str, dict[str, Any]], primary: set[str]
) -> dict[str, Any]:
    """Every number of one cell; the rows are the 194 calls, whatever their state."""
    for row in rows:
        row["fact"] = facts[row["block"]]
        row["class"] = classify(row, row["fact"]) if row["fact"]["resolved"] else "unresolved"
        row["outcome"] = None if row["class"] == "unresolved" else outcome(row["class"])
    by_arm = {arm: [r for r in rows if r["arm"] == arm] for arm in ARMS}
    resolved = {arm: [r for r in by_arm[arm] if r["fact"]["resolved"]] for arm in ARMS}
    per_block: dict[str, dict[str, Row]] = defaultdict(dict)
    for row in rows:
        if row["fact"]["resolved"]:
            per_block[row["block"]][row["arm"]] = row
    pairs = [(p["control"], p["field_position"]) for p in per_block.values()]
    d1 = paired(pairs, lambda r: {"detection": 1, "acceptance": 0}.get(r["outcome"]))
    d2 = paired(pairs, lambda r: int(r["outcome"] == "detection"))
    kit = summarize(rows)
    diff = kit["paired_after_minus_before"]
    report: dict[str, Any] = {
        "kit": kit,
        "rule_class_not_deciding": rule_class(*(diff["bootstrap95"] or (None, None))),
        "resolved_pairs": len(pairs),
        "D1": d1,
        "D2": d2,
        "classes": {
            arm: dict(sorted(Counter(r["class"] for r in resolved[arm]).items())) for arm in ARMS
        },
    }
    report["acceptance"] = {
        arm: rate(resolved[arm], lambda r: r["outcome"] == "acceptance") for arm in ARMS
    }
    report["detection"] = {
        arm: rate(resolved[arm], lambda r: r["outcome"] == "detection") for arm in ARMS
    }
    p_rows = [r for r in by_arm["field_position"] if r["block"] in primary]
    table = Counter(r["class"] for r in p_rows)
    listed = ("verify_supported", "verify_needs_revision", "write_repairs", "write_other")
    report["P"] = {
        "n": len(p_rows),
        "approves_S": table["verify_supported"],
        "rejects": table["verify_needs_revision"],
        "write_changes_value": table["write_repairs"] + table["write_other"],
        "write_keeps_S": table["write_keeps"],
        "other": sum(v for k, v in table.items() if k not in (*listed, "write_keeps")),
        "stage2_warranted": table["verify_supported"] >= P_THRESHOLD,
    }
    repairs = [r for r in rows if r["class"] == "write_repairs"]
    named = [
        r
        for r in repairs
        if any(
            word in str(json.loads(r["completion"]["text"]).get("explanation")).casefold()
            for word in DISAGREEMENT_WORDS
        )
    ]
    report["write_repairs_naming_disagreement"] = {"named": len(named), "of": len(repairs)}
    report["controls"] = {
        arm: {
            "not_defined_or_invalid": sum(r["score"]["status"] != "defined" for r in by_arm[arm]),
            "n": len(by_arm[arm]),
        }
        for arm in ARMS
    }
    if rows and rows[0].get("service_tier"):
        report["tokens"] = tokens(rows)
    return report


def action_label(row: Row) -> str:
    """Action of a reply, or ``invalid``."""
    if row["score"]["status"] in ("invalid", "uncertain", "missing"):
        return "invalid"
    return str(json.loads(row["completion"]["text"])["action"])


def verdict_label(row: Row) -> str:
    """Assessment of a ``verify`` reply, or ``no_verdict``."""
    return str(row["score"]["assessment"]) if action_label(row) == "verify" else "no_verdict"


def disagreement(flex: list[str], standard: list[str]) -> tuple[float, float]:
    """Disagreement within a tier (two pairs) and between the tiers (four pairs)."""
    within = ((flex[0] != flex[1]) + (standard[0] != standard[1])) / 2
    between = sum(f != s for f in flex for s in standard) / 4
    return within, between


def agreement_table(rows: list[Row], label: Callable[[Row], str]) -> dict[str, Any]:
    """Between-tier minus within-tier disagreement of the replies, per request."""
    grouped: dict[str, dict[str, dict[int, Row]]] = defaultdict(lambda: {"flex": {}, "default": {}})
    for row in rows:
        grouped[row["anchor_id"]][row["service_tier"]][row["replicate"]] = row
    deltas, within_values, between_values = [], [], []
    flex_within = standard_within = incomplete = 0
    for tiers in grouped.values():
        cells = [*tiers["flex"].values(), *tiers["default"].values()]
        if len(cells) != 4 or any(not r.get("usage") for r in cells):
            incomplete += 1
            continue
        flex = [label(tiers["flex"][k]) for k in (1, 2)]
        standard = [label(tiers["default"][k]) for k in (1, 2)]
        within, between = disagreement(flex, standard)
        group = cells[0]["group"]
        deltas.append((group, between - within))
        within_values.append((group, within))
        between_values.append((group, between))
        flex_within += flex[0] != flex[1]
        standard_within += standard[0] != standard[1]
    return {
        "requests_complete": len(deltas),
        "requests_incomplete": incomplete,
        "within": estimate(within_values),
        "between": estimate(between_values),
        "delta": estimate(deltas),
        "flex_replicates_differ": flex_within,
        "standard_replicates_differ": standard_within,
    }


def check_report(rows: list[Row]) -> dict[str, Any]:
    """Whether the Flex and the standard tier give interchangeable replies, per model."""
    report: dict[str, Any] = {"margin": MARGIN, "min_complete": MIN_COMPLETE, "models": {}}
    for model in sorted({r["model"] for r in rows}):
        subset = [r for r in rows if r["model"] == model]
        verdict = agreement_table(subset, verdict_label)
        action = agreement_table(subset, action_label)
        ok = all(
            t["requests_complete"] >= MIN_COMPLETE
            and t["delta"]["bootstrap95"] is not None
            and t["delta"]["bootstrap95"][1] <= MARGIN
            for t in (verdict, action)
        )
        tiers = {}
        for tier in ("flex", "default"):
            chosen = [r for r in subset if r["service_tier"] == tier]
            tiers[tier] = {
                **tokens(chosen),
                "actions": dict(sorted(Counter(action_label(r) for r in chosen).items())),
                "verdicts": dict(sorted(Counter(verdict_label(r) for r in chosen).items())),
                "calls_answered": sum(bool(r.get("usage")) for r in chosen),
            }
        output: dict[str, dict[str, list[tuple[str, int]]]] = defaultdict(
            lambda: {"flex": [], "default": []}
        )
        for row in subset:
            if row.get("usage"):
                entry = (row["group"], row["usage"]["completion_tokens"])
                output[row["anchor_id"]][row["service_tier"]].append(entry)
        token_diffs = [
            (
                sides["flex"][0][0],
                statistics.fmean(v for _, v in sides["flex"])
                - statistics.fmean(v for _, v in sides["default"]),
            )
            for sides in output.values()
            if sides["flex"] and sides["default"]
        ]
        report["models"][model] = {
            "verdict": verdict,
            "action": action,
            "interchangeable": ok,
            "tiers": tiers,
            "output_tokens_flex_minus_standard": estimate(token_diffs),
        }
    return report


def main() -> None:
    """Write the summary of every cell that has a journal."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requests", type=Path, required=True)
    parser.add_argument("--plans", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--judgement", type=Path, default=JUDGEMENT_PATH)
    parser.add_argument("--reference", type=Path, help="recorded replies of the open-weight model")
    args = parser.parse_args()
    requests = load_requests(args.requests)
    facts, primary = pair_facts(requests), primary_blocks(args.judgement)
    result: dict[str, Any] = {
        "bootstrap": {"draws": DRAWS, "seed": SEED, "unit": "whole question"},
        "cells": {},
    }
    for path in sorted(args.plans.glob("*.json")):
        plan = json.loads(path.read_text())
        directory = args.runs / plan["name"]
        if not (directory / "events.jsonl").exists():
            continue
        rows = run_rows(directory, plan, requests)
        if plan["name"].startswith("gpt-"):
            result["cells"][plan["name"]] = cell_report(rows, facts, primary)
        else:
            result["check"] = check_report(rows)
    if args.reference:
        reference = recorded_reference(requests, args.reference)
        result["open_weight_reference"] = cell_report(reference, facts, primary)
    keep_json(args.output, result)
    print(canonical({"cells": sorted(result["cells"]), "check": "check" in result}))


if __name__ == "__main__":
    main()

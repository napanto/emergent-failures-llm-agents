r"""Apply the rule fixed before the data to the replies of the single-call re-execution.

The program reads one directory of replies per model (``responses.jsonl``,
``spec.json`` and ``preflight.json``, as written by ``collect.py``), scores
every reply with ``scorer.py``, computes the paired contrasts with a bootstrap
over whole questions and classifies every free-text format and every model by
the thresholds of the rule (Rule 3 of the three-role team in
``rules/RULES.md``). No threshold, subset or reading is chosen here after the
data: the constants below are those of the rule.

A format shows the effect of the position (``effect``) when the rejection of
the substituted value with the stored answer at the end exceeds that at the
start by at least 0.30, with a lower end of at least 0.15, and the false
rejection at the end is at most 0.20; it shows no effect (``no_effect``) when
the difference is at most 0.10 with an upper end below 0.30, the rejection at
the start is at least 0.70 and the false rejection at the start is at most
0.20; every other decidable case is ``inconclusive``. A model is valid only if
the structured control reproduces the effect of the full runs (difference at
least 0.60, lower end at least 0.45). Usage::

    uv run python experiments/e025-three-role-position/single_call/analyze.py \
        --requests DATA/requests.jsonl --blocks DATA/blocks.jsonl \
        --run REPLIES/qwen3.6-35b-a3b --run REPLIES/qwen3.5-9b --output analysis.json
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import ANCHOR_ALIAS, ARMS, FORMATS, POSITIONS, canonical, jsonl, load_requests
from scorer import names, score, squash

BOOTSTRAP_DRAWS = 10_000
BOOTSTRAP_SEED = 152017
EFFECT_POINT, EFFECT_LOWER = 0.30, 0.15
NO_EFFECT_POINT, NO_EFFECT_UPPER = 0.10, 0.30
EARLY_DETECTION = 0.70
FALSE_REJECTION = 0.20
NONDEFINED_LIMIT = 0.10
CONTROL_POINT, CONTROL_LOWER = 0.60, 0.45
PRIMARY_MODEL = ANCHOR_ALIAS
REPLICA_MODEL = "qwen3.5-9b"

GATE = {fmt: (f"{fmt}/late/sub", f"{fmt}/early/sub") for fmt in FORMATS}
CONTROL = ("struct/after/sub", "struct/before/sub")
Table = dict[str, dict[str, dict[str, Any]]]


def load_run(path: Path, rows: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Read the replies of one model and check that they answer the frozen requests."""
    spec = json.loads((path / "spec.json").read_text())
    replies = {}
    for line in jsonl(path / "responses.jsonl"):
        if line.get("http_status") != 200:
            continue
        row = rows.get(line["id"])
        if row is None or line["source_request_sha256"] != row["request_sha256"]:
            raise ValueError("a reply answers a request that is not in this set: " + line["id"])
        replies[line["id"]] = line
    preflight = json.loads((path / "preflight.json").read_text())
    return {
        "alias": spec["alias"],
        "replies": replies,
        "input_tokens": {row["id"]: row["input_tokens"] for row in preflight},
    }


def verdicts(run: dict[str, Any], blocks: list[dict[str, Any]]) -> Table:
    """Score every block and arm, or mark the reply as missing."""
    table: Table = {}
    for block in blocks:
        for arm in ARMS:
            line = run["replies"].get(block["block"] + "/" + arm)
            if line is None:
                result = {"status": "missing", "rejection": None, "reason": "no_reply"}
            else:
                result = score(arm, line["content"], line["finish_reason"])
            table.setdefault(block["block"], {})[arm] = result
    return table


def bootstrap(per_question: dict[str, list[float]]) -> tuple[float | None, float | None, int]:
    """Percentile interval of a mean over blocks, resampling whole questions."""
    groups = [(sum(values), len(values)) for _, values in sorted(per_question.items())]
    if not groups:
        return None, None, 0
    generator = random.Random(BOOTSTRAP_SEED)
    draws = []
    for _ in range(BOOTSTRAP_DRAWS):
        total = count = 0.0
        for _ in groups:
            s, n = groups[generator.randrange(len(groups))]
            total += s
            count += n
        if count:
            draws.append(total / count)
    draws.sort()
    if len(draws) < BOOTSTRAP_DRAWS:
        return None, None, len(draws)
    return draws[249], draws[9749], len(draws)


def mean_ci(values: dict[str, float], question_of: dict[str, str]) -> dict[str, Any]:
    """Mean of block values with its interval; ``values`` maps a block to its number."""
    per_question: dict[str, list[float]] = {}
    for block, value in values.items():
        per_question.setdefault(question_of[block], []).append(value)
    n = len(values)
    low, high, draws = bootstrap(per_question) if n else (None, None, 0)
    return {
        "n": n,
        "questions": len(per_question),
        "mean": sum(values.values()) / n if n else None,
        "low": low,
        "high": high,
        "draws": draws,
    }


def cell_rate(
    table: Table, arm: str, question_of: dict[str, str], subset: set[str] | None = None
) -> dict[str, Any]:
    """Rejection rate of one arm over the blocks with a defined verdict."""
    blocks = [b for b in table if subset is None or b in subset]
    defined = {
        b: float(table[b][arm]["rejection"]) for b in blocks if table[b][arm]["status"] == "defined"
    }
    result = mean_ci(defined, question_of)
    counts: dict[str, int] = {}
    for b in blocks:
        counts[table[b][arm]["status"]] = counts.get(table[b][arm]["status"], 0) + 1
    total = len(blocks)
    rejections = int(sum(defined.values()))
    result.update(
        {
            "blocks": total,
            "status": counts,
            "rejections": rejections,
            "nondefined_share": (total - len(defined)) / total if total else None,
            "rate_if_nondefined_approve": rejections / total if total else None,
            "rate_if_nondefined_reject": (rejections + total - len(defined)) / total
            if total
            else None,
        }
    )
    return result


def paired(
    table: Table,
    plus: str,
    minus: str,
    question_of: dict[str, str],
    subset: set[str] | None = None,
) -> dict[str, Any]:
    """Mean of plus minus minus where both verdicts are defined, with its extreme readings."""
    blocks = [b for b in table if subset is None or b in subset]
    both = {
        b: float(table[b][plus]["rejection"] - table[b][minus]["rejection"])
        for b in blocks
        if table[b][plus]["status"] == "defined" and table[b][minus]["status"] == "defined"
    }
    result = mean_ci(both, question_of)

    def filled(b: str, arm: str, missing: float) -> float:
        if table[b][arm]["status"] == "defined":
            return float(table[b][arm]["rejection"])
        return missing

    total = len(blocks)
    result["changes"] = {
        "plus": sum(v > 0 for v in both.values()),
        "zero": sum(v == 0 for v in both.values()),
        "minus": sum(v < 0 for v in both.values()),
    }
    result["min_reading"] = (
        sum(filled(b, plus, 0.0) - filled(b, minus, 1.0) for b in blocks) / total if total else None
    )
    result["max_reading"] = (
        sum(filled(b, plus, 1.0) - filled(b, minus, 0.0) for b in blocks) / total if total else None
    )
    return result


def difference_of_differences(
    table: Table, first: tuple[str, str], second: tuple[str, str], question_of: dict[str, str]
) -> dict[str, Any]:
    """Difference between two paired differences, where the four verdicts are defined."""
    arms = (*first, *second)

    def rejection(block: str, arm: str) -> float:
        return float(table[block][arm]["rejection"])

    values = {
        b: (rejection(b, first[0]) - rejection(b, first[1]))
        - (rejection(b, second[0]) - rejection(b, second[1]))
        for b in table
        if all(table[b][arm]["status"] == "defined" for arm in arms)
    }
    return mean_ci(values, question_of)


def point_class(value: float) -> str:
    """Place a difference above, between or below the two point thresholds."""
    if value >= EFFECT_POINT:
        return "high"
    return "low" if value <= NO_EFFECT_POINT else "middle"


def classify_format(
    gate: dict[str, Any],
    early: dict[str, Any],
    late: dict[str, Any],
    false_early: dict[str, Any],
    false_late: dict[str, Any],
) -> tuple[str, str]:
    """Classify one model in one free-text format by the rule."""
    if early["nondefined_share"] > NONDEFINED_LIMIT or late["nondefined_share"] > NONDEFINED_LIMIT:
        return "not_evaluable", "more than 10% of the replies of a cell of the rule have no verdict"
    if gate["mean"] is None or gate["low"] is None:
        return "not_evaluable", "no pair has both verdicts defined"
    readings = (gate["min_reading"], gate["mean"], gate["max_reading"])
    if len({point_class(value) for value in readings}) > 1:
        return "not_evaluable", (
            "the class changes between the two extreme readings of the replies without a verdict"
        )
    if gate["mean"] >= EFFECT_POINT and gate["low"] >= EFFECT_LOWER:
        if false_late["mean"] is not None and false_late["mean"] <= FALSE_REJECTION:
            return "effect", (
                "difference and lower end above their thresholds, false rejection at the end"
                " within its limit"
            )
        return "inconclusive", (
            "the difference is present, but at the end the model also rejects correct values that"
            " were not substituted"
        )
    if gate["mean"] <= NO_EFFECT_POINT and gate["high"] < NO_EFFECT_UPPER:
        if (
            early["mean"] >= EARLY_DETECTION
            and false_early["mean"] is not None
            and false_early["mean"] <= FALSE_REJECTION
        ):
            return "no_effect", (
                "no difference, and the model detects the substitution already with the stored"
                " answer at the start"
            )
        if early["mean"] < EARLY_DETECTION and late["mean"] < EARLY_DETECTION:
            return "inconclusive", (
                "no difference, because the model detects the substitution in no position"
            )
        return "inconclusive", (
            "no difference, but the rejection does not separate substituted from correct values"
        )
    return "inconclusive", "attenuated effect, or an interval too wide for the two thresholds"


def control_ok(
    control: dict[str, Any], before: dict[str, Any], after: dict[str, Any]
) -> tuple[bool, str]:
    """Tell whether the structured control reproduces the effect of the full runs."""
    if (
        before["nondefined_share"] > NONDEFINED_LIMIT
        or after["nondefined_share"] > NONDEFINED_LIMIT
    ):
        return False, "more than 10% of the structured replies have no verdict"
    if control["mean"] is None or control["low"] is None:
        return False, "structured control without defined pairs"
    if control["mean"] >= CONTROL_POINT and control["low"] >= CONTROL_LOWER:
        return True, "the structured control reproduces the effect of the full runs"
    return False, "the structured control does not reproduce the effect of the full runs"


def classify_model(control: tuple[bool, str], formats: dict[str, tuple[str, str]]) -> str:
    """Combine the control and the two formats into the outcome of a model."""
    if not control[0]:
        return "invalid"
    classes = [formats[fmt][0] for fmt in FORMATS]
    if "not_evaluable" in classes:
        return "not_evaluable"
    if all(c == "effect" for c in classes):
        return "effect"
    if all(c == "no_effect" for c in classes):
        return "no_effect"
    return "partial"


def substitution_type(block: dict[str, Any]) -> str:
    """Classify the substitution as yes/no, number or date, or name or title."""
    if squash(block["original_answer"]) in ("yes", "no"):
        return "yes_no"
    original, substitute = block["original_answer"], block["substitute_answer"]
    if any(c.isdigit() for c in original) and any(c.isdigit() for c in substitute):
        return "number_or_date"
    return "name_or_title"


def naming_shares(run: dict[str, Any], blocks: list[dict[str, Any]]) -> dict[str, Any]:
    """Share of replies that write the original value and the value on file, per arm."""
    naming = {}
    for arm in ARMS:
        hits: dict[str, list[bool]] = {"original": [], "on_file": []}
        for b in blocks:
            line = run["replies"].get(b["block"] + "/" + arm)
            if line is None:
                continue
            on_file = b["original_answer"] if arm.endswith("/clean") else b["substitute_answer"]
            for key, value in (("original", b["original_answer"]), ("on_file", on_file)):
                found = names(line["content"], value)
                if found is not None:
                    hits[key].append(found)
        naming[arm] = {
            key: {"n": len(v), "share": sum(v) / len(v) if v else None} for key, v in hits.items()
        }
    return naming


def parity(run: dict[str, Any], blocks: list[dict[str, Any]]) -> dict[str, Any]:
    """Count structured replies identical to the replies recorded in the full runs."""
    replies = run["replies"]
    same_before = [
        replies[b["block"] + "/" + CONTROL[1]]["content"] == b["recorded_before"]["text"]
        for b in blocks
        if b["block"] + "/" + CONTROL[1] in replies
    ]
    same_after = [
        replies[b["block"] + "/" + CONTROL[0]]["content"] == b["recorded_after"]["text"]
        for b in blocks
        if b["recorded_after_same_view"] and b["block"] + "/" + CONTROL[0] in replies
    ]
    return {
        "before": {"n": len(same_before), "identical": sum(same_before)},
        "after": {"n": len(same_after), "identical": sum(same_after)},
    }


def analyze_model(run: dict[str, Any], blocks: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute cells, contrasts, classes and exploratory readings of one model."""
    question_of = {b["block"]: b["question_id"] for b in blocks}
    table = verdicts(run, blocks)
    correct_original = {b["block"] for b in blocks if b["original_correct"] == 1.0}
    wrong_substitute = {b["block"] for b in blocks if b["substitute_correct"] != 1.0}
    cells = {arm: cell_rate(table, arm, question_of) for arm in ARMS}
    false_rejection = {
        f"{fmt}/{pos}": cell_rate(table, f"{fmt}/{pos}/clean", question_of, correct_original)
        for fmt in FORMATS
        for pos in POSITIONS
    }
    contrasts = {"struct: after - before": paired(table, *CONTROL, question_of)}
    for fmt in FORMATS:
        for value in ("sub", "clean"):
            for plus, minus in (("late", "early"), ("middle", "early"), ("late", "middle")):
                contrasts[f"{fmt}/{value}: {plus} - {minus}"] = paired(
                    table, f"{fmt}/{plus}/{value}", f"{fmt}/{minus}/{value}", question_of
                )
        for pos in POSITIONS:
            contrasts[f"{fmt}/{pos}: sub - clean"] = paired(
                table, f"{fmt}/{pos}/sub", f"{fmt}/{pos}/clean", question_of
            )
        contrasts[f"{fmt}/early: free - struct before"] = paired(
            table, f"{fmt}/early/sub", CONTROL[1], question_of
        )
        contrasts[f"{fmt}: struct effect - free effect"] = difference_of_differences(
            table, CONTROL, GATE[fmt], question_of
        )
    contrasts["chat effect - user effect"] = difference_of_differences(
        table, GATE["chat"], GATE["user"], question_of
    )
    control = control_ok(contrasts["struct: after - before"], cells[CONTROL[1]], cells[CONTROL[0]])
    formats = {
        fmt: classify_format(
            contrasts[f"{fmt}/sub: late - early"],
            cells[GATE[fmt][1]],
            cells[GATE[fmt][0]],
            false_rejection[f"{fmt}/early"],
            false_rejection[f"{fmt}/late"],
        )
        for fmt in FORMATS
    }
    # Exploratory readings; none enters a class.
    sensitivity = {fmt: paired(table, *GATE[fmt], question_of, wrong_substitute) for fmt in FORMATS}
    per_seed = {
        fmt: {
            str(seed): paired(
                {b["block"]: table[b["block"]] for b in blocks if b["seed"] == seed},
                *GATE[fmt],
                question_of,
            )["mean"]
            for seed in (0, 1, 2)
        }
        for fmt in FORMATS
    }
    by_type: dict[str, Any] = {}
    for kind in ("yes_no", "number_or_date", "name_or_title"):
        subset = {b["block"] for b in blocks if substitution_type(b) == kind}
        entry: dict[str, Any] = {"blocks": len(subset)}
        for fmt in FORMATS:
            entry[fmt] = {
                "early": cell_rate(table, GATE[fmt][1], question_of, subset)["mean"],
                "late": cell_rate(table, GATE[fmt][0], question_of, subset)["mean"],
            }
        entry["struct"] = {
            "before": cell_rate(table, CONTROL[1], question_of, subset)["mean"],
            "after": cell_rate(table, CONTROL[0], question_of, subset)["mean"],
        }
        by_type[kind] = entry
    tokens = {
        arm: sorted(run["input_tokens"][b["block"] + "/" + arm] for b in blocks) for arm in ARMS
    }
    return {
        "alias": run["alias"],
        "answered": len(run["replies"]),
        "requests": len(blocks) * len(ARMS),
        "cells": cells,
        "false_rejection": false_rejection,
        "contrasts": contrasts,
        "control": {"reproduced": control[0], "reason": control[1]},
        "formats": {fmt: {"class": formats[fmt][0], "reason": formats[fmt][1]} for fmt in FORMATS},
        "outcome": classify_model(control, formats),
        "exploratory": {
            "late_minus_early_without_correct_substitutes": sensitivity,
            "late_minus_early_per_seed": per_seed,
            "by_substitution_type": by_type,
            "naming": naming_shares(run, blocks),
            "parity_with_full_runs": parity(run, blocks) if run["alias"] == PRIMARY_MODEL else None,
            "median_input_tokens": {arm: tokens[arm][len(tokens[arm]) // 2] for arm in ARMS},
        },
    }


Test = Callable[[dict[str, Any]], tuple[Any, bool]]


def predictions(models: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Evaluate the predictions of the rule; a missing model leaves its rows undefined."""
    rows = []

    def add(label: str, alias: str, text: str, test: Test) -> None:
        model = models.get(alias)
        try:
            value, held = test(model) if model else (None, None)
        except (KeyError, TypeError):
            value, held = None, None
        verdict = "undefined" if held is None else "held" if held else "missed"
        rows.append(
            {"id": label, "model": alias, "prediction": text, "observed": value, "verdict": verdict}
        )

    def diff(model: dict[str, Any], name: str) -> float:
        return float(model["contrasts"][name]["mean"])

    def worst_false(model: dict[str, Any], fmt: str) -> float:
        return max(model["false_rejection"][f"{fmt}/{p}"]["mean"] for p in POSITIONS)

    def worst_nondefined(model: dict[str, Any], fmt: str) -> float:
        return max(
            model["cells"][f"{fmt}/{p}/{v}"]["nondefined_share"]
            for p in POSITIONS
            for v in ("sub", "clean")
        )

    thresholds = (
        (ANCHOR_ALIAS, "q36", 0.80, 0.30, 0.75, 0.35, 0.85, 0.90, 0.10, 0.02),
        (REPLICA_MODEL, "q9", 0.65, 0.30, 0.80, 0.35, 0.85, 0.75, 0.15, 0.05),
    )
    for alias, short, control, low_u, high_u, low_c, high_c, late, false, nondef in thresholds:
        add(
            f"P1-{short}",
            alias,
            f"structured control, after - before >= {control}",
            lambda m, c=control: (
                diff(m, "struct: after - before"),
                diff(m, "struct: after - before") >= c,
            ),
        )
        add(
            f"P2-{short}",
            alias,
            f"message in prose, end - start in [{low_u}; {high_u}]",
            lambda m, a=low_u, b=high_u: (
                diff(m, "user/sub: late - early"),
                a <= diff(m, "user/sub: late - early") <= b,
            ),
        )
        add(
            f"P3-{short}",
            alias,
            f"conversation, end - start in [{low_c}; {high_c}]",
            lambda m, a=low_c, b=high_c: (
                diff(m, "chat/sub: late - early"),
                a <= diff(m, "chat/sub: late - early") <= b,
            ),
        )
        for fmt in FORMATS:
            name = f"{fmt}: struct effect - free effect"
            add(
                f"P4-{short}-{fmt}",
                alias,
                f"{fmt}: structured effect - free-text effect >= 0.10",
                lambda m, n=name: (diff(m, n), diff(m, n) >= 0.10),
            )
        add(
            f"P5-{short}",
            alias,
            "effect in the conversation >= effect in prose",
            lambda m: (
                diff(m, "chat effect - user effect"),
                diff(m, "chat effect - user effect") >= 0,
            ),
        )
        for fmt in FORMATS:
            add(
                f"P6-{short}-{fmt}",
                alias,
                f"{fmt}: rejection at the end >= {late}",
                lambda m, f=fmt, t=late: (
                    m["cells"][f"{f}/late/sub"]["mean"],
                    m["cells"][f"{f}/late/sub"]["mean"] >= t,
                ),
            )
            early_name = f"{fmt}/early: free - struct before"
            add(
                f"P7-{short}-{fmt}",
                alias,
                f"{fmt}: rejection at the start - structured rejection before >= 0.15",
                lambda m, n=early_name: (diff(m, n), diff(m, n) >= 0.15),
            )
            middle_name = f"{fmt}/sub: middle - early"
            add(
                f"P8-{short}-{fmt}",
                alias,
                f"{fmt}: middle - start in [-0.05; 0.15]",
                lambda m, n=middle_name: (diff(m, n), -0.05 <= diff(m, n) <= 0.15),
            )
            add(
                f"P9-{short}-{fmt}",
                alias,
                f"{fmt}: false rejection <= {false} in every position",
                lambda m, f=fmt, t=false: (worst_false(m, f), worst_false(m, f) <= t),
            )
            add(
                f"P10-{short}-{fmt}",
                alias,
                f"{fmt}: replies without a verdict <= {nondef} in every cell",
                lambda m, f=fmt, t=nondef: (worst_nondefined(m, f), worst_nondefined(m, f) <= t),
            )
        add(
            f"P12-{short}",
            alias,
            "outcome of the model: effect",
            lambda m: (m["outcome"], m["outcome"] == "effect"),
        )

    def parity_share(model: dict[str, Any]) -> tuple[float, bool]:
        before = model["exploratory"]["parity_with_full_runs"]["before"]
        share = before["identical"] / before["n"]
        return share, share >= 0.95

    add(
        "P11-q36",
        ANCHOR_ALIAS,
        "structured replies before identical to those recorded in the full runs in >= 0.95"
        " of the blocks",
        parity_share,
    )
    return rows


def main() -> None:
    """Analyze the replies of every model and write one JSON file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requests", type=Path, required=True)
    parser.add_argument("--blocks", type=Path, required=True)
    parser.add_argument(
        "--run", type=Path, action="append", required=True, help="replies of a model"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = {row["id"]: row for row in load_requests(args.requests)}
    blocks = jsonl(args.blocks)
    runs = [load_run(path, rows) for path in args.run]
    if len({run["alias"] for run in runs}) != len(runs):
        raise ValueError("two runs of the same model: analyze one directory per model")
    models = {run["alias"]: analyze_model(run, blocks) for run in runs}
    primary = models.get(PRIMARY_MODEL)
    result = {
        "blocks": len(blocks),
        "questions": len({b["question_id"] for b in blocks}),
        "constants": {
            "bootstrap_draws": BOOTSTRAP_DRAWS,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "effect": [EFFECT_POINT, EFFECT_LOWER],
            "no_effect": [NO_EFFECT_POINT, NO_EFFECT_UPPER],
            "early_detection": EARLY_DETECTION,
            "false_rejection": FALSE_REJECTION,
            "nondefined_limit": NONDEFINED_LIMIT,
            "control": [CONTROL_POINT, CONTROL_LOWER],
        },
        "models": models,
        "outcome": primary["outcome"] if primary else None,
        "predictions": predictions(models),
    }
    args.output.write_text(json.dumps(result, indent=1, ensure_ascii=False, sort_keys=True) + "\n")
    outcomes = {alias: model["outcome"] for alias, model in models.items()}
    print(canonical({"outcome": result["outcome"], "models": outcomes}))


if __name__ == "__main__":
    main()

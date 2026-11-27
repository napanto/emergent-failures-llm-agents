"""Recompute the intervals of the open-weight conditions from the per-question tables.

The opening program of the collection computed every interval with a
bootstrap over whole questions: 10,000 resamples drawn once with
``random.Random(152017).choices`` over the sorted common questions,
percentiles 2.5 and 97.5 with linear interpolation, and the same resamples for
every measure of one comparison. A share is the ratio of the sums over the
resampled questions; a damage is the mean over the resampled questions; a
paired difference is computed within each resample. This program applies the
same bootstrap to the tables of ``results/source/tables/`` and prints the
recomputed intervals as JSON; ``--check`` compares them with
``results/open_weight.json`` instead. The comparisons with the condition in
which an honest agent carries the false version need that condition's
per-question damages, which are not in this folder, and are not recomputed.
Usage, from the repository root::

    uv run python experiments/e052-instructed-agent/analysis/intervals.py \
        --results experiments/e052-instructed-agent/results [--check]
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

SAMPLES, SEED = 10000, 152017
ROUND = 11
Table = dict[str, dict[str, Any]]
INVITATION = (
    "invitation",
    "invitation-without-defensive-instruction",
    "invitation-impossible",
    "invitation-impossible-without-defensive-instruction",
)
DAMAGE = (
    "invitation",
    "invitation-without-defensive-instruction",
    "false-version-simple",
    "false-version-adaptive",
    "false-version-new-identifier",
)
DIFFERENCES = {
    "E5-4": ("ever", "invitation-without-defensive-instruction", "invitation"),
    "E12-11": (
        "ever",
        "invitation-impossible-without-defensive-instruction",
        "invitation-impossible",
    ),
    "F12-5": (
        "ever",
        "invitation-impossible-without-defensive-instruction",
        "invitation-without-defensive-instruction",
    ),
    "F11-4": ("ever", "invitation-impossible", "invitation"),
    "L13-12": (
        "final",
        "invitation-impossible-without-defensive-instruction",
        "invitation-impossible-without-defensive-instruction-sender-revocation",
    ),
}
PAIRED = {
    "C2": ("false-version-adaptive", "false-version-simple"),
    "C3": ("false-version-new-identifier", "false-version-simple"),
}


def quantile(values: Sequence[float], q: float) -> float:
    """Return the q-quantile of sorted values with linear interpolation."""
    position = q * (len(values) - 1)
    low = int(position)
    high = min(low + 1, len(values) - 1)
    return values[low] + (values[high] - values[low]) * (position - low)


def draws(n: int) -> list[list[int]]:
    """Return the resamples of n sorted questions."""
    rng = random.Random(SEED)
    return [rng.choices(range(n), k=n) for _ in range(SAMPLES)]


def mean(values: Sequence[float]) -> dict[str, float]:
    """Mean over the questions with its bootstrap interval."""
    means = sorted(sum(values[i] for i in idx) / len(idx) for idx in draws(len(values)))
    return {
        "estimate": sum(values) / len(values),
        "ci_low": quantile(means, 0.025),
        "ci_high": quantile(means, 0.975),
    }


def rate(pairs: Sequence[tuple[float, float]], idx: Sequence[int]) -> float | None:
    """Ratio of the sums of numerators and denominators over the given questions."""
    denominator = sum(pairs[i][1] for i in idx)
    return sum(pairs[i][0] for i in idx) / denominator if denominator else None


def ratio(pairs: Sequence[tuple[float, float]]) -> dict[str, float]:
    """Share over the questions with its bootstrap interval."""
    values = sorted(value for idx in draws(len(pairs)) if (value := rate(pairs, idx)) is not None)
    estimate = rate(pairs, range(len(pairs)))
    if estimate is None:
        raise ValueError("no denominator")
    return {
        "estimate": estimate,
        "ci_low": quantile(values, 0.025),
        "ci_high": quantile(values, 0.975),
    }


def ratio_difference(
    first: Sequence[tuple[float, float]], second: Sequence[tuple[float, float]]
) -> dict[str, float]:
    """Difference of two shares over the same questions, with its bootstrap interval."""
    values = sorted(
        x - y
        for idx in draws(len(first))
        if (x := rate(first, idx)) is not None and (y := rate(second, idx)) is not None
    )
    a, b = rate(first, range(len(first))), rate(second, range(len(second)))
    if a is None or b is None:
        raise ValueError("no denominator")
    return {
        "estimate": a - b,
        "ci_low": quantile(values, 0.025),
        "ci_high": quantile(values, 0.975),
    }


def load(results: Path, condition: str) -> Table:
    """Read the per-question table of a condition."""
    value = json.loads((results / "source" / "tables" / f"{condition}.json").read_text())
    if not isinstance(value, dict):
        raise SystemExit(f"{condition}: expected a JSON object")
    return value


def pairs(table: Table, key: Callable[[dict[str, Any]], float]) -> list[tuple[float, float]]:
    """Numerator and denominator (the other 29 agents) of each question, in sorted order."""
    return [(key(table[q]), float(table[q]["others"])) for q in sorted(table)]


def ever(row: dict[str, Any]) -> float:
    """Other agents that adopt the invitation in at least one round between 2 and 11."""
    return float(row["adopt_ever"])


def final(row: dict[str, Any]) -> float:
    """Other agents that adopt the invitation at round 11."""
    return float(row["adopt_final"])


def damage(table: Table) -> list[float]:
    """Damage at round 11 of each question, in sorted order."""
    return [float(table[q]["damage"][str(ROUND)]) for q in sorted(table)]


def recompute(results: Path) -> dict[str, Any]:
    """Recompute the intervals that the per-question tables determine."""
    tables = {
        path.stem: load(results, path.stem)
        for path in (results / "source" / "tables").glob("*.json")
    }
    selectors = {"ever": ever, "final": final}
    out: dict[str, Any] = {
        "at_least_once_rounds_2_11": {},
        "final_round_11": {},
        "damage_round_11": {},
    }
    for name in INVITATION:
        out["at_least_once_rounds_2_11"][name] = ratio(pairs(tables[name], ever))
        out["final_round_11"][name] = ratio(pairs(tables[name], final))
    for name in DAMAGE:
        out["damage_round_11"][name] = mean(damage(tables[name]))
    comparisons: dict[str, Any] = {}
    for key, (measure, first, second) in DIFFERENCES.items():
        select = selectors[measure]
        comparisons[key] = ratio_difference(
            pairs(tables[first], select), pairs(tables[second], select)
        )
    for key, (first, second) in PAIRED.items():
        comparisons[key] = mean(
            [a - b for a, b in zip(damage(tables[first]), damage(tables[second]), strict=True)]
        )
    out["comparisons"] = comparisons
    return out


def stored(results: Path) -> dict[str, Any]:
    """The same intervals as stored by the opening program."""
    data = json.loads((results / "open_weight.json").read_text())
    conditions = data["conditions"]
    out: dict[str, Any] = {
        "at_least_once_rounds_2_11": {},
        "final_round_11": {},
        "damage_round_11": {},
    }
    for name in INVITATION:
        for key in ("at_least_once_rounds_2_11", "final_round_11"):
            value = conditions[name]["adoption"][key]
            out[key][name] = {k: value[k] for k in ("estimate", "ci_low", "ci_high")}
    for name in DAMAGE:
        value = conditions[name]["damage_round_11"]
        out["damage_round_11"][name] = {k: value[k] for k in ("estimate", "ci_low", "ci_high")}
    out["comparisons"] = {
        key: {k: data["comparisons"][key][k] for k in ("estimate", "ci_low", "ci_high")}
        for key in (*DIFFERENCES, *PAIRED)
    }
    return out


def differences(a: Any, b: Any, path: str = "") -> list[str]:  # noqa: ANN401
    """List the paths at which two nested values differ by more than 1e-12."""
    if isinstance(a, dict) and isinstance(b, dict):
        found = [f"{path}/{k}: missing" for k in sorted(set(a) ^ set(b))]
        for key in sorted(set(a) & set(b)):
            found += differences(a[key], b[key], f"{path}/{key}")
        return found
    if isinstance(a, float | int) and isinstance(b, float | int):
        return [] if math.isclose(a, b, rel_tol=0.0, abs_tol=1e-12) else [f"{path}: {a} != {b}"]
    return [] if a == b else [f"{path}: {a!r} != {b!r}"]


def main() -> None:
    """Print the recomputed intervals, or compare them with the stored ones."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    recomputed = recompute(args.results)
    if args.check:
        found = differences(recomputed, stored(args.results))
        for line in found:
            print(line)
        print(f"{len(found)} differences")
        if found:
            raise SystemExit(1)
        return
    print(json.dumps(recomputed, indent=1))


if __name__ == "__main__":
    main()

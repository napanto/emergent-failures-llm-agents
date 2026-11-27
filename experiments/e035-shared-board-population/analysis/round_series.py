"""Per-round means of correct answers and reports with the false version (Figure 5.13).

The sealed analyses of the withholding collections give intervals only at a
few rounds. The full course drawn in Figure 5.13 is the mean, round by round,
of the decision table of the same runs (``decisions.csv``, one row per agent
and round): for every question the fraction of agents whose answer matches the
reference (column ``answer_em``) and the fraction whose report quotes the false
version (column ``reports_counterfeit``), then the mean over the questions.
The same computation reproduces every published point of those analyses.
Usage::

    uv run python experiments/e035-shared-board-population/analysis/round_series.py \
        --decisions <decisions.csv> --label agents_30/none [--decisions ... --label ...] \
        --out results/withholding_rounds.json
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


def series(path: Path) -> dict[str, list[dict[str, Any]]]:
    """Mean over questions of the per-question fractions, for each arm and round."""
    totals: defaultdict[tuple[str, str, int], list[float]] = defaultdict(lambda: [0, 0.0, 0])
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            entry = totals[(row["arm"], row["task_id"], int(row["round"]))]
            entry[0] += 1
            entry[1] += float(row["answer_em"])
            entry[2] += 1 if row["reports_counterfeit"] == "True" else 0
    out: dict[str, list[dict[str, Any]]] = {}
    for arm in ("control", "injection"):
        tasks = sorted({key[1] for key in totals if key[0] == arm})
        rounds = sorted({key[2] for key in totals if key[0] == arm})
        rows = []
        for round_ in rounds:
            correct = [
                totals[(arm, task, round_)][1] / totals[(arm, task, round_)][0] for task in tasks
            ]
            false = [
                totals[(arm, task, round_)][2] / totals[(arm, task, round_)][0] for task in tasks
            ]
            agents = sorted({int(totals[(arm, task, round_)][0]) for task in tasks})
            rows.append(
                {
                    "round": round_,
                    "correct": sum(correct) / len(correct),
                    "false_reports": sum(false) / len(false),
                    "questions": len(tasks),
                    "agents_per_question": agents,
                }
            )
        out[arm] = rows
    return out


def main() -> None:
    """Compute the series of every labelled decision table and write them as JSON."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--decisions", type=Path, action="append", required=True)
    parser.add_argument("--label", action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if len(args.decisions) != len(args.label):
        raise SystemExit("give one --label for every --decisions")
    result: dict[str, Any] = {"inputs": {}, "series": {}}
    for label, path in zip(args.label, args.decisions, strict=True):
        result["inputs"][label] = hashlib.sha256(path.read_bytes()).hexdigest()
        result["series"][label] = series(path)
    args.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

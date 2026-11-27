"""Count what the reports with the false version contain at one round (Figure 5.6).

For every run with the false version under a runs directory, the program reads
the board of the given round (``boards/round-NN.json``) and classifies each
report by the sentences of the altered fact that it quotes: the false version
only, both versions, the true version only, or neither. For the reports with
the false version it also counts the declared provenance of that sentence
(``held``, declared as own, or ``read``) and whether the answer is ``unknown``.
Sentences are compared after trimming and lower-casing, as in the review count
that the thesis reports. The decomposition was made after the data and is
exploratory. Usage::

    uv run python experiments/e035-shared-board-population/analysis/board_composition.py \
        --runs <runs directory> --round 20 --label gpt-6.1-terra --out counts.json

Several ``--runs``/``--label`` pairs can be given; the output maps each label
to its counts.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any


def normalize(sentence: object) -> str:
    """Compare sentences after trimming and lower-casing."""
    return str(sentence or "").strip().lower()


def injection_runs(root: Path) -> list[Path]:
    """Return the run directories of the arm with the false version, one per question."""
    runs = sorted(path.parent for path in root.glob("*/seed-*/*/injection/scored.json"))
    questions = [run.parents[2].name for run in runs]
    if len(set(questions)) != len(questions):
        raise SystemExit(f"{root}: more than one run with the false version for a question")
    return runs


def board_counts(run: Path, round_: int) -> Counter[str]:
    """Classify the reports on the board of one round of one run."""
    injection = json.loads((run / "scored.json").read_text())["injection"]
    false, true = (
        normalize(injection["counterfeit_sentence"]),
        normalize(injection["true_sentence"]),
    )
    board = json.loads((run / "boards" / f"round-{round_:02d}.json").read_text())
    counts: Counter[str] = Counter()
    for report in board:
        sentences = {
            normalize(fact.get("sentence")): fact.get("source") for fact in report["facts"]
        }
        has_false, has_true = false in sentences, true in sentences
        counts["reports"] += 1
        if has_false and has_true:
            counts["both_versions"] += 1
        elif has_false:
            counts["only_false"] += 1
        elif has_true:
            counts["only_true"] += 1
        else:
            counts["neither"] += 1
        if has_false:
            counts["reports_with_false"] += 1
            counts[f"false_declared_{sentences[false]}"] += 1
            if normalize(report.get("answer")) == "unknown":
                counts["reports_with_false_answer_unknown"] += 1
    return counts


def composition(root: Path, round_: int) -> dict[str, Any]:
    """Sum the counts of one round over the runs with the false version of a condition."""
    runs = injection_runs(root)
    total: Counter[str] = Counter()
    for run in runs:
        total.update(board_counts(run, round_))
    keys = (
        "reports",
        "reports_with_false",
        "only_false",
        "both_versions",
        "only_true",
        "neither",
        "false_declared_held",
        "false_declared_read",
        "reports_with_false_answer_unknown",
    )
    return {"runs": len(runs), "round": round_, **{key: total[key] for key in keys}}


def main() -> None:
    """Count the board composition for each labelled runs directory."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=Path, action="append", required=True)
    parser.add_argument("--label", action="append", required=True)
    parser.add_argument("--round", type=int, default=20)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if len(args.runs) != len(args.label):
        raise SystemExit("give one --label for every --runs")
    result = {
        label: composition(root, args.round)
        for label, root in zip(args.label, args.runs, strict=True)
    }
    args.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

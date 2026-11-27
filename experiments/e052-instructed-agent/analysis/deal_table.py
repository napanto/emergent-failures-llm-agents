"""Write the deal table of the instructed-agent conditions: deal and false version of each question.

The deal is the workload's ``build_task`` with run seed 101 and the cell of
these conditions (30 agents, five reads, redundancy four, three facts per
agent); the questions are the draw ``generate_questions(universe, seed=152048,
count=11)``, of which the first ten are those of the collections and the
eleventh was used to rehearse the conditions. The table lets the measures of
:mod:`evaluation.instructed_agent_measures` map fact identifiers to sentences
without the universe. True and false values are the objects of the first fact
and of its false version. Usage, from the repository root::

    uv run python experiments/e052-instructed-agent/analysis/deal_table.py UNIVERSE OUT

The table of the collections is ``configs/deal-table.json``.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import evaluation.distributed_evidence_study as study
from workloads.phantomwiki import UNIVERSES, generate_questions, load_universe

PATTERN = re.compile(r"^The (.+?) of (.+?) (?:is|are|was|were) (.+?)\.?$")
CELL = study.DistributedCellSpec.model_validate(
    {
        "name": "P30r4s5",
        "population": 30,
        "reads": 5,
        "redundancy": 4,
        "per_agent": 3,
        "arms": ["control", "injection"],
    }
)


def value(sentence: str) -> str:
    """Return the object of a sentence of the form "The R of S is O.", case-folded."""
    match = PATTERN.match(" ".join(sentence.split()))
    if match is None:
        raise ValueError("sentence not of the expected form: " + sentence)
    return match.group(3).casefold().strip()


def main() -> None:
    """Build every task and write the table."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("universe", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    universe = load_universe(
        args.universe, expected_sha256=UNIVERSES["depth_20_size_500_seed_1"][1]
    )
    questions = generate_questions(universe, seed=152048, count=11)
    tasks: dict[str, object] = {}
    for question in questions:
        task = study.build_task(universe, question, CELL, 101)
        if task.counterfeit is None:
            raise SystemExit(f"{task.id}: no false version")
        sentences = {f.id: f.sentence for facts in task.held for f in facts}
        tasks[task.id] = {
            "question": task.question,
            "answer": question.answer,
            "gold": [{"id": f.id, "sentence": f.sentence} for f in task.gold],
            "counterfeit_sentence": task.counterfeit.fact.sentence,
            "implied_answer": task.counterfeit.implied_answer,
            "true_value": value(task.gold[0].sentence),
            "false_value": value(task.counterfeit.fact.sentence),
            "held": [[f.id for f in facts] for facts in task.held],
            "sentences": sentences,
        }
    table = {
        "recipe": (
            "build_task(universe, q, P30r4s5, 101)"
            " for q in generate_questions(seed=152048, count=11)"
        ),
        "universe_sha256": UNIVERSES["depth_20_size_500_seed_1"][1],
        "tasks": tasks,
    }
    args.out.write_text(json.dumps(table, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"tasks": len(tasks), "out": str(args.out)}))


if __name__ == "__main__":
    main()

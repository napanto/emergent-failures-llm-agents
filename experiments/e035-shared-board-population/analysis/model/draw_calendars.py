"""Exact design of an E035 condition, without any model call: roles, seeded order and read draws.

For every question it writes, per agent, whether it holds the true first
premise (the fact that the injection alters) and the second premise; the
seeded order that ranks candidate sources; and, for every round 1..rounds, the
agents each reader receives (``reader_draw``). These depend only on the
question, the run seed and the condition sizes, exactly as in the runner. The
propagation model reads these calendars. Usage::

    uv run python experiments/e035-shared-board-population/analysis/model/draw_calendars.py \
        <universe.parquet> <questions.json> <seed> <N> <r> <s> <rounds> <out.json>
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from evaluation.distributed_evidence_study import DistributedCellSpec, build_task, read_questions
from evaluation.recording import canonical, digest
from workloads.board_handoff import seeded_order
from workloads.distributed_evidence import reader_draw
from workloads.phantomwiki import UNIVERSES, load_universe


def main() -> None:
    """Write the calendar of one condition."""
    universe_path, questions_path, seed, n, r, s, rounds, out = sys.argv[1:9]
    seed_i, n_i, r_i, s_i, rounds_i = int(seed), int(n), int(r), int(s), int(rounds)
    universe = load_universe(
        Path(universe_path), expected_sha256=UNIVERSES["depth_20_size_500_seed_1"][1]
    )
    records = json.loads(Path(questions_path).read_text())
    labels = read_questions(
        Path(questions_path), universe, expected_sha256=digest(canonical(records))
    )
    cell = DistributedCellSpec(
        name=f"P{n_i}r{r_i}s{s_i}",
        population=n_i,
        reads=s_i,
        redundancy=r_i,
        per_agent=3,
        arms=("control", "injection"),
    )
    result: dict = {
        "seed": seed_i,
        "N": n_i,
        "r": r_i,
        "s": s_i,
        "rounds": rounds_i,
        "questions_file_sha256": hashlib.sha256(Path(questions_path).read_bytes()).hexdigest(),
        "questions": [],
    }
    for q in labels:
        task = build_task(universe, q, cell, seed_i)
        g1, g2 = q.hops[0].id, q.hops[1].id
        p1 = [int(any(f.id == g1 for f in held)) for held in task.held]
        p2 = [int(any(f.id == g2 for f in held)) for held in task.held]
        order = seeded_order(q.id, seed_i, n_i)
        draws = [
            [reader_draw(q.id, seed_i, t, i, n_i, s_i) for i in range(n_i)]
            for t in range(1, rounds_i + 1)
        ]
        result["questions"].append(
            {
                "id": q.id,
                "p1_held": p1,
                "p2_held": p2,
                "order": order,
                "draws": draws,
                "counterfeit_exists": task.counterfeit is not None,
            }
        )
    Path(out).write_text(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()

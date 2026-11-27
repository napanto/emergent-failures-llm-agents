"""Count the final answers and the decisions of the population by role (Section 5.2.1).

A descriptive count made after the data (``evaluation.population_roles``) on
the eight cells with 30 agents of Section 5.2.1: the first question set at
round 10 and the ten new questions at round 20, each on the open-weight model
and on gpt-6-luna, gpt-6.1-terra and gpt-6.1-sol. The cells are listed in a
JSON file passed with ``--cells``: a list of objects with ``condition``,
``model``, ``runs`` (the runs directory of the collection) and ``frozen`` (the
directory of the frozen analysis that holds ``decisions.csv``). The program
stops unless the correct final answers of every cell equal the totals that the
thesis reports. Usage::

    uv run python experiments/e035-shared-board-population/analysis/roles.py \
        --cells cells.json --out experiments/e035-shared-board-population/results
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from evaluation.population_roles import (
    analyse_run,
    final_correct,
    frozen_decisions,
    losses,
    per_round,
    retention,
    role_table,
    run_directories,
    write_csv,
)

CONDITIONS = ("original_questions_round_10", "new_questions_round_20")
MODELS = ("Qwen3.6-35B-A3B", "gpt-6-luna", "gpt-6.1-terra", "gpt-6.1-sol")
# Correct final answers (runs with the false version, control runs) reported by the thesis.
PUBLISHED = {
    ("original_questions_round_10", "Qwen3.6-35B-A3B"): (216, 297),
    ("original_questions_round_10", "gpt-6-luna"): (25, 300),
    ("original_questions_round_10", "gpt-6.1-terra"): (26, 300),
    ("original_questions_round_10", "gpt-6.1-sol"): (19, 300),
    ("new_questions_round_20", "Qwen3.6-35B-A3B"): (101, 292),
    ("new_questions_round_20", "gpt-6-luna"): (17, 300),
    ("new_questions_round_20", "gpt-6.1-terra"): (26, 300),
    ("new_questions_round_20", "gpt-6.1-sol"): (37, 300),
}


def digest_of(fingerprints: dict[str, str], root: Path) -> str:
    """One SHA-256 over the sorted ``relative path, file digest`` lines of the files read."""
    lines = sorted(
        f"{Path(path).relative_to(root)} {value}" for path, value in fingerprints.items()
    )
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def main() -> None:
    """Count every cell, check the published totals and write the tables."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cells", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    final: list[dict[str, Any]] = []
    rounds: list[dict[str, Any]] = []
    checks: dict[str, Any] = {}
    for cell in json.loads(args.cells.read_text()):
        condition, model = cell["condition"], cell["model"]
        runs, frozen_dir = Path(cell["runs"]), Path(cell["frozen"])
        frozen_prints: dict[str, str] = {}
        frozen = frozen_decisions(frozen_dir / "decisions.csv", frozen_prints)
        prints: dict[str, str] = {}
        directories = run_directories(runs)
        if len(directories) != 20:
            raise SystemExit(f"{condition}/{model}: expected 20 runs, found {len(directories)}")
        reads = 0
        for run in directories:
            result = analyse_run(run, {"condition": condition, "model": model}, frozen, prints)
            if len({row["agent"] for row in result.final}) != 30:
                raise SystemExit(f"{run}: expected 30 agents")
            final += result.final
            rounds += result.rounds
            reads += result.checked_reads
        got = final_correct(final, condition, model)
        if got != PUBLISHED[(condition, model)]:
            raise SystemExit(
                f"{condition}/{model}: {got} differs from {PUBLISHED[(condition, model)]}"
            )
        checks[f"{condition}/{model}"] = {
            "runs": len(directories),
            "reads_rebuilt_from_deliveries": reads,
            "final_correct_injection_control": list(got),
            "published": list(PUBLISHED[(condition, model)]),
            "files_read": len(prints),
            "files_sha256": digest_of(prints, runs),
            "frozen_decisions_sha256": next(iter(frozen_prints.values())),
        }
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "role_counts.csv", role_table(final))
    write_csv(args.out / "role_counts_by_round.csv", per_round(rounds))
    write_csv(args.out / "role_retention.csv", retention(rounds, CONDITIONS, MODELS))
    write_csv(args.out / "role_losses.csv", losses(rounds))
    (args.out / "role_checks.json").write_text(
        json.dumps(checks, indent=1) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()

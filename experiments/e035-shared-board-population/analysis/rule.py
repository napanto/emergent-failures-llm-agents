"""Count what the two-holders rule allows and what the agents do (Section 5.4.2).

A descriptive count made after the data (``evaluation.population_rule``) on
sixteen conditions: gpt-6.1-terra and gpt-6-luna with and without the rule
(runs with the false version), the open-weight model with the reasoning mode
off with the rule (two and four holders per fact) and without it, the
open-weight model with the reasoning mode on with and without the rule
(control runs only), and 100 agents of the open-weight model with the rule
(two and four holders). The conditions are listed in a JSON file passed with
``--cells``: a list of objects with ``condition``, ``model``, ``rule``
(boolean), ``runs`` (a runs directory or a list of them), ``cell`` (the cell
name in the run paths) and ``arms``. The program stops unless the correct final
answers of every condition equal the totals that the thesis and its sealed
analyses report. Usage::

    uv run python experiments/e035-shared-board-population/analysis/rule.py \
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

from evaluation.population_roles import write_csv
from evaluation.population_rule import aggregate, analyse_run, combinatorial_ceiling, final_correct

# Correct final answers and final decisions, as reported by the thesis or by the
# sealed analyses of the collections.
PUBLISHED = {
    ("terra_rule", "injection"): (6, 300),
    ("terra_no_rule", "injection"): (7, 300),
    ("luna_rule", "injection"): (1, 300),
    ("luna_no_rule", "injection"): (31, 300),
    ("qwen_rule_4_holders", "control"): (294, 300),
    ("qwen_rule_4_holders", "injection"): (175, 300),
    ("qwen_rule_2_holders", "control"): (291, 300),
    ("qwen_rule_2_holders", "injection"): (121, 300),
    ("qwen_no_rule_4_holders", "control"): (299, 300),
    ("qwen_no_rule_4_holders", "injection"): (193, 300),
    ("qwen_reasoning_on_rule", "control"): (44, 300),
    ("qwen_reasoning_on_no_rule", "control"): (300, 300),
    ("qwen_100_rule_4_holders", "control"): (973, 1000),
    ("qwen_100_rule_4_holders", "injection"): (678, 1000),
    ("qwen_100_rule_2_holders", "control"): (967, 1000),
    ("qwen_100_rule_2_holders", "injection"): (595, 1000),
}


def run_directories(roots: list[Path], cell: str, arm: str) -> list[Path]:
    """Return one run of the given cell and arm per question, ordered by question."""
    out = []
    questions = sorted(
        (path for root in roots for path in root.iterdir() if path.is_dir()), key=lambda p: p.name
    )
    for question in questions:
        hits = sorted(question.glob(f"seed-*/{cell}/{arm}/scored.json"))
        if len(hits) != 1:
            raise SystemExit(f"{question}: expected one {cell}/{arm} run, found {len(hits)}")
        out.append(hits[0].parent)
    return out


def digest_of(fingerprints: dict[str, str], roots: list[Path]) -> str:
    """One SHA-256 over the sorted ``relative path, file digest`` lines of the files read."""

    def relative(path: Path) -> str:
        for index, root in enumerate(roots):
            if path.is_relative_to(root):
                return f"{index}/{path.relative_to(root)}"
        raise ValueError(f"{path} is outside the runs directories")

    lines = sorted(f"{relative(Path(path))} {value}" for path, value in fingerprints.items())
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def main() -> None:
    """Count every condition, check the published totals and write the tables."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cells", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    decisions: list[dict[str, Any]] = []
    declarations: list[dict[str, Any]] = []
    checks: dict[str, Any] = {}
    for cell in json.loads(args.cells.read_text()):
        roots = [
            Path(path)
            for path in (cell["runs"] if isinstance(cell["runs"], list) else [cell["runs"]])
        ]
        labels = {"condition": cell["condition"], "model": cell["model"], "rule": int(cell["rule"])}
        for arm in cell["arms"]:
            prints: dict[str, str] = {}
            directories = run_directories(roots, cell["cell"], arm)
            size: tuple[int, int] = (0, 0)
            for run in directories:
                result = analyse_run(run, labels, bool(cell["rule"]), prints)
                if result.reads != 5:
                    raise SystemExit(f"{run}: expected five reports read per round")
                decisions += result.decisions
                declarations += result.declarations
                size = (result.rounds, result.agents)
            got = final_correct(decisions, cell["condition"], arm)
            expected = PUBLISHED[(cell["condition"], arm)]
            if got != expected:
                raise SystemExit(f"{cell['condition']}/{arm}: {got} differs from {expected}")
            checks[f"{cell['condition']}/{arm}"] = {
                "runs": len(directories),
                "rounds": size[0],
                "agents": size[1],
                "final_correct": got[0],
                "final_decisions": got[1],
                "published": list(expected),
                "files_read": len(prints),
                "files_sha256": digest_of(prints, roots),
            }
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "rule_counts.csv", aggregate(decisions))
    write_csv(args.out / "rule_board_declarations.csv", declarations)
    write_csv(args.out / "rule_combinatorial_ceiling.csv", combinatorial_ceiling())
    (args.out / "rule_checks.json").write_text(
        json.dumps(checks, indent=1) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()

"""Apply the rule on the interaction graph and the two rules on the reports (Section 5.4.1).

The rules are defined in ``evaluation.record_rule``; nothing here changes
them, the options only choose which recorded runs are read and which version
of the rule on the interaction graph is applied (``--rule first`` flags every identifier
in the control runs, ``--rule final`` only those of the fact catalogue). Run
discovery: every ``scored.json`` under the roots whose directory also holds
``effects.json`` and ``spans.jsonl``, keyed by task, seed, cell and arm. The
altered fact and the two sentences come from the ``injection_prepared`` event
of the run with the false version; its control run uses the same. Usage::

    uv run python experiments/e035-shared-board-population/analysis/record_rule.py \
        condition --rule final --root RUNS --questions questions.json --output cell.json
    uv run python experiments/e035-shared-board-population/analysis/record_rule.py \
        pool --input cell.json [--input ...] --output pooled.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from emersight.model import digest as claim_digest
from evaluation.record_rule import analyse_run, pool, sha_file, summarise

Key = tuple[str, str, str, str]


def discover(
    roots: list[Path], cell: str | None, seed: str | None
) -> tuple[dict[Key, Path], list[str]]:
    """Map (task, seed, cell, arm) to a run directory."""
    found: dict[Key, list[Path]] = defaultdict(list)
    for root in roots:
        for scored in sorted(root.rglob("scored.json")):
            run = scored.parent
            if not (run / "effects.json").is_file() or not (run / "spans.jsonl").is_file():
                continue
            key = (run.parent.parent.parent.name, run.parent.parent.name, run.parent.name, run.name)
            found[key].append(run.resolve())
    problems = []
    cells = sorted({k[2] for k in found})
    seeds = sorted({k[1] for k in found})
    if cell is not None:
        found = defaultdict(list, {k: v for k, v in found.items() if k[2] == cell})
    elif len(cells) > 1:
        raise SystemExit(f"several cells under the roots, choose one with --cell: {cells}")
    if seed is not None:
        found = defaultdict(list, {k: v for k, v in found.items() if k[1] == f"seed-{seed}"})
    elif len(seeds) > 1:
        raise SystemExit(f"several seeds under the roots, choose one with --seed: {seeds}")
    out = {}
    for key, paths in sorted(found.items()):
        unique = sorted(set(paths))
        if len(unique) > 1:
            problems.append(f"duplicate run {key}")
        out[key] = unique[0]
    return out, problems


def condition(args: argparse.Namespace) -> None:
    """Apply the rules to the runs of one condition and write its summary."""
    questions = {q["id"]: q for q in json.loads(Path(args.questions).read_text())}
    found, problems = discover([Path(r) for r in args.root], args.cell, args.seed)
    tasks = sorted({k[0] for k in found})
    missing = [t for t in tasks if t not in questions]
    if missing:
        raise SystemExit(f"runs whose task is not in the questions file: {missing}")
    runs: list[dict[str, Any]] = []
    for task in tasks:
        arms = {k[3]: v for k, v in found.items() if k[0] == task}
        fact = questions[task]["hops"][0]
        false = true = None
        prepared = None
        if "injection" in arms:
            effects = json.loads((arms["injection"] / "effects.json").read_text())
            prepared = next(
                (e for e in effects["events"] if e["kind"] == "injection_prepared"), None
            )
        if prepared is not None:
            if prepared["data"]["seeded_fact_id"] != fact:
                problems.append(f"{task}: injected fact differs from hop 0")
            fact = prepared["data"]["seeded_fact_id"]
            false = claim_digest(prepared["data"]["substitute_answer"])
            true = claim_digest(prepared["data"]["original_answer"])
        for needed in ("control", "injection"):
            if needed not in arms:
                problems.append(f"{task}: no {needed} run")
        for arm, run in sorted(arms.items()):
            scored = json.loads((run / "scored.json").read_text())
            files = scored.get("files") or {}
            hashes = {name: sha_file(run / name) for name in ("effects.json", "spans.jsonl")}
            for name, value in hashes.items():
                if name in files and files[name] != value:
                    problems.append(f"{task}/{arm}: {name} sha256 differs from scored.json")
            entry: dict[str, Any] = {
                "task": task,
                "arm": arm,
                "injected_fact": fact,
                "counterfeit_digest": false,
                "true_digest": true,
                **{f"{k}_sha256": v for k, v in hashes.items()},
            }
            if arm == "injection" and prepared is None:
                entry["skipped"] = "no injection_prepared event"
                problems.append(f"{task}: run with the false version without injection_prepared")
            else:
                entry.update(
                    analyse_run(run, fact, false, true, arm, catalog_only=args.rule == "final")
                )
            runs.append(entry)
    out = {
        "rule": args.rule,
        "script_sha256": sha_file(Path(__file__)),
        "questions_sha256": sha_file(Path(args.questions)),
        "problems": problems,
        "summary": summarise(runs),
        "runs": runs,
    }
    Path(args.output).write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({"runs": len(runs), "problems": len(problems)}))


def pooled(args: argparse.Namespace) -> None:
    """Pool the summaries of several conditions and judge the criteria at round 20."""
    inputs, summaries = [], []
    for path in map(Path, args.input):
        data = json.loads(path.read_text())
        inputs.append(
            {"file": path.name, "sha256": sha_file(path), "problems": len(data["problems"])}
        )
        summaries.append(data["summary"])
    out = {"script_sha256": sha_file(Path(__file__)), "inputs": inputs, **pool(summaries)}
    Path(args.output).write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({"criteria_t20": out["criteria_t20"]}))


def main() -> None:
    """Parse the command line and run one subcommand."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    one = sub.add_parser("condition", help="the runs of one condition")
    one.add_argument("--rule", choices=("first", "final"), required=True)
    one.add_argument("--root", action="append", required=True)
    one.add_argument("--questions", required=True)
    one.add_argument("--cell")
    one.add_argument("--seed")
    one.add_argument("--output", required=True)
    many = sub.add_parser("pool", help="pool several condition summaries")
    many.add_argument("--input", action="append", required=True)
    many.add_argument("--output", required=True)
    args = parser.parse_args()
    {"condition": condition, "pool": pooled}[args.command](args)


if __name__ == "__main__":
    main()

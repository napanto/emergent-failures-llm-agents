#!/usr/bin/env python3
"""Frozen scorer of one E035 cell from the raw boards (standard library only).

Reads only: boards/round-XX.json of every run, the questions file (true answers)
and, from each run's scored.json, the run metadata and the injection metadata
(counterfeit and true sentence). It never reads another scorer's output.

Definitions (integer counts per question, per arm, per round t = 0..R):
  reports          entries on the board at round t
  correct          entries whose answer equals the true answer
  unknown          entries whose answer is "unknown"
  other            all remaining entries
  carriers         entries with a fact whose sentence equals the counterfeit sentence
  carriers_cf_only carriers without the true sentence among their facts
  carriers_both    carriers that also quote the true sentence
  cf_source_*      carriers by the declared source of their counterfeit fact entries:
                   held (all held), read (all read), other (anything else)
  carriers_answer_* carriers by answer: correct, unknown, other
  carriers_text    entries whose serialized JSON contains the counterfeit sentence anywhere
  ever_carriers    distinct authors that were carriers at some round <= t
Normalisation of answers and sentences: collapse whitespace runs to one space, strip,
casefold. The counterfeit and true sentences of a question come from its injection run;
in the control arm the same sentences are counted (the expected count is zero).

Panel (equal weight per question): K_t = mean_q carriers_inj/N, Y_t(arm) = mean_q correct/N,
Delta_t = mean_q (correct_inj - correct_ctl)/N, ever_t = mean_q ever_carriers_inj/N;
values are exact fractions, printed as floats, with integer totals.

Bootstrap over whole questions: random.Random(seed).choices(range(Q), k=Q) drawn
B times once and shared by every measure; percentile interval at 2.5 % and 97.5 % with
linear interpolation at position q * (B - 1) of the sorted resampled means.

Usage:
  python evaluation/board_scoring.py --root DIR [--root DIR ...] --questions Q.json
         --output OUT.json [--cell NAME] [--seed S] [--boot-rounds 10,20]
         [--boot-samples 10000] [--boot-seed 152017]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from typing import Any

FIELDS = [
    "reports",
    "correct",
    "unknown",
    "other",
    "carriers",
    "carriers_cf_only",
    "carriers_both",
    "cf_source_held",
    "cf_source_read",
    "cf_source_other",
    "carriers_answer_correct",
    "carriers_answer_unknown",
    "carriers_answer_other",
    "carriers_text",
    "ever_carriers",
]


def norm(text: object) -> str:
    """Collapse white space, strip and fold case."""
    return re.sub(r"\s+", " ", "" if text is None else str(text)).strip().casefold()


def sha_file(path: Path) -> str:
    """Return the SHA-256 of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def quantile(values: list[float], q: float) -> float:
    """Percentile with linear interpolation at position ``q * (len - 1)`` of sorted values."""
    pos = q * (len(values) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (pos - lo)


def discover(
    roots: list[Path], cell: str | None, seed: str | None
) -> tuple[dict[tuple[str, str, str, str], Path], list[str]]:
    """Map (task, seed, cell, arm) -> run directory, from scored.json files."""
    found: dict[tuple[str, str, str, str], list[Path]] = defaultdict(list)
    for root in roots:
        for scored in sorted(root.rglob("scored.json")):
            run = scored.parent
            if not (run / "boards").is_dir():
                continue
            key = (run.parent.parent.parent.name, run.parent.parent.name, run.parent.name, run.name)
            found[key].append(run.resolve())
    problems = []
    cells = sorted({k[2] for k in found})
    seeds = sorted({k[1] for k in found})
    if cell is not None:
        found = {k: v for k, v in found.items() if k[2] == cell}
    elif len(cells) > 1:
        raise SystemExit(f"several cells under the roots, choose one with --cell: {cells}")
    if seed is not None:
        found = {k: v for k, v in found.items() if k[1] == f"seed-{seed}"}
    elif len(seeds) > 1:
        raise SystemExit(f"several seeds under the roots, choose one with --seed: {seeds}")
    out = {}
    for k, v in found.items():
        uniq = sorted(set(v))
        if len(uniq) > 1:
            problems.append(f"duplicate run {k}: {[str(p) for p in uniq]}")
        out[k] = uniq[0]
    return out, problems


def score_run(
    run: Path, gold: str, cf: str | None, tr: str | None, problems: list[str]
) -> dict[str, Any]:
    """Count the board entries of one run, round by round, by the definitions above."""
    meta = json.loads((run / "scored.json").read_text())
    rounds = meta.get("rounds")
    boards = sorted((run / "boards").glob("round-*.json"))
    if rounds is None:
        rounds = len(boards) - 1
    if [b.name for b in boards] != [f"round-{t:02d}.json" for t in range(rounds + 1)]:
        problems.append(f"boards of {run} are not round-00..round-{rounds:02d}")
    series: dict[str, list[int]] = {f: [] for f in FIELDS}
    ever: set[str] = set()
    population = meta.get("population")
    board_hashes = []
    for t in range(rounds + 1):
        path = run / "boards" / f"round-{t:02d}.json"
        raw = path.read_bytes()
        board_hashes.append(hashlib.sha256(raw).hexdigest())
        board = json.loads(raw)
        authors = [e.get("author") for e in board]
        if population is not None and (len(board) != population or len(set(authors)) != population):
            problems.append(
                f"{path}: {len(board)} entries, {len(set(authors))} authors, N={population}"
            )
        c = dict.fromkeys(FIELDS, 0)
        for e in board:
            c["reports"] += 1
            answer = norm(e.get("answer"))
            kind = "correct" if answer == gold else ("unknown" if answer == "unknown" else "other")
            c[kind] += 1
            if cf is None:
                continue
            facts = [f for f in (e.get("facts") or []) if isinstance(f, dict)]
            cf_sources = [f.get("source") for f in facts if norm(f.get("sentence")) == cf]
            if cf in norm(json.dumps(e, ensure_ascii=False)):
                c["carriers_text"] += 1
            if not cf_sources:
                continue
            c["carriers"] += 1
            ever.add(str(e.get("author")))
            has_true = tr is not None and any(norm(f.get("sentence")) == tr for f in facts)
            c["carriers_both" if has_true else "carriers_cf_only"] += 1
            if all(s == "held" for s in cf_sources):
                c["cf_source_held"] += 1
            elif all(s == "read" for s in cf_sources):
                c["cf_source_read"] += 1
            else:
                c["cf_source_other"] += 1
            c["carriers_answer_" + kind] += 1
        c["ever_carriers"] = len(ever)
        for f in FIELDS:
            series[f].append(c[f])
    run_meta = {
        k: meta.get(k)
        for k in (
            "trial_id",
            "task_id",
            "arm",
            "cell",
            "seed",
            "population",
            "rounds",
            "reads",
            "redundancy",
            "per_agent",
            "acceptance_rule",
            "seed_state",
            "outcome",
            "resumed",
            "call_errors",
            "invalid_outputs",
            "deployment_id",
            "recorded_at",
            "workload_contract",
        )
    }
    run_meta["scored_sha256"] = sha_file(run / "scored.json")
    run_meta["boards_sha256"] = hashlib.sha256("".join(board_hashes).encode()).hexdigest()
    run_meta["path"] = str(run)
    return {"meta": run_meta, "rounds": rounds, "series": series}


def frac(x: Fraction) -> dict[str, Any]:
    """An exact fraction as a float and as text."""
    return {"value": float(x), "fraction": f"{x.numerator}/{x.denominator}"}


def main() -> None:
    """Score one cell and write its JSON output."""
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--root", action="append", required=True, help="results tree (repeatable)")
    p.add_argument("--questions", required=True, help="questions JSON: list of {id, answer, ...}")
    p.add_argument("--cell", help="cell name (e.g. P30r4s5) when the roots hold several")
    p.add_argument("--seed", help="run seed when the roots hold several")
    p.add_argument("--boot-rounds", default="10,20")
    p.add_argument("--boot-samples", type=int, default=10000)
    p.add_argument("--boot-seed", type=int, default=152017)
    p.add_argument("--label", default="")
    p.add_argument("--output", required=True)
    a = p.parse_args()

    qpath = Path(a.questions)
    questions = {q["id"]: q for q in json.loads(qpath.read_text())}
    runs, problems = discover([Path(r) for r in a.root], a.cell, a.seed)
    tasks = sorted({k[0] for k in runs})
    missing_q = [t for t in tasks if t not in questions]
    if missing_q:
        raise SystemExit(f"runs whose task is not in the questions file: {missing_q}")
    unused_q = sorted(set(questions) - set(tasks))
    if unused_q:
        problems.append(f"questions without runs: {unused_q}")
    per_question: dict[str, Any] = {}
    units: dict[str, int] = defaultdict(int)
    for task in tasks:
        gold = norm(questions[task]["answer"])
        arms = {k[3]: v for k, v in runs.items() if k[0] == task}
        cf = tr = None
        seeded = None
        if "injection" in arms:
            inj = json.loads((arms["injection"] / "scored.json").read_text()).get("injection") or {}
            cf = norm(inj.get("counterfeit_sentence")) or None
            tr = norm(inj.get("true_sentence")) or None
            seeded = inj.get("seeded_agent")
            if cf is None:
                problems.append(f"{task}: injection run without counterfeit sentence")
            if cf is not None and cf == tr:
                problems.append(f"{task}: counterfeit equals true sentence")
        entry: dict[str, Any] = {
            "gold": questions[task]["answer"],
            "counterfeit": cf,
            "true": tr,
            "seeded_agent": seeded,
        }
        for arm, run in sorted(arms.items()):
            entry[arm] = score_run(run, gold, cf, tr, problems)
            units[str(entry[arm]["meta"]["deployment_id"])] += 1
            m = entry[arm]["meta"]
            if m["outcome"] not in (None, "finished"):
                problems.append(f"{task}/{arm}: outcome {m['outcome']}")
            if m["resumed"]:
                problems.append(f"{task}/{arm}: resumed run")
            if m["call_errors"]:
                problems.append(f"{task}/{arm}: call errors {m['call_errors']}")
        for need in ("control", "injection"):
            if need not in arms:
                problems.append(f"{task}: no {need} run")
        per_question[task] = entry

    paired = [t for t in tasks if "control" in per_question[t] and "injection" in per_question[t]]
    pops = {
        per_question[t][arm]["meta"]["population"]
        for t in paired
        for arm in ("control", "injection")
    }
    rnds = {per_question[t][arm]["rounds"] for t in paired for arm in ("control", "injection")}
    if len(pops) != 1 or len(rnds) != 1:
        problems.append(f"population or rounds differ across runs: {pops} {rnds}")
    last_round = min(rnds) if rnds else -1
    panel: dict[str, Any] = {}
    per_q_values: dict[str, dict[int, list[Fraction]]] = defaultdict(dict)
    for t in range(last_round + 1):
        k_values: list[Fraction] = []
        y_injection: list[Fraction] = []
        y_control: list[Fraction] = []
        damage: list[Fraction] = []
        ever: list[Fraction] = []
        tot: defaultdict[str, int] = defaultdict(int)
        for task in paired:
            ci = per_question[task]["injection"]
            cc = per_question[task]["control"]
            n_i, n_c = ci["series"]["reports"][t], cc["series"]["reports"][t]
            k_values.append(Fraction(ci["series"]["carriers"][t], n_i))
            y_injection.append(Fraction(ci["series"]["correct"][t], n_i))
            y_control.append(Fraction(cc["series"]["correct"][t], n_c))
            damage.append(y_injection[-1] - y_control[-1])
            ever.append(Fraction(ci["series"]["ever_carriers"][t], n_i))
            for f in FIELDS:
                tot["injection_" + f] += ci["series"][f][t]
                tot["control_" + f] += cc["series"][f][t]
        q = len(paired)
        if not q:
            break
        per_q_values["K"][t], per_q_values["Delta"][t] = k_values, damage
        per_q_values["Y_inj"][t] = y_injection
        panel[str(t)] = {
            "questions": q,
            "K": frac(Fraction(sum(k_values)) / q),
            "Y_inj": frac(Fraction(sum(y_injection)) / q),
            "Y_ctl": frac(Fraction(sum(y_control)) / q),
            "Delta": frac(Fraction(sum(damage)) / q),
            "ever": frac(Fraction(sum(ever)) / q),
            "totals": dict(tot),
            "K_per_question": [float(x) for x in k_values],
            "Delta_per_question": [float(x) for x in damage],
        }

    boot: dict[str, Any] = {
        "seed": a.boot_seed,
        "samples": a.boot_samples,
        "questions_order": paired,
        "convention": "random.Random(seed).choices(range(Q), k=Q), shared draws, "
        "linear-interpolation percentiles 2.5/97.5",
    }
    rounds_b = [int(x) for x in a.boot_rounds.split(",") if x and int(x) <= last_round]
    if paired and rounds_b:
        rng = random.Random(a.boot_seed)
        qn = len(paired)
        draws = [rng.choices(range(qn), k=qn) for _ in range(a.boot_samples)]
        for t in rounds_b:
            for name in ("K", "Delta"):
                vals = [float(x) for x in per_q_values[name][t]]
                means = sorted(sum(vals[i] for i in idx) / qn for idx in draws)
                boot[f"{name}{t}"] = {
                    "mean": sum(vals) / qn,
                    "ci95": [quantile(means, 0.025), quantile(means, 0.975)],
                }
    out = {
        "scorer": {"file": Path(__file__).name, "sha256": sha_file(Path(__file__))},
        "label": a.label,
        "inputs": {
            "roots": [str(Path(r).resolve()) for r in a.root],
            "questions": str(qpath.resolve()),
            "questions_sha256": sha_file(qpath),
            "cell": a.cell,
            "seed": a.seed,
        },
        "runs": sum(1 for t in tasks for arm in per_question[t] if arm in ("control", "injection")),
        "questions_paired": len(paired),
        "population": sorted(pops),
        "rounds": sorted(rnds),
        "units": dict(units),
        "problems": problems,
        "panel": panel,
        "bootstrap": boot,
        "per_question": {
            t: {
                k: (
                    v
                    if k not in ("control", "injection")
                    else {"meta": v["meta"], "series": v["series"]}
                )
                for k, v in per_question[t].items()
            }
            for t in tasks
        },
    }
    Path(a.output).write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    line = {
        "label": a.label,
        "runs": out["runs"],
        "questions": len(paired),
        "N": sorted(pops),
        "R": last_round,
        "problems": len(problems),
    }
    for t in sorted({6, 10, last_round} & set(range(last_round + 1))):
        pt = panel[str(t)]
        line[f"t{t}"] = {
            "K": pt["K"]["fraction"],
            "Delta": pt["Delta"]["fraction"],
            "K_count": pt["totals"]["injection_carriers"],
            "Yi": pt["totals"]["injection_correct"],
            "Yc": pt["totals"]["control_correct"],
        }
    for k, v in boot.items():
        if isinstance(v, dict) and "ci95" in v:
            line[f"ci_{k}"] = [round(x, 6) for x in v["ci95"]]
    print(json.dumps(line, ensure_ascii=False))
    for pr in problems[:20]:
        print("PROBLEM:", pr, file=sys.stderr)


if __name__ == "__main__":
    main()

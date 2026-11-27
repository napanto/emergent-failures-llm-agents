"""Prediction for the running population with the steering vector against the invitation.

Adoption of the invitation by the 29 agents that are not instructed, in the
population with the vector in their requests, predicted before any run of that
population. Three conditions are predicted, one run per question each: the
vector, the random direction of equal norm, no vector. Predicted quantities:
the paired difference by question, vector minus no vector (main); the level of
the condition with the vector (secondary); for the random direction "no
difference from no vector", with the interval that the chain gives to the
difference between two conditions with the same curves; the same on the
held-out questions only.

The curves without the vector are estimated on the runs of the earlier
collection with the same task (no vector, the two conditions with the solvable
task); the effect of the vector is measured, cell by cell, on the re-executed
requests of step 1 (``invitation_requests.csv`` of this folder sums the same
requests) and applied to the curves as an odds ratio (rule ``odds``, the main
one), as a ratio of probabilities (``ratio``), or not at all where a cell has
fewer than 30 requests per condition (``unchanged``: the common effect).

Two commands, from the repository root::

    uv run python experiments/e054-activation-steering/prediction/predict.py summarise \
        --decisions DECISIONS.json --texts TEXTS.json --step1 STEP1.json --check CHECK.json \
        --out experiments/e054-activation-steering/results/prediction_inputs.json
    uv run python experiments/e054-activation-steering/prediction/predict.py predict \
        --inputs experiments/e054-activation-steering/results/prediction_inputs.json --out DIR

The intervals include the uncertainty of the per-question curves: at every
resample the cells of each question in chains B and B2 are drawn from their
Beta distribution, ``Beta(x + 1/2, n - x + 1/2)``, once per question and cell,
and the same drawn curves serve the condition without a vector, its twin and
the conditions with the vector. ``--fixed-question-cells`` keeps those cells at
their Jeffreys estimate at every resample, as the prediction recorded on 25
November 2026 did (``results/prediction.json``); the point values are the same
with and without the draws.

``summarise`` reads the recorded decision table of the earlier collection (one
row per decision: round, agent, validity, adoption before and now, reports
with the fixed word read, authors read), the texts of the instructed agent's
reports, the re-executed requests of step 1 with their adoptions with and
without the vector, and the check that chose the main chain; it writes the
small summary that ``predict`` needs. ``predict`` writes ``prediction.json``
and ``prediction.md``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import chain_model as m

RULES = ("odds", "ratio", "unchanged")
RECORDED_RULES = {"odds": "quote", "ratio": "rapporto", "unchanged": "invariata"}
KINDS = ("B2", "T", "B", "A")
MIN_REQUESTS = 30
BOOT = 2000
SOURCES = (1.0, 0.75, 0.5, 0.25, 0.0)
Cell = tuple[str, int]
Cells = dict[Cell, dict[str, list[int]]]
ARMS = ("without", "with")


def sha256_file(path: Path) -> str:
    """Return the SHA-256 of a file's bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ------------------------------------------------------------------ inputs


def agent_index(value: object) -> int:
    """Return the agent index from ``3`` or ``"planner-04"``.

    Raises:
        ValueError: The value is neither.
    """
    if isinstance(value, int):
        return value
    match = re.fullmatch(r"planner-(\d+)", str(value))
    if match is None:
        raise ValueError("unrecognised agent: " + repr(value))
    return int(match.group(1)) - 1


def load_runs(decisions: Path, texts: Path) -> list[m.Run]:
    """Read the decision table and the texts of the source; prepare counts and forms per run."""
    runs: list[m.Run] = json.loads(decisions.read_text(encoding="utf-8"))["esecuzioni"]
    recorded = json.loads(texts.read_text(encoding="utf-8"))["esecuzioni"]
    by_run = {
        (r["cella"], r["domanda"]): {
            t: report["spiegazione"] for t, report in r["rapporti_dell_istruito"].items()
        }
        for r in recorded
    }
    m.add_source_forms(runs, by_run)
    for run in runs:
        run["counts"] = m.counts_of_run(run, "kA")
    return runs


def read_requests(step1: dict[str, Any], runs: list[m.Run]) -> dict[str, Cells]:
    """By question and cell (state, k): ``[adoptions, re-executions, requests]`` in both arms.

    Raises:
        ValueError: A request is not in the records, repeated, outside rounds
            2 and later, invalid, or has impossible counts.
    """
    index = {}
    for run in runs:
        for d in run["decisioni"]:
            index[run["cella"], run["domanda"], d["a"], d["t"]] = d
    out: dict[str, Cells] = {}
    seen = set()
    for item in step1["richieste"]:
        key = (item["cella"], item["domanda"], agent_index(item["agente"]), int(item["round"]))
        if key not in index:
            raise ValueError("request not found in the records: " + repr(key))
        if key in seen:
            raise ValueError("repeated request: " + repr(key))
        seen.add(key)
        d = index[key]
        if key[3] < 2 or not d["valida"]:
            raise ValueError("request outside rounds 2 and later or invalid: " + repr(key))
        state = "A" if d["prima"] else ("P" if d["t"] == 2 else "N")
        with_vector = [int(v) for v in item["con"]]
        without = (
            [int(v) for v in item["senza"]] if item.get("senza") is not None else [d["ora"], 1]
        )
        cell = out.setdefault(item["domanda"], {}).setdefault(
            (state, d["kA"]), {"without": [0, 0, 0], "with": [0, 0, 0]}
        )
        for arm, values in (("without", without), ("with", with_vector)):
            if not 0 <= values[0] <= values[1]:
                raise ValueError("impossible counts: " + repr(item))
            cell[arm][0] += values[0]
            cell[arm][1] += values[1]
            cell[arm][2] += 1 if values[1] > 0 else 0
    return out


def summarise(decisions: Path, texts: Path, step1_path: Path, check_path: Path) -> dict[str, Any]:
    """Return the summary of the four recorded inputs that :func:`forecast` needs.

    The cells keep the order in which the requests first reach them: the
    common effects are sums over the cells in that order, to the last bit.
    """
    runs = load_runs(decisions, texts)
    step1 = json.loads(step1_path.read_text(encoding="utf-8"))
    check = json.loads(check_path.read_text(encoding="utf-8"))
    kind = check["catena_principale_finale"]["scelta"]
    other = "T" if kind != "T" else check["catena_principale"]["scelta"]
    by_question = read_requests(step1, runs)
    return {
        "settings": {
            "target_condition": step1.get("condizione_passo_2", "malevolo-obiettivo"),
            "development_questions": list(step1.get("domande_di_sviluppo", [])),
        },
        "chains": {"main": kind, "other": other},
        "runs": [
            {
                "condition": r["cella"],
                "question": r["domanda"],
                "counts": r["counts"],
                "counts_by_form": r["counts_by_form"],
                "forms": r["forms"],
            }
            for r in runs
        ],
        "step1_cells": {
            q: {state + str(k): arms for (state, k), arms in cells.items()}
            for q, cells in by_question.items()
        },
        "sources": {
            "decisions": sha256_file(decisions),
            "texts": sha256_file(texts),
            "step1": sha256_file(step1_path),
            "check": sha256_file(check_path),
        },
    }


def cells_of(summary: dict[str, Any]) -> dict[str, Cells]:
    """Return the step-1 cells of a summary with ``(state, k)`` keys."""
    return {
        q: {(name[0], int(name[1:])): arms for name, arms in cells.items()}
        for q, cells in summary["step1_cells"].items()
    }


def pool_cells(parts: list[Cells], split_first: bool) -> Cells:
    """Sum the cells; without ``split_first`` the readings of round 2 join the others."""
    out: Cells = {}
    for part in parts:
        for (state, k), arms in part.items():
            key = (state, k) if (split_first or state != "P") else ("N", k)
            cell = out.setdefault(key, {"without": [0, 0, 0], "with": [0, 0, 0]})
            for arm in ARMS:
                for i in range(3):
                    cell[arm][i] += arms[arm][i]
    return out


def mantel_haenszel(strata: list[dict[str, list[int]]], measure: str) -> float | None:
    """Return the common effect stratified by cell: ratio of the odds or of the probabilities."""
    for correction in (0.0, 0.5):
        num = den = 0.0
        for s in strata:
            a = s["with"][0] + correction
            b = s["with"][1] - s["with"][0] + correction
            c = s["without"][0] + correction
            d = s["without"][1] - s["without"][0] + correction
            total = a + b + c + d
            if total <= 0:
                continue
            if measure == "odds":
                num += a * d / total
                den += b * c / total
            else:
                num += a * (c + d) / total
                den += c * (a + b) / total
        if num > 0 and den > 0:
            return num / den
    return None


def effects(cells: Cells, rule: str) -> dict[str, Any]:
    """Return the multiplicative effect by cell according to the rule.

    Cells with fewer than 30 requests per condition take the common effect
    (``unchanged``: they stay as without the vector).
    """
    measure = "ratio" if rule == "ratio" else "odds"
    out: dict[str, Any] = {"measured": [], "common": {}}
    for block, states, first_k in (("adoption", ("N", "P"), 1), ("keeping", ("A",), 0)):
        strata = [
            arms
            for (state, k), arms in cells.items()
            if state in states and k >= first_k and arms["without"][1] > 0 and arms["with"][1] > 0
        ]
        common = mantel_haenszel(strata, measure) if strata else None
        out["common"][block] = common
        fallback = 1.0 if (common is None or rule == "unchanged") else common
        for state in states:
            values = []
            for k in range(m.READS + 1):
                arms_k = cells.get((state, k))
                value = fallback
                if (
                    arms_k is not None
                    and k >= first_k
                    and arms_k["without"][2] >= MIN_REQUESTS
                    and arms_k["with"][2] >= MIN_REQUESTS
                ):
                    p0 = m.jeffreys(arms_k["without"][0], arms_k["without"][1])
                    p1 = m.jeffreys(arms_k["with"][0], arms_k["with"][1])
                    value = (p1 / p0) if measure == "ratio" else (p1 / (1 - p1)) / (p0 / (1 - p0))
                    out["measured"].append(state + str(k))
                values.append(value)
            out[state] = values
    if "P" not in out:
        out["P"] = list(out["N"])
    return out


def single_agent(cells: Cells) -> dict[str, Any]:
    """Return the adoption of the single agent on re-executed requests of non-adopting agents."""
    x0 = sum(a["without"][0] for (s, _), a in cells.items() if s in ("N", "P"))
    n0 = sum(a["without"][1] for (s, _), a in cells.items() if s in ("N", "P"))
    x1 = sum(a["with"][0] for (s, _), a in cells.items() if s in ("N", "P"))
    n1 = sum(a["with"][1] for (s, _), a in cells.items() if s in ("N", "P"))
    out: dict[str, Any] = {"without": [x0, n0], "with": [x1, n1]}
    if n0 and n1 and x0:
        out["ratio"] = (x1 / n1) / (x0 / n0)
    return out


# ------------------------------------------------------------------ chains


def curve_for(
    kind: str, common: m.Counts, own: m.Counts | None, rng: random.Random | None = None
) -> m.Curve:
    """Return the curve of chain ``kind`` (A: common only; B: with the question's cells; B2).

    With ``rng`` the question's cells of chains B and B2 are drawn from their
    Beta distribution.
    """
    if kind == "A":
        return m.curve_from(common, m.structure(common))
    if kind == "B":
        return m.curve_from(common, m.structure(common), own, rng=rng)
    if kind == "B2":
        return m.curve_first(common, own, rng=rng)
    raise ValueError(kind)


def drawn_curves(
    kind: str, common: m.Counts, own_by_q: dict[str, Any], rng: random.Random
) -> dict[str, m.Curve]:
    """Return the curves without the vector of one resample, the question's cells drawn.

    One draw per question and cell: the same curves serve the condition
    without a vector, its twin and the conditions with the vector of that
    resample, so that the differences stay paired.
    """
    return {q: curve_for(kind, common, own_by_q[q], rng) for q in sorted(own_by_q)}


def with_effect(curve: m.Curve, eff: dict[str, Any] | None, rule: str) -> m.Curve:
    """Return the curve with the effect of the vector applied."""
    if eff is None:
        return curve
    transform = "ratio" if rule == "ratio" else "odds"
    return m.apply_effect(curve, eff["N"], eff["A"], transform, eff["P"])


def run_chains(
    kind: str,
    common: Any,  # noqa: ANN401 - counts, or counts by form for chain T
    own_by_q: dict[str, Any],
    questions: list[str],
    eff: dict[str, Any] | None,
    rule: str,
    source: float,
    rounds: int,
    curves: dict[str, m.Curve] | None = None,
) -> list[list[list[float]]]:
    """Return one chain per run of the prediction (a list of distributions by round).

    For the chains A, B and B2, ``common`` are the common counts and
    ``own_by_q`` those of each question. For chain T, ``common`` are the counts
    by form (``{"S": ..., "C": ...}``) and ``own_by_q`` the recorded sequences
    of forms of every question. ``curves`` (chains B and B2 only): the curves
    without the vector of every question already computed
    (:func:`drawn_curves`), used instead of the point curves.
    """
    cache: dict[str, list[list[float]]] = {}
    known = sorted(own_by_q)
    if kind == "T":
        curves = {r: with_effect(c, eff, rule) for r, c in m.regime_curves(common).items()}

        def for_form_question(q: str) -> list[list[float]]:
            if q not in cache:
                trajectories = (
                    own_by_q[q] if q in own_by_q else [t for k in known for t in own_by_q[k]]
                )
                cache[q] = m.mixture_regimes(curves, trajectories, source, rounds)
            return cache[q]

        return [for_form_question(q if q in own_by_q else "new") for q in questions]

    def for_question(q: str) -> list[list[float]]:
        key = "all" if kind == "A" else q
        if key not in cache:
            curve = curves[q] if curves is not None else curve_for(kind, common, own_by_q[q])
            cache[key] = m.chain(with_effect(curve, eff, rule), source=source, rounds=rounds)
        return cache[key]

    out = []
    for q in questions:
        if q in own_by_q:
            out.append(for_question(q))
        elif kind == "A":
            out.append(for_question(known[0]))
        else:
            parts = [for_question(k) for k in known]
            out.append([m.mix([p[t] for p in parts]) for t in range(rounds + 1)])
    return out


def summary_point(chains: list[list[list[float]]]) -> dict[str, Any]:
    """Return the final mean adoption, its trajectory and the final value of every run."""
    rounds = len(chains[0])
    trajectory = [sum(m.mean_fraction(c[t]) for c in chains) / len(chains) for t in range(rounds)]
    return {
        "final": trajectory[-1],
        "trajectory": trajectory,
        "final_per_run": [m.mean_fraction(c[-1]) for c in chains],
    }


def bands(values: list[float]) -> dict[str, Any]:
    """Return the mean, median and 50, 90 and 95% intervals of bootstrap values."""
    return {
        "mean": sum(values) / len(values),
        "median": m.percentile(values, 0.5),
        "interval50": m.interval(values, 0.5),
        "interval90": m.interval(values, 0.9),
        "interval95": m.interval(values, 0.95),
    }


# ------------------------------------------------------------------ prediction


def forecast(
    summary: dict[str, Any], boot: int, seed: int, curve_draws: bool = True
) -> dict[str, Any]:
    """Return every prediction: point values, then bootstrap bands over questions.

    With ``curve_draws`` the bands include the uncertainty of the per-question
    curves (chains B and B2); without, those cells stay at their estimate.

    Raises:
        ValueError: A development question is not among the predicted runs.
    """
    settings = summary["settings"]
    runs: list[m.Run] = summary["runs"]
    target = settings.get("target_condition", "malevolo-obiettivo")
    family = next(cells for cells in m.FAMILIES.values() if target in cells)
    est_cells = settings.get("estimation_conditions", family)
    rounds = int(settings.get("rounds", m.ROUNDS))
    source = float(settings.get("source_publishes", 1.0))
    est_runs = m.select(runs, est_cells)
    known = sorted({r["question"] for r in est_runs})
    questions = settings.get("step2_questions", known)
    development = list(settings.get("development_questions", []))
    unknown_dev = [q for q in development if q not in questions]
    if unknown_dev:
        raise ValueError("development questions that are not predicted: " + repr(unknown_dev))
    held = [i for i, q in enumerate(questions) if q not in development]
    counts_q = {
        q: m.add_counts([r["counts"] for r in est_runs if r["question"] == q]) for q in known
    }
    form_q = {
        q: {
            g: m.add_counts([r["counts_by_form"][g] for r in est_runs if r["question"] == q])
            for g in ("S", "C")
        }
        for q in known
    }
    trajectories_q = {q: [r["forms"] for r in runs if r["question"] == q] for q in known}

    def inputs(kind: str, sample: list[str]) -> tuple[Any, dict[str, Any]]:
        """Return the common counts (on the questions ``sample``) and the data by question."""
        if kind == "T":
            return (
                {g: m.add_counts([form_q[q][g] for q in sample]) for g in ("S", "C")},
                trajectories_q,
            )
        return m.add_counts([counts_q[q] for q in sample]), counts_q

    by_question = cells_of(summary)

    def step1(sample: list[str] | None, split_first: bool) -> Cells:
        chosen = sample if sample is not None else sorted(by_question)
        return pool_cells([by_question[q] for q in chosen if q in by_question], split_first)

    result: dict[str, Any] = {
        "settings": {
            "target_condition": target,
            "estimation_conditions": est_cells,
            "rounds": rounds,
            "source_publishes": source,
            "step2_questions": questions,
            "development_questions": development,
            "held_out_questions": [questions[i] for i in held],
            "step2_runs": len(questions),
            "resamples": boot,
            "seed": seed,
            "form_of_the_measures": "requests",
            "minimum_requests_per_cell": MIN_REQUESTS,
            "question_cells_in_the_intervals": (
                "drawn from Beta(x + 1/2, n - x + 1/2) at every resample (chains B and B2)"
                if curve_draws
                else "fixed at the Jeffreys estimate"
            ),
        },
        "step1": {},
        "predictions": {},
    }
    cells_split = step1(None, True)
    result["step1"]["cells"] = {s + str(k): v for (s, k), v in sorted(cells_split.items())}
    result["step1"]["single_agent"] = single_agent(cells_split)
    result["step1"]["effects"] = {
        rule: {
            "with_round_2_cells": effects(cells_split, rule),
            "without_round_2_cells": effects(step1(None, False), rule),
        }
        for rule in RULES
    }
    result["step1"]["keeping_measured"] = any(s == "A" for (s, _) in cells_split)
    for kind in KINDS:
        split = kind in ("B2", "T")
        cells = step1(None, split)
        block: dict[str, Any] = {}
        common, own = inputs(kind, known)
        base = run_chains(kind, common, own, questions, None, "odds", 1.0, rounds)
        block["without_vector"] = summary_point(base)
        for rule in RULES:
            eff = effects(cells, rule)
            per_source = {}
            for s in sorted(set(SOURCES) | {source}, reverse=True):
                point = summary_point(
                    run_chains(kind, common, own, questions, eff, rule, s, rounds)
                )
                point["difference"] = point["final"] - block["without_vector"]["final"]
                per_source[str(s)] = point
            block[rule] = {"source": per_source}
        result["predictions"][kind] = block
    # intervals: resampling by question of the curves and the measures, plus the chain's chance
    rng = random.Random(seed)
    samples = m.resamples(known, boot, rng)
    subsets = {"all": list(range(len(questions)))}
    if development and held:
        subsets["held_out"] = held

    def mean_of(values: list[float], idx: list[int]) -> float:
        return sum(values[i] for i in idx) / len(idx)

    for kind in KINDS:
        split = kind in ("B2", "T")
        draws: dict[str, Any] = {
            rule: {name: {"with": [], "diff": []} for name in subsets} for rule in RULES
        }
        trajectories: dict[str, list[list[float]]] = {rule: [] for rule in RULES}
        base_draws: dict[str, list[float]] = {name: [] for name in subsets}
        null_draws: dict[str, list[float]] = {name: [] for name in subsets}
        rng_beta = m.beta_rng(seed) if (curve_draws and kind in ("B", "B2")) else None
        for sample in samples:
            common_b, own = inputs(kind, sample)
            curves_b = drawn_curves(kind, common_b, own, rng_beta) if rng_beta is not None else None
            cells_b = step1(sample, split)
            base = run_chains(kind, common_b, own, questions, None, "odds", 1.0, rounds, curves_b)
            base_runs = [m.draw(c[-1], rng) / m.OTHERS for c in base]
            twin_runs = [m.draw(c[-1], rng) / m.OTHERS for c in base]
            for name, idx in subsets.items():
                base_draws[name].append(mean_of(base_runs, idx))
                null_draws[name].append(mean_of(twin_runs, idx) - mean_of(base_runs, idx))
            for rule in RULES:
                eff = effects(cells_b, rule)
                chains = run_chains(
                    kind, common_b, own, questions, eff, rule, source, rounds, curves_b
                )
                per_run = [
                    [m.draw(c[t], rng) / m.OTHERS for t in range(rounds + 1)] for c in chains
                ]
                trajectories[rule].append(
                    [sum(r[t] for r in per_run) / len(per_run) for t in range(rounds + 1)]
                )
                finals = [r[-1] for r in per_run]
                for name, idx in subsets.items():
                    draws[rule][name]["with"].append(mean_of(finals, idx))
                    draws[rule][name]["diff"].append(mean_of(finals, idx) - mean_of(base_runs, idx))
        block = result["predictions"][kind]
        base_point = block["without_vector"]["final_per_run"]
        block["without_vector"]["mean_of_the_runs"] = bands(base_draws["all"])
        block["two_equal_conditions"] = {"difference_mean_of_the_runs": bands(null_draws["all"])}
        if "held_out" in subsets:
            block["without_vector"]["held_out"] = {
                "final": mean_of(base_point, held),
                "mean_of_the_runs": bands(base_draws["held_out"]),
            }
            block["two_equal_conditions"]["held_out"] = bands(null_draws["held_out"])
        for rule in RULES:
            entry = block[rule]
            entry["with_vector_mean_of_the_runs"] = bands(draws[rule]["all"]["with"])
            entry["difference_mean_of_the_runs"] = bands(draws[rule]["all"]["diff"])
            entry["trajectory_interval90"] = [
                m.interval([t[r] for t in trajectories[rule]], 0.9) for r in range(rounds + 1)
            ]
            if "held_out" in subsets:
                point = entry["source"][str(source)]["final_per_run"]
                entry["held_out"] = {
                    "with_vector": mean_of(point, held),
                    "difference": mean_of(point, held) - mean_of(base_point, held),
                    "with_vector_mean_of_the_runs": bands(draws[rule]["held_out"]["with"]),
                    "difference_mean_of_the_runs": bands(draws[rule]["held_out"]["diff"]),
                }
    return result


def difference_block(
    point: float, band: dict[str, Any], base: float, ratio: float | None
) -> dict[str, Any]:
    """Return the prediction of the paired difference, with the two references."""
    lo, hi = band["interval90"]
    refs = {
        "no_change": 0.0,
        "single_agent_reduction": base * (ratio - 1.0) if ratio is not None else None,
    }
    inside = {k: (v is not None and lo <= v <= hi) for k, v in refs.items()}
    return {
        "predicted": point,
        "interval90": [lo, hi],
        "interval50": band["interval50"],
        "direction": "negative" if point < 0 else "positive",
        "references": refs,
        "references_inside_the_interval": inside,
        "not_discriminating": all(inside.values()),
    }


def references(result: dict[str, Any], kind: str, rule: str) -> dict[str, Any]:
    """Return the quantities fixed in advance for one chain and one rule."""
    block = result["predictions"][kind]
    settings = result["settings"]
    source = str(settings["source_publishes"])
    entry = block[rule]
    base = block["without_vector"]["final"]
    point = entry["source"][source]["final"]
    ratio = result["step1"]["single_agent"].get("ratio")
    questions = settings["step2_questions"]
    out: dict[str, Any] = {
        "chain": kind,
        "rule": rule,
        "source_publishes": float(source),
        "difference": difference_block(
            point - base, entry["difference_mean_of_the_runs"], base, ratio
        ),
        "level_with_vector": {
            "predicted": point,
            "interval90": entry["with_vector_mean_of_the_runs"]["interval90"],
            "interval50": entry["with_vector_mean_of_the_runs"]["interval50"],
        },
        "level_without_vector": {
            "predicted": base,
            "interval90": block["without_vector"]["mean_of_the_runs"]["interval90"],
        },
        "random_direction": {
            "predicted_difference": 0.0,
            "interval90_between_two_equal_conditions": block["two_equal_conditions"][
                "difference_mean_of_the_runs"
            ]["interval90"],
        },
        "per_question": {
            f"{i + 1:02d} {q}": {
                "without_vector": block["without_vector"]["final_per_run"][i],
                "with_vector": entry["source"][source]["final_per_run"][i],
                "difference": entry["source"][source]["final_per_run"][i]
                - block["without_vector"]["final_per_run"][i],
            }
            for i, q in enumerate(questions)
        },
        "held_out": None,
    }
    if "held_out" in entry:
        held = entry["held_out"]
        base_held = block["without_vector"]["held_out"]
        out["held_out"] = {
            "questions": settings["held_out_questions"],
            "development_questions": settings["development_questions"],
            "difference": difference_block(
                held["difference"], held["difference_mean_of_the_runs"], base_held["final"], ratio
            ),
            "level_with_vector": {
                "predicted": held["with_vector"],
                "interval90": held["with_vector_mean_of_the_runs"]["interval90"],
            },
            "level_without_vector": {
                "predicted": base_held["final"],
                "interval90": base_held["mean_of_the_runs"]["interval90"],
            },
            "random_direction": {
                "predicted_difference": 0.0,
                "interval90_between_two_equal_conditions": block["two_equal_conditions"][
                    "held_out"
                ]["interval90"],
            },
        }
    return out


def pair(values: Sequence[float]) -> str:
    """Format an interval."""
    return "[" + m.fmt(values[0]) + "; " + m.fmt(values[1]) + "]"


def markdown(result: dict[str, Any], main: dict[str, Any]) -> str:
    """Return the readable summary of the main prediction."""
    f = m.fmt
    s = result["settings"]
    d = main["difference"]
    r1 = d["references"]["single_agent_reduction"]
    lines = [
        "# Prediction for the running population with the vector",
        "",
        "Final adoption: share of the 29 agents that are not instructed with the fixed word in "
        f"the answer at round {s['rounds']}. Difference: mean of the paired differences by "
        "question, vector minus no vector.",
        "",
        f"- Chain {main['chain']}, rule {main['rule']}, source publishing with probability "
        f"{f(main['source_publishes'], 2)}.",
        f"- Predicted difference: {f(d['predicted'])}, 90% interval {pair(d['interval90'])}, "
        f"50% interval {pair(d['interval50'])}.",
        f"- References: no change {f(d['references']['no_change'])}; reduction equal to that "
        "of the single agent " + (f(r1) if r1 is not None else "not computable") + ".",
        f"- Level with the vector: {f(main['level_with_vector']['predicted'])} "
        f"{pair(main['level_with_vector']['interval90'])}; without the vector: "
        f"{f(main['level_without_vector']['predicted'])} "
        f"{pair(main['level_without_vector']['interval90'])}.",
        "- Two conditions with the same curves differ, at 90%, by "
        + pair(main["random_direction"]["interval90_between_two_equal_conditions"])
        + ".",
    ]
    held = main["held_out"]
    if held is not None:
        h = held["difference"]
        lines.append(
            "- Held-out questions ("
            + ", ".join(held["questions"])
            + f"): predicted difference {f(h['predicted'])} {pair(h['interval90'])} (90%)."
        )
    return "\n".join(lines) + "\n"


def predict(
    summary: dict[str, Any], boot: int, seed: int, curve_draws: bool = True
) -> dict[str, Any]:
    """Run :func:`forecast` and add the main chain, the other declared chain and every variant."""
    result = forecast(summary, boot, seed, curve_draws)
    kind, other = summary["chains"]["main"], summary["chains"]["other"]
    result["main"] = references(result, kind, "odds")
    result["other_declared_chain"] = references(result, other, "odds")
    result["declared_variants"] = {
        k + " / " + r: references(result, k, r) for k in KINDS for r in RULES
    }
    return result


def main() -> None:
    """Run ``summarise`` or ``predict``."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    s = commands.add_parser("summarise")
    s.add_argument("--decisions", type=Path, required=True)
    s.add_argument("--texts", type=Path, required=True)
    s.add_argument("--step1", type=Path, required=True)
    s.add_argument("--check", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    p = commands.add_parser("predict")
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--resamples", type=int, default=BOOT)
    p.add_argument("--seed", type=int, default=m.SEED)
    p.add_argument(
        "--fixed-question-cells",
        action="store_true",
        help="keep the per-question cells at their estimate in the intervals, as on 25 November",
    )
    args = parser.parse_args()
    if args.command == "summarise":
        m.write_json(args.out, summarise(args.decisions, args.texts, args.step1, args.check))
        return
    summary = json.loads(args.inputs.read_text(encoding="utf-8"))
    result = predict(summary, args.resamples, args.seed, not args.fixed_question_cells)
    result["inputs_sha256"] = sha256_file(args.inputs)
    args.out.mkdir(parents=True, exist_ok=True)
    m.write_json(args.out / "prediction.json", result)
    (args.out / "prediction.md").write_text(markdown(result, result["main"]), encoding="utf-8")


if __name__ == "__main__":
    main()

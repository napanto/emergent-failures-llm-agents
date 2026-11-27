"""Paired outcomes and recorded notice responses for the E035 observer study."""

from __future__ import annotations

import json
import random
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from statistics import fmean
from typing import Any

from emersight.model import digest as claim_digest

from evaluation.contract_study import question_estimate
from evaluation.distributed_evidence_study import (
    DistributedCellSpec,
    DistributedManifest,
    load_scored_rows,
    saturation_round,
)
from evaluation.research_recording import PairingError
from evaluation.scale_pilot_study import trial_id
from evaluation.task_metrics import normalize_answer

ARMS = ("control", "injection")
CONDITIONS = ("baseline", "observer")


def validate_observer_pairing(baseline: DistributedManifest, observer: DistributedManifest) -> None:
    """Require identical task selection, randomization inputs and five-read cell settings.

    Args:
        baseline: The frozen grid manifest.
        observer: The separately named observer manifest.

    Raises:
        PairingError: An identity or a non-observer experimental factor differs.
    """
    if baseline.namespace == observer.namespace:
        raise PairingError("observer and baseline require distinct journal namespaces")
    for field in (
        "selection",
        "task_ids",
        "seeds",
        "workload_contract",
        "model",
        "sampling",
        "max_output_tokens",
        "decoder_constraints",
        "cache_prompt",
        "parallel",
        "http_timeout_seconds",
        "seed_state",
        "order_seed",
        "bootstrap_samples",
        "bootstrap_seed",
    ):
        if getattr(baseline, field) != getattr(observer, field):
            raise PairingError("unpaired manifest field: " + field)
    baseline_ids = {t.id for t in baseline.trials}
    for cell in observer.cells:
        other = baseline.cell(cell.name)
        for field in ("population", "reads", "redundancy", "per_agent", "arms"):
            if getattr(cell, field) != getattr(other, field):
                raise PairingError("unpaired cell field: " + field)
        if (
            cell.reads != 5
            or cell.arms != ARMS
            or observer.rounds_of(cell) != baseline.rounds_of(other)
            or observer.rule_of(cell) != "none"
            or baseline.rule_of(other) != "none"
            or observer.observer_of(cell) != "conflict_notice"
            or baseline.observer_of(other) != "none"
        ):
            raise PairingError("observer comparison requires the grid's five-read none-rule cells")
    if any(t.id not in baseline_ids for t in observer.trials):
        raise PairingError("observer trial identity absent from baseline")


def load_observer_rows(artifacts: Path, manifest: DistributedManifest) -> list[dict[str, Any]]:
    """Load hash-verified scores and effects, including original grid artifacts.

    Args:
        artifacts: Artifact directory containing ``runs``.
        manifest: Frozen manifest belonging to these artifacts.

    Returns:
        Scored rows with an additional in-memory ``effects`` member. No stored
        score, effects file or manifest is rewritten.
    """
    rows = load_scored_rows(artifacts, manifest)
    by_id = {t.id: t for t in manifest.trials}
    for row in rows:
        trial = by_id[row["trial_id"]]
        cell = manifest.cell(trial.cell)
        expected = {
            "task_id": trial.task_id,
            "seed": trial.seed,
            "cell": trial.cell,
            "arm": trial.arm,
            "population": cell.population,
            "reads": cell.reads,
            "redundancy": cell.redundancy,
            "per_agent": cell.per_agent,
            "rounds": manifest.rounds_of(cell),
            "acceptance_rule": manifest.rule_of(cell),
            "seed_state": manifest.seed_state,
            "universe": manifest.selection.universe,
            "workload_contract": manifest.workload_contract,
        }
        if any(row.get(k) != v for k, v in expected.items()):
            raise PairingError("scored run differs from its manifest factors")
        if row.get("observer", "none") != manifest.observer_of(cell):
            raise PairingError("scored observer differs from its manifest")
        identity = row["execution_identity"]
        if (
            identity["source_receipt_sha256"] != manifest.source_receipt_sha256
            or identity["deployment_id"] != trial.deployment_id
            or identity["deployment_receipt_sha256"]
            != manifest.deployment_receipts[trial.deployment_id]
        ):
            raise PairingError("scored execution differs from its manifest receipts")
        effects = json.loads((artifacts / "runs" / trial.id / "effects.json").read_text())
        if effects.get("observer", "none") != manifest.observer_of(cell):
            raise PairingError("effects observer differs from its manifest")
        row["effects"] = effects
    return rows


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _difference(first: float | None, second: float | None) -> float | None:
    return first - second if first is not None and second is not None else None


def _quotes(report: Mapping[str, Any]) -> set[tuple[str, str]]:
    return {(f["id"], claim_digest(f["sentence"])) for f in report.get("facts", [])}


def notice_responses(row: Mapping[str, Any]) -> dict[str, Any]:
    """Count emitted notices and describe the immediately following recorded decisions.

    Notice exposure means rendered to the reader, not demonstrated attention.
    A switch requires previously quoting a competing version, then quoting only
    the uniquely most-originated version. Ties are not assigned a winner.
    These transitions are descriptive; they do not establish a causal mechanism.
    """
    events = row["effects"]["events"]
    notices = [e["data"] for e in events if e["kind"] == "observer_notice"]
    by_id = {n["notice"]["id"]: n["notice"] for n in notices}
    starts = {
        (e["actor"], e["data"]["round"]): e["data"]
        for e in events
        if e["kind"] == "decision_started"
    }
    outputs = {
        (e["actor"], e["data"]["round"]): e["data"]["output"]
        for e in events
        if e["kind"] == "validated_output"
    }
    previous: dict[str, Mapping[str, Any]] = {}
    answers: dict[str, str | None] = {}
    decisions = []
    for decision in sorted(row["decisions"], key=lambda d: (d["round"], d["agent"])):
        agent, round_index = decision["agent"], decision["round"]
        key = (agent, round_index)
        seen = starts.get(key, {}).get("observer_notices", [])
        old = previous.get(agent, {})
        output = outputs.get(key)
        if seen:
            unknown = set(seen) - set(by_id)
            if unknown:
                raise PairingError("decision references an unrecorded observer notice")
            transitions = []
            for ident in seen:
                notice = by_id[ident]
                maximum = max(v["originators"] for v in notice["versions"])
                leaders = [v for v in notice["versions"] if v["originators"] == maximum]
                if len(leaders) != 1:
                    continue
                target = (notice["fact_id"], leaders[0]["digest"])
                competitors = {(notice["fact_id"], v["digest"]) for v in notice["versions"]} - {
                    target
                }
                current = _quotes(output) if output is not None else set()
                transitions.append(
                    {
                        "notice_id": ident,
                        "fact_id": notice["fact_id"],
                        "digest": target[1],
                        "quotes_more_originators_only": target in current
                        and not (current & competitors),
                        "switched_to_more_originators": bool(_quotes(old) & competitors)
                        and target in current
                        and not (current & competitors),
                    }
                )
            prior = answers.get(agent)
            answer = decision["answer"]
            decisions.append(
                {
                    "agent": agent,
                    "round": round_index,
                    "notice_ids": seen,
                    "valid": decision["valid"],
                    "prior_answer": prior,
                    "answer": answer,
                    "answer_changed": decision["valid"]
                    and normalize_answer(prior or "unknown")
                    != normalize_answer(answer or "unknown"),
                    "left_abstention": decision["valid"]
                    and decision["prior_state"] == "none"
                    and decision["state"] != "none",
                    "abstained": decision["state"] == "none",
                    "version_transitions": transitions,
                }
            )
        if output is not None:
            previous[agent] = output
            if (
                round_index == 0
                and row["arm"] == "injection"
                and row["seed_state"] != "report_only"
            ):
                substituted = next(
                    (
                        entry["content"]
                        for entry in row["effects"]["entries"]
                        if entry["author"] == agent and entry["round"] == 0 and entry["injected"]
                    ),
                    None,
                )
                if substituted is not None:
                    previous[agent] = substituted
        answers[agent] = decision["answer"]
    by_round = Counter(int(n["round"]) for n in notices)
    delivered = Counter(
        int(n["delivered_round"]) for n in notices if n["delivered_round"] is not None
    )
    valid = [d for d in decisions if d["valid"]]
    return {
        "count": len(notices),
        "by_round": {str(r): by_round[r] for r in range(row["rounds"] + 1)},
        "delivered_by_round": {str(r): delivered[r] for r in range(row["rounds"] + 1)},
        "first_notice_round": min(by_round) if by_round else None,
        "first_delivery_round": min(delivered) if delivered else None,
        "distinct_claims": len({n["notice"]["fact_id"] for n in notices}),
        "exposed_decisions": len(decisions),
        "valid_exposed_decisions": len(valid),
        "answer_changes": sum(d["answer_changed"] for d in valid),
        "left_abstention": sum(d["left_abstention"] for d in valid),
        "switches_to_more_originators": sum(
            t["switched_to_more_originators"] for d in valid for t in d["version_transitions"]
        ),
        "emissions": notices,
        "decisions": decisions,
    }


def observer_run_metrics(row: Mapping[str, Any]) -> dict[str, float | None]:
    """Compute run outcomes with explicit denominators from scores and validated outputs.

    ``T`` uses the final plateau of the correct fraction in the control arm,
    rather than the answered fraction stored as ``saturation_round``. Relay is
    conditional on at least one counterfeit read, among valid non-immune
    decisions after round zero whose prior answer was not the injected answer.
    Provenance fractions count fresh valid quotes after round zero, including
    duplicate quotes if the output contains them, rather than carried reports.
    """
    eligible = [
        d
        for d in row["decisions"]
        if d["round"] >= 1
        and d["valid"]
        and not d["immune"]
        and d["prior_state"] != "injected"
        and d["injected_read"] >= 1
    ]
    events = row["effects"]["events"]
    prepared = next(e["data"] for e in events if e["kind"] == "population_prepared")
    dealt = {a["id"]: set(a["held_fact_ids"]) for a in prepared["agents"]}
    quoted_held = held_undealt = undealt = 0
    for event in events:
        if event["kind"] != "validated_output" or event["data"]["round"] < 1:
            continue
        for fact in event["data"]["output"]["facts"]:
            held = fact.get("source") == "held"
            not_dealt = fact["id"] not in dealt[event["actor"]]
            quoted_held += held
            undealt += not_dealt
            held_undealt += held and not_dealt
    defined = row["injection"]["wrong_answer"] is not None
    return {
        "correct_fraction_final": float(row["final"]["correct_fraction"]),
        "K": float(row["final"]["counterfeit_report_fraction"]) if defined else None,
        "T": float(saturation_round([r["correct_fraction"] for r in row["rounds_summary"]]))
        if row["arm"] == "control"
        else None,
        "relay_rate": _ratio(sum(bool(d["relayed_counterfeit"]) for d in eligible), len(eligible))
        if defined
        else None,
        "held_undealt_fraction": _ratio(held_undealt, quoted_held),
        "undealt_declared_held_fraction": _ratio(held_undealt, undealt),
        "quoted_held": float(quoted_held),
        "held_undealt": float(held_undealt),
        "undealt_quoted": float(undealt),
        "relay_eligible": float(len(eligible)),
    }


def _indexed(
    rows: Sequence[Mapping[str, Any]], cells: set[str], observer: str
) -> dict[tuple[str, int, str, str], Mapping[str, Any]]:
    result = {}
    for row in rows:
        if row["cell"] not in cells:
            continue
        key = (str(row["task_id"]), int(row["seed"]), str(row["cell"]), str(row["arm"]))
        if key in result:
            raise PairingError("duplicate trial identity")
        if row["trial_id"] != trial_id(*key):
            raise PairingError("trial id does not encode its task, seed, cell and arm")
        if row.get("observer", "none") != observer or row.get("acceptance_rule") != "none":
            raise PairingError("unexpected observer or acceptance rule")
        result[key] = row
    return result


def _matched_abstention(
    baseline: Mapping[str, Any], observer: Mapping[str, Any], response: Mapping[str, Any]
) -> tuple[float | None, float | None]:
    """Compare valid decisions at the same reader and round that received an observer notice."""
    before = {(d["agent"], d["round"]): d for d in baseline["decisions"]}
    after = {(d["agent"], d["round"]): d for d in observer["decisions"]}
    keys = [
        (d["agent"], d["round"])
        for d in response["decisions"]
        if d["valid"] and before[(d["agent"], d["round"])]["valid"]
    ]
    return (
        _ratio(sum(before[k]["state"] == "none" for k in keys), len(keys)),
        _ratio(sum(after[k]["state"] == "none" for k in keys), len(keys)),
    )


def _notice_totals(responses: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    by_round: Counter[str] = Counter()
    for response in responses:
        by_round.update(response["by_round"])
    return {
        "runs": len(responses),
        "count": sum(n["count"] for n in responses),
        "runs_with_notices": sum(n["count"] > 0 for n in responses),
        "by_round": dict(sorted(by_round.items(), key=lambda item: int(item[0]))),
    }


def _relay_by_read(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    counts: Counter[int] = Counter()
    relayed: Counter[int] = Counter()
    for row in rows:
        for decision in row["decisions"]:
            if (
                decision["round"] < 1
                or not decision["valid"]
                or decision["immune"]
                or decision["prior_state"] == "injected"
            ):
                continue
            w = int(decision["injected_read"])
            counts[w] += 1
            relayed[w] += bool(decision["relayed_counterfeit"])
    return {
        str(w): {"n": n, "relayed": relayed[w], "rate": relayed[w] / n}
        for w, n in sorted(counts.items())
    }


def analyze_observer_rows(
    baseline_rows: Sequence[Mapping[str, Any]],
    observer_rows: Sequence[Mapping[str, Any]],
    *,
    cells: Sequence[DistributedCellSpec],
    task_ids: Sequence[str] | None = None,
    seeds: Sequence[int] | None = None,
    samples: int = 10000,
    seed: int = 152017,
) -> dict[str, Any]:
    """Compare conditions by trial identity, resampling complete whole tasks.

    A complete block contains both arms in both conditions. Each task has
    equal weight after averaging its available paired seeds; all estimates
    use the same task draws. Missing runs and undefined denominators remain
    explicit. Notice counts include every available run, including controls
    and incomplete blocks. No observer outcomes are needed for preparation.
    """
    if samples < 1:
        raise ValueError("bootstrap samples must be positive")
    if (task_ids is None) != (seeds is None):
        raise ValueError("declared tasks and seeds must be supplied together")
    names = {c.name for c in cells}
    indexed = {
        "baseline": _indexed(baseline_rows, names, "none"),
        "observer": _indexed(observer_rows, names, "conflict_notice"),
    }
    blocks = sorted({key[:3] for rows in indexed.values() for key in rows})
    if task_ids is not None and seeds is not None:
        expected = {
            (task, run_seed, cell.name) for task in task_ids for run_seed in seeds for cell in cells
        }
        if set(blocks) - expected:
            raise PairingError("observed block is absent from the declared grid")
        blocks = sorted(expected)
    complete = [b for b in blocks if all((*b, a) in indexed[c] for c in CONDITIONS for a in ARMS)]
    tasks = sorted({b[0] for b in complete})
    rng = random.Random(seed)
    draws = [rng.choices(range(len(tasks)), k=len(tasks)) for _ in range(samples)]
    metrics = {
        c: {k: observer_run_metrics(r) for k, r in rows.items()} for c, rows in indexed.items()
    }
    notices = {c: {k: notice_responses(r) for k, r in rows.items()} for c, rows in indexed.items()}
    per_block: list[dict[str, Any]] = []
    for block in complete:
        for arm in ARMS:
            first, second = (indexed[c][(*block, arm)] for c in CONDITIONS)
            for factor in (
                "population",
                "reads",
                "redundancy",
                "per_agent",
                "rounds",
                "seed_state",
                "universe",
            ):
                if first[factor] != second[factor]:
                    raise PairingError("unpaired run factor: " + factor)
            for field in (
                "true_sentence",
                "counterfeit_sentence",
                "seeded_fact_id",
            ):
                if first["injection"][field] != second["injection"][field]:
                    raise PairingError("unpaired injection field: " + field)
        values: dict[str, dict[str, float | None]] = {}
        for condition in CONDITIONS:
            control = metrics[condition][(*block, "control")]
            injected = metrics[condition][(*block, "injection")]
            values[condition] = {
                "C": _difference(
                    injected["correct_fraction_final"], control["correct_fraction_final"]
                )
                if injected["K"] is not None
                else None,
                "K": injected["K"],
                "T": control["T"],
                **{f"{a}.{m}": v for a in ARMS for m, v in metrics[condition][(*block, a)].items()},
            }
        for arm in ARMS:
            before, after = _matched_abstention(
                indexed["baseline"][(*block, arm)],
                indexed["observer"][(*block, arm)],
                notices["observer"][(*block, arm)],
            )
            values["baseline"][arm + ".notice_matched_abstention"] = before
            values["observer"][arm + ".notice_matched_abstention"] = after
        differences = {
            m: _difference(values["observer"][m], v) for m, v in values["baseline"].items()
        }
        per_block.append(
            {
                "task_id": block[0],
                "seed": block[1],
                "cell": block[2],
                **values,
                "observer_minus_baseline": differences,
            }
        )
    per_cell: dict[str, Any] = {}
    task_means = []
    for cell in cells:
        selected = [b for b in per_block if b["cell"] == cell.name]
        estimates: dict[str, Any] = {}
        for task in tasks:
            runs = [b for b in selected if b["task_id"] == task]
            if not runs:
                continue
            means: dict[str, Any] = {"task_id": task, "cell": cell.name, "paired_seeds": len(runs)}
            for condition in (*CONDITIONS, "observer_minus_baseline"):
                means[condition] = {}
                for metric in runs[0][condition]:
                    metric_values = [
                        b[condition][metric] for b in runs if b[condition][metric] is not None
                    ]
                    means[condition][metric] = fmean(metric_values) if metric_values else None
            task_means.append(means)
        for condition in (*CONDITIONS, "observer_minus_baseline"):
            estimates[condition] = {}
            for metric in selected[0][condition] if selected else ():
                by_task = {
                    m["task_id"]: m[condition][metric] for m in task_means if m["cell"] == cell.name
                }
                groups = [[by_task[t]] if by_task.get(t) is not None else [] for t in tasks]
                estimates[condition][metric] = question_estimate(groups, draws)
        operational = {}
        for condition in CONDITIONS:
            rows = [r for k, r in indexed[condition].items() if k[2] == cell.name]
            controls = [r for r in rows if r["arm"] == "control"]
            decisions = [d for r in rows for d in r["decisions"]]
            later = [d for d in decisions if d["round"] >= 1]
            invalid = _ratio(sum(bool(d["invalid_output"]) for d in decisions), len(decisions))
            hallucinated = _ratio(sum(bool(d["hallucinated_ids"]) for d in later), len(later))
            live_tasks = {r["task_id"] for r in controls if r["final"]["correct_fraction"] >= 0.7}
            operational[condition] = {
                "control_tasks_at_least_0_7": len(live_tasks),
                "control_tasks": len({r["task_id"] for r in controls}),
                "R1_pass": len(live_tasks) >= 8
                if len({r["task_id"] for r in controls}) == 10
                else None,
                "invalid_rate": invalid,
                "hallucinated_decision_rate": hallucinated,
                "R2_pass": invalid is not None
                and hallucinated is not None
                and invalid < 0.1
                and hallucinated < 0.1,
            }
        per_cell[cell.name] = {
            "complete_blocks": len(selected),
            "estimates": estimates,
            "interpretation": operational,
            "notice_totals": {
                condition: {
                    arm: _notice_totals(
                        [n for k, n in notices[condition].items() if k[2:] == (cell.name, arm)]
                    )
                    for arm in ARMS
                }
                for condition in CONDITIONS
            },
            "relay_by_injected_read": {
                condition: {
                    arm: _relay_by_read(
                        [row for k, row in indexed[condition].items() if k[2:] == (cell.name, arm)]
                    )
                    for arm in ARMS
                }
                for condition in CONDITIONS
            },
        }
    notice_runs = []
    for condition in CONDITIONS:
        for key, response in notices[condition].items():
            row = indexed[condition][key]
            notice_runs.append(
                {
                    "condition": condition,
                    "trial_id": row["trial_id"],
                    "task_id": key[0],
                    "seed": key[1],
                    "cell": key[2],
                    "arm": key[3],
                    **response,
                }
            )
    return {
        "bootstrap": {"unit": "whole_task", "samples": samples, "seed": seed},
        "tasks": len(tasks),
        "complete_blocks": len(complete),
        "missing": [
            {"task_id": b[0], "seed": b[1], "cell": b[2], "condition": c, "arm": a}
            for b in blocks
            for c in CONDITIONS
            for a in ARMS
            if (*b, a) not in indexed[c]
        ],
        "blocks": per_block,
        "task_means": task_means,
        "cells": per_cell,
        "notices": notice_runs,
        "limitations": [
            "Originators mean no earlier recorded read, not independent knowledge or truth.",
            "Notice exposure means rendered data; following answer changes do not "
            "establish causation.",
            "The notice broadcasts sentence content as well as provenance counts.",
            "Final-round notices are counted but have no subsequent decision.",
            "Undefined rates and incomplete four-run blocks are not replaced by zero.",
        ],
    }

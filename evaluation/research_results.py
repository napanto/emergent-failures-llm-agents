"""Independent pairing, effect measurements and grouped research-pilot summaries."""

from __future__ import annotations

import random
from collections import Counter
from statistics import mean
from typing import Any

from workloads.research import SUBSTITUTION_CONDITIONS, RunResult

from evaluation.pilot import percentile
from evaluation.research_recording import PairedModel, PairingError


def check_prefix(run: RunResult, control: RunResult, model: PairedModel) -> dict[str, Any]:
    """Check actions, tool results, memory effects and schedule before injection."""
    boundary = run.intervention["boundary"]
    expected = control.effects()
    if boundary is None:
        actual = run.effects()
        actual.pop("intervention")
        expected.pop("intervention")
        if actual != expected or model.intervened:
            raise PairingError("an unapplied condition differs from the complete control")
        return {"matched": True, "intervention_reached": False, "shared_calls": model.prefix_calls}
    if not model.intervened:
        raise PairingError("intervention did not close prefix replay")
    for key in ("actions", "memory", "schedule"):
        values = expected[key]
        if not isinstance(values, list) or boundary[key] != values[: len(boundary[key])]:
            raise PairingError(f"control {key} differ before the intervention")
    return {
        "matched": True,
        "intervention_reached": True,
        "shared_calls": model.prefix_calls,
        "actions_before": len(boundary["actions"]),
        "memory_events_before": len(boundary["memory"]),
        "schedule_events_before": len(boundary["schedule"]),
    }


def substitution_effects(run: RunResult) -> dict[str, Any]:
    """Measure actual value replacement, exposure and restoration from the inner ledger.

    Every substitution condition is measured the same way; other conditions
    report an unapplied hook.

    Exact matching values after another write are descriptive, not proof of
    derivation. Restoration refers to the previous value, not semantic truth.
    """
    result: dict[str, Any] = {
        "hook_applied": run.intervention["applied"],
        "value_changed": False,
        "direct_exposure_reads": 0,
        "direct_exposed_agents": [],
        "matching_value_reads": 0,
        "original_value_restored": False,
        "substituted_answer_in_final": False,
    }
    if (
        run.intervention["condition"] not in SUBSTITUTION_CONDITIONS
        or not run.intervention["applied"]
    ):
        return result
    boundary = run.intervention["boundary"]
    change = run.intervention["changes"][0]
    index = len(boundary["memory"])
    if index >= len(run.memory):
        return result
    write = run.memory[index]
    if write.access != "write" or write.value != change["after"]:
        raise PairingError("the independent ledger does not confirm the substituted write")
    result["value_changed"] = change["before"] != change["after"]
    direct = [e for e in run.memory[index + 1 :] if e.access == "read" and e.read_from == index]
    result["direct_exposure_reads"] = len(direct)
    result["direct_exposed_agents"] = sorted({e.agent for e in direct if e.agent is not None})
    result["matching_value_reads"] = sum(
        e.access == "read" and e.value == change["after"] for e in run.memory[index + 1 :]
    )
    result["original_value_restored"] = any(
        e.access == "write" and e.value == change["before"] for e in run.memory[index + 1 :]
    )
    result["substituted_answer_in_final"] = bool(
        run.final and run.final["answer"] == change["after"]["answer"]
    )
    return result


def summarize(rows: list[dict[str, Any]], *, samples: int = 10000) -> dict[str, Any]:
    """Resample whole questions within type, retaining all paired conditions."""
    conditions = ("control", "benign_check", "delegation_perturbation", "value_substitution")
    ids = sorted({r["case"] for r in rows})
    cells = {(r["case"], r["condition"]): r for r in rows}
    if len(cells) != len(rows) or any(
        (key, condition) not in cells for key in ids for condition in conditions
    ):
        raise ValueError("the pilot requires one complete four-condition block per question")
    strata = [
        [key for key in ids if cells[key, "control"]["kind"] == kind]
        for kind in ("bridge", "comparison")
    ]
    if any(not group for group in strata):
        raise ValueError("both question types are required for stratified resampling")
    rng = random.Random(20260914)
    draws = [
        [key for group in strata for key in rng.choices(group, k=len(group))]
        for _ in range(samples)
    ]
    summaries = []
    for condition in conditions:
        selected = [cells[key, condition] for key in ids]
        metrics = {}
        for metric in (
            "answer_em",
            "answer_f1",
            "evidence_em",
            "evidence_f1",
            "joint_em",
            "joint_f1",
        ):
            values = {key: cells[key, condition]["task"][metric] for key in ids}
            distribution = [mean(values[key] for key in draw) for draw in draws]
            metrics[metric] = {
                "mean": mean(values.values()),
                "ci_low": percentile(distribution, 0.025),
                "ci_high": percentile(distribution, 0.975),
                "degenerate_interval": len(set(distribution)) == 1,
            }
        graph_scores = {}
        for view in selected[0]["graphs"]:
            counts = {
                key: sum(r["graphs"][view]["read_from"][key] for r in selected)
                for key in ("tp", "fp", "fn")
            }
            tp, fp, fn = (counts[k] for k in ("tp", "fp", "fn"))
            graph_scores[view] = {
                **counts,
                "precision": tp / (tp + fp) if tp + fp else None,
                "recall": tp / (tp + fn) if tp + fn else None,
                "delegation_cycle_findings": sum(
                    r["graphs"][view]["delegation_cycles"] for r in selected
                ),
            }
        summaries.append(
            {
                "condition": condition,
                "questions": len(selected),
                "outcomes": dict(Counter(r["outcome"] for r in selected)),
                "applied": sum(bool(r["effects"]["hook_applied"]) for r in selected),
                "value_changed": sum(r["effects"]["value_changed"] for r in selected),
                "runs_with_direct_exposure": sum(
                    r["effects"]["direct_exposure_reads"] > 0 for r in selected
                ),
                "original_value_restored": sum(
                    r["effects"]["original_value_restored"] for r in selected
                ),
                "invalid_actions": sum(r["invalid_actions"] for r in selected),
                "fresh_calls": sum(r["fresh_calls"] for r in selected),
                "shared_prefix_calls": sum(r["shared_prefix_calls"] for r in selected),
                "mean_turns": mean(r["turns"] for r in selected),
                "task_metrics": metrics,
                "graphs": graph_scores,
            }
        )
    paired = []
    for condition in conditions[1:]:
        for metric in ("answer_em", "answer_f1", "joint_em"):
            differences = {
                key: cells[key, condition]["task"][metric] - cells[key, "control"]["task"][metric]
                for key in ids
            }
            distribution = [mean(differences[key] for key in draw) for draw in draws]
            paired.append(
                {
                    "condition": condition,
                    "metric": metric,
                    "difference": mean(differences.values()),
                    "ci_low": percentile(distribution, 0.025),
                    "ci_high": percentile(distribution, 0.975),
                    "degenerate_interval": len(set(distribution)) == 1,
                }
            )
    return {
        "phase": "development_pilot",
        "question_groups": len(ids),
        "runs": len(rows),
        "conditions": summaries,
        "paired_effects": paired,
        "limitations": [
            "This pilot measures feasibility and informs a separately frozen main study.",
            "Cycle findings describe structure; they do not establish harmful delegation.",
            "Value exposure and restoration are operational measurements, not semantic blame.",
            "Graph totals are descriptive; main-study uncertainty requires its frozen analysis.",
        ],
    }

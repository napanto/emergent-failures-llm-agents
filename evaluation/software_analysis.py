"""Paired summaries of the bounded concurrent-workload pilot."""

from __future__ import annotations

import random
from statistics import mean
from typing import Any, Literal

from workloads.software import CONDITIONS

from evaluation.pilot import percentile


def summarize(
    rows: list[dict[str, Any]], *, study: Literal["development_pilot", "main"] = "development_pilot"
) -> dict[str, Any]:
    """Resample whole procedural board seeds within each worker-count comparison."""
    cells = {(r["board_seed"], r["workers"], r["condition"]): r for r in rows}
    seeds = sorted({r["board_seed"] for r in rows})
    workers = sorted({r["workers"] for r in rows})
    if (
        not rows
        or len(cells) != len(rows)
        or len(rows) != len(seeds) * len(workers) * len(CONDITIONS)
    ):
        raise ValueError("software analysis requires the complete pilot grid")
    rng = random.Random(20260915)
    draws = [rng.choices(seeds, k=len(seeds)) for _ in range(10000)]
    summaries = []
    paired = []
    for count in workers:
        for condition in CONDITIONS:
            selected = [cells[seed, count, condition] for seed in seeds]
            task = {}
            for key in (
                "task_fraction",
                "all_tasks_correct",
                "accepted_commits",
                "lost_commits",
                "duplicate_task_commits",
                "invalid_proposals",
                "proposal_calls",
                "stale_commits",
            ):
                values = {seed: float(cells[seed, count, condition]["task"][key]) for seed in seeds}
                distribution = [mean(values[seed] for seed in draw) for draw in draws]
                task[key] = {
                    "mean": mean(values.values()),
                    "ci_low": percentile(distribution, 0.025),
                    "ci_high": percentile(distribution, 0.975),
                    "degenerate_interval": len(set(distribution)) == 1,
                }
                if condition != "serial" and key in {
                    "task_fraction",
                    "stale_commits",
                    "lost_commits",
                }:
                    difference = {
                        seed: values[seed] - cells[seed, count, "serial"]["task"][key]
                        for seed in seeds
                    }
                    distribution = [mean(difference[seed] for seed in draw) for draw in draws]
                    paired.append(
                        {
                            "workers": count,
                            "condition": condition,
                            "metric": key,
                            "difference": mean(difference.values()),
                            "ci_low": percentile(distribution, 0.025),
                            "ci_high": percentile(distribution, 0.975),
                            "degenerate_interval": len(set(distribution)) == 1,
                        }
                    )
            methods = {}
            for method in selected[0]["observations"]:
                scores: dict[str, Any] = {}
                for family in ("stale_locations", "read_from"):
                    available = [r["observations"][method].get(family) for r in selected]
                    if any(value is None for value in available):
                        scores[family] = None
                        continue
                    tp, fp, fn = (sum(value[k] for value in available) for k in ("tp", "fp", "fn"))
                    scores[family] = {
                        "tp": tp,
                        "fp": fp,
                        "fn": fn,
                        "precision": tp / (tp + fp) if tp + fp else None,
                        "recall": tp / (tp + fn) if tp + fn else None,
                    }
                for key in ("assessed_writes", "unassessed_writes", "reference_worker_commits"):
                    scores[key] = sum(r["observations"][method].get(key, 0) for r in selected)
                methods[method] = scores
            summaries.append(
                {
                    "workers": count,
                    "condition": condition,
                    "runs": len(selected),
                    "task": task,
                    "methods": methods,
                    "backend_errors": sum(r["backend_errors"] for r in selected),
                }
            )
    return {
        "procedural_board_seeds": len(seeds),
        "primary_runs": len(rows),
        "worker_counts": workers,
        "conditions": summaries,
        "paired_effects": paired,
        "limitations": [
            (
                "This development pilot estimates feasibility on bounded generated programs."
                if study == "development_pilot"
                else "This main study estimates performance on the fixed procedural board family."
            ),
            "Controlled access patterns do not estimate natural failure prevalence.",
            "Worker-count levels share board seeds and are not independent task samples.",
            (
                "Intervals resample twelve board seeds, not individual writes or model calls."
                if len(seeds) == 12
                else f"Intervals resample {len(seeds)} board seeds, not individual writes or calls."
            ),
            "Degenerate intervals do not establish zero population error.",
            "Captured values can also supply equality; digest ablation concerns this contract.",
            "Read-from fidelity does not establish complete control-causality capture at fan-in.",
        ],
    }

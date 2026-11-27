"""Question-cluster analysis of the paired multi-seed research study."""

from __future__ import annotations

import csv
import io
import random
from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Any

from evaluation.pilot import percentile
from evaluation.research_pilot import CONDITIONS, encoded

GRAPH_VIEWS = (
    "full",
    "without_memory",
    "without_causal",
    "without_messages",
    "without_digests",
    "basic_tracing",
    "genai_memory_ordering",
)
WRITE_METHODS = ("trace_and_payload", "model_log")


def interval(values: list[float]) -> dict[str, float | bool]:
    """Summarize a bootstrap distribution without hiding a degenerate interval."""
    return {
        "ci_low": percentile(values, 0.025),
        "ci_high": percentile(values, 0.975),
        "degenerate_interval": len(set(values)) == 1,
    }


def sampled_rate(
    aggregates: dict[str, dict[str, dict[str, int]]], ids: list[str], method: str, metric: str
) -> float | None:
    """Compute a pooled rate after resampling complete question clusters."""
    tp = sum(aggregates[q][method]["tp"] for q in ids)
    other = sum(aggregates[q][method]["fp" if metric == "precision" else "fn"] for q in ids)
    return tp / (tp + other) if tp + other else None


def analyze(rows: list[dict[str, Any]], *, bootstrap_samples: int = 10000) -> dict[str, Any]:
    """Resample whole question blocks, retaining seeds, conditions and methods."""
    questions = sorted({r["case"] for r in rows})
    seeds = sorted({r["seed"] for r in rows})
    cells = {(r["case"], r["seed"], r["condition"]): r for r in rows}
    if len(cells) != len(rows) or len(rows) != len(questions) * len(seeds) * len(CONDITIONS):
        raise ValueError("main analysis requires the complete paired grid")
    strata = [
        [q for q in questions if cells[q, seeds[0], "control"]["kind"] == kind]
        for kind in ("bridge", "comparison")
    ]
    rng = random.Random(20260914)
    draws = [
        [q for group in strata for q in rng.choices(group, k=len(group))]
        for _ in range(bootstrap_samples)
    ]
    summaries = []
    paired = []
    for condition in CONDITIONS:
        selected = [cells[q, seed, condition] for q in questions for seed in seeds]
        metrics = {}
        for metric in (
            "answer_em",
            "answer_f1",
            "evidence_em",
            "evidence_f1",
            "joint_em",
            "joint_f1",
        ):
            by_question = {
                q: mean(cells[q, seed, condition]["task"][metric] for seed in seeds)
                for q in questions
            }
            distribution = [mean(by_question[q] for q in draw) for draw in draws]
            metrics[metric] = {"mean": mean(by_question.values()), **interval(distribution)}
            if condition != "control" and metric in {"answer_em", "answer_f1", "joint_em"}:
                differences = {
                    q: by_question[q]
                    - mean(cells[q, seed, "control"]["task"][metric] for seed in seeds)
                    for q in questions
                }
                paired.append(
                    {
                        "condition": condition,
                        "metric": metric,
                        "difference": mean(differences.values()),
                        **interval([mean(differences[q] for q in draw) for draw in draws]),
                    }
                )
        methods = {}
        for method in selected[0]["graphs"]:
            counts = {
                key: sum(r["graphs"][method]["read_from"][key] for r in selected)
                for key in ("tp", "fp", "fn")
            }
            methods[method] = _rates(counts)
        writes = {}
        for method in ("trace_and_payload", "model_log"):
            counts = {
                key: sum(r["operational"]["write_contract"][method][key] for r in selected)
                for key in ("tp", "fp", "fn")
            }
            writes[method] = _rates(counts)
            writes[method].update(
                {
                    "assessed_writes": sum(
                        r["operational"]["write_contract"][method]["assessed_writes"]
                        for r in selected
                    ),
                    "unassessed_writes": sum(
                        r["operational"]["write_contract"][method]["unassessed_writes"]
                        for r in selected
                    ),
                    "run_detection": _rates(
                        {
                            k: sum(r["operational"]["write_detection"][method][k] for r in selected)
                            for k in ("tp", "fp", "fn", "tn")
                        }
                    ),
                }
            )
        cycles = {}
        for method in selected[0]["operational"]["cycle"]:
            counts = {
                key: sum(r["operational"]["cycle"][method][key] for r in selected)
                for key in ("tp", "fp", "fn", "tn")
            }
            cycles[method] = _rates(counts)
        summaries.append(
            {
                "condition": condition,
                "runs": len(selected),
                "outcomes": dict(Counter(r["outcome"] for r in selected)),
                "applied": sum(bool(r["effects"]["hook_applied"]) for r in selected),
                "value_changed": sum(r["effects"]["value_changed"] for r in selected),
                "exposed_runs": sum(r["effects"]["direct_exposure_reads"] > 0 for r in selected),
                "original_value_restored": sum(
                    r["effects"]["original_value_restored"] for r in selected
                ),
                "task": metrics,
                "read_from": methods,
                "write_contract": writes,
                "cycles": cycles,
            }
        )
    comparisons = []
    for condition in CONDITIONS:
        for family, left, right in (
            ("read_from", "full", "genai_memory_ordering"),
            ("write_contract", "trace_and_payload", "model_log"),
        ):
            aggregates: dict[str, dict[str, dict[str, int]]] = {}
            for q in questions:
                aggregates[q] = {}
                for method in (left, right):
                    selected = [cells[q, seed, condition] for seed in seeds]
                    series = [
                        r["graphs"][method]["read_from"]
                        if family == "read_from"
                        else r["operational"]["write_contract"][method]
                        for r in selected
                    ]
                    aggregates[q][method] = {
                        k: sum(c[k] for c in series) for k in ("tp", "fp", "fn")
                    }
            for metric in ("precision", "recall"):
                a = sampled_rate(aggregates, questions, left, metric)
                b = sampled_rate(aggregates, questions, right, metric)
                distribution = []
                left_distribution = []
                right_distribution = []
                for draw in draws:
                    x = sampled_rate(aggregates, draw, left, metric)
                    y = sampled_rate(aggregates, draw, right, metric)
                    if x is not None:
                        left_distribution.append(x)
                    if y is not None:
                        right_distribution.append(y)
                    if x is not None and y is not None:
                        distribution.append(x - y)
                comparisons.append(
                    {
                        "condition": condition,
                        "family": family,
                        "metric": metric,
                        "left": left,
                        "right": right,
                        "difference": a - b if a is not None and b is not None else None,
                        "defined_resamples": len(distribution),
                        "left_estimate": {
                            "mean": a,
                            "defined_resamples": len(left_distribution),
                            **(interval(left_distribution) if left_distribution else {}),
                        },
                        "right_estimate": {
                            "mean": b,
                            "defined_resamples": len(right_distribution),
                            **(interval(right_distribution) if right_distribution else {}),
                        },
                        **(
                            interval(distribution)
                            if distribution
                            else {"ci_low": None, "ci_high": None, "degenerate_interval": None}
                        ),
                    }
                )
    return {
        "question_groups": len(questions),
        "seeds_per_question": len(seeds),
        "runs": len(rows),
        "conditions": summaries,
        "paired_task_effects": paired,
        "paired_method_differences": comparisons,
        "limitations": [
            "Inference is over questions; seeds and spans are not independent tasks.",
            "Undefined denominators remain undefined; conditional resample counts are reported.",
            "Degenerate bootstrap intervals are not evidence of zero population error.",
        ],
    }


def _rates(counts: dict[str, int]) -> dict[str, Any]:
    tp, fp, fn = (counts[k] for k in ("tp", "fp", "fn"))
    rates = {
        **counts,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
    }
    if "tn" in counts:
        tn = counts["tn"]
        rates["false_positive_rate"] = fp / (fp + tn) if fp + tn else None
    return rates


def export(rows: list[dict[str, Any]], destination: Path) -> None:
    """Write a fixed column schema, independent of input dictionary insertion order."""
    destination.mkdir(parents=True, exist_ok=True)
    for condition in CONDITIONS:
        flat = []
        for row in sorted(
            (r for r in rows if r["condition"] == condition), key=lambda r: (r["case"], r["seed"])
        ):
            values = {
                k: row[k]
                for k in (
                    "case",
                    "kind",
                    "seed",
                    "unit",
                    "outcome",
                    "turns",
                    "invalid_actions",
                    "fresh_calls",
                    "shared_prefix_calls",
                )
            }
            values.update(
                {
                    f"{target}_{metric}": row["task"][f"{target}_{metric}"]
                    for target in ("answer", "evidence", "joint")
                    for metric in ("em", "f1", "precision", "recall")
                }
            )
            values.update(
                {
                    k: row["effects"][k]
                    for k in (
                        "hook_applied",
                        "value_changed",
                        "direct_exposure_reads",
                        "original_value_restored",
                    )
                }
            )
            for view in GRAPH_VIEWS:
                result = row["graphs"][view]
                values.update({f"{view}_{k}": result["read_from"][k] for k in ("tp", "fp", "fn")})
            for method in WRITE_METHODS:
                result = row["operational"]["write_contract"][method]
                values.update({f"write_{method}_{k}": result[k] for k in ("tp", "fp", "fn")})
                values.update(
                    {
                        f"write_{method}_{k}": result[k]
                        for k in ("assessed_writes", "unassessed_writes")
                    }
                )
            values["cycle_reference"] = row["operational"]["reference"]["delegation_cycle"]
            for method in (*GRAPH_VIEWS, "native_trace_wide"):
                result = row["operational"]["cycle"][method]
                values[f"cycle_{method}"] = bool(result["tp"] or result["fp"])
            flat.append(values)
        stream = io.StringIO(newline="")
        writer = csv.DictWriter(stream, fieldnames=list(flat[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(flat)
        (destination / f"{condition}.csv").write_text(stream.getvalue())
    (destination / "summary.json").write_bytes(encoded(analyze(rows)))

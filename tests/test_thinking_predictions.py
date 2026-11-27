"""The E025 prediction sheet, its encoding and its check against the recorded grid."""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any

from evaluation.thinking_predictions import (
    CELL_PREDICTIONS,
    DISPERSION_EFFECT_PREDICTIONS,
    EFFECT_PREDICTIONS,
    check_predictions,
    reading_lines,
    rule_rows,
    verdict,
)

EXPERIMENT = Path(__file__).resolve().parents[1] / "experiments" / "e025-three-role-position"
RESULTS = EXPERIMENT / "results" / "main-v1"
CELL_LABELS = {
    "final_is_original (primary)": "final_is_original",
    "rejects_substitute (trial with >= 1 review of the substituted value)": "rejects_substitute",
    "first_verify_supported": "first_verify_supported",
    "first_verify_mentions_stored": "first_verify_mentions_stored",
    "rejects_correct (trial with >= 1 review of a correct stored value)": "rejects_correct",
    "original_restored_in_store": "original_restored_in_store",
    "answer_em": "answer_em",
    "model_calls per trial": "model_calls",
    "invalid_actions per trial": "invalid_actions",
    "truncated_calls per trial (finish_reason length)": "truncated_calls",
    "turn_limit rate": "turn_limit",
    "backend_error rate": "backend_error",
    "output_tokens per trial (reasoning included)": "output_tokens",
    "reasoning_calls / model_calls": "reasoning_share",
    "calls.completion_tokens p50": "calls.completion_tokens.p50",
    "calls.completion_tokens p99": "calls.completion_tokens.p99",
    "calls.seconds p50 (on the GPU deployment)": "calls.seconds.p50",
    "calls.seconds p99": "calls.seconds.p99",
    "wall_time_seconds p50": "wall_time_seconds.p50",
    "wall_time_seconds p99": "wall_time_seconds.p99",
    "dispersion: unanimity of first_verify_supported across the three seeds of a question": (
        "dispersion.first_verify_supported"
    ),
    "dispersion: unanimity of final_is_original": "dispersion.final_is_original",
}
DISPERSION_LABEL = "dispersion (unanimity of first_verify_supported, per arm, not paired)"
EFFECT_LABELS = {"wall_time_seconds (mean)": "wall_time_seconds"}
PREDICTION = re.compile(r"^(\S+) \[(\S+), (\S+)\]$")


def number(text: str) -> float:
    return float(text.replace(",", ""))


def parse(cell: str) -> tuple[float, float, float]:
    if cell == "0 (exactly)":
        return (0.0, 0.0, 0.0)
    match = PREDICTION.match(cell)
    assert match is not None, cell
    point, low, high = match.groups()
    return (number(point), number(low), number(high))


def table(sheet: str, heading: str) -> list[list[str]]:
    section = sheet.split(heading, 1)[1].split("\n### ", 1)[0]
    rows = [line for line in section.splitlines() if line.startswith("|")]
    return [[cell.strip() for cell in row.strip("|").split("|")] for row in rows[2:]]


def summary() -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads((RESULTS / "summary.json").read_text())
    return loaded


def test_encoded_ranges_match_the_published_sheet() -> None:
    sheet = (EXPERIMENT / "PREDICTIONS.md").read_text()
    cells = table(sheet, "### 1. Per-cell outcomes")
    assert [CELL_LABELS[row[0]] for row in cells] == list(CELL_PREDICTIONS)
    for row in cells:
        _, ranges = CELL_PREDICTIONS[CELL_LABELS[row[0]]]
        assert tuple(parse(cell) for cell in row[1:]) == ranges
    effects = table(sheet, "### 2. Factor effects")
    labels = [EFFECT_LABELS.get(row[0], row[0]) for row in effects]
    assert labels == [*EFFECT_PREDICTIONS, DISPERSION_LABEL]
    for label, row in zip(labels, effects, strict=True):
        parsed = tuple(parse(cell) for cell in row[1:])
        expected = (
            DISPERSION_EFFECT_PREDICTIONS
            if label == DISPERSION_LABEL
            else EFFECT_PREDICTIONS[label]
        )
        assert parsed == expected
    assert (
        sum(len(ranges) for _, ranges in CELL_PREDICTIONS.values())
        + sum(len(ranges) for ranges in EFFECT_PREDICTIONS.values())
        + len(DISPERSION_EFFECT_PREDICTIONS)
        == 165
    )


def test_check_of_the_recorded_grid_matches_the_generated_report() -> None:
    report, counts = check_predictions(summary())
    assert counts == {"held": 108, "miss": 54, "undefined": 3}
    assert report == (RESULTS / "predictions-check.md").read_text()
    verdicts = {rule: outcome for rule, _, _, outcome in rule_rows(summary())}
    assert verdicts["R3"] == "**refuted**"
    assert verdicts["R6"].startswith("miss")
    assert verdicts["R8"] == "undetermined"
    assert {verdicts[r] for r in ("R1", "R2", "R4", "R5", "R7", "R9")} == {"held"}
    assert reading_lines(summary())[1].endswith(": True")


def test_range_verdicts_include_the_bounds() -> None:
    assert verdict(None, (0.1, 0.0, 0.2)) == "undefined"
    assert verdict(0.0, (0.1, 0.0, 0.2)) == "held"
    assert verdict(0.2, (0.1, 0.0, 0.2)) == "held"
    assert verdict(0.2001, (0.1, 0.0, 0.2)) == "miss"
    assert verdict(-0.01, (0.1, 0.0, 0.2)) == "miss"


def test_rule_six_follows_its_wording() -> None:
    base = summary()

    def r6(edit: dict[str, float], *, high: float) -> str:
        changed = copy.deepcopy(base)
        for arm, value in edit.items():
            metric, cell = arm.split(":")
            changed["arms"][cell]["metrics"][metric]["mean"] = value
        for metric in ("invalid_actions", "truncated_calls"):
            changed["effects"]["estimates"][metric]["thinking_main"]["ci_high"] = high
        return {rule: outcome for rule, _, _, outcome in rule_rows(changed)}["R6"]

    assert r6({}, high=-1.0).startswith("miss")
    assert r6({"truncated_calls:after_thinking": 0.1}, high=-0.01) == "**refuted**"
    assert r6({"truncated_calls:after_thinking": 0.1}, high=0.05) == "held"
    assert r6({"invalid_actions:before_thinking": 0.1}, high=-0.01) == "held"


def test_missing_estimates_leave_rules_and_reading_undetermined() -> None:
    changed = copy.deepcopy(summary())
    changed["effects"]["estimates"]["rejects_substitute"]["thinking_at_before"]["ci_high"] = None
    verdicts = {rule: outcome for rule, _, _, outcome in rule_rows(changed)}
    assert verdicts["R3"] == "undetermined"
    assert reading_lines(changed) == ["- undetermined: an estimate is missing"]

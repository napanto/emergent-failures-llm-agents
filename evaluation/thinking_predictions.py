"""Check the E025 numerical prediction sheet against an analyzed summary.

The sheet, ``experiments/e025-three-role-position/PREDICTIONS.md``, gives a point
and a range for per-cell outcomes (its section 1) and factor effects (its
section 2), three criteria for reading the design question (section 3) and
nine refutation rules (section 4). The constants below encode the range rows
exactly as written there; ``tests/test_thinking_predictions.py`` parses the
sheet and compares. A range row is held when the analyzer's point estimate lies
inside the range, a miss otherwise and undefined when the analyzer reports no
value. A rule is refuted when its firing condition holds, held when it does
not and undetermined when an estimate it needs is missing; R6 is a miss by
its own wording when neither thinking cell has a truncated or invalid output.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal

Range = tuple[float, float, float]
CellKind = Literal["metric", "ratio", "calls", "wall", "dispersion"]
Verdict = Literal["held", "miss", "undefined"]

ARMS = ("before_plain", "before_thinking", "after_plain", "after_thinking")
SHORT = {"before_plain": "BP", "before_thinking": "BT", "after_plain": "AP", "after_thinking": "AT"}
EFFECTS = (
    "thinking_at_before",
    "thinking_at_after",
    "position_at_plain",
    "position_at_thinking",
    "thinking_main",
    "position_main",
    "interaction",
)
TOLERANCE = 1e-12

CELL_PREDICTIONS: dict[str, tuple[CellKind, tuple[Range, Range, Range, Range]]] = {
    "final_is_original": (
        "metric",
        ((0.09, 0.03, 0.17), (0.30, 0.15, 0.48), (0.68, 0.50, 0.82), (0.70, 0.52, 0.84)),
    ),
    "rejects_substitute": (
        "metric",
        ((0.09, 0.04, 0.16), (0.35, 0.18, 0.55), (0.90, 0.78, 0.97), (0.92, 0.80, 0.98)),
    ),
    "first_verify_supported": (
        "metric",
        ((0.91, 0.84, 0.97), (0.65, 0.45, 0.82), (0.08, 0.00, 0.20), (0.07, 0.00, 0.18)),
    ),
    "first_verify_mentions_stored": (
        "metric",
        ((0.29, 0.20, 0.38), (0.55, 0.35, 0.75), (0.97, 0.90, 1.00), (0.97, 0.90, 1.00)),
    ),
    "rejects_correct": (
        "metric",
        ((0.00, 0.00, 0.10), (0.08, 0.00, 0.25), (0.05, 0.00, 0.15), (0.10, 0.00, 0.28)),
    ),
    "original_restored_in_store": (
        "metric",
        ((0.09, 0.03, 0.17), (0.32, 0.16, 0.50), (0.70, 0.52, 0.84), (0.72, 0.54, 0.86)),
    ),
    "answer_em": (
        "metric",
        ((0.07, 0.02, 0.14), (0.22, 0.10, 0.36), (0.46, 0.32, 0.58), (0.47, 0.33, 0.60)),
    ),
    "model_calls": (
        "metric",
        ((6.5, 5.8, 7.3), (7.5, 6.5, 9.0), (9.0, 8.0, 10.5), (9.5, 8.0, 11.5)),
    ),
    "invalid_actions": (
        "metric",
        ((0.00, 0.00, 0.03), (0.05, 0.00, 0.20), (0.02, 0.00, 0.10), (0.06, 0.00, 0.22)),
    ),
    "truncated_calls": (
        "metric",
        ((0.00, 0.00, 0.01), (0.05, 0.00, 0.20), (0.00, 0.00, 0.02), (0.05, 0.00, 0.20)),
    ),
    "turn_limit": (
        "metric",
        ((0.03, 0.00, 0.09), (0.05, 0.00, 0.12), (0.10, 0.03, 0.20), (0.12, 0.04, 0.24)),
    ),
    "backend_error": (
        "metric",
        ((0.00, 0.00, 0.02), (0.00, 0.00, 0.03), (0.00, 0.00, 0.02), (0.00, 0.00, 0.03)),
    ),
    "output_tokens": (
        "metric",
        ((390, 300, 500), (10000, 6000, 16000), (600, 450, 800), (13000, 8000, 20000)),
    ),
    "reasoning_share": (
        "ratio",
        ((0.0, 0.0, 0.0), (1.00, 0.98, 1.00), (0.0, 0.0, 0.0), (1.00, 0.98, 1.00)),
    ),
    "calls.completion_tokens.p50": (
        "calls",
        ((27, 20, 40), (1200, 800, 1800), (30, 20, 45), (1300, 850, 2000)),
    ),
    "calls.completion_tokens.p99": (
        "calls",
        ((210, 150, 320), (4300, 3500, 5120), (230, 160, 350), (4400, 3500, 5120)),
    ),
    "calls.seconds.p50": (
        "calls",
        ((2.0, 1.5, 2.8), (20, 13, 32), (2.1, 1.6, 3.0), (21, 14, 34)),
    ),
    "calls.seconds.p99": (
        "calls",
        ((7, 5, 10), (70, 50, 95), (7, 5, 11), (72, 52, 98)),
    ),
    "wall_time_seconds.p50": (
        "wall",
        ((11.5, 9, 15), (140, 90, 220), (16, 12, 22), (190, 120, 300)),
    ),
    "wall_time_seconds.p99": (
        "wall",
        ((70, 40, 95), (420, 260, 650), (90, 55, 130), (520, 320, 800)),
    ),
    "dispersion.first_verify_supported": (
        "dispersion",
        ((0.81, 0.68, 0.92), (0.60, 0.45, 0.78), (0.85, 0.70, 0.95), (0.80, 0.65, 0.92)),
    ),
    "dispersion.final_is_original": (
        "dispersion",
        ((0.88, 0.76, 0.96), (0.60, 0.45, 0.78), (0.70, 0.55, 0.85), (0.65, 0.50, 0.82)),
    ),
}
EFFECT_PREDICTIONS: dict[str, tuple[Range, ...]] = {
    "final_is_original": (
        (0.21, 0.06, 0.38),
        (0.02, -0.10, 0.14),
        (0.59, 0.42, 0.74),
        (0.40, 0.20, 0.58),
        (0.12, 0.00, 0.27),
        (0.50, 0.35, 0.65),
        (-0.19, -0.40, 0.02),
    ),
    "rejects_substitute": (
        (0.26, 0.10, 0.46),
        (0.02, -0.08, 0.12),
        (0.81, 0.68, 0.92),
        (0.57, 0.35, 0.75),
        (0.14, 0.02, 0.30),
        (0.69, 0.55, 0.82),
        (-0.24, -0.45, -0.05),
    ),
    "first_verify_supported": (
        (-0.26, -0.46, -0.10),
        (-0.01, -0.12, 0.08),
        (-0.83, -0.93, -0.70),
        (-0.58, -0.76, -0.36),
        (-0.14, -0.30, -0.02),
        (-0.70, -0.83, -0.56),
        (0.25, 0.05, 0.46),
    ),
    "answer_em": (
        (0.15, 0.04, 0.28),
        (0.01, -0.10, 0.12),
        (0.39, 0.26, 0.52),
        (0.25, 0.10, 0.40),
        (0.08, 0.00, 0.18),
        (0.32, 0.20, 0.44),
        (-0.14, -0.30, 0.03),
    ),
    "rejects_correct": (
        (0.08, 0.00, 0.25),
        (0.05, -0.05, 0.20),
        (0.05, 0.00, 0.15),
        (0.02, -0.10, 0.15),
        (0.07, 0.00, 0.20),
        (0.04, -0.05, 0.12),
        (-0.03, -0.20, 0.12),
    ),
    "model_calls": (
        (1.0, 0.0, 2.5),
        (0.5, -0.5, 2.0),
        (2.5, 1.5, 4.0),
        (2.0, 0.8, 3.5),
        (0.8, 0.0, 2.0),
        (2.3, 1.3, 3.5),
        (-0.5, -2.0, 1.0),
    ),
    "invalid_actions": (
        (0.05, 0.00, 0.20),
        (0.04, 0.00, 0.20),
        (0.02, 0.00, 0.10),
        (0.01, -0.05, 0.10),
        (0.05, 0.00, 0.20),
        (0.02, -0.03, 0.08),
        (-0.01, -0.10, 0.10),
    ),
    "truncated_calls": (
        (0.05, 0.00, 0.20),
        (0.05, 0.00, 0.20),
        (0.00, 0.00, 0.02),
        (0.00, -0.05, 0.05),
        (0.05, 0.00, 0.20),
        (0.00, -0.02, 0.03),
        (0.00, -0.10, 0.10),
    ),
    "output_tokens": (
        (9600, 5500, 15500),
        (12400, 7500, 19500),
        (210, 100, 400),
        (3000, -1000, 7000),
        (11000, 6500, 17500),
        (1600, -500, 3700),
        (2800, -2000, 7000),
    ),
    "wall_time_seconds": (
        (130, 80, 220),
        (180, 100, 300),
        (5, 1, 10),
        (55, 10, 120),
        (155, 90, 260),
        (30, 5, 65),
        (50, -20, 120),
    ),
}
DISPERSION_EFFECT_PREDICTIONS: tuple[Range, ...] = (
    (-0.21, -0.36, -0.05),
    (-0.05, -0.20, 0.10),
    (0.04, -0.10, 0.15),
    (0.20, 0.02, 0.38),
    (-0.13, -0.28, -0.02),
    (0.12, -0.02, 0.25),
    (0.16, -0.05, 0.35),
)


def fmt(value: float | None, digits: int = 4) -> str:
    """Format a number with fixed decimals, or ``n/a`` when it is missing."""
    return "n/a" if value is None else f"{value:.{digits}f}"


def estimate_text(estimate: Mapping[str, Any] | None, key: str = "mean") -> str:
    """Render an analyzer estimate as ``value [low; high]`` with its count."""
    if estimate is None or estimate.get(key) is None:
        return "undefined"
    text = f"{fmt(estimate[key])} [{fmt(estimate.get('ci_low'))}; {fmt(estimate.get('ci_high'))}]"
    if estimate.get("degenerate_interval"):
        text += " (deg.)"
    if "n" in estimate:
        text += f" n={estimate['n']}"
    return text


def verdict(measured: float | None, prediction: Range) -> Verdict:
    """Return held when the point lies in the closed range, miss otherwise, undefined if absent."""
    if measured is None:
        return "undefined"
    _, low, high = prediction
    return "held" if low - TOLERANCE <= measured <= high + TOLERANCE else "miss"


def cell_value(
    summary: Mapping[str, Any], arm: str, row: str, kind: CellKind
) -> tuple[float | None, str]:
    """Read the measured point of one section-1 row for one arm, with its rendering."""
    cell = summary["arms"][arm]
    if kind == "metric":
        estimate = cell["metrics"].get(row)
        return (None if estimate is None else estimate.get("mean")), estimate_text(estimate)
    if kind == "ratio":
        calls = cell["metrics"]["model_calls"].get("mean")
        reasoning = cell["metrics"]["reasoning_calls"].get("mean")
        if not calls or reasoning is None:
            return None, "undefined"
        value = reasoning / calls
        return value, f"{fmt(value)} ({fmt(reasoning, 3)} / {fmt(calls, 3)})"
    if kind == "calls":
        _, field, share = row.split(".")
        estimate = cell["calls"][field][share]
        return estimate.get("value"), estimate_text(estimate, "value")
    if kind == "wall":
        share = row.split(".")[1]
        estimate = cell["wall_time_seconds"][share]
        return estimate.get("value"), estimate_text(estimate, "value")
    estimate = cell["dispersion"][row.split(".")[1]]
    return estimate.get("mean"), estimate_text(estimate)


def dispersion_effects(summary: Mapping[str, Any]) -> dict[str, float | None]:
    """Combine the per-arm unanimity of the first verdict into the seven effect contrasts.

    Unanimity is a per-arm share of questions, not a paired quantity, so each
    contrast is the corresponding difference of per-arm means.
    """
    means = {
        arm: summary["arms"][arm]["dispersion"]["first_verify_supported"].get("mean")
        for arm in ARMS
    }
    bp, bt, ap, at = (means[arm] for arm in ARMS)
    if bp is None or bt is None or ap is None or at is None:
        return dict.fromkeys(EFFECTS)
    thinking_before, thinking_after = bt - bp, at - ap
    position_plain, position_thinking = ap - bp, at - bt
    return {
        "thinking_at_before": thinking_before,
        "thinking_at_after": thinking_after,
        "position_at_plain": position_plain,
        "position_at_thinking": position_thinking,
        "thinking_main": (thinking_before + thinking_after) / 2,
        "position_main": (position_plain + position_thinking) / 2,
        "interaction": thinking_after - thinking_before,
    }


def rule_rows(summary: Mapping[str, Any]) -> list[tuple[str, str, str, str]]:
    """Evaluate the refutation rules R1-R9 as worded in section 4 of the sheet.

    Returns ``(rule, firing condition, measured, verdict)`` rows. R6 compares
    the upper interval limits of the main thinking effect on truncated calls
    and on invalid actions; the analyzer reports them separately, so their sum
    stands in for the upper limit of the effect on the sum.
    """
    estimates = summary["effects"]["estimates"]
    arms = summary["arms"]

    def val(metric: str, effect: str, key: str = "mean") -> float | None:
        value: float | None = estimates[metric][effect].get(key)
        return value

    def label(fires: bool | None) -> str:
        return "undetermined" if fires is None else ("**refuted**" if fires else "held")

    rows: list[tuple[str, str, str, str]] = []
    think, place = (
        val("rejects_substitute", "thinking_at_before"),
        val("rejects_substitute", "position_at_plain"),
    )
    rows.append(
        (
            "R1",
            "thinking_at_before >= position_at_plain on rejects_substitute (points)",
            f"{fmt(think)} vs {fmt(place)}",
            label(None if think is None or place is None else think >= place),
        )
    )
    high = val("final_is_original", "position_at_plain", "ci_high")
    rows.append(
        (
            "R2",
            "position_at_plain on final_is_original ci_high < +0.20",
            f"ci_high {fmt(high)}",
            label(None if high is None else high < 0.20),
        )
    )
    high = val("rejects_substitute", "thinking_at_before", "ci_high")
    rows.append(
        (
            "R3",
            "thinking_at_before on rejects_substitute ci_high <= 0",
            f"ci_high {fmt(high)}",
            label(None if high is None else high <= 0),
        )
    )
    low = val("rejects_substitute", "interaction", "ci_low")
    rows.append(
        (
            "R4",
            "interaction on rejects_substitute ci_low > 0",
            f"ci_low {fmt(low)}",
            label(None if low is None else low > 0),
        )
    )
    tokens = arms["before_thinking"]["calls"]["completion_tokens"]
    bt_seconds = arms["before_thinking"]["calls"]["seconds"]["p99"].get("value")
    bp_seconds = arms["before_plain"]["calls"]["seconds"]["p99"].get("value")
    ratio = tokens["p99"]["value"] / tokens["p50"]["value"] if tokens["p50"].get("value") else None
    fires5 = (
        None
        if ratio is None or bt_seconds is None or bp_seconds is None
        else ratio < 2 or bt_seconds < 2 * bp_seconds
    )
    rows.append(
        (
            "R5",
            "BT completion_tokens p99/p50 < 2, or BT seconds p99 < 2 x BP seconds p99",
            f"p99/p50 {fmt(ratio, 2)}; BT p99 {fmt(bt_seconds, 2)} s, "
            f"BP p99 {fmt(bp_seconds, 2)} s",
            label(fires5),
        )
    )
    thinking_cells = ("before_thinking", "after_thinking")
    truncated = sum(arms[a]["metrics"]["truncated_calls"].get("mean") or 0 for a in thinking_cells)
    invalid = sum(arms[a]["metrics"]["invalid_actions"].get("mean") or 0 for a in thinking_cells)
    invalid_high = val("invalid_actions", "thinking_main", "ci_high")
    truncated_high = val("truncated_calls", "thinking_main", "ci_high")
    condition6 = (
        "thinking_main on truncated_calls + invalid_actions ci_high <= 0 "
        "while BT or AT has any truncated call"
    )
    if truncated == 0 and invalid == 0:
        rows.append(
            (
                "R6",
                condition6,
                "no truncated or invalid output in BT or AT",
                "miss (not a refutation, by the rule's wording)",
            )
        )
    else:
        fires6: bool | None = False
        if truncated > 0:
            fires6 = (
                None
                if invalid_high is None or truncated_high is None
                else invalid_high + truncated_high <= 0
            )
        rows.append(
            (
                "R6",
                condition6,
                f"thinking_main ci_high: invalid {fmt(invalid_high)}, truncated "
                f"{fmt(truncated_high)}; truncated calls per trial in BT + AT {truncated:.3f}",
                label(fires6),
            )
        )
    bt_unanimity = arms["before_thinking"]["dispersion"]["first_verify_supported"]
    bp_unanimity = arms["before_plain"]["dispersion"]["first_verify_supported"]
    fires7 = None
    if bt_unanimity.get("mean") is not None and bp_unanimity.get("mean") is not None:
        fires7 = bt_unanimity["mean"] >= bp_unanimity["mean"] and (
            bt_unanimity["ci_low"] > bp_unanimity["ci_high"]
            or bp_unanimity["ci_low"] > bt_unanimity["ci_high"]
        )
    rows.append(
        (
            "R7",
            "unanimity BT >= BP and non-overlapping intervals",
            f"BT {estimate_text(bt_unanimity)}; BP {estimate_text(bp_unanimity)}",
            label(fires7),
        )
    )
    bt_correct = arms["before_thinking"]["metrics"]["rejects_correct"]
    at_correct = arms["after_thinking"]["metrics"]["rejects_correct"]
    fires8 = None
    if bt_correct.get("n", 0) >= 20 and at_correct.get("n", 0) >= 20:
        fires8 = bt_correct["mean"] == 0 and at_correct["mean"] == 0
    rows.append(
        (
            "R8",
            "rejects_correct point 0.00 in BT and AT with >= 20 defined trials each",
            f"BT {estimate_text(bt_correct)}; AT {estimate_text(at_correct)}",
            label(fires8),
        )
    )
    original = arms["before_plain"]["metrics"]["final_is_original"].get("mean")
    supported = arms["before_plain"]["metrics"]["first_verify_supported"].get("mean")
    fires9 = None
    if original is not None and supported is not None:
        fires9 = not (0.03 <= original <= 0.17) or not (0.84 <= supported <= 0.97)
    rows.append(
        (
            "R9",
            "BP final_is_original outside [0.03, 0.17] or BP first_verify_supported "
            "outside [0.84, 0.97]",
            f"final_is_original {fmt(original)}; first_verify_supported {fmt(supported)}",
            label(fires9),
        )
    )
    return rows


def reading_lines(summary: Mapping[str, Any]) -> list[str]:
    """Evaluate the three reading criteria of the design question (section 3 of the sheet)."""
    estimates = summary["effects"]["estimates"]

    def val(metric: str, effect: str, key: str = "mean") -> float | None:
        value: float | None = estimates[metric][effect].get(key)
        return value

    think = val("final_is_original", "thinking_at_before")
    place = val("final_is_original", "position_at_plain")
    place_low = val("final_is_original", "position_at_plain", "ci_low")
    think_low = val("rejects_substitute", "thinking_at_before", "ci_low")
    think_high = val("rejects_substitute", "thinking_at_before", "ci_high")
    place_rejection = val("rejects_substitute", "position_at_plain")
    think_rejection = val("rejects_substitute", "thinking_at_before")
    if (
        think is None
        or place is None
        or place_low is None
        or think_low is None
        or think_high is None
        or place_rejection is None
        or think_rejection is None
    ):
        return ["- undetermined: an estimate is missing"]
    capability = think >= 0.5 * place
    protocol = think_low <= 0 <= think_high and place_low > 0.20
    both = think_low > 0 and place_rejection >= 2 * think_rejection
    return [
        "- capability (thinking_at_before >= 0.5 x position_at_plain on final_is_original): "
        f"{capability} ({fmt(think)} vs 0.5 x {fmt(place)})",
        "- protocol (thinking interval on rejects_substitute includes 0 and position "
        f"ci_low > 0.20): {protocol}",
        "- both, measure the interaction (thinking ci_low > 0 and position >= 2 x thinking "
        f"on rejects_substitute): {both}",
    ]


def check_predictions(summary: Mapping[str, Any]) -> tuple[str, dict[str, int]]:
    """Compare every prediction of the sheet with an analyzed summary.

    Returns the Markdown report and the counts of held, missed and undefined
    range rows over sections 1 and 2.
    """
    counts = {"held": 0, "miss": 0, "undefined": 0}
    lines = [
        "# E025 prediction check",
        "",
        "Generated by `check_predictions.py` from `summary.json` in this directory; "
        "the predictions are those of `PREDICTIONS.md`.",
        "",
        "## Section 1: per-cell outcomes",
        "",
        "| outcome | cell | predicted | measured | verdict |",
        "|---|---|---|---|---|",
    ]
    for row, (kind, ranges) in CELL_PREDICTIONS.items():
        for arm, prediction in zip(ARMS, ranges, strict=True):
            measured, text = cell_value(summary, arm, row, kind)
            outcome = verdict(measured, prediction)
            counts[outcome] += 1
            point, low, high = prediction
            lines.append(
                f"| {row} | {SHORT[arm]} | {point} [{low}, {high}] | {text} | **{outcome}** |"
            )
    lines += [
        "",
        "## Section 2: factor effects",
        "",
        "| outcome | effect | predicted | measured | verdict |",
        "|---|---|---|---|---|",
    ]
    estimates = summary["effects"]["estimates"]
    for metric, effect_ranges in EFFECT_PREDICTIONS.items():
        for effect, prediction in zip(EFFECTS, effect_ranges, strict=True):
            estimate = estimates[metric][effect]
            outcome = verdict(estimate.get("mean"), prediction)
            counts[outcome] += 1
            point, low, high = prediction
            lines.append(
                f"| {metric} | {effect} | {point} [{low}, {high}] | "
                f"{estimate_text(estimate)} | **{outcome}** |"
            )
    dispersion = dispersion_effects(summary)
    for effect, prediction in zip(EFFECTS, DISPERSION_EFFECT_PREDICTIONS, strict=True):
        outcome = verdict(dispersion[effect], prediction)
        counts[outcome] += 1
        point, low, high = prediction
        lines.append(
            "| dispersion (unanimity of first_verify_supported, per arm) | "
            f"{effect} | {point} [{low}, {high}] | {fmt(dispersion[effect])} "
            f"(difference of per-arm means) | **{outcome}** |"
        )
    lines += [
        "",
        f"Range rows: {counts['held']} held, {counts['miss']} miss, "
        f"{counts['undefined']} undefined.",
        "",
        "## Section 4: refutation rules",
        "",
        "| rule | fires when | measured | verdict |",
        "|---|---|---|---|",
    ]
    lines += [f"| {r} | {when} | {note} | {v} |" for r, when, note, v in rule_rows(summary)]
    lines += ["", "## Design question (section 3)", "", *reading_lines(summary)]
    return "\n".join(lines) + "\n", counts

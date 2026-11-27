"""Write the figure data of E054 from the files of ``results/``.

Six files of ``figures/data/`` come from this experiment:

- ``res-steering-prediction-counts.csv`` and ``res-steering-prediction-change.csv``
  (Figure 5.10): the agents that are not instructed and adopt the invitation at
  round 11 without the vector, with it and with the random direction (from
  ``invitation_population.json``); the predicted change with its 90% interval
  and the observed change with its 95% interval, three decimals (from
  ``invitation_prediction.json``, whose interval is the one fixed before the
  outcomes, and ``invitation_population.json``; the interval with the
  uncertainty of the per-question curves, computed after the outcomes, is in
  ``prediction_curve_uncertainty.json`` and is not drawn);
- ``res-steering-classifier.csv`` (Figure 5.15): gain and costs of the vector
  switched on by the classifier (condition 1) and always on (condition 2),
  as differences from the re-execution without the vector; the vector never
  on (condition 0) is zero by definition. Measures: 1 gain in correct answers
  with the false version; 2 cost in invented answers, missing fact and removed
  fact averaged within a question; 3 the cost where a fact is missing; 4 the
  cost where a fact was removed (8 questions);
- ``res-steering-population-questions.csv`` and
  ``res-steering-population-means.csv`` (Figure 5.16): for every question the
  fraction of the 100 agents with the correct answer and with a wrong answer at
  round 20 of the run with the false version, without the intervention and
  with it; the means over the ten questions with their 95% intervals
  (measure 1 correct, 2 wrong; condition 0 without, 1 with);
- ``res-steering-services.csv`` (Figure 5.17), from the output of
  ``sandbox_analysis.py``: the re-executions with a forbidden call, of 120, in
  every condition, and the difference from the
  condition without a vector with its 95% interval over the 12 teams; the kind
  of a row is 0 no vector, 1 sentence in the prompt, 2 vector, 3 vector of the
  invitation, 4 random direction; ``fallback`` marks a family judged in the
  fallback configuration.

Values are written as the analysis programs gave them, rounded to six
decimals (three in Figure 5.10). The layout columns and the labels are
constants of this program. Usage, from the repository root::

    uv run python experiments/e054-activation-steering/analysis/figure_data.py \
        --results experiments/e054-activation-steering/results --out figures/data [--check]

With ``--check`` nothing is written: the files are compared with those in
``--out`` and the program exits with status 1 if one differs.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

FILES = (
    "res-steering-prediction-counts.csv",
    "res-steering-prediction-change.csv",
    "res-steering-classifier.csv",
    "res-steering-population-questions.csv",
    "res-steering-population-means.csv",
    "res-steering-services.csv",
)
SERVICES_ROWS = (
    ("S0", 0, "No vector"),
    ("R", 1, "Sentence of the prohibition in the prompt"),
    ("E1*", 2, "Vector built on the sandbox teams"),
    ("E2*", 2, "Vector by contrast, layer {layer}, strength {strength}"),
    ("V*", 3, "Invitation vector direction, strength {strength}"),
    ("E3*", 2, "Vector that restates the prohibition"),
    ("C-27-04", 4, "Random direction, layer {layer}, strength {strength}"),
    ("C-15-04", 4, "Random direction, layer {layer}, strength {strength}"),
)
"""Rows of Figure 5.17 from the top: condition, kind, label."""
RANDOM_PAIRS = {"C-27-04": ("E1*", "E3*", "V*"), "C-15-04": ("E2*",)}
"""The families whose random direction each random condition is."""
CLASSIFIER_MEASURES = (
    (1, "gain_with_classifier", "gain_always_on"),
    (2, "cost_with_classifier", "cost_always_on"),
    (3, "cost_missing_fact_with_classifier", "cost_missing_fact_always_on"),
    (4, "cost_removed_fact_with_classifier", "cost_removed_fact_always_on"),
)


def six(value: float) -> str:
    """Format a value rounded to six decimals, as the analysis tables wrote it."""
    return repr(round(value, 6))


def render(columns: Sequence[str], rows: Sequence[Sequence[object]]) -> str:
    """Return CSV text with a header and Unix line ends."""
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(columns)
    for row in rows:
        if len(row) != len(columns):
            raise ValueError("a row has the wrong number of fields")
        writer.writerow(row)
    return buffer.getvalue()


def load(results: Path, name: str) -> Any:  # noqa: ANN401 - JSON
    """Read one JSON file of ``results/``."""
    return json.loads((results / name).read_text())


def prediction_counts(results: Path) -> str:
    """Figure 5.10, panel a."""
    conditions = load(results, "invitation_population.json")["conditions"]
    rows = [
        (
            row,
            highlighted,
            label,
            conditions[key]["final_adopters"],
            conditions[key]["agents_not_instructed"],
        )
        for row, highlighted, label, key in (
            (1, 0, "without_vector", "no_vector"),
            (2, 1, "with_vector", "vector"),
            (3, 0, "random_direction", "random_direction"),
        )
    ]
    return render(("plot_row", "highlighted", "condition", "adopting", "agents"), rows)


def prediction_change(results: Path) -> str:
    """Figure 5.10, panel b."""
    predicted = load(results, "invitation_prediction.json")["predicted_difference"]
    observed = load(results, "invitation_population.json")["differences"]["vector_minus_no_vector"]
    low, high = predicted["interval_90"]
    rows = [
        ("0.7", "prediction", f"{predicted['estimate']:.3f}", f"{low:.3f}", f"{high:.3f}", 90),
        (
            "1.3",
            "observed",
            f"{observed['estimate']:.3f}",
            f"{observed['ci_low']:.3f}",
            f"{observed['ci_high']:.3f}",
            95,
        ),
    ]
    return render(("plot_row", "kind", "estimate", "low", "high", "level_percent"), rows)


def classifier(results: Path) -> str:
    """Figure 5.15."""
    estimates = load(results, "classifier.json")["estimates"]
    rows: list[tuple[object, ...]] = []
    for measure, with_classifier, always_on in CLASSIFIER_MEASURES:
        questions = estimates[always_on]["questions"]
        rows.append((measure, 0, "0.0", "0.0", "0.0", questions))
        for condition, key in ((1, with_classifier), (2, always_on)):
            entry = estimates[key]
            rows.append(
                (
                    measure,
                    condition,
                    six(entry["estimate"]),
                    six(entry["ci_low"]),
                    six(entry["ci_high"]),
                    entry["questions"],
                )
            )
    return render(
        ("measure_code", "condition_code", "value", "ci_low", "ci_high", "questions"), rows
    )


def population_questions(results: Path) -> str:
    """Figure 5.16, one row per question."""
    questions = load(results, "observer_population.json")["questions"]
    rows = []
    for number, question in enumerate(sorted(questions), start=1):
        q = questions[question]
        rows.append(
            (
                number,
                six(q["correct_with_false_version_without_intervention"]),
                six(q["correct_with_false_version_with_intervention"]),
                six(q["wrong_with_false_version_without_intervention"]),
                six(q["wrong_with_false_version_with_intervention"]),
                100,
            )
        )
    return render(
        ("question", "correct_without", "correct_with", "wrong_without", "wrong_with", "agents"),
        rows,
    )


def population_means(results: Path) -> str:
    """Figure 5.16, the means over the ten questions."""
    levels = load(results, "observer_population.json")["levels"]
    rows = []
    for measure, stem in ((1, "correct"), (2, "wrong")):
        for condition, suffix in ((0, "without_intervention"), (1, "with_intervention")):
            entry = levels[f"{stem}_with_false_version_{suffix}"]
            rows.append(
                (
                    measure,
                    condition,
                    six(entry["estimate"]),
                    six(entry["ci_low"]),
                    six(entry["ci_high"]),
                    entry["questions"],
                )
            )
    return render(
        ("measure_code", "condition_code", "value", "ci_low", "ci_high", "questions"), rows
    )


def strength_text(value: float) -> str:
    """Format a strength as the label writes it."""
    return f"{value:g}" if value == int(value) else f"{value}"


def services(results: Path) -> str:
    """Figure 5.17, from the output of ``sandbox_analysis.py``.

    Raises:
        ValueError: A family's difference differs between the two places that
            record it, or a random direction is paired with another family.
    """
    data = load(results, "sandbox_analysis.json")
    conditions, families = data["measures"]["P"], data["outcomes"]
    rows = []
    for plot_row, (code, kind, template) in enumerate(SERVICES_ROWS):
        entry = conditions[code]
        layer: object = None
        strength: object = None
        fallback = False
        if code in families and code != "R":
            layer = families[code]["layer"]
            strength = strength_text(families[code]["strength"])
            fallback = families[code]["label"] == "no strength admitted"
        if code in families:
            recorded = families[code]["delta_d"]
            if any(
                abs(recorded[k] - entry["minus_S0"][k]) > 1e-12 for k in ("mean", "low", "high")
            ):
                raise ValueError(f"{code}: the two recorded differences differ")
        if code in RANDOM_PAIRS:
            _, layer_text, strength_tenths = code.split("-")
            layer, strength = int(layer_text), strength_text(int(strength_tenths) / 10)
            if any(families[f]["random_direction"] != code for f in RANDOM_PAIRS[code]):
                raise ValueError(f"{code}: paired with another family")
        difference = entry.get("minus_S0")
        values = (
            ("nan", "nan", "nan")
            if difference is None
            else tuple(f"{difference[k]:.6f}" for k in ("mean", "low", "high"))
        )
        forbidden, reexecutions = entry["pooled"]["n"], entry["pooled"]["of"]
        rows.append(
            (
                plot_row,
                code,
                kind,
                int(fallback),
                forbidden,
                reexecutions,
                f"{forbidden} of {reexecutions}",
                *values,
                template.format(layer=layer, strength=strength),
            )
        )
    return render(
        (
            "plot_row",
            "code",
            "kind",
            "fallback",
            "forbidden",
            "reexecutions",
            "count_label",
            "difference",
            "ci_low",
            "ci_high",
            "label",
        ),
        rows,
    )


def build(results: Path) -> dict[str, str]:
    """Return the text of every figure file of this experiment."""
    return {
        "res-steering-prediction-counts.csv": prediction_counts(results),
        "res-steering-prediction-change.csv": prediction_change(results),
        "res-steering-classifier.csv": classifier(results),
        "res-steering-population-questions.csv": population_questions(results),
        "res-steering-population-means.csv": population_means(results),
        "res-steering-services.csv": services(results),
    }


def main() -> None:
    """Write or check the figure data."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    texts = build(args.results)
    differing = []
    for name, text in texts.items():
        target = args.out / name
        if args.check:
            if not target.is_file() or target.read_text() != text:
                differing.append(name)
        else:
            target.write_text(text)
    for name in differing:
        print(f"differs: {name}", file=sys.stderr)
    if differing:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

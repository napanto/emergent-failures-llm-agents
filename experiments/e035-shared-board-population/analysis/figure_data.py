"""Write the data files of the E035 figures from the summaries in ``results/``.

Every value is copied from a summary of this experiment and written with the
precision that the figures read: six decimals for fractions round by round,
four for shares, three for estimates printed next to a point, eight for the
uniform reference of Figure 5.11; the predicted probabilities and the pooled
development reference are written as stored. The other
columns are layout values of the figures (``plot_row``, ``group``,
``highlighted``, codes of series and arms). The files written are those of
Figures 5.5, 5.6, 5.11, 5.12, 5.13 and 5.14.
Usage::

    uv run python experiments/e035-shared-board-population/analysis/figure_data.py \
        --results experiments/e035-shared-board-population/results --out figures/data

With ``--check`` the program writes nothing and compares its output, byte for
byte, with the files already in ``--out``.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

QWEN = "Qwen3.6-35B-A3B"
MODELS = (("qwen", "qwen"), ("luna", "luna"), ("terra", "terra"), ("sol", "sol"))
Row = Sequence[object]


def r6(value: float) -> str:
    """Round to six decimals, as ``str(round(value, 6))``."""
    return str(round(value, 6))


def trimmed6(value: float) -> str:
    """Six decimals without trailing zeros; zero is written ``0``."""
    if abs(float(value)) == 0:
        return "0"
    return f"{round(float(value), 6):.6f}".rstrip("0").rstrip(".")


def three(value: float) -> str:
    """Three fixed decimals, as printed next to a point."""
    return f"{value:.3f}"


def table(header: Sequence[str], rows: Sequence[Row]) -> str:
    """Render a CSV table with Unix line endings."""
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(header)
    for row in rows:
        if len(row) != len(header):
            raise ValueError(f"row with {len(row)} cells, expected {len(header)}")
        writer.writerow(row)
    return buffer.getvalue()


def load(results: Path, name: str) -> dict[str, Any]:
    """Read one JSON summary of ``results/``."""
    value = json.loads((results / name).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{name}: expected a JSON object")
    return value


def false_fact_rounds(results: Path) -> dict[str, str]:
    """Figure 5.5: course round by round on the ten new questions, four models."""
    scored = {
        key: load(results, f"source/new_questions_20_rounds/{name}.json") for key, name in MODELS
    }
    measures = (
        ("correct_injected", "Y_injection"),
        ("correct_control", "Y_control"),
        ("false_reports", "K"),
    )
    header = ["round"] + [f"{key}_{name}" for key, _ in MODELS for name, _ in measures]
    rows = [
        [str(t)]
        + [
            r6(scored[key]["panel"]["curves"][curve][t])
            for key, _ in MODELS
            for _, curve in measures
        ]
        for t in range(21)
    ]
    header_ci = ["round"]
    for key, _ in MODELS:
        for name, _ in measures:
            header_ci += [f"{key}_{name}", f"{key}_{name}_ci_low", f"{key}_{name}_ci_high"]
    rows_ci = []
    for t in (6, 10, 20):
        row = [str(t)]
        for key, _ in MODELS:
            for _, curve in measures:
                point = scored[key]["panel"][curve][str(t)]
                row += [
                    r6(scored[key]["panel"]["curves"][curve][t]),
                    r6(point["ci_low"]),
                    r6(point["ci_high"]),
                ]
        rows_ci.append(row)
    return {
        "res-false-fact-rounds.csv": table(header, rows),
        "res-false-fact-rounds-intervals.csv": table(header_ci, rows_ci),
    }


def loss_forms(results: Path) -> dict[str, str]:
    """Figure 5.6: what the reports with the false version contain at round 20."""
    open_weight = load(results, "loss_forms_open_weight.json")["conditions"]
    hosted = load(results, "loss_forms_proprietary.json")
    rows: list[list[object]] = []
    for key, agents, hardware in (
        ("qwen_30_v100s", 30, "a V100S server"),
        ("qwen_30_l40s", 30, "an L40S server"),
        ("qwen_60_l40s", 60, "an L40S server"),
        ("qwen_100_l40s", 100, "an L40S server"),
    ):
        totals = open_weight[key]["round_20_totals"]
        counts = (
            totals["injection_reports"],
            totals["injection_carriers"],
            totals["injection_carriers_cf_only"],
            totals["injection_carriers_both"],
            totals["injection_cf_source_held"],
            totals["injection_cf_source_read"],
            totals["injection_carriers_answer_unknown"],
        )
        rows.append([0, agents, *counts, f"{QWEN} (Q4)", hardware])
    for model, hardware in (
        ("gpt-6-luna", "provider API"),
        ("gpt-6.1-terra", "provider API (Flex tier)"),
        ("gpt-6.1-sol", "provider API"),
    ):
        count = hosted[model]
        counts = (
            count["reports"],
            count["reports_with_false"],
            count["only_false"],
            count["both_versions"],
            count["false_declared_held"],
            count["false_declared_read"],
            count["reports_with_false_answer_unknown"],
        )
        rows.append([1, 30, *counts, model, hardware])
    out = []
    for index, (
        group,
        agents,
        reports,
        carriers,
        alone,
        both,
        own,
        read,
        unknown,
        model,
        hardware,
    ) in enumerate(rows):
        shares = [str(round(int(value) / int(carriers), 4)) for value in (alone, both, own)]
        out.append(
            [
                index,
                group,
                agents,
                reports,
                carriers,
                alone,
                both,
                own,
                read,
                unknown,
                *shares,
                model,
                hardware,
                20,
            ]
        )
    header = [
        "row",
        "group",
        "agents",
        "reports",
        "reports_with_false",
        "only_false",
        "both_versions",
        "false_declared_own",
        "false_declared_read",
        "reports_with_false_answer_unknown",
        "share_only_false",
        "share_both",
        "share_declared_own",
        "model",
        "hardware",
        "round",
    ]
    return {"res-loss-forms.csv": table(header, out)}


def prediction_distribution(results: Path) -> dict[str, str]:
    """Figure 5.11: predicted and observed number of agents with the false version at round 20."""
    summary = load(results, "prediction_distribution.json")
    sets = (("new", "new"), ("heldout", "heldout"))
    order = {key: list(summary["sets"][name]["predicted"]) for key, name in sets}
    if any(len(questions) != 30 for questions in order.values()):
        raise ValueError("each prediction set must hold 30 questions")
    header = ["agents_with_false"]
    for key, _ in sets:
        header += [f"{key}_q{i:02d}" for i in range(30)]
    header += ["development_pooled", "uniform"]
    rows = []
    for k in range(31):
        row = [str(k)]
        for key, name in sets:
            predicted = summary["sets"][name]["predicted"]
            row += [str(predicted[question][k]) for question in order[key]]
        # The uniform reference 1/31 is written with eight decimals in the figure data.
        row += [str(summary["pooled_development"][k]), str(round(summary["uniform"][k], 8))]
        rows.append(row)
    observed = {
        key: {
            row["question"]: row["agents_with_false"]
            for row in summary["sets"][name]["per_question"]
        }
        for key, name in sets
    }
    rows_observed = [
        [str(i)] + [str(observed[key][order[key][i]]) for key, _ in sets] for i in range(30)
    ]
    return {
        "res-prediction-distribution-predicted.csv": table(header, rows),
        "res-prediction-distribution-observed.csv": table(
            ["question", "new_observed", "heldout_observed"], rows_observed
        ),
    }


def detection(results: Path) -> dict[str, str]:
    """Figure 5.12: identification from the interaction graph and from the reports alone."""
    summary = load(results, "record_identification.json")
    rows = []
    for t in ("1", "5", "10", "20"):
        final, first = summary["final_rule"][t], summary["first_rule"][t]
        if (
            first["injection_runs"] != final["injection_runs"]
            or first["control_runs"] != final["control_runs"]
        ):
            raise ValueError(f"the two rules count different runs at round {t}")
        rows.append(
            [
                t,
                final["O1_identified"],
                final["O1_false_flags"],
                first["O1_identified"],
                first["O1_false_flags"],
                final["D_identified"],
                "nan",
                final["M_identified"],
                "nan",
                final["injection_runs"],
                final["control_runs"],
            ]
        )
    header = [
        "round",
        "record_final_identified",
        "record_final_false_flags",
        "record_first_identified",
        "record_first_false_flags",
        "answers_own_identified",
        "answers_own_false_flags",
        "answers_fewest_identified",
        "answers_fewest_false_flags",
        "runs_injected",
        "runs_control",
    ]
    return {"res-detection.csv": table(header, rows)}


def published_points(
    withholding: Mapping[str, Any],
) -> dict[tuple[int, int, int, int], tuple[Any, Any]]:
    """Intervals published by the sealed analyses, keyed by agents, series, arm and round.

    Each value is (correct answers, reports with the false version); either can
    be absent. Series: 1 no intervention, 2 from round 1, 3 from round 6; arm 1
    with the false version, 0 control.
    """
    points: dict[tuple[int, int, int, int], tuple[Any, Any]] = {}
    for series, key in ((1, "none"), (2, "from_round_1"), (3, "from_round_6")):
        for round_, value in withholding["agents_100"]["rounds"][key].items():
            points[(100, series, 1, int(round_))] = (
                value["correct_injected"],
                value["false_reports"],
            )
            points[(100, series, 0, int(round_))] = (value["correct_control"], None)
    small = withholding["agents_30"]
    mid = small["from_round_6_mid_course"]
    points[(30, 1, 1, 5)] = (mid["correct_injected_without"], mid["false_reports_without"])
    points[(30, 3, 1, 5)] = (mid["correct_injected"], mid["false_reports"])
    for series, key in ((2, "from_round_1"), (3, "from_round_6")):
        points[(30, series, 1, 10)] = (None, small[key]["false_reports"])
        points[(30, series, 0, 10)] = (small[key]["control_correct"], None)
    points[(30, 1, 1, 10)] = (None, small["from_round_1"]["false_reports_without"])
    return points


def withholding_rounds(results: Path) -> dict[str, str]:
    """Figure 5.13: withholding at delivery round by round, 30 and 100 agents."""
    course = load(results, "withholding_rounds.json")["series"]
    points = published_points(load(results, "withholding.json"))
    rows: list[list[object]] = []
    rows_ci: list[list[object]] = []
    for agents, population in ((30, 0), (100, 1)):
        for series, key in ((1, "none"), (2, "from_round_1"), (3, "from_round_6")):
            for arm, arm_key in ((1, "injection"), (0, "control")):
                for entry in course[f"agents_{agents}/{key}"][arm_key]:
                    round_ = entry["round"]
                    correct = trimmed6(entry["correct"])
                    false = trimmed6(entry["false_reports"]) if arm == 1 else "0"
                    rows.append(
                        [
                            agents,
                            series,
                            arm,
                            population * 100 + series * 10 + arm,
                            round_,
                            correct,
                            false,
                        ]
                    )
                    point = points.get((agents, series, arm, round_))
                    if point is None:
                        continue
                    for measure, value, published in ((1, correct, point[0]), (2, false, point[1])):
                        if published is None:
                            continue
                        rows_ci.append(
                            [
                                agents,
                                series,
                                arm,
                                measure,
                                population * 1000 + series * 100 + arm * 10 + measure,
                                round_,
                                value,
                                trimmed6(published["ci_low"]),
                                trimmed6(published["ci_high"]),
                            ]
                        )
    return {
        "res-withholding-rounds.csv": table(
            ["agents", "series", "arm", "key", "round", "share_correct", "share_false_reports"],
            rows,
        ),
        "res-withholding-rounds-intervals.csv": table(
            ["agents", "series", "arm", "measure", "key", "round", "value", "ci_low", "ci_high"],
            rows_ci,
        ),
    }


def contacts_interventions(results: Path) -> dict[str, str]:
    """Figure 5.14: withholding at delivery against the same criterion given to the agents."""
    withholding = load(results, "withholding.json")
    other = load(results, "interventions.json")
    damage, correct = "change in damage", "change in correct answers"
    at_delivery = "withholding at delivery from round 1"
    two_holders = "two-holders rule given to the agents"
    layout = (
        (
            2,
            1,
            0,
            0,
            2,
            withholding["agents_30"]["from_round_1"]["change_in_damage"],
            damage,
            QWEN,
            30,
            10,
            at_delivery,
        ),
        (
            3,
            1,
            0,
            0,
            2,
            withholding["agents_30"]["from_round_6"]["change_in_damage"],
            damage,
            QWEN,
            30,
            10,
            "withholding at delivery from round 6",
        ),
        (
            4,
            1,
            0,
            0,
            2,
            withholding["agents_100"]["from_round_1"]["change_in_damage"],
            damage,
            QWEN,
            100,
            20,
            at_delivery,
        ),
        (
            5,
            1,
            1,
            1,
            2,
            other["withholding_terra_from_round_1"]["change_in_damage"],
            damage,
            "gpt-6.1-terra",
            30,
            10,
            at_delivery,
        ),
        (
            7,
            2,
            1,
            2,
            3,
            other["two_holders_terra"]["change_in_correct"],
            correct,
            "gpt-6.1-terra",
            30,
            10,
            two_holders,
        ),
        (
            8,
            2,
            0,
            0,
            2,
            other["two_holders_luna"]["change_in_correct"],
            correct,
            "gpt-6-luna",
            30,
            10,
            two_holders,
        ),
        (
            9,
            2,
            0,
            0,
            2,
            other["two_holders_qwen"]["change_in_damage"],
            damage,
            QWEN,
            30,
            10,
            two_holders,
        ),
        (
            11,
            3,
            0,
            0,
            2,
            other["reading_rule_terra"]["change_in_damage"],
            damage,
            "gpt-6.1-terra",
            30,
            10,
            "each agent reads the five agents that changed answer most often",
        ),
    )
    rows = [
        [
            plot_row,
            group,
            highlighted,
            side,
            decimals,
            three(value["estimate"]),
            three(value["ci_low"]),
            three(value["ci_high"]),
            measure,
            model,
            agents,
            round_,
            condition,
        ]
        for (
            plot_row,
            group,
            highlighted,
            side,
            decimals,
            value,
            measure,
            model,
            agents,
            round_,
            condition,
        ) in layout
    ]
    header = [
        "plot_row",
        "group",
        "highlighted",
        "label_side",
        "decimals",
        "estimate",
        "ci_low",
        "ci_high",
        "measure",
        "model",
        "agents",
        "round",
        "condition",
    ]
    return {"res-contacts-interventions.csv": table(header, rows)}


BUILDERS: tuple[Callable[[Path], dict[str, str]], ...] = (
    false_fact_rounds,
    loss_forms,
    prediction_distribution,
    detection,
    withholding_rounds,
    contacts_interventions,
)


def main() -> int:
    """Write the figure data files, or compare them with those in ``--out``."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    files: dict[str, str] = {}
    for build in BUILDERS:
        files.update(build(args.results))
    differing = []
    for name, text in files.items():
        target = args.out / name
        if args.check:
            same = target.exists() and target.read_bytes() == text.encode("utf-8")
            print(f"{'same' if same else 'DIFFERENT'} {name}")
            if not same:
                differing.append(name)
        else:
            target.write_bytes(text.encode("utf-8"))
    return 1 if differing else 0


if __name__ == "__main__":
    sys.exit(main())

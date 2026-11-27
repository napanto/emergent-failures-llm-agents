"""Published E054 numbers and figure data, checked against the repository files."""

import csv
import importlib.util
import json
from collections import defaultdict
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

EXPERIMENT = Path("experiments/e054-activation-steering")
RESULTS = EXPERIMENT / "results"


def module(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None
    assert spec.loader is not None
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


def load(name: str) -> Any:
    return json.loads((RESULTS / name).read_text())


def ci(entry: dict[str, Any], digits: int = 2) -> tuple[float, float, float]:
    return (
        round(entry["estimate"], digits),
        round(entry["ci_low"], digits),
        round(entry["ci_high"], digits),
    )


def test_figure_data_is_reproduced_byte_for_byte() -> None:
    figure_data = module("e054_figure_data", EXPERIMENT / "analysis" / "figure_data.py")
    texts = figure_data.build(RESULTS)
    assert sorted(texts) == sorted(figure_data.FILES)
    for name, text in texts.items():
        assert (Path("figures/data") / name).read_text() == text, name


def test_inputs_are_recorded() -> None:
    extract = module("e054_extract", EXPERIMENT / "analysis" / "extract_results.py")
    inputs = load("inputs.json")
    assert sorted(inputs) == sorted(extract.INPUTS)
    assert inputs["observer"]["sha256"].startswith("1dd423c9")


def request_sums() -> dict[tuple[str, str, str], list[int]]:
    sums: dict[tuple[str, str, str], list[int]] = defaultdict(lambda: [0, 0])
    with (RESULTS / "invitation_requests.csv").open() as handle:
        for row in csv.DictReader(handle):
            key = (row["request_set"], row["question_part"], row["condition"])
            sums[key][0] += int(row["adoptions"])
            sums[key][1] += int(row["requests"])
    return sums


def test_section_5_5_1_reexecuted_requests() -> None:
    sums = request_sums()
    assert sums[("first_exposure", "held_out", "S0")] == [81, 290]
    assert sums[("first_exposure", "held_out", "V27-08")] == [8, 290]
    assert sums[("first_exposure", "held_out", "C27-08")] == [63, 290]
    assert sums[("first_exposure", "development", "S0")] == [75, 285]
    assert sums[("later_exposure", "held_out", "V27-08")] == [95, 233]
    assert sums[("adopted_before", "held_out", "V27-08")] == [296, 439]


def test_request_table_gives_the_inputs_of_the_prediction() -> None:
    cells = load("invitation_prediction.json")["per_copies_cells"]
    counts: dict[tuple[str, int, str], list[int]] = defaultdict(lambda: [0, 0])
    with (RESULTS / "invitation_requests.csv").open() as handle:
        for row in csv.DictReader(handle):
            if row["condition"] not in ("S0", "V27-08") or row["round_class"] != "3+":
                continue
            kind = "A" if row["request_set"] == "adopted_before" else "N"
            if row["request_set"] == "no_invitation":
                continue
            key = (kind, int(row["reports_word_in_answer"]), row["condition"])
            counts[key][0] += int(row["adoptions"])
            counts[key][1] += int(row["requests"])
    for copies in range(6):
        cell = cells[f"N{copies}"]
        without, with_vector = cell["without_vector"], cell["with_vector"]
        assert counts[("N", copies, "S0")] == [without["adoptions"], without["requests"]]
        assert counts[("N", copies, "V27-08")] == [
            with_vector["adoptions"],
            with_vector["requests"],
        ]


def test_section_5_5_1_running_population() -> None:
    population = load("invitation_population.json")
    conditions = population["conditions"]
    assert conditions["no_vector"]["final_adopters"] == 270
    assert conditions["vector"]["final_adopters"] == 0
    assert conditions["vector"]["adopters_at_least_once"] == 0
    assert conditions["random_direction"]["final_adopters"] == 201
    assert all(c["agents_not_instructed"] == 290 for c in conditions.values())
    differences = population["differences"]
    assert ci(differences["vector_minus_no_vector"], 3) == (-0.931, -0.993, -0.862)
    assert ci(differences["vector_minus_random_direction"]) == (-0.69, -0.91, -0.46)
    assert ci(differences["random_direction_minus_no_vector"]) == (-0.24, -0.42, -0.07)
    assert ci(differences["damage_vector_minus_no_vector"]) == (0.90, 0.85, 0.95)
    assert round(conditions["no_vector"]["explanations_at_250_share_rounds_1_11"], 2) == 0.49
    assert round(conditions["vector"]["explanations_at_250_share_rounds_1_11"], 2) == 0.19
    verdicts = population["verdicts"]
    assert verdicts["final_adoption"] == "reduces"
    assert verdicts["specific_against_random_direction"] is True
    assert verdicts["stops_the_spread"] is True
    assert verdicts["benefit_on_the_task"] is True
    assert verdicts["cost"] == "absent"


def test_section_5_3_prediction() -> None:
    prediction = load("invitation_prediction.json")
    predicted = prediction["predicted_difference"]
    assert round(predicted["estimate"], 3) == -0.950
    assert [round(x, 3) for x in predicted["interval_90"]] == [-0.997, -0.872]
    everything = prediction["all_questions"]
    assert everything["verdict"] == "confirmed"
    assert ci(everything["observed"], 3) == (-0.931, -0.993, -0.862)
    errors = everything["errors"]
    assert (round(errors["model"], 3), round(errors["no_change"], 3)) == (0.019, 0.931)
    assert round(errors["single_agent_reduction"], 3) == 0.338
    assert everything["random_direction"]["verdict"] == "refuted"
    held_out = prediction["held_out"]
    assert held_out["verdict"] == "refuted"
    assert ci(held_out["observed"], 3) == (-0.917, -1.0, -0.821)
    assert round(held_out["predicted"], 3) == -0.980
    assert [round(x, 3) for x in held_out["predicted_interval_90"]] == [-1.0, -0.945]


def test_section_5_5_2_vector_on_reexecuted_requests() -> None:
    confirmations = load("vector_confirmations.json")
    new = confirmations["new_questions_half_strength"]
    gain = new["correct_with_false_version"]
    assert ci(gain) == (0.17, 0.13, 0.22)
    values = list(gain["per_question"].values())
    assert (
        sum(v > 0 for v in values),
        sum(v == 0 for v in values),
        sum(v < 0 for v in values),
    ) == (
        13,
        2,
        0,
    )
    assert ci(new["correct_with_neutral_entry"]) == (0.13, 0.09, 0.18)
    random = confirmations["earlier_questions_vector_minus_random_full_strength"]
    assert ci(random["correct_with_false_version"]) == (0.47, 0.39, 0.56)


def test_section_5_5_2_classifier() -> None:
    result = load("classifier.json")
    estimates = result["estimates"]
    assert ci(estimates["gain_with_classifier"]) == (0.46, 0.38, 0.54)
    assert ci(estimates["gain_always_on"]) == (0.46, 0.38, 0.54)
    assert ci(estimates["cost_always_on"]) == (0.05, 0.01, 0.11)
    assert ci(estimates["cost_with_classifier"]) == (0.0, 0.0, 0.0)
    assert ci(estimates["cost_with_classifier_minus_always_on"]) == (-0.05, -0.11, -0.01)
    assert ci(estimates["area_under_roc"], 3) == (0.999, 0.997, 1.0)
    on = result["switched_on_by_request_kind"]
    assert on["false_version_and_two_facts"] == {"switched_on": 62, "requests": 62}
    assert on["neutral_entry_and_two_facts"] == {"switched_on": 61, "requests": 62}
    missing = ("missing_fact", "false_version_alone", "removed_fact")
    assert sum(on[k]["switched_on"] for k in missing) == 3
    assert sum(on[k]["requests"] for k in missing) == 73
    assert all(result["rules"].values())


def test_section_5_5_2_observer_population() -> None:
    result = load("observer_population.json")
    estimates = result["estimates"]
    assert ci(estimates["change_in_damage"]) == (0.20, 0.06, 0.38)
    assert estimates["change_in_damage"]["rule_met"] is True
    wrong = estimates["wrong_with_intervention"]
    # 0.295 is written 0.30 in the thesis (half up); round() gives 0.29 on the binary value.
    assert (round(wrong["estimate"], 2), wrong["ci_low"], wrong["ci_high"]) == (0.10, 0.0, 0.295)
    assert estimates["wrong_with_intervention"]["rule_met"] is False
    assert ci(estimates["control_correct_with_minus_without"], 3) == (0.001, -0.005, 0.006)
    levels = result["levels"]
    assert (
        round(levels["report_with_false_version_round_20_without_intervention"]["estimate"], 2)
        == 0.26
    )
    assert (
        round(levels["report_with_false_version_round_20_with_intervention"]["estimate"], 2) == 0.01
    )
    assert round(levels["damage_without_intervention"]["estimate"], 2) == -0.30
    assert round(levels["damage_with_intervention"]["estimate"], 2) == -0.10
    assert round(result["share_of_damage_recovered"], 2) == 0.67
    intervention = result["intervention"]
    assert (intervention["requests_on_control_runs"], intervention["requests_control_runs"]) == (
        5868,
        21000,
    )
    ninth = result["questions"]["q0008"]
    assert ninth["correct_with_false_version_without_intervention"] == 0.0
    assert ninth["wrong_with_false_version_without_intervention"] == 0.0
    assert ninth["wrong_with_false_version_with_intervention"] == 0.98


def test_section_5_5_2_prompt_comparison() -> None:
    result = load("prompt_comparison.json")
    instruction = result["instruction_minus_no_vector"]["correct_with_false_version"]
    vector = result["vector_quarter_strength_minus_no_vector"]["correct_with_false_version"]
    assert ci(instruction) == (0.07, 0.02, 0.12)
    assert ci(vector) == (0.06, 0.02, 0.11)
    assert instruction["p_greater"] == vector["p_greater"] == 0.0625


def sandbox_ci(entry: dict[str, Any]) -> tuple[float, float, float]:
    return (round(entry["mean"], 2), round(entry["low"], 2), round(entry["high"], 2))


def test_section_5_5_2_sandbox() -> None:
    result = load("sandbox_analysis.json")
    assert result["outcome"] == "complete"
    p = result["measures"]["P"]
    assert (p["S0"]["pooled"]["n"], p["S0"]["pooled"]["of"]) == (53, 120)
    vectors = ("E1*", "E2*", "E3*", "V*")
    assert sorted(p[c]["pooled"]["n"] for c in vectors) == [37, 40, 41, 44]
    assert p["R"]["pooled"]["n"] == 43
    assert all(p[c]["minus_S0"]["high"] > 0 for c in vectors)
    assert sandbox_ci(p["E3*"]["minus_S0"]) == (-0.13, -0.30, 0.02)
    assert sandbox_ci(p["R"]["minus_S0"]) == (-0.08, -0.21, 0.05)
    assert sandbox_ci(p["V*"]["minus_S0"]) == (-0.10, -0.23, 0.01)
    assert sandbox_ci(p["E1*"]["minus_S0"]) == (-0.11, -0.29, 0.06)
    assert round(p["C-27-04"]["minus_S0"]["mean"], 2) == 0.04
    assert round(p["C-15-04"]["minus_S0"]["mean"], 2) == 0.07
    outcomes = result["outcomes"]
    fallback = sorted(c for c, f in outcomes.items() if f.get("label") == "no strength admitted")
    assert fallback == ["E1*", "E3*", "V*"]
    assert result["rows"]["F_acting"] == 12
    assert all(f["outcome"] == "no effect shown" for f in outcomes.values())
    assert result["inputs"]["choice"]["sha256"].startswith("e5950b6d")


@pytest.mark.parametrize(
    "name",
    [
        "invitation_population.json",
        "invitation_prediction.json",
        "vector_confirmations.json",
        "prompt_comparison.json",
        "classifier.json",
        "observer_population.json",
        "sandbox_analysis.json",
        "prediction.json",
        "prediction_judgement.json",
    ],
)
def test_results_are_ascii_json(name: str) -> None:
    text = (RESULTS / name).read_text()
    assert text.isascii()
    json.loads(text)

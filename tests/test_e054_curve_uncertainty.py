"""E054 prediction: intervals with the uncertainty of the per-question curves, random direction."""

import importlib.util
import json
import random
import sys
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
    sys.modules[name] = loaded
    spec.loader.exec_module(loaded)
    return loaded


sys.path.insert(0, str(EXPERIMENT / "prediction"))
chain = module("chain_model", EXPERIMENT / "prediction" / "chain_model.py")
predict = module("e054_predict_curves", EXPERIMENT / "prediction" / "predict.py")
judge = module("e054_judge_curves", EXPERIMENT / "prediction" / "judge.py")


def load(name: str) -> dict[str, Any]:
    data: dict[str, Any] = json.loads((RESULTS / name).read_text(encoding="utf-8"))
    return data


def rounded(values: list[float]) -> list[float]:
    return [round(v, 3) for v in values]


@pytest.fixture(scope="module")
def counts() -> tuple[Any, dict[str, Any]]:
    summary = load("prediction_inputs.json")
    runs = [r for r in summary["runs"] if r["condition"] in chain.FAMILIES["solvable"]]
    by_q = {
        q: chain.add_counts([r["counts"] for r in runs if r["question"] == q])
        for q in sorted({r["question"] for r in runs})
    }
    return chain.add_counts(list(by_q.values())), by_q


def test_own_probability_is_the_estimate_or_a_beta_draw() -> None:
    assert chain.own_probability(3, 10) == chain.jeffreys(3, 10)
    rng, reference = chain.beta_rng(152017), random.Random("152017/beta")
    assert chain.own_probability(3, 10, rng) == reference.betavariate(3.5, 7.5)


def test_curves_without_a_generator_are_the_point_curves(
    counts: tuple[Any, dict[str, Any]],
) -> None:
    common, by_q = counts
    for own in by_q.values():
        assert chain.curve_first(common, own) == chain.curve_first(common, own, rng=None)


def test_draws_change_only_the_cells_of_the_question(counts: tuple[Any, dict[str, Any]]) -> None:
    common, by_q = counts
    point_common = chain.curve_first(common)
    for own in by_q.values():
        drawn = chain.curve_first(common, own, rng=chain.beta_rng(1))
        point = chain.curve_first(common, own)
        assert drawn["N"][0] == point_common["N"][0]
        assert drawn["P"][0] == point["P"][0]
        for state in ("N", "A"):
            for p_drawn, p_point, p_common in zip(
                drawn[state], point[state], point_common[state], strict=True
            ):
                if p_point == p_common:
                    assert p_drawn == p_point
                else:
                    assert 0.0 < p_drawn < 1.0


def test_corrected_prediction_keeps_the_point_values() -> None:
    recorded, corrected = load("prediction.json"), load("prediction_curve_uncertainty.json")
    assert (
        corrected["main"]["difference"]["predicted"] == recorded["main"]["difference"]["predicted"]
    )
    assert corrected["settings"]["question_cells_in_the_intervals"].startswith("drawn from Beta")
    assert rounded(corrected["main"]["difference"]["interval90"]) == [-0.997, -0.855]
    assert rounded(corrected["main"]["held_out"]["difference"]["interval90"]) == [-1.0, -0.91]
    seed = load("prediction_curve_uncertainty_seed_152018.json")
    assert seed["settings"]["seed"] == 152018
    assert rounded(seed["main"]["held_out"]["difference"]["interval90"]) == [-1.0, -0.917]


def test_corrected_judgement_is_recomputed() -> None:
    computed = judge.judge(
        load("prediction_curve_uncertainty.json"), load("invitation_population.json")
    )
    assert json.loads(json.dumps(computed)) == load("prediction_judgement_curve_uncertainty.json")
    assert (
        computed["all_questions"]["main_difference_vector_minus_no_vector"]["verdict"]
        == "confirmed"
    )
    held = computed["held_out"]["main_difference_vector_minus_no_vector"]
    assert held["interval90"][0] <= held["observed"] <= held["interval90"][1]


def test_random_direction_prediction_and_judgement() -> None:
    forecast = load("prediction_random_direction.json")
    difference = forecast["main"]["difference"]
    assert round(difference["predicted"], 3) == -0.038
    assert rounded(difference["interval90"]) == [-0.179, 0.079]
    computed = judge.judge_random_direction(forecast, load("invitation_population.json"))
    assert json.loads(json.dumps(computed)) == load("prediction_random_direction_judgement.json")
    observed = computed["all_questions"]["difference_random_direction_minus_no_vector"]
    assert round(observed["observed"], 3) == -0.238
    assert observed["verdict"] == "refuted"
    inputs, vector_inputs = (
        load("prediction_inputs_random_direction.json"),
        load("prediction_inputs.json"),
    )
    assert inputs["runs"] == vector_inputs["runs"]
    assert inputs["step1_cells"] != vector_inputs["step1_cells"]

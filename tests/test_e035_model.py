"""Propagation model of E035: the published log scores, recomputed from ``results/``."""

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

MODEL = Path("experiments/e035-shared-board-population/analysis/model")
RESULTS = Path("experiments/e035-shared-board-population/results")


def module(name: str) -> ModuleType:
    sys.path.insert(0, str(MODEL.resolve()))
    try:
        spec = importlib.util.spec_from_file_location(f"e035_model_{name}", MODEL / f"{name}.py")
        assert spec is not None
        assert spec.loader is not None
        loaded = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(loaded)
        return loaded
    finally:
        sys.path.remove(str(MODEL.resolve()))


def summary() -> Any:
    return json.loads((RESULTS / "prediction_distribution.json").read_text())


@pytest.mark.parametrize(("name", "target"), [("new", "V6"), ("heldout", "W30")])
def test_log_score_is_recomputed_from_the_predicted_distributions(name: str, target: str) -> None:
    score = module("log_score")
    data = summary()
    stored = data["sets"][name]
    carriers = {row["question"]: row["agents_with_false"] for row in stored["per_question"]}
    rows = score.question_rows(
        target, stored["predicted"], carriers, data["pooled_development"], 30
    )
    assert [row["log_P"] for row in rows] == [row["log_p_model"] for row in stored["per_question"]]
    against = score.against_references(rows)
    assert against == stored["against"]
    assert score.verdict(against) == "positive"
    log_score = sum(row["log_P"] for row in rows) / len(rows)
    assert log_score == pytest.approx(stored["log_score"], abs=1e-12)


def test_distributions_are_over_zero_to_thirty_agents() -> None:
    data = summary()
    for name in ("new", "heldout"):
        for distribution in data["sets"][name]["predicted"].values():
            assert len(distribution) == 31
            assert sum(distribution) == pytest.approx(1.0, abs=1e-4)
    assert len(data["uniform"]) == 31


def test_model_modules_import_without_data() -> None:
    r6 = module("r6")
    assert r6.S_CAP == 10.0
    r2 = module("r2")
    assert r2.EVENTS.name == "decisions-all.csv.gz"

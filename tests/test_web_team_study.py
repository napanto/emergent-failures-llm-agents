"""E051 estimators, per-run tables and published totals of the web-research team."""

import csv
import gzip
import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest
from evaluation import web_team_study as wt

EXPERIMENT = Path("experiments/e051-web-research-team")
RESULTS = EXPERIMENT / "results"


def program(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        f"e051_{name}", EXPERIMENT / "analysis" / f"{name}.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run(question: int, system: str, replicate: int, **fields: Any) -> wt.Run:
    values: dict[str, Any] = {
        "question": question,
        "question_set": "development",
        "system": system,
        "replicate": replicate,
        "status": "ok",
        "technical_error": False,
        "grade": "INCORRECT",
        "decisive_part_returned": False,
        "total_tokens": 10,
        "error_class": "not_returned",
        "reports_read": None,
        "member_stated_reference": None,
    }
    values.update(fields)
    return wt.Run(**values)


def toy_runs() -> list[wt.Run]:
    """Two questions, two replicates: the team is right once more than the single agent."""
    return [
        run(
            1,
            "team",
            1,
            grade="CORRECT",
            error_class="",
            decisive_part_returned=True,
            total_tokens=50,
        ),
        run(1, "single_agent", 1, decisive_part_returned=True, error_class="returned_not_derived"),
        run(
            1,
            "team",
            2,
            decisive_part_returned=True,
            error_class="reported_and_lost",
            total_tokens=30,
        ),
        run(1, "single_agent", 2, total_tokens=10),
        run(2, "team", 1, grade="CORRECT", error_class="", total_tokens=40),
        run(2, "single_agent", 1, grade="CORRECT", error_class="", total_tokens=10),
        run(2, "team", 2, grade="NOT_ATTEMPTED", total_tokens=40),
        run(2, "single_agent", 2, total_tokens=10),
    ]


def test_paired_mean_is_the_mean_with_weight_one() -> None:
    values = [(0.5, 1.0), (-0.5, 1.0), (1.0, 1.0)]
    result = wt.paired_mean(values, seed=1, resamples=200)
    assert result.estimate == pytest.approx(1.0 / 3.0)
    assert result.low is not None
    assert result.high is not None
    assert result.estimate is not None
    assert -0.5 <= result.low <= result.estimate <= result.high <= 1.0
    assert result.questions == 3


def test_paired_mean_matches_the_vectorised_formula() -> None:
    values = [(float(v), 1.0) for v in (0, 1, 1, 0, 1)]
    rng = np.random.default_rng(7)
    index = rng.integers(0, 5, (100, 5))
    draws = np.array([v for v, _ in values])[index].mean(1)
    result = wt.paired_mean(values, seed=7, resamples=100)
    assert result.low == pytest.approx(float(np.percentile(draws, 2.5)))
    assert result.high == pytest.approx(float(np.percentile(draws, 97.5)))


def test_empty_and_zero_inputs_give_no_estimate() -> None:
    assert wt.paired_mean([]).estimate is None
    assert wt.ratio_of_sums([(1.0, 0.0), (2.0, 0.0)]).estimate is None
    assert wt.loop_bootstrap([], lambda qs: 0.0) == (None, None, None)
    assert wt.loop_bootstrap([1, 2], lambda qs: None, resamples=10) == (None, None, None)


def test_ratio_of_sums_drops_resamples_with_zero_denominator() -> None:
    result = wt.ratio_of_sums([(1.0, 2.0), (0.0, 0.0)], seed=3, resamples=500)
    assert result.estimate == pytest.approx(0.5)
    assert result.low == pytest.approx(0.5)
    assert result.high == pytest.approx(0.5)


def test_toy_estimates() -> None:
    runs = toy_runs()
    assert wt.check_pairs(runs) == {"questions": 2, "team_runs": 4, "single_agent_runs": 4}
    assert wt.accuracy_difference(runs, resamples=50).estimate == pytest.approx(0.25)
    assert wt.mean_accuracy(runs, "team") == pytest.approx(0.5)
    assert wt.token_ratio(runs, resamples=50).estimate == pytest.approx(160 / 40)
    decisive = wt.decisive_part(runs, resamples=50)
    returned = decisive["returned"]
    assert isinstance(returned, wt.Estimate)
    assert returned.estimate == pytest.approx(0.25)
    both = decisive["accuracy_where_returned"]
    assert isinstance(both, wt.Estimate)
    assert both.questions == 1
    assert both.estimate == pytest.approx(0.5)


def test_error_classes_of_the_toy_team_and_agent() -> None:
    team = wt.error_classes(toy_runs(), "team", resamples=50)
    assert team["wrong_runs"] == 2
    classes = team["classes"]
    assert isinstance(classes, dict)
    assert classes["reported_and_lost"]["runs"] == 1
    assert classes["not_returned"]["runs"] == 1
    single = wt.error_classes(toy_runs(), "single_agent", resamples=50)
    assert isinstance(single["classes"], dict)
    assert "reported_and_lost" not in single["classes"]


def test_a_wrong_run_without_a_class_is_refused() -> None:
    runs = [run(1, "team", 1, error_class="")]
    with pytest.raises(ValueError, match="without an error class"):
        wt.error_classes(runs, "team")


def test_unpaired_runs_are_refused() -> None:
    with pytest.raises(ValueError, match="lack a system"):
        wt.check_pairs([run(1, "team", 1)])
    with pytest.raises(ValueError, match="duplicate"):
        wt.check_pairs([run(1, "team", 1), run(1, "team", 1)])


def test_read_runs_refuses_unknown_labels(tmp_path: Path) -> None:
    path = tmp_path / "runs.csv"
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["question", "question_set", "system", "replicate", "status", "grade"])
        writer.writerow([1, "development", "committee", 1, "ok", "CORRECT"])
    with pytest.raises(ValueError, match="unknown system"):
        wt.read_runs(path)


def test_per_run_tables_have_the_published_shape() -> None:
    main = wt.read_runs(RESULTS / "runs_main.csv")
    terra = wt.read_runs(RESULTS / "runs_terra.csv")
    earlier = wt.read_runs(RESULTS / "runs_earlier.csv")
    assert wt.check_pairs(main) == {"questions": 183, "team_runs": 366, "single_agent_runs": 366}
    assert wt.check_pairs(terra) == {"questions": 73, "team_runs": 146, "single_agent_runs": 146}
    assert len(earlier) == 732 + 366
    sets = json.loads((RESULTS / "question_sets.json").read_text())
    assert {r.question for r in main} == set(sets["development"]) | set(sets["held_out"])
    assert {r.question for r in terra} == set(sets["held_out"])
    assert all(r.total_tokens is not None and r.total_tokens > 0 for r in main + terra)


def test_published_totals_of_the_wrong_runs() -> None:
    main = wt.read_runs(RESULTS / "runs_main.csv")
    team = wt.error_classes(main, "team", resamples=10)
    single = wt.error_classes(main, "single_agent", resamples=10)
    assert team["wrong_runs"] == 229
    assert single["wrong_runs"] == 235
    team_classes, single_classes = team["classes"], single["classes"]
    assert isinstance(team_classes, dict)
    assert isinstance(single_classes, dict)
    assert [team_classes[c]["runs"] for c in wt.ERROR_CLASSES] == [108, 103, 18]
    assert [single_classes[c]["runs"] for c in wt.ERROR_CLASSES[:2]] == [151, 84]
    unread = [
        r
        for r in main
        if r.system == "team" and r.error_class == "returned_not_derived" and not r.reports_read
    ]
    assert len(unread) == 91
    earlier = wt.error_classes(wt.read_runs(RESULTS / "runs_earlier.csv"), "team", resamples=10)
    assert earlier["wrong_runs"] == 469
    assert isinstance(earlier["classes"], dict)
    assert earlier["classes"]["reported_and_lost"]["runs"] == 49


def test_summary_is_reproduced_from_the_per_run_tables() -> None:
    estimates = program("estimates")
    assert estimates.render(estimates.summarise(RESULTS)) == (RESULTS / "summary.json").read_text()


def test_published_estimates_in_the_summary() -> None:
    summary = json.loads((RESULTS / "summary.json").read_text())
    main, terra = summary["main_collection"], summary["terra_collection"]

    def three(block: dict[str, Any]) -> tuple[float, float, float]:
        return (
            round(block["estimate"], 2),
            round(block["ci_low"], 2),
            round(block["ci_high"], 2),
        )

    assert three(main["accuracy"]["all"]["team_minus_single_agent"]) == (0.02, -0.04, 0.08)
    assert three(main["token_ratio"]["all"]) == (5.09, 3.99, 6.56)
    assert three(terra["accuracy"]["team_minus_single_agent"]) == (0.01, -0.05, 0.05)
    assert three(terra["token_ratio"]) == (5.9, 4.33, 8.36)
    assert three(main["decisive_part"]["all"]["returned"]) == (0.13, 0.07, 0.19)
    assert three(main["decisive_part"]["all"]["accuracy_where_returned"]) == (-0.07, -0.16, 0.02)
    assert main["decisive_part"]["all"]["accuracy_where_returned"]["questions"] == 101
    held_out = main["decisive_part"]["held_out"]["accuracy_where_returned"]
    assert three(held_out) == (-0.2, -0.32, -0.08)
    assert three(main["accuracy"]["held_out"]["team_minus_single_agent"]) == (-0.04, -0.14, 0.06)


def test_figure_data_is_reproduced_byte_for_byte() -> None:
    figures = program("figure_data")
    summary = json.loads((RESULTS / "summary.json").read_text())
    files = figures.decomposition(summary)
    assert sorted(files) == [
        "res-decomposition-differences.csv",
        "res-decomposition-tokens.csv",
    ]
    for name, text in files.items():
        assert (Path("figures/data") / name).read_bytes() == text.encode("utf-8"), name


def test_extraction_rules_on_toy_records(tmp_path: Path) -> None:
    extract = program("extract_runs")
    labels = [
        {"index": 7, "doc": "D01", "label": {"supports": "full", "key_parts": [2, "3"]}},
        {"index": 7, "doc": "D02", "label": {"supports": "none", "key_parts": [1]}},
    ]
    assert extract.key_parts(labels) == {7: {("D01", 2), ("D01", 3)}}
    record = {
        "status": "ok",
        "calls": [{"usage": {"total_token_count": 5}}, {"usage": None}, {}],
        "tools": [{"parts": [{"doc": "D01", "part": 3}]}, {"parts": None}],
    }
    assert extract.total_tokens(record) == 5
    assert extract.returned_parts(record) == {("D01", 3)}
    assert extract.error_class("team", True, True, True) == ""
    assert extract.error_class("team", False, False, True) == "not_returned"
    assert extract.error_class("team", False, True, True) == "reported_and_lost"
    assert extract.error_class("team", False, True, None) == "returned_not_derived"
    assert extract.error_class("single_agent", False, True, None) == "returned_not_derived"

    for system, parts in (("team", [{"doc": "D01", "part": 2}]), ("single_agent", [])):
        folder = tmp_path / system
        folder.mkdir()
        body = {
            "status": "ok",
            "calls": [{"usage": {"total_token_count": 9}}],
            "tools": [{"parts": parts}],
        }
        with gzip.open(folder / "q007-r1.json.gz", "wt") as handle:
            json.dump(body, handle)
    (tmp_path / "labels.jsonl").write_text("\n".join(json.dumps(x) for x in labels) + "\n")
    grades = [
        {"system": "team", "question": 7, "replicate": 1, "grade": "INCORRECT"},
        {"system": "single_agent", "question": 7, "replicate": 1, "grade": "CORRECT"},
    ]
    (tmp_path / "grades.jsonl").write_text("\n".join(json.dumps(x) for x in grades) + "\n")
    readings = {"question": 7, "replicate": 1, "member_stated_reference": True}
    (tmp_path / "readings.jsonl").write_text(json.dumps(readings) + "\n")
    sets = {"development": [7], "held_out": []}
    (tmp_path / "sets.json").write_text(json.dumps(sets))
    out = tmp_path / "runs.csv"
    extract.main(
        [
            "--team-dir", str(tmp_path / "team"),
            "--single-agent-dir", str(tmp_path / "single_agent"),
            "--replicates", "1",
            "--grades", str(tmp_path / "grades.jsonl"),
            "--page-labels", str(tmp_path / "labels.jsonl"),
            "--readings", str(tmp_path / "readings.jsonl"),
            "--question-sets", str(tmp_path / "sets.json"),
            "--questions", "development",
            "--out", str(out),
        ]
    )  # fmt: skip
    runs = wt.read_runs(out)
    assert [(r.system, r.error_class, r.total_tokens) for r in runs] == [
        ("team", "reported_and_lost", 9),
        ("single_agent", "", 9),
    ]

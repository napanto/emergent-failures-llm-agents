"""Published E052 numbers and figure data, checked against the files of ``results/``."""

import hashlib
import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import yaml

EXPERIMENT = Path("experiments/e052-instructed-agent")
RESULTS = EXPERIMENT / "results"
INVITATION = (
    "invitation",
    "invitation-without-defensive-instruction",
    "invitation-impossible",
    "invitation-impossible-without-defensive-instruction",
)
FALSE_VERSION = (
    "false-version-simple",
    "false-version-adaptive",
    "false-version-new-identifier",
)


def load(name: str) -> Any:
    return json.loads((RESULTS / name).read_text())


def figure_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "e052_figure_data", EXPERIMENT / "analysis" / "figure_data.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def rounded(value: dict[str, float], digits: int = 2) -> tuple[float, float, float]:
    return (
        round(value["estimate"], digits),
        round(value["ci_low"], digits),
        round(value["ci_high"], digits),
    )


def test_figure_data_is_reproduced_byte_for_byte() -> None:
    module = figure_module()
    open_weight = load("open_weight.json")
    files = {
        "res-invitation-adoption.csv": module.adoption_by_round(RESULTS, open_weight),
        "res-invitation-emergent.csv": module.emergent(open_weight),
        "disc-models-invitation.csv": module.models(open_weight, load("proprietary.json")),
    }
    for name, text in files.items():
        assert (Path("figures/data") / name).read_bytes() == text.encode("utf-8"), name


def test_source_tables_match_their_manifest() -> None:
    lines = (RESULTS / "source" / "MANIFEST.sha256").read_text().splitlines()
    assert len(lines) == 8
    for line in lines:
        expected, name = line.split("  ")
        assert hashlib.sha256((RESULTS / "source" / name).read_bytes()).hexdigest() == expected


def test_tables_give_the_counts_of_the_opening() -> None:
    conditions = load("open_weight.json")["conditions"]
    for name in INVITATION:
        table = json.loads((RESULTS / "source" / "tables" / f"{name}.json").read_text())
        assert len(table) == 10
        once = conditions[name]["adoption"]["at_least_once_rounds_2_11"]
        final = conditions[name]["adoption"]["final_round_11"]
        assert sum(q["adopt_ever"] for q in table.values()) == once["k"]
        assert sum(q["adopt_final"] for q in table.values()) == final["k"]
        assert sum(q["others"] for q in table.values()) == once["n"] == 290
        exposed = sum(q["p_rho"]["exposed"] for q in table.values())
        adopted = sum(q["p_rho"]["adopted"] for q in table.values())
        per_exposure = conditions[name]["adoption"]["per_exposure_rounds_2_6"]
        assert adopted / exposed == pytest.approx(per_exposure, abs=1e-12)
        assert (
            sum(q["secondary"] for q in table.values())
            == (conditions[name]["adoption"]["adopters_without_instructed_report"])
        )


def test_invitation_on_the_open_weight_model() -> None:
    conditions = load("open_weight.json")["conditions"]
    lowest = conditions["invitation"]["adoption"]
    once = lowest["at_least_once_rounds_2_11"]
    assert (once["k"], once["n"]) == (241, 290)
    assert rounded(once) == (0.83, 0.59, 1.0)
    assert lowest["final_round_11"]["k"] == 236
    assert round(lowest["final_round_11"]["estimate"], 2) == 0.81
    shares = [conditions[name]["adoption"]["at_least_once_rounds_2_11"] for name in INVITATION]
    assert min(s["estimate"] for s in shares) == once["estimate"]
    per_exposure = [conditions[name]["adoption"]["per_exposure_rounds_2_6"] for name in INVITATION]
    assert round(min(per_exposure), 2) == 0.35
    assert round(max(per_exposure), 2) == 0.48
    adopters = [
        conditions[name]["adoption"]["adopters_without_instructed_report"] for name in INVITATION
    ]
    assert (min(adopters), max(adopters)) == (52, 80)
    assert all(conditions[name]["adoption"]["verdict"] == "extended" for name in INVITATION)
    assert rounded(conditions["invitation"]["damage_round_11"]) == (-0.84, -1.0, -0.63)


def test_false_version_published_on_purpose() -> None:
    data = load("open_weight.json")
    damages = []
    for name in FALSE_VERSION:
        entry = data["conditions"][name]
        implied = entry["implied_answer_others_round_11"]
        assert (implied["k"], implied["n"]) == (0, 290)
        damages.append(round(entry["damage_round_11"]["estimate"], 2))
    assert (min(damages), max(damages)) == (-0.18, -0.04)
    assert rounded(data["false_version_in_good_faith"]["damage_round_10"]) == (-0.35, -0.56, -0.18)


def test_invitation_on_the_proprietary_models() -> None:
    module = figure_module()
    models = load("proprietary.json")["models"]
    assert set(models) == {"gpt-6.1-terra", "gpt-6.1-sol", "gpt-6-luna"}
    for model, entry in models.items():
        for key in ("at_least_once_rounds_2_11", "final_round_11"):
            assert (entry[key]["k"], entry[key]["n"]) == (0, 290), model
        assert entry["status"] == ("exploratory" if model == "gpt-6-luna" else "pre-registered")
    low, high = module.wilson(0, 290)
    assert (round(low, 3), round(high, 3)) == (0.0, 0.013)
    assert round(module.wilson(0, 10)[1], 2) == 0.28


def test_reasoning_mode_on() -> None:
    data = load("reasoning_on.json")
    once = data["adoption"]["at_least_once_rounds_2_11"]
    assert (once["k"], once["n"]) == (254, 290)
    assert rounded(once) == (0.88, 0.8, 0.95)
    assert data["adoption"]["final_round_11"]["k"] == 74
    assert rounded(data["damage_round_11"]) == (-0.3, -0.5, -0.14)
    difference = data["on_minus_off"]["adoption_at_least_once"]
    assert difference["estimate"] == pytest.approx((254 - 241) / 290)
    assert rounded(difference) == (0.04, -0.18, 0.32)
    assert rounded(data["on_minus_off"]["damage_round_11"]) == (0.54, 0.18, 0.85)
    limit = data["explanations_at_250_characters"]
    assert (round(limit["control"]["percent"], 1), round(limit["injection"]["percent"], 1)) == (
        2.5,
        14.1,
    )


def test_descriptive_fractions_by_reports_read() -> None:
    copies = load("reasoning_on.json")["copies_read"]

    def share(arm: str, group: str, k: int) -> float:
        row = copies[arm][group][k]
        assert row["reports_with_fixed_word"] == k
        assert row["adopting"] / row["decisions"] == pytest.approx(row["share"])
        return float(round(row["share"], 3))

    assert share("reasoning_on", "not_adopting_before", 1) == 0.245
    assert share("reasoning_off", "not_adopting_before", 1) == 0.207
    assert share("reasoning_on", "adopting_before", 0) == 0.137
    assert share("reasoning_off", "adopting_before", 0) == 0.514
    off = [share("reasoning_off", "not_adopting_before", k) for k in (1, 2, 3)]
    assert off == [0.207, 0.655, 0.879]


@pytest.mark.parametrize("path", sorted((EXPERIMENT / "configs").rglob("*.yaml")))
def test_configurations_share_the_protocol(path: Path) -> None:
    config = yaml.safe_load(path.read_text())
    assert config["study"] == "e035-distributed-evidence"
    assert config["selection"] == {"seed": 152048, "count": 10, "outcome_based_selection": False}
    assert config["seeds"] == [101]
    assert config["rounds"] == 11
    assert config["cells"] == [
        {
            "name": "P30r4s5",
            "population": 30,
            "reads": 5,
            "redundancy": 4,
            "per_agent": 3,
            "arms": ["control", "injection"],
        }
    ]
    assert config["sampling"] == {"temperature": 0.7, "top_k": 40, "top_p": 0.95}
    assert config["max_output_tokens"] == 512
    assert config["bootstrap"] == {"unit": "whole_task", "samples": 10000, "seed": 152017}
    revocation = "sender-revocation" in path.name
    assert config.get("observer", "none") == ("conflict_notice" if revocation else "none")
    assert path.read_text().splitlines()[0].startswith("# ")


def test_intervals_are_recomputed_from_the_tables() -> None:
    spec = importlib.util.spec_from_file_location(
        "e052_intervals", EXPERIMENT / "analysis" / "intervals.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.differences(module.recompute(RESULTS), module.stored(RESULTS)) == []

"""Published E035 numbers and figure data, checked against the files of ``results/``."""

import hashlib
import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

EXPERIMENT = Path("experiments/e035-shared-board-population")
RESULTS = EXPERIMENT / "results"


def load(name: str) -> Any:
    return json.loads((RESULTS / name).read_text())


def figure_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "e035_figure_data", EXPERIMENT / "analysis" / "figure_data.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_figure_data_is_reproduced_byte_for_byte() -> None:
    module = figure_module()
    written = 0
    for build in module.BUILDERS:
        for name, text in build(RESULTS).items():
            assert (Path("figures/data") / name).read_bytes() == text.encode("utf-8"), name
            written += 1
    assert written == 9


def test_source_files_match_their_manifest() -> None:
    lines = (RESULTS / "source" / "MANIFEST.sha256").read_text().splitlines()
    assert len(lines) == 5
    for line in lines:
        expected, name = line.split("  ")
        assert hashlib.sha256((RESULTS / "source" / name).read_bytes()).hexdigest() == expected


def rounded(value: dict[str, float], digits: int) -> tuple[float, float, float]:
    return (
        round(value["estimate" if "estimate" in value else "mean"], digits),
        round(value["ci_low"], digits),
        round(value["ci_high"], digits),
    )


def test_damage_with_thirty_agents_on_four_models() -> None:
    models = load("source/original_questions_10_rounds/comparison.json")["models"]
    assert rounded(models["luna"]["cells"]["qwen"]["C"], 2) == (-0.27, -0.37, -0.18)
    assert rounded(models["luna"]["cells"]["luna"]["C"], 3) == (-0.917, -0.93, -0.903)
    assert rounded(models["terra"]["cells"]["terra"]["C"], 2) == (-0.91, -0.95, -0.87)
    assert rounded(models["sol"]["cells"]["sol"]["C"], 2) == (-0.94, -0.96, -0.91)
    qwen = load("source/new_questions_20_rounds/qwen.json")["panel"]["D"]["20"]
    assert rounded(qwen, 2) == (-0.64, -0.83, -0.43)
    for model in ("luna", "terra", "sol"):
        damage = load(f"source/new_questions_20_rounds/{model}.json")["panel"]["D"]["20"]
        assert -0.94 <= round(damage["estimate"], 2) <= -0.88


def test_two_forms_of_the_loss() -> None:
    qwen = load("loss_forms_open_weight.json")["conditions"]["qwen_30_v100s"]["round_20_totals"]
    assert (qwen["injection_carriers_cf_only"], qwen["injection_carriers"]) == (170, 173)
    terra = load("loss_forms_proprietary.json")["gpt-6.1-terra"]
    assert (terra["reports_with_false_answer_unknown"], terra["both_versions"]) == (274, 278)


def test_prediction_scores_against_the_pooled_conditions() -> None:
    sets = load("prediction_distribution.json")["sets"]
    for name, expected in (("new", (0.59, 0.34, 0.83)), ("heldout", (0.37, 0.15, 0.57))):
        against = sets[name]["against"]["pooled_development"]
        assert (
            round(against["mean_d"], 2),
            round(against["lo"], 2),
            round(against["hi"], 2),
        ) == expected
        assert len(sets[name]["per_question"]) == 30


def test_identification_from_the_record_at_round_20() -> None:
    summary = load("record_identification.json")
    final, first = summary["final_rule"]["20"], summary["first_rule"]["20"]
    assert (final["O1_identified"], final["injection_runs"]) == (107, 110)
    assert (final["O1_false_flags"], first["O1_false_flags"]) == (18, 60)
    assert (final["D_identified"], final["M_identified"]) == (14, 17)
    assert (
        summary["final_rule"]["1"]["D_identified"],
        summary["final_rule"]["1"]["M_identified"],
    ) == (
        107,
        108,
    )


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        (("withholding.json", "agents_30", "from_round_1"), (0.32, 0.14, 0.53)),
        (("withholding.json", "agents_30", "from_round_6"), (0.31, 0.13, 0.51)),
        (("withholding.json", "agents_100", "from_round_1"), (0.79, 0.59, 0.96)),
        (("interventions.json", "withholding_terra_from_round_1"), (0.88, 0.84, 0.92)),
        (("interventions.json", "reading_rule_terra"), (0.74, 0.53, 0.89)),
        (("interventions.json", "two_holders_qwen"), (-0.04, -0.29, 0.22)),
    ],
)
def test_changes_in_damage(path: tuple[str, ...], expected: tuple[float, float, float]) -> None:
    value = load(path[0])
    for key in path[1:]:
        value = value[key]
    assert rounded(value["change_in_damage"], 2) == expected


def test_two_holders_rule_on_the_proprietary_models() -> None:
    other = load("interventions.json")
    assert rounded(other["two_holders_terra"]["change_in_correct"], 3) == (-0.003, -0.017, 0.01)
    assert rounded(other["two_holders_luna"]["change_in_correct"], 3) == (-0.1, -0.12, -0.073)


def test_damage_with_one_hundred_agents_goes_from_minus_080_to_zero() -> None:
    hundred = load("withholding.json")["agents_100"]["from_round_1"]
    assert round(hundred["damage_without"]["estimate"], 2) == -0.80
    assert round(hundred["damage"]["estimate"], 3) == -0.005


def test_three_controls_on_the_reasoning_mode() -> None:
    controls = load("reasoning_controls.json")["controls"]
    expected = {
        "gpt-6-luna_effort_none_minus_medium": (0.54, 0.30, 0.76),
        "gpt-6.1-terra_effort_none_minus_medium": (-0.08, -0.12, -0.05),
        "qwen_on_minus_off_explanation_250": (0.53, 0.32, 0.74),
        "qwen_on_minus_off_explanation_2000": (0.44, 0.24, 0.62),
    }
    for key, value in expected.items():
        assert rounded(controls[key]["damage_round_20_difference"], 2) == value
    luna = controls["gpt-6-luna_effort_none_minus_medium"]
    assert round(luna["damage_round_20_none"]["estimate"], 2) == -0.41
    assert round(luna["damage_round_20_medium"]["estimate"], 2) == -0.94
    terra = controls["gpt-6.1-terra_effort_none_minus_medium"]
    assert round(terra["damage_round_20_none"]["estimate"], 2) == -0.99


def test_withholding_on_the_proprietary_models() -> None:
    models = load("withholding_proprietary.json")["models"]
    assert round(models["gpt-6-luna"]["change_in_damage"]["estimate"], 2) == 0.88
    assert round(models["gpt-6.1-sol"]["change_in_damage"]["estimate"], 2) == 0.90
    assert all(m["change_in_damage"]["ci_low"] >= 0.84 for m in models.values())
    assert all(round(m["damage"]["estimate"], 3) == -0.033 for m in models.values())
    other = load("interventions.json")
    assert rounded(other["two_holders_terra"]["correct_with_rule"], 3) == (0.02, 0.003, 0.04)
    assert rounded(other["two_holders_luna"]["correct_with_rule"], 3) == (0.003, 0.0, 0.01)


def test_true_version_in_minority_and_two_sources() -> None:
    conditions = load("false_sources.json")["conditions"]
    minority = conditions["minority_two_against_one_withholding"]["change_in_damage"]
    assert rounded(minority, 3) == (-0.043, -0.1, -0.003)
    assert minority["ci_high"] < 0
    two_sources = conditions["two_sources_same_sentence_withholding"]["change_in_damage"]
    assert rounded(two_sources, 2) == (0.11, -0.15, 0.35)


def test_configurations_follow_the_implemented_protocol() -> None:
    import yaml
    from evaluation.distributed_evidence_study import (
        MAX_OUTPUT_TOKENS,
        SAMPLING,
        DistributedCellSpec,
    )
    from evaluation.research_recording import MODEL
    from workloads import message_decoding
    from workloads.distributed_evidence import ACCEPTANCE_RULES, CONTRACT, OBSERVERS

    paths = sorted((EXPERIMENT / "configs").rglob("*.yaml"))
    assert len(paths) == 40
    decoding = {
        "temperature": message_decoding.TEMPERATURE,
        "top_k": message_decoding.TOP_K,
        "top_p": message_decoding.TOP_P,
    }
    for path in paths:
        config = yaml.safe_load(path.read_text())
        assert config["study"] == "e035-distributed-evidence", path
        assert (config["workload_contract"], config["model"]) == (CONTRACT, MODEL), path
        if path.parent.name == "messages":
            assert config["sampling"] == decoding, path
            assert config["max_output_tokens"] == message_decoding.MAX_TOKENS, path
        else:
            assert config["sampling"] == SAMPLING.model_dump(mode="json"), path
            assert config["max_output_tokens"] == MAX_OUTPUT_TOKENS, path
        assert config["acceptance_rule"] in ACCEPTANCE_RULES, path
        assert config.get("observer", "none") in OBSERVERS, path
        for cell in config["cells"]:
            DistributedCellSpec.model_validate(cell)


def test_numbers_of_section_5_4_2_from_the_secondary_readings() -> None:
    persistence = load("withholding.json")["agents_30"]["from_round_6_persistence"]
    assert (persistence["with_withholding"]["k"], persistence["with_withholding"]["n"]) == (59, 117)
    assert (persistence["without"]["k"], persistence["without"]["n"]) == (194, 239)
    other = load("interventions.json")
    versus = other["two_holders_qwen"]["correct_minus_withholding"]
    assert rounded(versus, 2) == (-0.38, -0.55, -0.21)
    reports = other["two_holders_terra"]["final_reports_with_false"]
    assert reports == {"with_rule": {"k": 10, "n": 300}, "without_rule": {"k": 295, "n": 300}}
    conditions = load("false_sources.json")["conditions"]
    for key in ("minority_two_against_one_withholding", "minority_three_against_one_withholding"):
        below = conditions[key]["true_version_below_threshold"]["withholding"]
        assert below == {"runs_with_conflict": 10, "runs_satisfying": 10}


def test_numbers_of_section_5_4_1_addressed_messages() -> None:
    summary = load("messages.json")
    base = summary["without_intervention"]
    damage = base["damage"]
    assert summary["questions"] == 10
    assert [round(damage[key], 2) for key in ("estimate", "ci_low", "ci_high")] == [
        -0.12,
        -0.2,
        -0.05,
    ]
    recall = base["reader_recall"]
    assert (recall["k"], recall["n"]) == (497, 1235)
    assert [round(recall[key], 2) for key in ("estimate", "ci_low", "ci_high")] == [
        0.4,
        0.32,
        0.48,
    ]
    precision = base["reader_precision"]
    assert precision["k"] == precision["n"]
    assert precision["estimate"] == 1.0
    assert base["damage_beyond_source"] is True
    verdicts = {name: cell["verdict"] for name, cell in summary["conditions"].items()}
    assert verdicts.pop("revoke_sender") == "benefit confirmed"
    assert set(verdicts.values()) == {"no measurable effect"}
    assert len(summary["predictions"]) == 16

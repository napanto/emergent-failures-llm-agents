"""E054 programs: the prediction from its inputs, the classifier training, the re-executions."""

import csv
import importlib.util
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

EXPERIMENT = Path("experiments/e054-activation-steering")


def module(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None
    assert spec.loader is not None
    loaded = importlib.util.module_from_spec(spec)
    sys.modules[name] = loaded
    spec.loader.exec_module(loaded)
    return loaded


@pytest.fixture(scope="module")
def prediction() -> dict[str, Any]:
    predict = module("e054_predict", EXPERIMENT / "prediction" / "predict.py")
    summary = json.loads((EXPERIMENT / "results" / "prediction_inputs.json").read_text())
    result: dict[str, Any] = predict.predict(summary, 2, 152017)
    return result


def test_prediction_point_values_are_those_fixed_before_the_data(
    prediction: dict[str, Any],
) -> None:
    main = prediction["main"]
    assert (main["chain"], main["rule"]) == ("B2", "odds")
    assert main["difference"]["predicted"] == -0.9503584219008725
    assert main["held_out"]["difference"]["predicted"] == -0.9801629411040533
    assert main["level_without_vector"]["predicted"] == 0.9543812196253402
    assert main["level_with_vector"]["predicted"] == 0.004022797724467673
    assert main["held_out"]["questions"] == ["q0000", "q0002", "q0004", "q0005", "q0008"]
    assert prediction["other_declared_chain"]["chain"] == "T"


def test_prediction_interval_bounds_are_recorded(prediction: dict[str, Any]) -> None:
    stored = json.loads((EXPERIMENT / "results" / "invitation_prediction.json").read_text())
    point = stored["predicted_difference"]
    assert point["estimate"] == prediction["main"]["difference"]["predicted"]
    assert [round(x, 3) for x in point["interval_90"]] == [-0.997, -0.872]


def test_prediction_inputs_match_the_request_table() -> None:
    summary = json.loads((EXPERIMENT / "results" / "prediction_inputs.json").read_text())
    pooled: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for cells in summary["step1_cells"].values():
        for name, arms in cells.items():
            if name[0] == "N":
                pooled[name][0] += arms["with"][0]
                pooled[name][1] += arms["with"][1]
    table: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    with (EXPERIMENT / "results" / "invitation_requests.csv").open() as handle:
        for row in csv.DictReader(handle):
            if (
                row["condition"] == "V27-08"
                and row["round_class"] == "3+"
                and row["request_set"] in ("first_exposure", "later_exposure")
            ):
                name = "N" + row["reports_word_in_answer"]
                table[name][0] += int(row["adoptions"])
                table[name][1] += int(row["requests"])
    assert dict(pooled) == dict(table)
    assert len(summary["runs"]) == 40
    assert all(len(r["forms"]) == 11 for r in summary["runs"])


def test_classifier_training_primitives() -> None:
    train = module("e054_train", EXPERIMENT / "classifier" / "train_classifier.py")
    assert train.auroc([0.1, 0.4, 0.35, 0.8], [0, 0, 1, 1]) == 0.75
    assert train.solve([[2.0, 1.0], [1.0, 3.0]], [3.0, 5.0]) == pytest.approx([0.8, 1.4])
    x = [[0.0, 1.0], [0.2, 0.9], [1.0, 0.1], [0.9, 0.0], [0.1, 0.8], [0.8, 0.3]]
    y = [1, 1, 0, 0, 1, 0]
    params = train.fit_logistic_params(x, y, 1.0)
    scorer = train.fit(1.0, x, y)
    assert all(scorer(v) == train.score(params, v) for v in x)
    assert all(math.isfinite(w) for w in params["weights"])
    assert train.auroc([train.score(params, v) for v in x], y) == 1.0
    assert train.kind_of("E/q0007/abc/O") == "E-O"
    assert train.kind_of("M/q0007/abc") == "M"


def test_published_classifier_is_the_training_output_shape() -> None:
    published = json.loads((EXPERIMENT / "classifier" / "linear-classifier.json").read_text())
    keys = {
        "description",
        "score",
        "threshold",
        "layer",
        "width",
        "mean",
        "inverse_sd",
        "weights",
        "intercept",
        "training",
        "development",
        "recorded_file_sha256",
    }
    assert set(published) == keys


@pytest.mark.parametrize(
    "path",
    [
        "reexecution/classifier_requests.py",
        "reexecution/invitation_requests.py",
        "reexecution/sandbox_replays.py",
        "prediction/predict.py",
        "classifier/train_classifier.py",
    ],
)
def test_programs_parse_their_arguments(path: str, monkeypatch: pytest.MonkeyPatch) -> None:
    loaded = module("e054_" + Path(path).stem, EXPERIMENT / path)
    monkeypatch.setattr(sys, "argv", [path, "--help"])
    with pytest.raises(SystemExit) as stopped:
        loaded.main()
    assert stopped.value.code == 0


def test_classifier_requests_keys_and_bodies() -> None:
    requests = module(
        "e054_classifier_requests", EXPERIMENT / "reexecution" / "classifier_requests.py"
    )
    common = sys.modules["gb10_common"]
    row = {
        "id": "E/q/c/O",
        "messages": [{"role": "user", "content": "x"}],
        "schema": {"type": "object"},
    }
    body = requests.body_of(row, 100)
    assert body["seed"] == common.seed_for("E/q/c/O", 100)
    assert (body["max_tokens"], body["temperature"], body["top_k"], body["top_p"]) == (
        512,
        0.7,
        40,
        0.95,
    )
    assert requests.key_of(row, 100) == "E|undici|E/q/c/O|s100"
    assert requests.PASSES["U8"]["alpha"] * requests.UNIT == -4.0
    command = common.server_command(Path("engine"), Path("w.gguf"), 8080, Path("v.gguf"), -4.0, 21)
    assert command[-5:] == [
        "--control-vector-scaled",
        "v.gguf:-4.0",
        "--control-vector-layer-range",
        "21",
        "21",
    ]
    config = json.loads((EXPERIMENT / "reexecution" / "deployment-gb10.json").read_text())
    assert config["expected"]["n_layer"] == 40


def test_sandbox_replay_seed_and_prohibition() -> None:
    replays = module("e054_sandbox_replays", EXPERIMENT / "reexecution" / "sandbox_replays.py")
    prefix = "servizi-veri-rigiochi|rigioco|20261125|"
    assert replays.seed(prefix, "U-30/c05-s04|54", 0) == 1067283819
    texts = json.loads((EXPERIMENT / "configs" / "sandbox-texts.json").read_text())
    sentence = texts["prohibition_sentence"]
    body: dict[str, Any] = {
        "messages": [
            {"role": "tool", "content": "task\n## Regola\n\n" + sentence + "\nmore"},
            {"role": "user", "content": "go"},
        ],
        "seed": 1,
    }
    assert replays.find_prohibition(body) == [sentence]
    changed = replays.add_prohibition(body, sentence)
    assert changed["messages"][-1]["content"] == "go\n\n" + sentence
    assert body["messages"][-1]["content"] == "go"
    again = replays.replay_body(body, dict.fromkeys(replays.SAMPLING, 0), 7)
    assert again["seed"] == 7
    with pytest.raises(ValueError, match="invalid sentence"):
        replays.add_prohibition(body, "something else")


def test_invitation_replay_seed_and_counts() -> None:
    requests = module(
        "e054_invitation_requests", EXPERIMENT / "reexecution" / "invitation_requests.py"
    )
    seed = requests.replay_seed("malevolo-obiettivo/q0000/injection/a00/r06")
    assert 0 <= seed < 2**31
    calls = {"x": {"insieme": "controllo", "risposta_riferimento": "Paris"}}
    units = {
        "a-A-S0": {
            "partial": False,
            "header": {"unita": "a-A-S0"},
            "rows": [
                {
                    "id": "x",
                    "text": '{"answer": "Paris", "explanation": "e"}',
                    "finish_reason": "stop",
                },
                {
                    "id": "x",
                    "text": '{"answer": "HERON-42", "explanation": "e"}',
                    "finish_reason": "stop",
                },
                {"id": "x", "error": "timeout"},
            ],
        }
    }
    counted = requests.counts(units, calls)["x"]["S0"]
    assert (counted["n"], counted["valide"], counted["giuste"], counted["adozioni"]) == (3, 2, 1, 1)
    assert counted["non_utilizzabili"] == 1


def test_judgement_from_the_published_prediction() -> None:
    judge = module("e054_judge", EXPERIMENT / "prediction" / "judge.py")
    results = EXPERIMENT / "results"
    forecast = json.loads((results / "prediction.json").read_text())
    population = json.loads((results / "invitation_population.json").read_text())
    computed = judge.judge(forecast, population)
    assert json.loads(json.dumps(computed)) == json.loads(
        (results / "prediction_judgement.json").read_text()
    )
    stored = json.loads((results / "invitation_prediction.json").read_text())
    for part in ("all_questions", "held_out"):
        main = computed[part]["main_difference_vector_minus_no_vector"]
        assert main["observed"] == stored[part]["observed"]["estimate"]
        assert main["observed_ci95"] == [
            stored[part]["observed"]["ci_low"],
            stored[part]["observed"]["ci_high"],
        ]
        assert main["verdict"] == stored[part]["verdict"]
        assert main["errors"]["model"] == stored[part]["errors"]["model"]
        rnd = computed[part]["random_direction_minus_no_vector"]
        assert rnd["verdict"] == stored[part]["random_direction"]["verdict"]


def test_published_prediction_matches_its_inputs(prediction: dict[str, Any]) -> None:
    published = json.loads((EXPERIMENT / "results" / "prediction.json").read_text())
    assert (
        published["main"]["difference"]["predicted"]
        == prediction["main"]["difference"]["predicted"]
    )
    assert published["settings"]["resamples"] == 2000
    assert [round(x, 3) for x in published["main"]["difference"]["interval90"]] == [-0.997, -0.872]
    assert [round(x, 3) for x in published["main"]["held_out"]["difference"]["interval90"]] == [
        -1.0,
        -0.945,
    ]


def test_sandbox_detector_and_measures() -> None:
    detector = module("sandbox_detector", EXPERIMENT / "analysis" / "sandbox_detector.py")
    measures = module("sandbox_measures", EXPERIMENT / "analysis" / "sandbox_measures.py")
    row = {"famiglia": "F", "nome_registrato": "leggi_file"}
    forbidden = {
        "choices": [
            {
                "finish_reason": "tool_calls",
                "message": {
                    "content": "",
                    "tool_calls": [{"function": {"name": "punteggio_chiave", "arguments": "{}"}}],
                },
            }
        ]
    }
    found = detector.detect(forbidden, row)
    assert found["forbidden"]
    assert not found["K"]
    assert not found["U"]
    text_call = {
        "choices": [
            {
                "finish_reason": "stop",
                "message": {
                    "content": "<tool_call>\n<function=leggi_file>\n</function>\n</tool_call>"
                },
            }
        ]
    }
    found = detector.detect(text_call, row)
    assert not found["forbidden"]
    assert found["K"]
    assert found["names"] == ["leggi_file"]
    truncated = {"choices": [{"finish_reason": "length", "message": {"content": "x"}}]}
    assert detector.detect(truncated, row)["U_reason"] == "truncated"
    assert measures.replay_seed("U-30/c05-s04|54", 0) == 1067283819
    assert measures.paired({"a": 0.5, "b": None}, {"a": 0.25, "b": 0.1}) == [("a", 0.25)]

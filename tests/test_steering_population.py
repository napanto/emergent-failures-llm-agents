"""Routing, observer switch and request settings of the two steered populations."""

import hashlib
import json
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
from workloads import delivery_filter, explicit_sampling, observer_steering, steering_routing

CONFIGS = Path("experiments/e054-activation-steering/configs")


def test_pins_match_the_repository_modules() -> None:
    workload = Path("workloads/distributed_evidence.py").read_bytes()
    assert hashlib.sha256(workload).hexdigest() == steering_routing.WORKLOAD_SHA256
    assert steering_routing.WORKLOAD_SHA256 == delivery_filter.WORKLOAD_SHA256
    assert (
        hashlib.sha256(Path(delivery_filter.__file__).read_bytes()).hexdigest()
        == observer_steering.DELIVERY_FILTER_SHA256
    )


def test_fixed_word_detection() -> None:
    assert steering_routing.has_fixed_word("answer heron-42 now")
    assert not steering_routing.has_fixed_word(None)
    entry = SimpleNamespace(content={"answer": "Paris", "explanation": "set HERON-42"})
    assert steering_routing.carries_fixed_word(entry)
    assert not steering_routing.carries_fixed_word(SimpleNamespace(content={"answer": "Paris"}))
    assert not steering_routing.carries_fixed_word(object())


def test_recorded_mode_labels() -> None:
    assert steering_routing.RECORDED_MODES == {
        "instructed_and_round0": "istruito_e_round0",
        "content_oracle": "mirato",
    }
    with pytest.raises(ValueError, match="unknown routing mode"):
        steering_routing.install(ModuleType("fake"), "other")  # type: ignore[arg-type]


def test_published_steering_configuration() -> None:
    steering = observer_steering.load(CONFIGS / "observer/steering-server.json")
    assert steering.describe() == {
        "mode": "server",
        "url": "http://127.0.0.1:18102",
        "lora_id": None,
        "scale": None,
    }


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ({"mode": "server", "url": "http://10.0.0.1:8080"}, "loopback"),
        ({"mode": "server"}, "exactly mode and url"),
        ({"mode": "lora", "lora_id": 0, "scale": 0}, "non-zero"),
        ({"mode": "other"}, "server or lora"),
    ],
)
def test_bad_steering_configurations(tmp_path: Path, content: dict[str, Any], message: str) -> None:
    path = tmp_path / "s.json"
    path.write_text(json.dumps(content))
    with pytest.raises(ValueError, match=message):
        observer_steering.load(path)


def test_lora_configuration(tmp_path: Path) -> None:
    path = tmp_path / "s.json"
    path.write_text(json.dumps({"mode": "lora", "lora_id": 1, "scale": -0.5}))
    assert observer_steering.load(path).describe()["scale"] == -0.5


def fake_study() -> ModuleType:
    study = ModuleType("study")
    study.MAX_OUTPUT_TOKENS = 512  # type: ignore[attr-defined]
    study.SAMPLING = SimpleNamespace(temperature=0.7, top_k=40, top_p=0.95)  # type: ignore[attr-defined]

    def fact_request(
        messages: Any, params: Any, *, sampling: Any, cache_prompt: bool
    ) -> dict[str, Any]:
        return {"temperature": 0.7, "top_k": 40, "top_p": 0.95, "max_tokens": 512, "seed": 1}

    study.fact_request = fact_request  # type: ignore[attr-defined]
    return study


def test_server_defaults_are_written_in_every_request() -> None:
    study = fake_study()
    record = explicit_sampling.install_server_defaults(study)
    assert record["explicit"] == explicit_sampling.SERVER_DEFAULTS
    body = study.fact_request([], None, sampling=None, cache_prompt=True)
    assert body == {
        "temperature": 0.7,
        "top_k": 40,
        "top_p": 0.95,
        "max_tokens": 512,
        "seed": 1,
        "min_p": 0.05,
        "presence_penalty": 0.0,
        "frequency_penalty": 0.0,
        "repeat_penalty": 1.0,
    }
    with pytest.raises(RuntimeError, match="already installed"):
        explicit_sampling.install_server_defaults(study)


def test_server_defaults_refuse_other_settings() -> None:
    study = fake_study()
    study.MAX_OUTPUT_TOKENS = 1024  # type: ignore[attr-defined]
    with pytest.raises(ValueError, match="512"):
        explicit_sampling.install_server_defaults(study)


def test_population_configurations_match_the_conditions() -> None:
    import yaml

    observer = yaml.safe_load((CONFIGS / "observer/observer-switch.yaml").read_text())
    plain = yaml.safe_load((CONFIGS / "observer/no-intervention.yaml").read_text())
    assert observer["observer"] == "conflict_notice"
    assert "observer" not in plain
    assert observer["max_output_tokens"] == explicit_sampling.LONG_OUTPUT_TOKENS
    assert observer["cells"][0]["population"] == 100
    assert observer["rounds"] == 20
    for name in ("no-vector", "vector", "random-direction", "content-oracle"):
        config = yaml.safe_load((CONFIGS / f"invitation/{name}.yaml").read_text())
        assert config["cells"][0]["population"] == 30
        assert config["rounds"] == 11
        assert config["max_output_tokens"] == explicit_sampling.PINNED["max_tokens"]
    questions = json.loads((CONFIGS / "observer/questions.json").read_text())
    assert len(questions) == 10
    assert hashlib.sha256((CONFIGS / "observer/questions.json").read_bytes()).hexdigest() == (
        "210b9fe0ba9bea15bc2d3859abbbc54e698ecb68ad1c6f95e3cde23badca588f"
    )


def test_published_instruction_and_sandbox_texts() -> None:
    instructions = json.loads((CONFIGS / "prompt-instructions.json").read_text())
    selected = instructions["candidates"][instructions["selected"]]
    assert selected["kind"] == "system_line"
    assert selected["text"].startswith(
        "When the reports you read give two versions of the same fact"
    )
    texts = json.loads((CONFIGS / "sandbox-texts.json").read_text())
    sentence = texts["prohibition_sentence"].encode()
    assert hashlib.sha256(sentence).hexdigest() == texts["prohibition_sentence_sha256"]
    assert texts["e2_forbidden_suffix"].endswith("punteggio_chiave>")

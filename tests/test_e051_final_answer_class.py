"""E051: wrong runs whose final answer states the reference answer, and the published counts."""

import csv
import importlib.util
import json
import math
from pathlib import Path
from types import ModuleType

import pytest

EXPERIMENT = Path("experiments/e051-web-research-team")
RESULTS = EXPERIMENT / "results"
FIGURE = Path("figures/data/res-error-types-final-answer.csv")


def program() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "e051_final_answer_class", EXPERIMENT / "analysis" / "final_answer_class.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


fa = program()


def test_prompt_is_the_recorded_one() -> None:
    prompt = fa.load_prompt()
    assert fa.fingerprint(prompt) == fa.PROMPT_SHA256
    assert set(prompt) == {"instructions", "template", "schema"}


def test_request_body_uses_the_strict_schema_and_no_storage() -> None:
    prompt = fa.load_prompt()
    entry = {"question_text": "Q", "reference": "R", "alternatives": "", "final_answer": "F"}
    body = fa.request_body(prompt, entry)
    assert body["model"] == "gpt-6-astra"
    assert body["reasoning"] == {"effort": "max"}
    assert body["service_tier"] == "flex"
    assert body["store"] is False
    assert body["text"]["format"]["strict"] is True
    assert "Accepted alternative forms:\nnone" in body["input"]


def test_label_stops_at_the_token_cap_and_reopens_the_ledger(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    texts = {"question_text": "Q", "reference": "R", "alternatives": "", "final_answer": "F"}
    worst = fa.worst_case_tokens(fa.load_prompt(), texts)
    assert worst == math.ceil((len(fa.load_prompt()["instructions"]) + 3 + 400) / 3) + 12000
    answer = {"states_reference_as_answer": False, "other_incorrect_or_contradicting": True}
    reply = {
        "model": "gpt-6-astra",
        "service_tier": "flex",
        "usage": {"input_tokens": worst - 12000, "output_tokens": 12000},
        "output": [
            {"type": "message", "content": [{"type": "output_text", "text": json.dumps(answer)}]}
        ],
    }
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setattr(fa, "call", lambda body, key: reply)
    source = tmp_path / "texts.jsonl"
    source.write_text(
        "".join(
            json.dumps({"question": q, "system": "team", "replicate": 15, **texts}) + "\n"
            for q in (1, 2, 3)
        )
    )
    out = tmp_path / "labels"
    assert fa.label(source, out, worst - 1) == 0
    assert fa.label(source, out, worst + worst // 2) == 1
    ledger = [json.loads(x) for x in (out / "ledger.jsonl").read_text().splitlines()]
    assert [row["tokens"] for row in ledger] == [worst]
    assert fa.label(source, out, worst + worst // 2) == 0  # the ledger counts towards the cap
    assert fa.label(source, out, 2 * worst) == 1
    assert len((out / "labels.jsonl").read_text().splitlines()) == 2


@pytest.mark.parametrize(
    ("run", "states", "expected"),
    [
        (
            {"error_class": "reported_and_lost", "system": "team", "reports_read": "1"},
            True,
            "states_reference",
        ),
        (
            {"error_class": "not_returned", "system": "team", "reports_read": "0"},
            False,
            "not_returned",
        ),
        (
            {"error_class": "reported_and_lost", "system": "team", "reports_read": "1"},
            False,
            "reported_and_lost",
        ),
        (
            {"error_class": "returned_not_derived", "system": "team", "reports_read": "0"},
            False,
            "returned_not_read",
        ),
        (
            {"error_class": "returned_not_derived", "system": "team", "reports_read": "1"},
            False,
            "returned_read_not_derived",
        ),
        (
            {"error_class": "returned_not_derived", "system": "single_agent", "reports_read": ""},
            False,
            "returned_not_derived",
        ),
    ],
)
def test_class_order(run: dict[str, str], states: bool, expected: str) -> None:
    assert fa.class_of(run, states) == expected


def test_labels_carry_no_text() -> None:
    with (RESULTS / "final_answer_labels.csv").open(encoding="utf-8") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == ["question", "system", "replicate", *fa.LABEL_FIELDS]
        rows = list(reader)
    assert len(rows) == 464
    assert {r[f] for r in rows for f in fa.LABEL_FIELDS} <= {"0", "1"}


def test_counts_and_figure_data_are_up_to_date() -> None:
    assert fa.count(RESULTS, FIGURE, check=True) == 0


def test_published_counts() -> None:
    classes = json.loads((RESULTS / "final_answer_classes.json").read_text(encoding="utf-8"))[
        "classes"
    ]
    team, single = classes["team"], classes["single_agent"]
    assert sum(c["runs"] for c in team.values()) == 229
    assert sum(c["runs"] for c in single.values()) == 235
    assert team["states_reference"]["runs"] == 31
    assert single["states_reference"]["runs"] == 26
    assert team["reported_and_lost"]["runs"] == 4
    assert team["returned_not_read"]["runs"] == 82
    assert [round(v, 3) for v in team["states_reference"]["ci95"]] == [0.097, 0.186]

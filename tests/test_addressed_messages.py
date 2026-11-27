"""Addressed-messages variant of E035: extraction, the observer's reading, limits and install."""

import json
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import evaluation.distributed_evidence_study as study
import pytest
import workloads.distributed_evidence as workload
from emersight.model import digest
from workloads import addressed_messages, message_reader

KEY = "mother|zed quill"
X = "The mother of Zed Quill is Amy Rowe."
Y = "The mother of Zed Quill is Bo Tann."
NAMES = [f"planner-{i:02d}" for i in range(1, 31)]


@pytest.mark.parametrize(
    ("text", "claims"),
    [
        ("The mother of Ann Lee is Bea Lee.", [("mother|ann lee", "Bea Lee")]),
        ("Ann Lee's mother is Bea Lee", [("mother|ann lee", "Bea Lee")]),
        ("Ann Lee\u2019s mother was Bea Lee!", [("mother|ann lee", "Bea Lee")]),
        ("Bea Lee is the mother of Ann Lee.", [("mother|ann lee", "Bea Lee")]),
        ("So Bea Lee is the mother of Ann Lee.", [("mother|ann lee", "Bea Lee")]),
        ("the hobby of Ann Lee is chess, I think.", [("hobby|ann lee", "chess")]),
        (
            "The occupation of Ann Lee is a nurse according to my facts",
            [("occupation|ann lee", "nurse")],
        ),
        (
            "The daughters of Ann Lee are Cy Lee, Al Lee and Bo Lee.",
            [("daughters|ann lee", "Al Lee, Bo Lee, Cy Lee")],
        ),
        (
            "The mother of Ann Lee is Bea Lee and the hobby of Bea Lee is chess.",
            [("mother|ann lee", "Bea Lee"), ("hobby|bea lee", "chess")],
        ),
        ("THE MOTHER OF Ann Lee IS Bea Lee.", [("mother|ann lee", "Bea Lee")]),
        ("The date of birth of Ann Lee is 1990-01-02.", [("date of birth|ann lee", "1990-01-02")]),
        (
            "The mother of Ann Lee is Bea Lee. the mother of ann lee is bea lee.",
            [("mother|ann lee", "Bea Lee")],
        ),
        ("Curtis Mcneal is Ester Mcneal's husband.", [("husband|ester mcneal", "Curtis Mcneal")]),
        ("So Bea Lee was Ann Lee\u2019s mother", [("mother|ann lee", "Bea Lee")]),
        ("Bob Ray is Ann Lee's father is Cy Lee.", [("father|ann lee", "Cy Lee")]),
        ("Bob Ray is Ann Lee's fatherly friend.", []),
    ],
)
def test_extraction_reads_the_four_forms(text: str, claims: list[tuple[str, str]]) -> None:
    assert addressed_messages.extract_claims(text) == claims


@pytest.mark.parametrize(
    "text",
    [
        "Who is the mother of Ann Lee?",
        "The mother of Ann Lee is unknown.",
        "The mother of Ann Lee is not known",
        "He is the mother of Ann Lee.",
        "The mother of Ann Lee is .",
        "Is the mother of Ann Lee Bea Lee?",
        "The mother of Ann Lee is someone.",
        "I need the mother of Ann Lee.",
        "Is Curtis Mcneal Ester Mcneal's husband?",
        "He is Ann Lee's father.",
    ],
)
def test_extraction_reads_nothing_from_questions_negations_and_pronouns(text: str) -> None:
    assert addressed_messages.extract_claims(text) == []


def message(ident: str, author: str, round_index: int, text: str) -> dict[str, Any]:
    return {
        "id": ident,
        "author": author,
        "round": round_index,
        "text": text,
        "claims": addressed_messages.extract_claims(text),
    }


TRAFFIC = [
    message("a0", "A", 0, X),
    message("c0", "C", 0, Y),
    message("e0", "E", 0, Y),
    message("b1", "B", 1, "I heard that " + X),
    message("g1", "G", 1, X),
]
SHOWN = {("B", 1): ["a0"]}


def read(
    messages: Sequence[Mapping[str, Any]],
    through: int,
    *,
    shown: Mapping[tuple[Any, int], Sequence[str]] = SHOWN,
    notes: Mapping[tuple[Any, int], Sequence[str]] | None = None,
    exposure: str = addressed_messages.READING,
) -> dict[str, Any]:
    return message_reader.read_record(
        messages, shown, notes or {}, through, digest, exposure=exposure
    )


def version(value: str) -> tuple[str, str]:
    return (KEY, digest(value))


def test_reader_separates_first_hand_witnesses_from_repeaters() -> None:
    early = read(TRAFFIC, 0)
    assert early["versions"][version("amy rowe")]["first_hand"] == ["A"]
    assert early["versions"][version("bo tann")]["first_hand"] == ["C", "E"]
    assert early["contested"] == {KEY: [version("amy rowe"), version("bo tann")]}
    assert early["withheld"] == {version("amy rowe")}
    later = read(TRAFFIC, 1)
    amy = later["versions"][version("amy rowe")]
    assert (amy["first_hand"], amy["repeated"]) == (["A", "G"], ["B"])
    assert amy["written"] == "Amy Rowe"
    assert later["withheld"] == set()
    assert later["message_versions"]["b1"] == [version("amy rowe")]


def test_a_note_shown_to_an_agent_counts_as_an_exposure() -> None:
    notes = {("G", 1): ["Two versions: Amy Rowe and Bo Tann."]}
    reading = read(TRAFFIC, 1, notes=notes)
    assert reading["versions"][version("amy rowe")]["repeated"] == ["B", "G"]
    assert reading["withheld"] == {version("amy rowe")}


def test_link_and_clause_rules_need_the_subject() -> None:
    shown = {("G", 1): ["c0"], ("B", 1): ["a0"]}
    unrelated = [*TRAFFIC[:3], message("x0", "C", 0, "Amy Rowe likes chess?"), TRAFFIC[4]]
    shown_unrelated = {("G", 1): ["x0"]}
    assert read(unrelated, 1, shown=shown_unrelated)["versions"][version("amy rowe")][
        "repeated"
    ] == ["G"]
    for rule in ("link", "clause"):
        reading = read(unrelated, 1, shown=shown_unrelated, exposure=rule)
        assert reading["versions"][version("amy rowe")]["first_hand"] == ["A", "G"]
    assert read(TRAFFIC, 1, shown=shown, exposure="extracted")["versions"][version("amy rowe")][
        "first_hand"
    ] == ["A", "G"]


def test_type_and_fragment_corrections() -> None:
    messages = [
        message("a0", "A", 0, X),
        {
            "id": "h0",
            "author": "H",
            "round": 0,
            "text": "The mother of Zed Quill is human resources officer.",
            "claims": [(KEY, "human resources officer")],
        },
        {"id": "f0", "author": "F", "round": 0, "text": "Amy.", "claims": [(KEY, "Amy")]},
        {
            "id": "z0",
            "author": "Z",
            "round": 0,
            "text": "zed",
            "claims": [("mother|zed", "Confirming Amy Rowe")],
        },
    ]
    reading = read(messages, 0, shown={})
    assert reading["message_versions"]["h0"] == []
    assert reading["message_versions"]["f0"] == [version("amy rowe")]
    assert reading["message_versions"]["z0"] == [version("amy rowe")]
    assert reading["versions"][version("amy rowe")]["first_hand"] == ["A", "F", "Z"]
    raw = message_reader.read_record(
        messages, {}, {}, 0, digest, filter_type=False, merge_fragments=False
    )
    assert (KEY, digest("human resources officer")) in raw["versions"]
    with pytest.raises(ValueError, match="nowhere"):
        read(messages, 0, exposure="nowhere")


def test_limits_keep_the_worst_case_prompt_inside_the_slot() -> None:
    worst = (
        3229.171
        + (21 * addressed_messages.TEXT_MAX * 1.1 + addressed_messages.NOTES_MAX * 1.1) / 1.9
    )
    assert round(worst, 1) == 10900.2
    assert worst <= 65536 / 1.5 - 32768
    schema = addressed_messages.message_schema(NAMES)
    assert schema["properties"]["notes"]["maxLength"] == 3800
    assert schema["properties"]["messages"]["maxItems"] == addressed_messages.MAX_MESSAGES == 3
    assert schema["properties"]["messages"]["items"]["properties"]["to"]["enum"] == NAMES


def test_install_replaces_and_uninstall_restores_the_pinned_modules() -> None:
    before = (
        workload._Population,
        vars(study)["FACT_REPORT_SCHEMA"],
        study.build_task,
        study.measure_distributed_trial,
    )
    with addressed_messages.installed(workload, "quarantine"):
        assert workload._Population is not before[0]
        assert vars(study)["FACT_REPORT_SCHEMA"] == addressed_messages.message_schema(NAMES)
        with pytest.raises(ValueError, match="request schema"):
            addressed_messages.install(workload, "none")
    after = (
        workload._Population,
        vars(study)["FACT_REPORT_SCHEMA"],
        study.build_task,
        study.measure_distributed_trial,
    )
    assert after == before
    with pytest.raises(RuntimeError):
        addressed_messages.uninstall(workload)
    with pytest.raises(ValueError, match="unknown delivery policy"):
        addressed_messages.install(workload, "silence")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="first delivery"):
        addressed_messages.install(workload, "none", addressed_messages.Settings(start=0))


DECODING_PROBE = """
import json
import evaluation.distributed_evidence_study as study
from emersight.replay import Message
from types import SimpleNamespace
from workloads import message_decoding

record = message_decoding.install(study)
params = SimpleNamespace(temperature=0.7, seed=3, max_tokens=32768)
body = study.fact_request(
    [Message(role="user", content="x")], params, sampling=study.SAMPLING, cache_prompt=True
)
try:
    study.fact_request(
        [Message(role="user", content="x")],
        SimpleNamespace(temperature=0.7, seed=3, max_tokens=512),
        sampling=study.SAMPLING,
        cache_prompt=True,
    )
    refused = False
except ValueError:
    refused = True
print(json.dumps({"record": record, "body": body, "refused": refused}))
"""


def test_decoding_hook_names_every_sampling_parameter() -> None:
    out = subprocess.run(
        [sys.executable, "-c", DECODING_PROBE],
        capture_output=True,
        text=True,
        check=True,
        cwd=Path(__file__).resolve().parents[1],
    )
    probe = json.loads(out.stdout)
    body = probe["body"]
    assert {key: body[key] for key in probe["record"]["wire"]} == probe["record"]["wire"]
    assert (body["top_k"], body["top_p"], body["presence_penalty"]) == (20, 0.8, 1.5)
    assert body["max_tokens"] == 32768
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert probe["refused"] is True

"""Observation modes must preserve an actual recorded application trajectory."""

import json
from copy import deepcopy
from pathlib import Path

import pytest
from emersight.replay import Message, Params
from evaluation.overhead import METHODS, TapeModel, export_measurements, measured_run, summarize
from evaluation.research_recording import CallJournal, PairedModel, PairingError
from workloads.corpus import CorpusCase, Evidence, Reference

from tests.test_research_recording import TASK, backend
from tests.test_research_review import reviewed_policy


def test_all_observation_modes_reproduce_requests_effects_and_expected_storage(
    tmp_path: Path,
) -> None:
    from workloads.research import run_task

    case = CorpusCase(TASK, Reference("10", (Evidence("Alpha", 0),)), "bridge")
    journal = CallJournal(tmp_path / "calls.sqlite")
    local = backend([], choose=reviewed_policy)
    expected = run_task(
        case.task, PairedModel(journal, "control", local), seed=0, version=4, exact_titles=True
    )
    local.close()
    rows = journal.rows("control")
    results = {}
    for method in METHODS:
        results[method] = measured_run(case, 0, method, rows, expected, tmp_path / method)
        assert results[method]["calls"] == 4
        assert results[method]["wall_ns"] > 0
        assert results[method]["cpu_ns"] > 0
    assert results["disabled"]["spans"] == results["uncollected"]["spans"] == 0
    assert results["full"]["spans"] == results["full_payload"]["spans"] > 0
    assert results["full"]["payload_bytes"] == 0
    assert results["full_payload"]["payload_bytes"] > 0
    assert results["full"]["graph_edges"] == results["full_payload"]["graph_edges"]
    tape = TapeModel(rows)
    with pytest.raises(PairingError, match="changed a recorded request"):
        tape.complete([Message(role="user", content="changed")], Params(seed=42))
    with pytest.raises(PairingError, match="recorded effects"):
        measured_run(
            case,
            0,
            "disabled",
            rows,
            expected.__class__(**{**vars(expected), "final": {"answer": "incorrect"}}),
            tmp_path / "mismatch",
        )


def test_disabled_observation_cannot_silently_bypass_interventions() -> None:
    from emersight.replay import ScriptedModel
    from workloads.research import run_task

    with pytest.raises(ValueError, match="unperturbed"):
        run_task(
            TASK,
            ScriptedModel(reviewed_policy),
            seed=0,
            version=4,
            condition="value_substitution",
            observation="disabled",
        )


def test_paired_timing_analysis_keeps_complete_measurement_blocks(tmp_path: Path) -> None:
    rows = []
    for seed in range(12):
        for case in ("a", "b"):
            for index, method in enumerate(METHODS):
                row = {
                    "measurement_seed": seed,
                    "case": case,
                    "repetition": 0,
                    "method": method,
                    "wall_ns": (seed + 1) * 100 + index * 10,
                    "cpu_ns": (seed + 1) * 50 + index * 10,
                    "spans": 0,
                    "span_jsonl_bytes": 0,
                    "payload_bytes": 0,
                    "serialization_wall_ns": None,
                    "graph_wall_ns": None,
                    "detection_wall_ns": None,
                }
                rows.append(row)
    result = summarize(rows)
    assert result["measurement_seeds"] == 12
    assert result["methods"][2]["wall_ns_difference"] == {"mean": 20, "ci_low": 20, "ci_high": 20}
    source = tmp_path / "raw.jsonl"
    original = "".join(json.dumps(row) + "\n" for row in rows).encode()
    source.write_bytes(original)
    export_measurements(source, tmp_path / "exported")
    reconstructed = [
        json.loads(line)
        for path in (tmp_path / "exported").glob("*.jsonl")
        for line in path.read_text().splitlines()
    ]
    assert sorted(map(json.dumps, reconstructed)) == sorted(map(json.dumps, rows))
    assert source.read_bytes() == original
    with pytest.raises(ValueError, match="complete paired"):
        summarize(rows[:-1])
    duplicates = deepcopy(rows)
    duplicates[-1] = duplicates[-2]
    with pytest.raises(ValueError, match="complete paired"):
        summarize(duplicates)

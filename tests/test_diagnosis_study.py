"""Study pairing, observation isolation, immutable requests and offline replay."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import httpx
import pytest
from evaluation.attribution import AttributionCase
from evaluation.diagnosis import Diagnosis
from evaluation.diagnosis_scoring import DiagnosticReference, score_baseline, score_diagnosis
from evaluation.diagnosis_study import (
    build_trials,
    evaluate,
    paired_summary,
    prepare,
    question_groups,
    snapshot_journal,
)
from evaluation.recording import Journal, JudgeRequest, RecordedResponse, RecordingError

from tests.test_diagnosis import diagnosis_value, trace

CAP = 1_000_000


def case() -> AttributionCase:
    observed = trace()
    return AttributionCase(
        "Algorithm-Generated/17.json",
        "group-1",
        "Algorithm-Generated",
        observed.question,
        observed.steps,
        "verifier",
        3,
        "source-hash",
    )


def test_methods_share_all_history_information_and_references_stay_outside_requests() -> None:
    trials = build_trials((case(),), "test-diagnostic-v1")
    assert {trial.method for trial in trials} == {"baseline", "diagnostic"}
    old, new = sorted(trials, key=lambda trial: trial.method)
    old_visible, new_visible = json.loads(old.request.trace), json.loads(new.request.trace)
    assert old_visible["question"] == new_visible["question"]
    assert old_visible["history"] == new_visible["history"]
    assert "source-hash" not in new.request.trace
    assert "Algorithm-Generated/17.json" not in new.request.trace
    assert old.reference == new.reference
    assert len({trial.identity for trial in trials}) == 2


def test_freeze_rejects_changed_requests_in_the_same_artifact_directory(tmp_path: Path) -> None:
    trials = build_trials((case(),), "test-diagnostic-v1")
    audit: dict[str, object] = {"cohort": "development"}
    first = prepare(trials, audit, tmp_path)
    assert first == prepare(trials, audit, tmp_path)
    altered = (
        replace(trials[0], request=replace(trials[0].request, instructions="changed")),
        *trials[1:],
    )
    with pytest.raises(ValueError, match="frozen artifact differs"):
        prepare(altered, audit, tmp_path)


def test_recorded_response_replays_without_key_or_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    trial = next(
        t for t in build_trials((case(),), "test-diagnostic-v1") if t.method == "diagnostic"
    )
    journal = Journal(tmp_path / "calibration.sqlite", cap_tokens=CAP)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    payload = {
        "status": "completed",
        "output": [
            {
                "type": "message",
                "content": [{"type": "output_text", "text": json.dumps(diagnosis_value())}],
            }
        ],
        "usage": {"input_tokens": 100, "output_tokens": 100},
    }
    journal.record(
        trial.request,
        replicate=trial.identity,
        transport=httpx.MockTransport(lambda _: httpx.Response(200, json=payload)),
    )
    monkeypatch.delenv("OPENAI_API_KEY")
    before = journal.summary()
    first = evaluate(trial, journal, record=False)
    second = evaluate(trial, journal, record=False)
    assert first == second
    assert first[0].candidate_match
    assert first[0].single_correction_coverage is False
    assert journal.summary() == before
    snapshot = tmp_path / "snapshot.sqlite"
    snapshot_journal(journal.path, snapshot)
    assert evaluate(trial, Journal(snapshot), record=False) == first
    with pytest.raises(ValueError, match="snapshot already exists"):
        snapshot_journal(journal.path, snapshot)


def test_replay_miss_does_not_become_a_recording_or_a_scored_result(tmp_path: Path) -> None:
    journal = Journal(tmp_path / "calibration.sqlite", cap_tokens=CAP)
    trial = build_trials((case(),), "test-diagnostic-v1")[0]
    before = journal.summary()
    with pytest.raises(RecordingError, match="replay miss"):
        evaluate(trial, journal, record=False)
    assert journal.summary() == before


def test_incomplete_provider_output_is_preserved_as_an_unsuccessful_attempt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    trial = next(
        t for t in build_trials((case(),), "test-diagnostic-v1") if t.method == "diagnostic"
    )
    journal = Journal(tmp_path / "calibration.sqlite", cap_tokens=CAP)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    journal.record(
        trial.request,
        replicate=trial.identity,
        transport=httpx.MockTransport(
            lambda _: httpx.Response(
                200,
                json={
                    "status": "incomplete",
                    "output": [],
                    "usage": {"input_tokens": 100, "output_tokens": 100},
                },
            )
        ),
    )
    row, observation = evaluate(trial, journal, record=False)
    assert not row.parsed
    assert row.candidate_match is False
    assert observation["failure"] == "provider response did not complete"


def test_pairing_requires_every_attempt_and_rejects_duplicate_questions() -> None:
    observed = trace()
    reference = DiagnosticReference(("verifier", 3), "review")
    old = score_baseline(observed, ("researcher", 1), reference)
    new = score_diagnosis(observed, Diagnosis.model_validate(diagnosis_value()), reference)
    result = paired_summary([old, new], resamples=20)
    assert result["independent_question_groups"] == 1
    assert result["difference"] == 1
    assert result["degenerate_interval"] is True
    assert result["interval_95"] == [1.0, 1.0]
    with pytest.raises(ValueError, match="every declared method"):
        paired_summary([new])
    with pytest.raises(ValueError, match="duplicate method"):
        paired_summary([old, new, new])


def test_groups_connect_normalized_questions_and_source_identifiers(tmp_path: Path) -> None:
    a = case()
    b = replace(a, id="Hand-Crafted/1.json", question="  find AN evidence-supported answer.  ")
    c = replace(
        a, id="Hand-Crafted/2.json", question="A different rendering of the same source question"
    )
    d = replace(a, id="Algorithm-Generated/99.json", question="An independent question")
    for item, identifier in ((a, 1), (b, 2), (c, 2), (d, 3)):
        path = tmp_path / "Who&When" / item.id
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"question_ID": identifier}))
    groups = question_groups((a, b, c, d), tmp_path)
    assert groups[a.id] == groups[b.id] == groups[c.id]
    assert groups[d.id] != groups[a.id]


def test_namespace_cannot_smuggle_paths_or_reuse_an_empty_identity() -> None:
    for namespace in ("", "../other-study", "study/v1", "STUDY"):
        with pytest.raises(ValueError, match="namespace"):
            build_trials((case(),), namespace)


def test_http_failure_has_identical_live_and_replayed_scoring(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    trial = next(t for t in build_trials((case(),), "test-failure-v1") if t.method == "diagnostic")
    journal = Journal(tmp_path / "calibration.sqlite", cap_tokens=CAP)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    original = journal.record

    def failing_record(
        request: JudgeRequest, *, replicate: str = "primary", replay_only: bool = False
    ) -> RecordedResponse:
        return original(
            request,
            replicate=replicate,
            replay_only=replay_only,
            transport=httpx.MockTransport(
                lambda _: httpx.Response(500, json={"error": "unavailable"})
            ),
        )

    monkeypatch.setattr(journal, "record", failing_record)
    live = evaluate(trial, journal, record=True)
    monkeypatch.setattr(journal, "record", original)
    monkeypatch.delenv("OPENAI_API_KEY")
    replay = evaluate(trial, journal, record=False)
    assert live == replay
    assert live[1]["failure"] == "recorded_attempt_failed: HTTP 500"
    assert live[0].candidate_match is False


@pytest.mark.parametrize(
    "prediction",
    [
        {"agent": "verifier", "step": 3},
        {"agent": "verifier", "step": 3, "reason": 123},
        {"agent": "verifier", "step": 3, "reason": "text", "extra": True},
    ],
)
def test_baseline_requires_its_complete_closed_schema(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, prediction: dict[str, object]
) -> None:
    trial = next(t for t in build_trials((case(),), "test-schema-v1") if t.method == "baseline")
    journal = Journal(tmp_path / "calibration.sqlite", cap_tokens=CAP)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    journal.record(
        trial.request,
        replicate=trial.identity,
        transport=httpx.MockTransport(
            lambda _: httpx.Response(
                200,
                json={
                    "status": "completed",
                    "output": [
                        {
                            "type": "message",
                            "content": [
                                {
                                    "type": "output_text",
                                    "text": json.dumps(prediction),
                                }
                            ],
                        }
                    ],
                    "usage": {"input_tokens": 100, "output_tokens": 100},
                },
            )
        ),
    )
    row, _ = evaluate(trial, journal, record=False)
    assert not row.parsed
    assert not row.candidate_match


def test_accounting_anomaly_is_fatal_on_both_collection_and_replay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    trial = next(t for t in build_trials((case(),), "test-overrun-v1") if t.method == "diagnostic")
    journal = Journal(tmp_path / "calibration.sqlite", cap_tokens=CAP)
    original = journal.record
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")

    def overrun(
        request: JudgeRequest, *, replicate: str = "primary", replay_only: bool = False
    ) -> RecordedResponse:
        return original(
            request,
            replicate=replicate,
            replay_only=replay_only,
            transport=httpx.MockTransport(
                lambda _: httpx.Response(
                    200,
                    json={
                        "status": "completed",
                        "output": [
                            {
                                "type": "message",
                                "content": [
                                    {
                                        "type": "output_text",
                                        "text": json.dumps(diagnosis_value()),
                                    }
                                ],
                            }
                        ],
                        "usage": {"input_tokens": 1000000000, "output_tokens": 100},
                    },
                )
            ),
        )

    monkeypatch.setattr(journal, "record", overrun)
    with pytest.raises(RecordingError, match="study requires accounting review"):
        evaluate(trial, journal, record=True)
    monkeypatch.setattr(journal, "record", original)
    monkeypatch.delenv("OPENAI_API_KEY")
    with pytest.raises(RecordingError, match="study requires accounting review"):
        evaluate(trial, journal, record=False)

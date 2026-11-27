"""Contract checks for the new diagnosis schema, not model-accuracy measurements."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import Any, cast

import pytest
from evaluation.attribution import AttributionCase, Step
from evaluation.diagnosis import MAST, Diagnosis, DiagnosticTrace, make_request
from evaluation.diagnosis_scoring import (
    DiagnosticReference,
    score_baseline,
    score_diagnosis,
    summarize,
    taxonomy_summary,
)
from pydantic import ValidationError


def trace() -> DiagnosticTrace:
    return DiagnosticTrace(
        "case-1",
        "question-1",
        "example",
        "Find an evidence-supported answer.",
        (
            Step("planner", "planner", "Ask the researcher to identify a source."),
            Step("researcher", "researcher", "The lookup raises a parsing exception."),
            Step("researcher", "researcher", "Repair the parser; the lookup now executes."),
            Step("verifier", "verifier", "Approve an answer without source support."),
        ),
        "failed",
        "An independent task evaluator reports failure.",
    )


def diagnosis_value() -> dict[str, Any]:
    return {
        "errors": [
            {
                "error_id": "E1",
                "location": {"agent": "researcher", "step": 1},
                "description": "The parser fails.",
                "evidence_steps": [1],
                "recovery": "recovered",
                "recovery_steps": [2],
                "residual_effects": "None observed.",
            },
            {
                "error_id": "E2",
                "location": {"agent": "verifier", "step": 3},
                "description": "Approval lacks source evidence.",
                "evidence_steps": [3],
                "recovery": "not_recovered",
                "recovery_steps": [],
                "residual_effects": "The submitted answer remains unsupported.",
            },
        ],
        "first_error_id": "E1",
        "attribution": {
            "candidates": [
                {
                    "error_id": "E2",
                    "role": "contributing",
                    "support": "moderate",
                    "evidence_steps": [3],
                    "explanation": "The final approval bypasses evidence.",
                }
            ],
            "abstention_reason": "",
        },
        "correction": {
            "status": "unknown",
            "error_ids": ["E2"],
            "minimal_correction": "Obtain and check relevant source evidence.",
            "outcome_link": "The effect on task correctness cannot be established.",
            "evidence_steps": [3],
            "limitations": "The correct answer is not supplied.",
        },
        "mast": [
            {
                "code": code,
                "status": "present" if code == "3.2" else "unknown",
                "evidence_steps": [3] if code == "3.2" else [],
                "explanation": "Evidence was not checked." if code == "3.2" else "Not established.",
            }
            for code in MAST
        ],
    }


def test_unknown_correction_preserves_a_supported_candidate_and_separate_scores() -> None:
    value = Diagnosis.model_validate(diagnosis_value())
    reference = DiagnosticReference(("verifier", 3), "independent-review-example")
    scored = score_diagnosis(trace(), value, reference)
    assert scored.coherent
    assert scored.candidate_coverage
    assert scored.candidate_match
    assert not scored.single_correction_coverage
    assert not scored.first_error_overlap
    assert (
        summarize([scored])["correction_semantic_validity"]
        == "unassessed_by_single_location_references"
    )


def test_distinct_errors_at_one_action_can_have_different_recovery_states() -> None:
    raw = diagnosis_value()
    raw["errors"].append(
        {
            **raw["errors"][0],
            "error_id": "E3",
            "description": "The query targets the wrong source.",
            "recovery": "not_recovered",
            "recovery_steps": [],
            "residual_effects": "Wrong source remains.",
        }
    )
    assert not Diagnosis.model_validate(raw).consistency_issues(trace())
    raw["errors"][-1]["error_id"] = "E1"
    assert "duplicate_error_id" in Diagnosis.model_validate(raw).consistency_issues(trace())


@pytest.mark.parametrize(
    ("mutation", "expected"),
    [
        ("speaker", "agent_step_reference_mismatch"),
        ("evidence", "evidence_reference_outside_trace"),
        ("candidate", "candidate_outside_inventory"),
        ("recovery", "recovery_does_not_follow_error"),
        ("first", "first_error_not_earliest_inventory_error"),
        ("joint", "joint_correction_requires_multiple_errors"),
        ("mode", "taxonomy_must_assess_each_code_once"),
    ],
)
def test_incoherent_references_are_retained_as_failed_attempts(
    mutation: str, expected: str
) -> None:
    raw = diagnosis_value()
    if mutation == "speaker":
        raw["errors"][1]["location"]["agent"] = "planner"
    elif mutation == "evidence":
        raw["errors"][1]["evidence_steps"] = [400]
    elif mutation == "candidate":
        raw["attribution"]["candidates"][0]["error_id"] = "E9"
    elif mutation == "recovery":
        raw["errors"][0]["recovery_steps"] = [0]
    elif mutation == "first":
        raw["first_error_id"] = "E2"
    elif mutation == "joint":
        raw["correction"]["status"] = "joint_supported"
    else:
        raw["mast"][-1]["code"] = "1.1"
    value = Diagnosis.model_validate(raw)
    scored = score_diagnosis(trace(), value, DiagnosticReference(("verifier", 3), "review"))
    assert scored.parsed
    assert not scored.coherent
    assert expected in scored.issues
    assert scored.candidate_coverage == (mutation in {"mode", "joint", "first"})
    assert scored.candidate_match == (mutation in {"mode", "joint", "first"})


def test_attribution_and_taxonomy_consistency_are_scored_independently() -> None:
    raw = diagnosis_value()
    raw["attribution"]["candidates"][0]["error_id"] = "E99"
    reference = DiagnosticReference(
        ("verifier", 3),
        "review",
        mast={"3.2": True},
        mast_source="review",
        mast_provenance="human",
    )
    scored = score_diagnosis(trace(), Diagnosis.model_validate(raw), reference)
    assert not scored.coherent
    assert not scored.attribution_valid
    assert scored.taxonomy_valid
    assert scored.modes[-2].match is True


def test_reported_success_retains_errors_and_taxonomy_but_has_no_failure_attribution() -> None:
    raw = diagnosis_value()
    succeeded = replace(trace(), outcome="succeeded")
    assert "failure_attribution_for_reported_success" in Diagnosis.model_validate(
        raw
    ).consistency_issues(succeeded)
    raw["attribution"] = {"candidates": [], "abstention_reason": "The task reportedly succeeded."}
    raw["correction"].update(status="not_applicable", error_ids=[])
    value = Diagnosis.model_validate(raw)
    assert not value.consistency_issues(succeeded)
    assert len(value.errors) == 2
    assert value.mast[-2].status == "present"


def test_unknown_outcome_is_explicit_and_does_not_support_a_failure_repair() -> None:
    raw = diagnosis_value()
    unknown = replace(trace(), outcome="unknown", outcome_basis="Outcome not observed.")
    assert not Diagnosis.model_validate(raw).consistency_issues(unknown)
    raw["correction"]["status"] = "single_supported"
    assert "supported_failure_repair_without_reported_failure" in Diagnosis.model_validate(
        raw
    ).consistency_issues(unknown)
    assert unknown.visible()["reported_outcome"] == "unknown"


def test_inventory_overlap_is_not_promoted_to_attribution_accuracy() -> None:
    raw = diagnosis_value()
    raw["attribution"] = {"candidates": [], "abstention_reason": "No candidate can be ranked."}
    scored = score_diagnosis(
        trace(), Diagnosis.model_validate(raw), DiagnosticReference(("verifier", 3), "review")
    )
    assert scored.inventory_overlap
    assert not scored.candidate_coverage
    assert not scored.candidate_match


def test_unknown_and_missing_mode_labels_are_not_negative_labels() -> None:
    reference = DiagnosticReference(
        mast={"1.1": True, "1.2": False, "3.2": True, "3.3": None},
        mast_source="blinded-review-example",
        mast_provenance="human",
    )
    scored = score_diagnosis(trace(), Diagnosis.model_validate(diagnosis_value()), reference)
    metrics = taxonomy_summary([scored])
    assert metrics["assessed_label_count"] == 3
    assert metrics["coverage"] == pytest.approx(1 / 3)
    assert metrics["agreement"] == pytest.approx(1 / 3)
    assert metrics["conditional_agreement"] == 1
    assert scored.modes[0].match is False
    assert not scored.modes[0].covered
    assert scored.modes[-1].match is None


def test_label_provenance_taxonomy_and_missing_values_are_validated() -> None:
    with pytest.raises(ValueError, match="taxonomy differs"):
        DiagnosticReference(taxonomy_version="MAST-round-1")
    with pytest.raises(ValueError, match="boolean"):
        DiagnosticReference(mast={"1.1": cast("Any", "nan")})
    with pytest.raises(ValueError, match="provenance"):
        DiagnosticReference(mast={"1.1": True})
    value = Diagnosis.model_validate(diagnosis_value())
    refs = [
        DiagnosticReference(mast={"1.1": True}, mast_source="source", mast_provenance=p)
        for p in ("human", "model")
    ]
    with pytest.raises(ValueError, match="provenance classes"):
        taxonomy_summary([score_diagnosis(trace(), value, ref) for ref in refs])


def test_failures_remain_in_denominators_and_repeats_are_grouped() -> None:
    reference = DiagnosticReference(("verifier", 3), "review")
    good = score_diagnosis(trace(), Diagnosis.model_validate(diagnosis_value()), reference)
    bad = score_diagnosis(replace(trace(), id="case-2", group="question-2"), None, reference)
    summary = summarize([good, good, good, bad])
    assert summary["attempt_agreement"] == 0.75
    assert summary["question_weighted_agreement"] == 0.5
    assert summary["independent_question_groups"] == 2
    assert summary["conditional_agreement"] == 1


def test_best_candidate_uses_rank_and_distinct_locations_for_top_three() -> None:
    raw = diagnosis_value()
    raw["attribution"]["candidates"].insert(
        0,
        {
            **raw["attribution"]["candidates"][0],
            "error_id": "E1",
        },
    )
    value = Diagnosis.model_validate(raw)
    scored = score_diagnosis(trace(), value, DiagnosticReference(("verifier", 3), "review"))
    assert not scored.candidate_match
    assert scored.top_three_match
    assert [(p.agent, p.step) for p in value.candidate_locations()] == [
        ("researcher", 1),
        ("verifier", 3),
    ]


def test_baseline_does_not_claim_taxonomy_or_correction_assessment() -> None:
    row = score_baseline(trace(), ("verifier", 3), DiagnosticReference(("verifier", 3), "review"))
    assert row.candidate_match
    assert row.top_three_match is None
    assert row.inventory_overlap is None
    assert not row.single_correction_coverage
    assert taxonomy_summary([row])["assessed_label_count"] == 0


def test_requests_exclude_reference_identity_and_use_closed_required_objects() -> None:
    original = trace()
    case = AttributionCase(
        "SECRET_CASE",
        "SECRET_GROUP",
        "SECRET_STRATUM",
        original.question,
        original.steps,
        "verifier",
        3,
        "SECRET_HASH",
    )
    request = make_request(DiagnosticTrace.from_case(case))
    rendered = json.dumps(request.body())
    assert "SECRET" not in rendered
    assert "best-supported" in request.instructions
    assert json.loads(request.trace)["history"][0]["original_speaker"] == "planner"
    schema: Any = request.schema
    for node in [schema, *schema["$defs"].values()]:
        if node.get("type") == "object":
            assert node["additionalProperties"] is False
            assert set(node["required"]) == set(node["properties"])


@pytest.mark.parametrize("step", [-1, True, 1.5, "3"])
def test_step_indices_are_strict_integers(step: Any) -> None:
    raw = diagnosis_value()
    raw["errors"][0]["location"]["step"] = step
    with pytest.raises(ValidationError):
        Diagnosis.model_validate(raw)

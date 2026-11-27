"""Reference checks for the published answer/evidence scoring definitions."""

import pytest
from evaluation.task_metrics import evaluate_final
from workloads.corpus import Evidence, Reference


def test_normalized_answer_and_partial_evidence_joint_score() -> None:
    final = {"answer": "The Alan Sokal.", "evidence": [{"title": "Alpha", "sentence": 0}]}
    reference = Reference("Alan Sokal", (Evidence("Alpha", 0), Evidence("Beta", 1)))
    metrics = evaluate_final(final, reference)
    assert metrics["answer_em"] == 1
    assert metrics["answer_f1"] == 1
    assert metrics["evidence_f1"] == pytest.approx(2 / 3)
    assert metrics["joint_em"] == 0
    assert metrics["joint_f1"] == pytest.approx(2 / 3)


def test_categorical_mismatch_and_missing_outputs_are_zero() -> None:
    reference = Reference("no", (Evidence("Alpha", 0),))
    final = {"answer": "no answer", "evidence": [{"title": "Alpha", "sentence": 0}]}
    assert evaluate_final(final, reference)["answer_f1"] == 0
    assert all(value == 0 for value in evaluate_final(None, reference).values())


def test_duplicate_citations_do_not_inflate_evidence_precision() -> None:
    reference = Reference("10", (Evidence("Alpha", 0),))
    citations = [{"title": "Alpha", "sentence": 0}] * 3
    citations.append({"title": "Beta", "sentence": 1})
    metrics = evaluate_final({"answer": "10", "evidence": citations}, reference)
    assert metrics["evidence_precision"] == 0.5
    assert metrics["evidence_recall"] == 1

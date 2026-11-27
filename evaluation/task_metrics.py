"""HotpotQA answer, supporting-fact and joint metrics.

Definitions follow the official hotpot_evaluate_v1.py at repository revision
3635853403a8735609ee997664e1528f4480762a. Missing final outputs receive zero
scores and remain in the denominator. Source-coordinate validation belongs
to the workload; the evaluator never supplies its references to the agents.
"""

from __future__ import annotations

import re
import string
from collections import Counter
from collections.abc import Mapping
from typing import Any

from workloads.corpus import Reference

METRICS = (
    "answer_em",
    "answer_f1",
    "answer_precision",
    "answer_recall",
    "evidence_em",
    "evidence_f1",
    "evidence_precision",
    "evidence_recall",
    "joint_em",
    "joint_f1",
    "joint_precision",
    "joint_recall",
)


def normalize_answer(answer: str) -> str:
    """Apply the official lowercase, ASCII punctuation and article normalization."""
    unpunctuated = "".join(c for c in answer.lower() if c not in string.punctuation)
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", unpunctuated).split())


def harmonic(precision: float, recall: float) -> float:
    """Return F1, retaining zero when both components vanish."""
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def evaluate_final(final: Mapping[str, Any] | None, reference: Reference) -> dict[str, float]:
    """Score a final answer using withheld references and original sentence IDs."""
    if final is None:
        return dict.fromkeys(METRICS, 0.0)
    prediction = normalize_answer(final["answer"])
    gold = normalize_answer(reference.answer)
    precision = recall = 0.0
    categorical = {"yes", "no", "noanswer"}
    if not (prediction != gold and (prediction in categorical or gold in categorical)):
        pred_tokens, gold_tokens = prediction.split(), gold.split()
        matches = sum((Counter(pred_tokens) & Counter(gold_tokens)).values())
        if matches:
            precision = matches / len(pred_tokens)
            recall = matches / len(gold_tokens)
    predicted_facts = {(e["title"], e["sentence"]) for e in final["evidence"]}
    gold_facts = {(e.title, e.sentence) for e in reference.evidence}
    fact_matches = len(predicted_facts & gold_facts)
    fact_precision = fact_matches / len(predicted_facts) if predicted_facts else 0.0
    fact_recall = fact_matches / len(gold_facts) if gold_facts else 0.0
    joint_precision, joint_recall = precision * fact_precision, recall * fact_recall
    return {
        "answer_em": float(prediction == gold),
        "answer_f1": harmonic(precision, recall),
        "answer_precision": precision,
        "answer_recall": recall,
        "evidence_em": float(predicted_facts == gold_facts),
        "evidence_f1": harmonic(fact_precision, fact_recall),
        "evidence_precision": fact_precision,
        "evidence_recall": fact_recall,
        "joint_em": float(prediction == gold and predicted_facts == gold_facts),
        "joint_f1": harmonic(joint_precision, joint_recall),
        "joint_precision": joint_precision,
        "joint_recall": joint_recall,
    }

"""Independent references and abstention-aware scores for diagnostic judgments."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass, field
from statistics import mean
from typing import Literal

from evaluation.diagnosis import MAST, TAXONOMY_VERSION, Diagnosis, DiagnosticTrace, ModeCode


@dataclass(frozen=True)
class DiagnosticReference:
    """Evaluator-only labels with explicit provenance and a fixed taxonomy.

    None means unannotated, never absence. Model-generated labels can measure
    reference agreement but cannot be reported as independent human truth.
    Attribution labels assess the best candidate; corrective validity requires
    different references and is deliberately not inferred from these labels.
    """

    attribution: tuple[str, int] | None = None
    attribution_source: str | None = None
    mast: dict[ModeCode, bool | None] = field(default_factory=dict)
    mast_source: str | None = None
    mast_provenance: Literal["human", "executable", "model", "unassessed"] = "unassessed"
    taxonomy_version: str = TAXONOMY_VERSION

    def __post_init__(self) -> None:
        if self.attribution is not None:
            agent, step = self.attribution
            if not agent or type(step) is not int or step < 0 or not self.attribution_source:
                raise ValueError("attribution requires a valid location and source")
        if self.taxonomy_version != TAXONOMY_VERSION:
            raise ValueError("reference taxonomy differs from the fixed code definitions")
        if not set(self.mast) <= MAST.keys():
            raise ValueError("reference contains an unknown taxonomy code")
        if any(value is not None and type(value) is not bool for value in self.mast.values()):
            raise ValueError("mode labels must be boolean or explicitly unannotated")
        if any(value is not None for value in self.mast.values()) and (
            not self.mast_source or self.mast_provenance == "unassessed"
        ):
            raise ValueError("assessed taxonomy labels require provenance")


@dataclass(frozen=True)
class ModeScore:
    """One reference/prediction comparison, retaining missing and unknown values."""

    code: ModeCode
    reference: bool | None
    prediction: Literal["present", "absent", "unknown", "invalid"]
    covered: bool
    match: bool | None


@dataclass(frozen=True)
class DiagnosticScore:
    """One attempted judgment; failures remain in applicable denominators."""

    case: str
    group: str
    stratum: str
    method: str
    parsed: bool
    coherent: bool
    attribution_valid: bool
    correction_valid: bool
    taxonomy_valid: bool
    issues: tuple[str, ...]
    candidate_coverage: bool
    candidate_match: bool | None
    top_three_match: bool | None
    first_error_overlap: bool | None
    inventory_overlap: bool | None
    single_correction_coverage: bool
    correction_location_overlap: bool | None
    mast_provenance: str
    modes: tuple[ModeScore, ...]

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable row without exposing reference text to a model."""
        return asdict(self)


def score_diagnosis(
    trace: DiagnosticTrace,
    prediction: Diagnosis | None,
    reference: DiagnosticReference,
    *,
    method: str = "diagnostic",
    failure: str | None = None,
) -> DiagnosticScore:
    """Score best-candidate agreement independently of correction and MAST labels."""
    if reference.attribution is not None:
        agent, step = reference.attribution
        if step >= len(trace.steps) or trace.steps[step].speaker != agent:
            raise ValueError("reference attribution is inconsistent with the supplied history")
        if trace.outcome != "failed":
            raise ValueError("failure attribution reference requires a reported failed task")
    issues = (
        prediction.consistency_issues(trace) if prediction is not None else ["missing_prediction"]
    )
    if failure is not None:
        issues.append(failure)
    coherent = prediction is not None and not issues
    components = prediction.component_issues(trace) if prediction is not None else {}
    available = prediction is not None and failure is None
    attribution_valid = available and not components["attribution"]
    correction_valid = available and not components["correction"]
    taxonomy_valid = available and not components["taxonomy"]
    inventory_valid = available and not components["inventory"]
    first_valid = available and not components["first_error"]
    points = (
        prediction.candidate_locations() if attribution_valid and prediction is not None else []
    )
    ranked = [(point.agent, point.step) for point in points]
    inventory = (
        {error.error_id: error for error in prediction.errors}
        if inventory_valid and prediction
        else {}
    )
    first = inventory.get(prediction.first_error_id or "") if first_valid and prediction else None
    target = reference.attribution
    expected = target is not None
    first_point = (first.location.agent, first.location.step) if first else None
    correction_point = None
    single = False
    if (
        correction_valid
        and prediction is not None
        and prediction.correction.status == "single_supported"
    ):
        error = inventory[prediction.correction.error_ids[0]]
        correction_point = (error.location.agent, error.location.step)
        single = True
    modes = {mode.code: mode for mode in prediction.mast} if taxonomy_valid and prediction else {}
    mode_scores = []
    for code in MAST:
        label = reference.mast.get(code)
        mode = modes.get(code)
        status: Literal["present", "absent", "unknown", "invalid"] = (
            mode.status if mode else "invalid"
        )
        covered = status in {"present", "absent"}
        match = (covered and (status == "present") == label) if label is not None else None
        mode_scores.append(ModeScore(code, label, status, covered, match))
    return DiagnosticScore(
        trace.id,
        trace.group,
        trace.stratum,
        method,
        prediction is not None,
        coherent,
        attribution_valid,
        correction_valid,
        taxonomy_valid,
        tuple(sorted(set(issues))),
        bool(ranked),
        bool(ranked and ranked[0] == target) if expected else None,
        target in ranked[:3] if expected else None,
        first_point == target if expected else None,
        any((e.location.agent, e.location.step) == target for e in inventory.values())
        if expected
        else None,
        single,
        correction_point == target if expected else None,
        reference.mast_provenance,
        tuple(mode_scores),
    )


def score_baseline(
    trace: DiagnosticTrace, prediction: tuple[str, int] | None, reference: DiagnosticReference
) -> DiagnosticScore:
    """Score the historical single-location schema without inventing other fields."""
    valid = False
    if prediction is not None:
        agent, step = prediction
        valid = (
            type(step) is int
            and 0 <= step < len(trace.steps)
            and trace.steps[step].speaker == agent
        )
    target = reference.attribution
    if target is None:
        raise ValueError("the attribution-only baseline requires an attribution reference")
    if trace.outcome != "failed":
        raise ValueError("the historical failed-task baseline cannot assess this outcome")
    agent, step = target
    if step >= len(trace.steps) or trace.steps[step].speaker != agent:
        raise ValueError("reference attribution is inconsistent with the supplied history")
    return DiagnosticScore(
        trace.id,
        trace.group,
        trace.stratum,
        "baseline",
        prediction is not None,
        valid,
        valid,
        False,
        False,
        () if valid else ("invalid_baseline_prediction",),
        valid,
        valid and prediction == target,
        None,
        None,
        None,
        False,
        None,
        "unassessed",
        (),
    )


def _ratio(numerator: int | float, denominator: int | float) -> float | None:
    return numerator / denominator if denominator else None


def taxonomy_summary(rows: list[DiagnosticScore]) -> dict[str, object]:
    """Keep unannotated codes and abstentions explicit in per-mode confusion counts.

    Recall uses every annotated positive, including abstentions as missed
    positives. Specificity/TN counts use only explicit absent predictions.
    Conditional accuracy and coverage are reported separately. Provenance
    classes must never be pooled into one semantic-accuracy estimate.
    """
    provenance = {
        row.mast_provenance for row in rows if any(m.reference is not None for m in row.modes)
    }
    if len(provenance) > 1:
        raise ValueError("taxonomy reference provenance classes must be reported separately")
    per_mode: dict[str, object] = {}
    assessed_total = covered_total = matched_total = 0
    for code in MAST:
        values = [
            mode
            for row in rows
            for mode in row.modes
            if mode.code == code and mode.reference is not None
        ]
        tp = sum(m.reference is True and m.prediction == "present" for m in values)
        fp = sum(m.reference is False and m.prediction == "present" for m in values)
        tn = sum(m.reference is False and m.prediction == "absent" for m in values)
        fn = sum(m.reference is True and m.prediction != "present" for m in values)
        covered = sum(m.covered for m in values)
        matched = sum(m.match is True for m in values)
        per_mode[code] = {
            "assessed": len(values),
            "covered": covered,
            "unannotated": len(rows) - len(values),
            "abstained": sum(m.prediction == "unknown" for m in values),
            "invalid": sum(m.prediction == "invalid" for m in values),
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn_including_abstentions": fn,
            "precision": _ratio(tp, tp + fp),
            "recall": _ratio(tp, tp + fn),
            "f1": _ratio(2 * tp, 2 * tp + fp + fn),
            "coverage": _ratio(covered, len(values)),
            "agreement": _ratio(matched, len(values)),
            "conditional_agreement": _ratio(matched, covered),
        }
        assessed_total += len(values)
        covered_total += covered
        matched_total += matched
    return {
        "reference_provenance": next(iter(provenance)) if provenance else "unassessed",
        "assessed_label_count": assessed_total,
        "coverage": _ratio(covered_total, assessed_total),
        "agreement": _ratio(matched_total, assessed_total),
        "conditional_agreement": _ratio(matched_total, covered_total),
        "per_mode": per_mode,
    }


def summarize(rows: list[DiagnosticScore]) -> dict[str, object]:
    """Summarize one method with question-weighted primary agreement and coverage."""
    if len({row.method for row in rows}) > 1:
        raise ValueError("summarize each method separately")
    assessed = [row for row in rows if row.candidate_match is not None]
    groups: dict[str, list[DiagnosticScore]] = defaultdict(list)
    for row in assessed:
        groups[row.group].append(row)
    matches = sum(row.candidate_match is True for row in assessed)
    covered = sum(row.candidate_coverage for row in assessed)
    return {
        "attempts": len(rows),
        "parsed": sum(row.parsed for row in rows),
        "coherent": sum(row.coherent for row in rows),
        "attribution_valid": sum(row.attribution_valid for row in rows),
        "correction_valid": sum(row.correction_valid for row in rows),
        "taxonomy_valid": sum(row.taxonomy_valid for row in rows),
        "attribution_assessed_attempts": len(assessed),
        "independent_question_groups": len(groups),
        "candidate_matches": matches,
        "candidate_covered": covered,
        "attempt_agreement": _ratio(matches, len(assessed)),
        "coverage": _ratio(covered, len(assessed)),
        "conditional_agreement": _ratio(matches, covered),
        "question_weighted_agreement": mean(
            mean(float(row.candidate_match is True) for row in group) for group in groups.values()
        )
        if groups
        else None,
        "question_weighted_coverage": mean(
            mean(float(row.candidate_coverage) for row in group) for group in groups.values()
        )
        if groups
        else None,
        "single_correction_covered": sum(row.single_correction_coverage for row in assessed),
        "correction_location_overlap": sum(
            row.correction_location_overlap is True for row in assessed
        ),
        "correction_semantic_validity": "unassessed_by_single_location_references",
        "secondary_overlap": {
            name: {
                "matches": sum(getattr(row, name) is True for row in rows),
                "assessed_attempts": sum(getattr(row, name) is not None for row in rows),
            }
            for name in ("top_three_match", "first_error_overlap", "inventory_overlap")
        },
        "taxonomy": taxonomy_summary(rows),
    }

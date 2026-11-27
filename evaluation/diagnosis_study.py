"""Freeze, record and replay a paired diagnostic-rubric comparison."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sqlite3
from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
from statistics import mean
from typing import Literal

from evaluation.attribution import AttributionCase, load_cases, select_pilot
from evaluation.attribution import make_request as baseline_request
from evaluation.diagnosis import (
    RUBRIC_VERSION,
    TAXONOMY_VERSION,
    ClosedModel,
    Diagnosis,
    DiagnosticTrace,
    StepId,
)
from evaluation.diagnosis import make_request as diagnostic_request
from evaluation.diagnosis_scoring import (
    DiagnosticReference,
    DiagnosticScore,
    score_baseline,
    score_diagnosis,
    summarize,
)
from evaluation.pilot import percentile
from evaluation.recording import (
    ENDPOINT,
    Journal,
    JudgeRequest,
    RecordingError,
    canonical,
    digest,
    reported_tokens,
    token_bound,
)
from evaluation.rubric_cohort import select_validation

ROOT = Path("experiments/e010-diagnostic-judge")
SOURCES = (
    "evaluation/diagnosis.py",
    "evaluation/diagnosis_scoring.py",
    "evaluation/diagnosis_study.py",
    "evaluation/attribution.py",
    "evaluation/recording.py",
    "evaluation/rubric_cohort.py",
    "evaluation/pilot.py",
    "pyproject.toml",
    "uv.lock",
    "experiments/e010-diagnostic-judge/README.md",
    "experiments/e010-diagnostic-judge/config.yaml",
)
COHORT_SEED = 20260915


class BaselineJudgment(ClosedModel):
    """Validate the original required fields instead of accepting partial JSON."""

    agent: str
    step: StepId
    reason: str


@dataclass(frozen=True)
class Trial:
    """One paired input with scoring references outside the request."""

    trace: DiagnosticTrace
    reference: DiagnosticReference
    method: Literal["baseline", "diagnostic"]
    request: JudgeRequest
    namespace: str

    @property
    def identity(self) -> str:
        """A fresh request identity fixed by the study namespace, method and case."""
        return f"{self.namespace}/{self.method}/{self.trace.id}"


def question_groups(cases: tuple[AttributionCase, ...], corpus: Path) -> dict[str, str]:
    """Connect source question IDs or normalized text before partition selection."""
    parent = {case.id: case.id for case in cases}

    def find(identifier: str) -> str:
        while parent[identifier] != identifier:
            parent[identifier] = parent[parent[identifier]]
            identifier = parent[identifier]
        return identifier

    seen: dict[tuple[str, str], str] = {}
    for case in cases:
        source = json.loads((corpus / "Who&When" / case.id).read_text())
        keys = (
            ("source_id", str(source["question_ID"])),
            ("text", " ".join(case.question.split()).casefold()),
        )
        for key in keys:
            if key in seen:
                parent[find(case.id)] = find(seen[key])
            else:
                seen[key] = case.id
    grouped: dict[str, list[str]] = defaultdict(list)
    for case in cases:
        grouped[find(case.id)].append(case.id)
    return {
        identifier: digest(canonical(sorted(members)))
        for members in grouped.values()
        for identifier in members
    }


def select_cases(
    corpus: Path, *, cohort: Literal["development", "heldout"], per_stratum: int
) -> tuple[tuple[AttributionCase, ...], dict[str, object]]:
    """Select without predictions, excluding all e003-e006 exposures for held-out use."""
    if per_stratum < 1:
        raise ValueError("per-stratum case count must be positive")
    cases = load_cases(corpus)
    groups = question_groups(cases, corpus)
    development = select_pilot(cases)
    previous, _ = select_validation(corpus, 15)
    prior = {case.id for case in development + previous} | {
        "Algorithm-Generated/1.json",
        "Hand-Crafted/1.json",
    }
    excluded = {groups[identifier] for identifier in prior}
    excluded |= {groups[case.id] for case in cases if not case.consistent}
    if cohort == "development":
        if per_stratum != 3:
            raise ValueError("development uses the six original traces, three per stratum")
        selected = list(development)
    else:
        used = set(excluded)
        selected = []
        for stratum in ("Hand-Crafted", "Algorithm-Generated"):
            candidates = sorted(
                (case for case in cases if case.stratum == stratum and case.consistent),
                key=lambda case: (digest("diagnostic-holdout-v1:" + groups[case.id]), case.id),
            )
            count = 0
            for case in candidates:
                if groups[case.id] in used:
                    continue
                selected.append(case)
                used.add(groups[case.id])
                count += 1
                if count == per_stratum:
                    break
            if count != per_stratum:
                raise ValueError("not enough unexposed independent question groups")
    selected = [replace(case, group=groups[case.id]) for case in selected]
    audit: dict[str, object] = {
        "cohort": cohort,
        "source_cases": len(cases),
        "question_groups": len(set(groups.values())),
        "excluded_groups": sorted(excluded),
        "previously_inspected_cases": sorted(prior),
        "selected": [
            {
                "id": case.id,
                "group": case.group,
                "stratum": case.stratum,
                "sha256": case.source_sha256,
            }
            for case in selected
        ],
    }
    return tuple(selected), audit


def build_trials(cases: tuple[AttributionCase, ...], namespace: str) -> tuple[Trial, ...]:
    """Pair a fresh baseline and diagnostic request on exactly the same conversations."""
    if not namespace or any(
        char not in "abcdefghijklmnopqrstuvwxyz0123456789-_" for char in namespace
    ):
        raise ValueError("namespace must use lowercase letters, numbers, hyphens or underscores")
    pairs: list[tuple[Trial, ...]] = []
    for case in cases:
        trace = DiagnosticTrace.from_case(case)
        reference = DiagnosticReference((case.agent, case.step), "Original Who&When annotation")
        baseline = Trial(
            trace, reference, "baseline", baseline_request(case, "gpt-6-astra"), namespace
        )
        diagnostic = Trial(trace, reference, "diagnostic", diagnostic_request(trace), namespace)
        pair = (baseline, diagnostic)
        pairs.append(pair if int(digest(namespace + case.group), 16) % 2 else pair[::-1])
    pairs.sort(key=lambda pair: digest(namespace + ":dispatch:" + pair[0].trace.group))
    return tuple(trial for pair in pairs for trial in pair)


def _preserve(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"frozen artifact differs: {path.name}")
    else:
        with path.open("xb") as stream:
            stream.write(data)


def prepare(trials: tuple[Trial, ...], audit: dict[str, object], folder: Path) -> dict[str, object]:
    """Preserve exact source bytes, inputs and request hashes before any dispatch."""
    sources = {name: hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in SOURCES}
    manifest: dict[str, object] = {
        "rubric_version": RUBRIC_VERSION,
        "taxonomy_version": TAXONOMY_VERSION,
        "source_sha256": sources,
        "selection": audit,
        "trials": [
            {
                "identity": trial.identity,
                "method": trial.method,
                "request_sha256": digest(canonical(trial.request.body())),
            }
            for trial in trials
        ],
    }
    for name in SOURCES:
        _preserve(folder / "source" / name, Path(name).read_bytes())
    _preserve(
        folder / "requests.json",
        (
            canonical(
                [{"identity": trial.identity, "request": trial.request.body()} for trial in trials]
            )
            + "\n"
        ).encode(),
    )
    _preserve(
        folder / "references.json",
        (
            canonical(
                [
                    {
                        "id": trial.trace.id,
                        "group": trial.trace.group,
                        "agent_step": trial.reference.attribution,
                        "source": trial.reference.attribution_source,
                    }
                    for trial in trials
                    if trial.method == "diagnostic"
                ]
            )
            + "\n"
        ).encode(),
    )
    _preserve(folder / "manifest.json", (canonical(manifest) + "\n").encode())
    return manifest


def _attempt_status(journal: Journal, recording_id: str) -> tuple[str, str | None, bool] | None:
    """Read a persisted attempt and whether its reported tokens passed their bound.

    The comparison is recomputed from the stored request and response, so
    collection and replay apply the same check.
    """
    with sqlite3.connect(journal.path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        db.execute("PRAGMA query_only=ON")
        row = db.execute(
            "SELECT status,error,request,response FROM calls WHERE id=?", (recording_id,)
        ).fetchone()
    if row is None:
        return None
    status, error, request, response = row
    reported = reported_tokens(json.loads(response)) if status == "received" else None
    return status, error, reported is not None and reported > token_bound(request)


def _check_accounting(status: tuple[str, str | None, bool] | None) -> None:
    if status is not None and status[2]:
        raise RecordingError(
            "provider usage exceeded reservation; study requires accounting review"
        )


def evaluate(
    trial: Trial, journal: Journal, *, record: bool
) -> tuple[DiagnosticScore, dict[str, object]]:
    """Retain unsuccessful requests and never convert inventory matches to primary matches."""
    prediction: Diagnosis | None = None
    baseline: tuple[str, int] | None = None
    failure = None
    recording_id = digest(canonical([ENDPOINT, canonical(trial.request.body()), trial.identity]))
    observation: dict[str, object] = {
        "identity": trial.identity,
        "recording_id": recording_id,
        "prediction": None,
    }
    try:
        response = journal.record(trial.request, replicate=trial.identity, replay_only=not record)
        _check_accounting(_attempt_status(journal, recording_id))
        observation.update(recording_id=response.recording_id, usage=response.payload.get("usage"))
        text = response.output_text()
        if trial.method == "diagnostic":
            prediction = Diagnosis.model_validate_json(text)
            observation["prediction"] = prediction.model_dump()
        else:
            parsed_baseline = BaselineJudgment.model_validate_json(text)
            observation["prediction"] = parsed_baseline.model_dump()
            baseline = parsed_baseline.agent, parsed_baseline.step
    except RecordingError as error:
        if "integrity check failed" in str(error):
            raise
        persisted = _attempt_status(journal, recording_id)
        if persisted is None:
            # Cap/key/replay misses without a persisted attempt are not model outcomes.
            raise
        _check_accounting(persisted)
        status, recorded_error, _ = persisted
        if status == "received":
            failure = str(error)
        else:
            # Journal.record reports different live/replay exceptions for the same failure.
            failure = f"recorded_attempt_{status}: {recorded_error or 'outcome_unknown'}"
    except ValueError as error:
        failure = type(error).__name__
    observation["failure"] = failure
    if trial.method == "baseline":
        row = score_baseline(trial.trace, baseline, trial.reference)
    else:
        row = score_diagnosis(trial.trace, prediction, trial.reference, failure=failure)
    return row, observation


def paired_summary(rows: list[DiagnosticScore], *, resamples: int = 10000) -> dict[str, object]:
    """Resample whole questions within strata; invalid/abstained attempts score zero."""
    pairs: dict[str, dict[str, DiagnosticScore]] = defaultdict(dict)
    for row in rows:
        if row.method in pairs[row.group]:
            raise ValueError("duplicate method in a question pair")
        pairs[row.group][row.method] = row
    strata: dict[str, list[float]] = defaultdict(list)
    for pair in pairs.values():
        if set(pair) != {"baseline", "diagnostic"}:
            raise ValueError("paired analysis requires every declared method attempt")
        old, new = pair["baseline"], pair["diagnostic"]
        if old.case != new.case or old.stratum != new.stratum:
            raise ValueError("paired methods must share the exact case and stratum")
        if old.candidate_match is None or new.candidate_match is None:
            raise ValueError("paired attribution requires reference labels")
        strata[old.stratum].append(float(new.candidate_match) - float(old.candidate_match))
    if not pairs or resamples < 1:
        raise ValueError("paired analysis needs observations and positive resample count")
    rng = random.Random(COHORT_SEED)
    draws = sorted(
        mean(rng.choice(values) for values in strata.values() for _ in values)
        for _ in range(resamples)
    )
    return {
        "independent_question_groups": len(pairs),
        "difference": mean(value for values in strata.values() for value in values),
        "interval_95": [percentile(draws, 0.025), percentile(draws, 0.975)],
        "degenerate_interval": draws[0] == draws[-1],
        "resampling_unit": "question_with_paired_methods_within_source_stratum",
        "bootstrap_seed": COHORT_SEED,
        "bootstrap_samples": resamples,
    }


def snapshot_journal(source: Path, destination: Path) -> None:
    """Copy a consistent completed journal without mutating its live source."""
    if destination.exists():
        raise ValueError("journal snapshot already exists")
    with sqlite3.connect(source.resolve().as_uri() + "?mode=ro", uri=True) as original:
        original.execute("PRAGMA query_only=ON")
        with sqlite3.connect(destination) as target:
            original.backup(target)


def main() -> None:
    """Prepare or replay by default; live collection requires the existing shared journal."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--namespace", required=True)
    parser.add_argument("--cohort", choices=["development", "heldout"], default="development")
    parser.add_argument("--per-stratum", type=int, default=3)
    parser.add_argument("--journal", type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--cap-tokens", type=int, help="token cap of the shared journal")
    args = parser.parse_args()
    if args.prepare_only and args.record:
        parser.error("prepare-only and record are mutually exclusive")
    if args.record and args.cap_tokens is None:
        parser.error("live calls require --cap-tokens, the shared journal's token cap")
    cases, audit = select_cases(args.corpus, cohort=args.cohort, per_stratum=args.per_stratum)
    trials = build_trials(cases, args.namespace)
    prepare(trials, audit, args.folder)
    if args.journal is not None and not args.journal.is_file():
        parser.error("use an existing journal; a second token ledger cannot be created here")
    if args.record and (args.journal is None or args.journal.name != "calibration.sqlite"):
        parser.error("live calls require the existing shared calibration.sqlite journal")
    journal = (
        Journal(args.journal, cap_tokens=args.cap_tokens) if args.journal is not None else None
    )
    if journal is not None:
        projected: int | None = None
        fits = True
        if args.cap_tokens is not None:
            projected, fits = journal.fits([(trial.request, trial.identity) for trial in trials])
        print(
            canonical({"accounting": journal.summary(), "projected_total_upper_tokens": projected}),
            flush=True,
        )
        if args.record and not fits:
            raise RecordingError("the full prespecified study does not fit the shared token cap")
    if args.prepare_only:
        print(canonical({"prepared_requests": len(trials), "cohort": args.cohort}), flush=True)
        return
    if journal is None:
        parser.error("replay or collection requires an existing journal")
    rows = []
    observations = []
    for index, trial in enumerate(trials):
        row, observation = evaluate(trial, journal, record=args.record)
        rows.append(row)
        observations.append(observation)
        print(
            canonical(
                {
                    "completed": index + 1,
                    "total": len(trials),
                    "method": trial.method,
                    "coherent": row.coherent,
                }
            ),
            flush=True,
        )
    report = {
        "cohort": args.cohort,
        "status": "development_diagnostic"
        if args.cohort == "development"
        else "heldout_reference_agreement",
        "sample_size_classification": "small_diagnostic"
        if args.per_stratum < 10
        else "reference_agreement_study",
        "methods": {
            method: summarize([row for row in rows if row.method == method])
            for method in ("baseline", "diagnostic")
        },
        "paired": paired_summary(rows),
        "semantic_correction_validation": "not_assessed_by_single_location_reference",
        "mast_validation": "unassessed_without_independent_final_taxonomy_labels",
    }
    for name, value in (
        ("scores.json", [row.to_dict() for row in rows]),
        ("judgments.json", observations),
        ("summary.json", report),
    ):
        _preserve(args.folder / name, (canonical(value) + "\n").encode())
    if args.record and not (args.folder / "calls-recorded.sqlite").exists():
        snapshot_journal(args.journal, args.folder / "calls-recorded.sqlite")


if __name__ == "__main__":
    main()

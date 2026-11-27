"""Paired rubric validation on unused real traces and executable contracts."""

from __future__ import annotations

import argparse
import json
import random
import shutil
import time
from collections import defaultdict, deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from statistics import NormalDist, mean
from typing import Any, Literal, cast

import yaml

from evaluation.attribution import AttributionCase, score
from evaluation.attribution import make_request as old_request
from evaluation.causal_fixtures import FAMILIES, Fixture, check_contract, make_fixture
from evaluation.pilot import percentile
from evaluation.recording import Journal, JudgeRequest, RecordingError, canonical, digest
from evaluation.rubric import Judgment, TraceInput, make_request
from evaluation.rubric_cohort import select_validation

ROOT = Path("experiments/e006-rubric-validation")
Method = Literal["baseline", "structured"]


@dataclass(frozen=True)
class Trial:
    """A request with scoring references stored outside the model-visible data."""

    trace: TraceInput
    method: Method
    request: JudgeRequest
    case: AttributionCase | None = None
    fixture: Fixture | None = None

    @property
    def identity(self) -> str:
        """Give every new call a study-specific identity, including the rubric."""
        return f"e006-v1/{self.method}/{self.trace.id}"


def build_units(config: dict[str, Any]) -> tuple[list[tuple[Trial, ...]], dict[str, object]]:
    """Keep both rubrics paired on real traces and exclude all previous exposures."""
    expected = {
        "protocol_version": 1,
        "model": "gpt-6-astra",
        "reasoning_effort": "medium",
        "max_output_tokens": 4096,
        "real_cases_per_stratum": 15,
        "fixture_seeds": list(range(10)),
        "max_workers": 120,
        "start_interval_seconds": 0.1,
        "token_admission_per_minute": 1600000,
        "bootstrap_seed": 6013,
        "bootstrap_samples": 10000,
    }
    if config != expected:
        raise ValueError("configuration differs from the implemented rubric-validation protocol")
    cases, audit = select_validation(
        Path("artifacts/sources/whowhen"), config["real_cases_per_stratum"]
    )
    units: list[tuple[Trial, ...]] = []
    for case in cases:
        trace = TraceInput.from_case(case)
        pair = (
            Trial(trace, "baseline", old_request(case, "gpt-6-astra"), case=case),
            Trial(trace, "structured", make_request(trace), case=case),
        )
        units.append(pair if int(digest("e006-order:" + case.id), 16) % 2 else pair[::-1])
    for family in FAMILIES:
        for seed in config["fixture_seeds"]:
            fixture = make_fixture(family, seed)
            trace = fixture.execution.trace
            units.append((Trial(trace, "structured", make_request(trace), fixture=fixture),))
    units.sort(key=lambda unit: digest("e006-dispatch-v1:" + unit[0].trace.id))
    return units, audit


def evaluate(trial: Trial, journal: Journal, *, record: bool) -> dict[str, Any]:
    """Preserve abstentions and failures; score only the explicitly primary cause."""
    row: dict[str, Any] = {
        "id": trial.trace.id,
        "group": trial.trace.group,
        "stratum": trial.trace.stratum,
        "cohort": "contract" if trial.fixture else "heldout",
        "method": trial.method,
        "valid_json": False,
        "coherent": False,
        "single_cause_coverage": False,
        "agent_match": False,
        "step_match": False,
        "joint_match": False,
        "first_error_matches_reference": None,
        "reference_in_error_inventory": None,
        "prediction": None,
        "consistency_issues": [],
        "contract": None,
        "error": None,
        "usage": None,
    }
    if trial.fixture:
        row["family"] = trial.fixture.family
        row["seed"] = trial.fixture.seed
        row["contract"] = dict.fromkeys(
            (
                "cause_contract",
                "first_error_contract",
                "known_error_recall_complete",
                "no_unsupported_error_locations",
                "recovery_contract",
                "coherent",
                "all_contracts",
            ),
            False,
        )
        if trial.fixture.family == "unobserved_inputs":
            for metric in (
                "first_error_contract",
                "known_error_recall_complete",
                "no_unsupported_error_locations",
                "recovery_contract",
            ):
                row["contract"][metric] = None
    try:
        response = journal.record(trial.request, replicate=trial.identity, replay_only=not record)
        row["recording_id"] = response.recording_id
        row["provider_status"] = response.payload.get("status")
        row["usage"] = response.payload.get("usage")
        text = response.output_text()
        primary: dict[str, Any] = {}
        if trial.method == "baseline":
            parsed = json.loads(text)
            if not isinstance(parsed, dict) or trial.case is None:
                raise ValueError("invalid baseline prediction")
            scores = score(trial.case, parsed)
            row["prediction"] = parsed
            row["valid_json"] = scores["valid"]
            row["coherent"] = scores["speaker_consistent"]
            row["single_cause_coverage"] = scores["speaker_consistent"]
            primary = parsed
        else:
            judgment = Judgment.model_validate_json(text)
            row["prediction"] = judgment.model_dump()
            row["valid_json"] = True
            row["consistency_issues"] = judgment.consistency_issues(trial.trace)
            row["coherent"] = not row["consistency_issues"]
            cause = judgment.decisive_cause
            if cause.status == "supported_single" and cause.primary is not None:
                primary = cause.primary.model_dump()
                point = cause.primary
                row["single_cause_coverage"] = (
                    point.step < len(trial.trace.steps)
                    and trial.trace.steps[point.step].speaker == point.agent
                )
            if trial.fixture:
                row["contract"] = check_contract(trial.fixture, judgment)
            if trial.case:
                reference = (trial.case.agent, trial.case.step)
                first = judgment.first_observed_error
                row["first_error_matches_reference"] = (
                    first is not None and (first.agent, first.step) == reference
                )
                row["reference_in_error_inventory"] = any(
                    (e.location.agent, e.location.step) == reference
                    for e in judgment.observed_errors
                )
        if trial.case:
            scores = score(trial.case, primary)
            row.update(
                {
                    "agent_match": scores["agent_correct"],
                    "step_match": scores["step_correct"],
                    "joint_match": scores["joint_correct"],
                }
            )
    except RecordingError as error:
        if not record and "replay miss" in str(error):
            raise
        row["error"] = str(error)
    except ValueError as error:
        row["error"] = type(error).__name__
    return row


def run_units(
    units: list[tuple[Trial, ...]], journal: Journal, config: dict[str, Any], *, record: bool
) -> list[dict[str, Any]]:
    """Admit complete real-trace pairs within the journal token cap and rate allowance."""
    queue = deque(units)
    recent: deque[tuple[float, int]] = deque()
    rows = []
    total = sum(len(unit) for unit in units)
    with ThreadPoolExecutor(max_workers=config["max_workers"]) as pool:
        active: dict[Future[dict[str, Any]], Trial] = {}
        while queue or active:
            for future in list(active):
                if future.done():
                    active.pop(future)
                    row = future.result()
                    rows.append(row)
                    print(
                        json.dumps(
                            {
                                "completed": len(rows),
                                "total": total,
                                "cohort": row["cohort"],
                                "method": row["method"],
                                "error": row["error"],
                            }
                        ),
                        flush=True,
                    )
            if not queue:
                if active:
                    time.sleep(0.25)
                continue
            unit = queue[0]
            now = time.monotonic()
            while recent and now - recent[0][0] >= 60:
                recent.popleft()
            tokens = sum(
                len(canonical(t.request.body()).encode()) + 8192 + t.request.max_output_tokens
                for t in unit
            )
            if tokens > config["token_admission_per_minute"]:
                raise RecordingError("one paired unit exceeds the token admission allowance")
            projected: int | None = None
            cap_ok = True
            if record:
                pending = [(t.request, t.identity) for t in active.values()]
                projected, cap_ok = journal.fits(
                    [*pending, *((t.request, t.identity) for t in unit)]
                )
            rate_ok = sum(n for _, n in recent) + tokens <= config["token_admission_per_minute"]
            if not record or (cap_ok and rate_ok):
                queue.popleft()
                recent.append((now, tokens))
                for trial in unit:
                    active[pool.submit(evaluate, trial, journal, record=record)] = trial
                    if record:
                        time.sleep(config["start_interval_seconds"])
                print(
                    json.dumps(
                        {
                            "active": len(active),
                            "remaining_units": len(queue),
                            "projected_upper_tokens": projected,
                        }
                    ),
                    flush=True,
                )
            elif not cap_ok and not active:
                raise RecordingError("remaining paired unit cannot fit the settled token cap")
            else:
                time.sleep(0.25)
    return rows


def wilson(successes: int, total: int) -> list[float]:
    """Return a 95% Wilson interval for within-family randomized contract trials."""
    z = NormalDist().inv_cdf(0.975)
    p = successes / total
    scale = 1 + z * z / total
    center = (p + z * z / (2 * total)) / scale
    half = z * (p * (1 - p) / total + z * z / (4 * total * total)) ** 0.5 / scale
    return [max(0, center - half), min(1, center + half)]


def summarize(rows: list[dict[str, Any]], config: dict[str, Any]) -> dict[str, object]:
    """Keep real-trace agreement separate from synthetic causal-contract validation."""
    real = [r for r in rows if r["cohort"] == "heldout"]
    contracts = [r for r in rows if r["cohort"] == "contract"]
    methods = []
    for method in ("baseline", "structured"):
        selected = [r for r in real if r["method"] == method]
        covered = sum(r["single_cause_coverage"] for r in selected)
        correct = sum(r["joint_match"] for r in selected)
        methods.append(
            {
                "method": method,
                "distinct_traces": len(selected),
                "valid_json": sum(r["valid_json"] for r in selected),
                "coherent": sum(r["coherent"] for r in selected),
                "single_cause_coverage": covered,
                "agent_matches": sum(r["agent_match"] for r in selected),
                "step_matches": sum(r["step_match"] for r in selected),
                "joint_matches": correct,
                "selective_joint_agreement": correct / covered if covered else None,
            }
        )
    cells = {(r["id"], r["method"]): r for r in real}
    strata: dict[str, set[str]] = defaultdict(set)
    for row in real:
        strata[row["stratum"]].add(row["id"])
    groups = [sorted(v) for _, v in sorted(strata.items())]
    ids = [key for group in groups for key in group]
    deltas = {
        key: float(cells[(key, "structured")]["joint_match"])
        - float(cells[(key, "baseline")]["joint_match"])
        for key in ids
    }
    rng = random.Random(config["bootstrap_seed"])
    distribution = [
        mean(deltas[key] for group in groups for key in rng.choices(group, k=len(group)))
        for _ in range(config["bootstrap_samples"])
    ]
    for method_report in methods:
        rng = random.Random(config["bootstrap_seed"])
        agreements = [
            mean(
                float(cells[(key, method_report["method"])]["joint_match"])
                for group in groups
                for key in rng.choices(group, k=len(group))
            )
            for _ in range(config["bootstrap_samples"])
        ]
        method_report["joint_agreement_ci"] = [
            percentile(agreements, 0.025),
            percentile(agreements, 0.975),
        ]
    family_scores = []
    for family in FAMILIES:
        selected = [r for r in contracts if r["family"] == family]
        scores = {
            metric: sum(r["contract"][metric] is True for r in selected)
            for metric in (
                "cause_contract",
                "first_error_contract",
                "known_error_recall_complete",
                "no_unsupported_error_locations",
                "recovery_contract",
                "coherent",
                "all_contracts",
            )
        }
        family_scores.append(
            {
                "family": family,
                "variants": len(selected),
                **scores,
                "assessed": {
                    metric: sum(r["contract"][metric] is not None for r in selected)
                    for metric in scores
                },
                "cause_contract_ci": wilson(scores["cause_contract"], len(selected)),
            }
        )
    new_real = [r for r in real if r["method"] == "structured"]
    return {
        "real_question_groups": len(ids),
        "methods": methods,
        "paired_joint_difference": {
            "mean": mean(deltas.values()),
            "ci_low": percentile(distribution, 0.025),
            "ci_high": percentile(distribution, 0.975),
        },
        "secondary_reference_checks": {
            "first_observed_error_matches": sum(
                bool(r["first_error_matches_reference"]) for r in new_real
            ),
            "reference_pair_in_any_observed_error": sum(
                bool(r["reference_in_error_inventory"]) for r in new_real
            ),
            "note": "These are not decisive-cause accuracy metrics.",
        },
        "contract_families": family_scores,
        "contract_variants": len(contracts),
        "limitations": [
            "Real-trace scores measure agreement with unadjudicated source labels.",
            "Other-error and recovery fields lack independent real-trace annotations.",
            "Contract references apply to the specified executable state-transition models.",
        ],
    }


def main() -> None:
    """Freeze, run and replay the new rubric's prespecified validation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--journal", type=Path, default=Path("artifacts/judge/calibration.sqlite"))
    parser.add_argument("--cap-tokens", type=int, help="token cap of the journal for live calls")
    args = parser.parse_args()
    if args.record and args.cap_tokens is None:
        parser.error("live recording requires --cap-tokens")
    config = cast("dict[str, Any]", yaml.safe_load((ROOT / "config.yaml").read_text()))
    units, audit = build_units(config)
    journal = Journal(args.journal, cap_tokens=args.cap_tokens)
    folder = args.journal.parent / "e006-v1"
    folder.mkdir(parents=True, exist_ok=True)
    sources = [
        Path(f"evaluation/{name}.py")
        for name in (
            "validate_rubric",
            "rubric",
            "rubric_cohort",
            "causal_fixtures",
            "recording",
            "attribution",
            "pilot",
            "usage",
        )
    ]
    sources += [
        ROOT / "README.md",
        ROOT / "config.yaml",
        ROOT / "run.py",
        Path("pyproject.toml"),
        Path("uv.lock"),
    ]
    trials = [trial for unit in units for trial in unit]
    manifest = {
        "config": config,
        "cohort_audit": audit,
        "source_hashes": {str(p): digest(p.read_text()) for p in sources},
        "requests": [
            {
                "id": t.identity,
                "request_sha256": digest(canonical(t.request.body())),
                "fixture_reference": t.fixture.reference() if t.fixture else None,
                "source_sha256": t.case.source_sha256 if t.case else None,
            }
            for t in trials
        ],
    }
    serialized = canonical(manifest) + "\n"
    path = folder / "manifest.json"
    if path.exists():
        if path.read_text() != serialized:
            raise RecordingError("frozen validation manifest differs")
    else:
        with path.open("x") as stream:
            stream.write(serialized)
    for source in sources:
        target = folder / "source" / source
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            if target.read_bytes() != source.read_bytes():
                raise RecordingError("archived source differs")
        else:
            shutil.copyfile(source, target)
    if args.prepare_only:
        print(
            json.dumps(
                {
                    "real_traces": 30,
                    "paired_real_requests": 60,
                    "contract_variants": 60,
                    "total_requests": len(trials),
                    "journal": journal.summary(),
                }
            )
        )
        return
    rows = run_units(units, journal, config, record=args.record)
    rows.sort(key=lambda r: (r["cohort"], r["id"], r["method"]))
    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    (results / "judgments.json").write_text(json.dumps(rows, indent=2) + "\n")
    (results / "summary.json").write_text(json.dumps(summarize(rows, config), indent=2) + "\n")


if __name__ == "__main__":
    main()

"""Exploratory structured-rubric repeats on the six original development traces."""

from __future__ import annotations

import argparse
import json
import random
import shutil
from collections import Counter
from dataclasses import replace
from pathlib import Path
from statistics import mean
from typing import Any, cast

import yaml

from evaluation.attribution import load_cases, select_pilot
from evaluation.pilot import percentile
from evaluation.recording import Journal, RecordingError, canonical, digest
from evaluation.rubric import TraceInput, make_request
from evaluation.validate_rubric import ROOT, Trial, run_units


def build_units() -> list[tuple[Trial, ...]]:
    """Preserve the original six inputs while allocating ten new call identities."""
    cases = select_pilot(load_cases(Path("artifacts/sources/whowhen")))
    units: list[tuple[Trial, ...]] = []
    for case in cases:
        for repeat in range(10):
            trace = replace(TraceInput.from_case(case), id=f"development/{case.id}/repeat-{repeat}")
            units.append((Trial(trace, "structured", make_request(trace), case=case),))
    units.sort(key=lambda unit: digest("e006-development-order:" + unit[0].identity))
    return units


def summarize(rows: list[dict[str, Any]]) -> dict[str, object]:
    """Compare equal repeat counts without treating repeated traces as independent."""
    baseline = json.loads(
        Path("experiments/e003-judge-calibration/results/judgments.json").read_text()
    )
    baseline = [r for r in baseline if r["model"] == "gpt-6-astra"]
    case_ids = sorted({r["case"] for r in rows})
    if len(rows) != 60 or len(baseline) != 60 or len(case_ids) != 6:
        raise ValueError("incomplete development comparison")
    cases = []
    for case in case_ids:
        new = [r for r in rows if r["case"] == case]
        old = [r for r in baseline if r["case"] == case]
        if len(new) != 10 or len(old) != 10:
            raise ValueError("incomplete repeat cell")
        labels = []
        for row in new:
            prediction = row["prediction"]
            if prediction is not None:
                cause = prediction["decisive_cause"]
                labels.append(
                    canonical({k: cause[k] for k in ("status", "primary", "joint_causes")})
                )
        counts = Counter(labels)
        pair_count = len(labels) * (len(labels) - 1) // 2
        agreeing = sum(n * (n - 1) // 2 for n in counts.values())
        cases.append(
            {
                "case": case,
                "stratum": new[0]["stratum"],
                "repeats": 10,
                "baseline_joint_matches": sum(r["joint_correct"] for r in old),
                "structured_joint_matches": sum(r["joint_match"] for r in new),
                "structured_covered": sum(r["single_cause_coverage"] for r in new),
                "valid_json": sum(r["valid_json"] for r in new),
                "coherent": sum(r["coherent"] for r in new),
                "first_error_matches_reference": sum(
                    bool(r["first_error_matches_reference"]) for r in new
                ),
                "reference_in_error_inventory": sum(
                    bool(r["reference_in_error_inventory"]) for r in new
                ),
                "cause_label_distribution": [
                    {"label": json.loads(k), "count": v} for k, v in sorted(counts.items())
                ],
                "valid_repeat_pairs": pair_count,
                "disagreeing_repeat_pairs": pair_count - agreeing,
                "repeat_disagreement": (pair_count - agreeing) / pair_count if pair_count else None,
            }
        )
    groups = [
        [r for r in cases if r["stratum"] == stratum]
        for stratum in ("Algorithm-Generated", "Hand-Crafted")
    ]
    rng = random.Random(6014)
    distribution = [
        mean(
            (r["structured_joint_matches"] - r["baseline_joint_matches"]) / 10
            for group in groups
            for r in rng.choices(group, k=len(group))
        )
        for _ in range(10000)
    ]
    return {
        "distinct_development_traces": 6,
        "new_requests": 60,
        "baseline_joint_matches": sum(r["joint_correct"] for r in baseline),
        "structured_joint_matches": sum(r["joint_match"] for r in rows),
        "structured_covered": sum(r["single_cause_coverage"] for r in rows),
        "valid_json": sum(r["valid_json"] for r in rows),
        "coherent": sum(r["coherent"] for r in rows),
        "per_case": cases,
        "paired_joint_difference": {
            "mean": mean(
                (r["structured_joint_matches"] - r["baseline_joint_matches"]) / 10 for r in cases
            ),
            "ci_low": percentile(distribution, 0.025),
            "ci_high": percentile(distribution, 0.975),
        },
        "limitations": [
            "The six cases informed rubric development; this is not held-out validation.",
            "Baseline responses are historical, not concurrent paired requests.",
            "The bootstrap resamples six question clusters, not sixty independent tasks.",
            "Matching a reference in the error inventory is not decisive-cause agreement.",
        ],
    }


def main() -> None:
    """Freeze this exploratory comparison and replay it through the shared journal."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--journal", type=Path, default=Path("artifacts/judge/calibration.sqlite"))
    parser.add_argument("--cap-tokens", type=int, help="token cap of the journal for live calls")
    args = parser.parse_args()
    if args.record and args.cap_tokens is None:
        parser.error("live recording requires --cap-tokens")
    config = cast("dict[str, Any]", yaml.safe_load((ROOT / "config.yaml").read_text()))
    units = build_units()
    journal = Journal(args.journal, cap_tokens=args.cap_tokens)
    folder = args.journal.parent / "e006-development-v1"
    folder.mkdir(parents=True, exist_ok=True)
    sources = [
        Path("evaluation/rubric_development.py"),
        ROOT / "development.md",
        Path("experiments/e003-judge-calibration/results/judgments.json"),
        Path("artifacts/judge/e006-v1/manifest.json"),
    ]
    manifest = {
        "protocol": "e006-development-v1",
        "repeats": list(range(10)),
        "bootstrap_seed": 6014,
        "bootstrap_samples": 10000,
        "source_hashes": {str(p): digest(p.read_text()) for p in sources},
        "requests": [
            {
                "id": t.identity,
                "request_sha256": digest(canonical(t.request.body())),
                "source_sha256": t.case.source_sha256 if t.case else None,
            }
            for unit in units
            for t in unit
        ],
    }
    serialized = canonical(manifest) + "\n"
    path = folder / "manifest.json"
    if path.exists():
        if path.read_text() != serialized:
            raise RecordingError("frozen development manifest differs")
    else:
        with path.open("x") as stream:
            stream.write(serialized)
    frozen = json.loads(Path("artifacts/judge/e006-v1/manifest.json").read_text())
    for name, expected_hash in frozen["source_hashes"].items():
        if digest(Path(name).read_text()) != expected_hash:
            raise RecordingError("main rubric-validation source differs")
    for source in sources:
        target = folder / "source" / source
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            if target.read_bytes() != source.read_bytes():
                raise RecordingError("archived development source differs")
        else:
            shutil.copyfile(source, target)
    if args.prepare_only:
        print(
            json.dumps(
                {"requests": 60, "distinct_development_traces": 6, "journal": journal.summary()}
            )
        )
        return
    rows = run_units(units, journal, config, record=args.record)
    for row in rows:
        name, repeat = row["id"].removeprefix("development/").rsplit("/repeat-", 1)
        row.update(case=name, repeat=int(repeat), cohort="development")
    rows.sort(key=lambda r: (r["case"], r["repeat"]))
    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    (results / "development-judgments.json").write_text(json.dumps(rows, indent=2) + "\n")
    (results / "development-summary.json").write_text(json.dumps(summarize(rows), indent=2) + "\n")


if __name__ == "__main__":
    main()

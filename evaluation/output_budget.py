"""Maximum-effort token-cap sensitivity on the unchanged six-trace cohort."""

from __future__ import annotations

import argparse
import json
import random
import shutil
from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
from statistics import mean
from typing import Any, cast

import yaml

from evaluation.attribution import STRATA, load_cases, make_request, select_pilot
from evaluation.effort import EffortJob, baseline, dispatch, observe
from evaluation.pilot import METRICS, percentile
from evaluation.recording import Journal, RecordingError, canonical, digest

ROOT = Path("experiments/e005-judge-output-budget")


@dataclass(frozen=True)
class BudgetJob(EffortJob):
    """A distinct recording namespace for the changed output-token allowance."""

    @property
    def identity(self) -> str:
        """Keep this sensitivity study separate from the original capped calls."""
        return f"e005-v1/max-cap8192/{self.case.id}/{self.replicate}"


def summarize(rows: list[dict[str, Any]]) -> dict[str, object]:
    """Compare both caps with paired question-level uncertainty."""
    cells: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    strata: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        cells[(row["case"], row["output_cap"])].append(row)
        strata[row["stratum"]].add(row["case"])
    scores = {
        (case, cap): mean(float(r["joint_correct"]) for r in observations)
        for (case, cap), observations in cells.items()
    }
    groups = [sorted(strata[s]) for s in STRATA]
    ids = [case for group in groups for case in group]
    rng = random.Random(1847)
    distribution = []
    for _ in range(10000):
        sample = [case for group in groups for case in rng.choices(group, k=len(group))]
        distribution.append(mean(scores[(case, 8192)] - scores[(case, 4096)] for case in sample))
    low, high = percentile(distribution, 0.025), percentile(distribution, 0.975)
    totals = []
    per_task = []
    for cap in (4096, 8192):
        selected = [r for r in rows if r["output_cap"] == cap]
        totals.append(
            {
                "output_cap": cap,
                "requests": len(selected),
                "valid": sum(r["valid"] for r in selected),
                "exact_joint_matches": sum(r["joint_correct"] for r in selected),
                "output_tokens": sum(r.get("usage", {}).get("output_tokens", 0) for r in selected),
                "all_60_correct": len(selected) == 60 and all(r["joint_correct"] for r in selected),
            }
        )
        for case in ids:
            observations = cells[(case, cap)]
            per_task.append(
                {
                    "case": case,
                    "output_cap": cap,
                    "requests": len(observations),
                    **{metric: mean(float(r[metric]) for r in observations) for metric in METRICS},
                }
            )
    return {
        "question_groups": len(ids),
        "totals": totals,
        "per_task": per_task,
        "paired_joint_difference": {
            "mean": mean(scores[(case, 8192)] - scores[(case, 4096)] for case in ids),
            "ci_low": low,
            "ci_high": high,
            "degenerate_interval": low == high,
        },
        "limitation": "Exploratory output-cap follow-up on six previously examined tasks.",
    }


def main() -> None:
    """Record or replay the prespecified larger-cap comparison."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--journal", type=Path, default=Path("artifacts/judge/calibration.sqlite"))
    parser.add_argument("--cap-tokens", type=int, help="token cap of the journal for live calls")
    args = parser.parse_args()
    if args.record and args.cap_tokens is None:
        parser.error("live recording requires --cap-tokens")
    config = cast("dict[str, Any]", yaml.safe_load((ROOT / "config.yaml").read_text()))
    expected = {
        "protocol_version": 1,
        "model": "gpt-6-astra",
        "reasoning_effort": "max",
        "output_cap": 8192,
        "reference_output_cap": 4096,
        "replicates": list(range(10)),
        "max_workers": 60,
        "start_interval_seconds": 0.1,
        "token_admission_per_minute": 1600000,
    }
    if config != expected:
        raise ValueError("configuration differs from the output-cap protocol")
    cases = load_cases(Path("artifacts/sources/whowhen"))
    _, input_tokens = baseline(cases)
    previous = Journal(Path("artifacts/judge/calibration-e004-v1.sqlite"))
    historical = []
    jobs: list[EffortJob] = []
    for case in select_pilot(cases):
        for rep in config["replicates"]:
            request = replace(make_request(case, "gpt-6-astra"), reasoning="max")
            row = observe(EffortJob(case, request, rep), previous, record=False)
            row.update({"output_cap": 4096, "historical": True})
            historical.append(row)
            jobs.append(BudgetJob(case, replace(request, max_output_tokens=8192), rep))
    jobs.sort(key=lambda job: (job.replicate, digest("e005-dispatch:" + job.identity)))
    journal = Journal(args.journal, cap_tokens=args.cap_tokens)
    folder = args.journal.parent / "e005-v1"
    folder.mkdir(parents=True, exist_ok=True)
    sources = [
        Path("evaluation/output_budget.py"),
        Path("evaluation/effort.py"),
        Path("evaluation/recording.py"),
        Path("evaluation/attribution.py"),
        Path("evaluation/pilot.py"),
        Path("evaluation/usage.py"),
        ROOT / "README.md",
        ROOT / "config.yaml",
        Path("pyproject.toml"),
        Path("uv.lock"),
    ]
    manifest = {
        "config": config,
        "source_hashes": {str(p): digest(p.read_text()) for p in sources},
        "requests": [
            {
                "case": j.case.id,
                "identity": j.identity,
                "source_sha256": j.case.source_sha256,
                "request_sha256": digest(canonical(j.request.body())),
            }
            for j in jobs
        ],
    }
    serialized = canonical(manifest) + "\n"
    path = folder / "manifest.json"
    if path.exists():
        if path.read_text() != serialized:
            raise RecordingError("existing output-cap manifest differs")
    else:
        with path.open("x") as stream:
            stream.write(serialized)
    for source in sources:
        target = folder / "source" / source
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            if target.read_bytes() != source.read_bytes():
                raise RecordingError("archived source changed")
        else:
            shutil.copyfile(source, target)
    if args.prepare_only:
        print(
            json.dumps(
                {
                    "new_calls": len(jobs),
                    "previous_calls": len(historical),
                    "journal": journal.summary(),
                }
            )
        )
        return
    new = dispatch(jobs, journal, input_tokens, config, record=args.record)
    for row in new:
        row["output_cap"] = 8192
    rows = sorted([*historical, *new], key=lambda r: (r["case"], r["output_cap"], r["replicate"]))
    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    (results / "judgments.json").write_text(json.dumps(rows, indent=2) + "\n")
    (results / "summary.json").write_text(json.dumps(summarize(rows), indent=2) + "\n")


if __name__ == "__main__":
    main()

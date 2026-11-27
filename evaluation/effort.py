"""Higher-effort Astra judgments on a fixed cohort, with token-capped parallel dispatch."""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sqlite3
import time
from collections import Counter, defaultdict, deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import Any, Literal, cast

import yaml

from evaluation.attribution import (
    REVISION,
    STRATA,
    AttributionCase,
    load_cases,
    make_request,
    select_pilot,
)
from evaluation.pilot import METRICS, Job, evaluate_job, percentile
from evaluation.recording import Journal, RecordingError, canonical, digest

Effort = Literal["high", "xhigh", "max"]
EFFORTS: tuple[Effort, ...] = ("high", "xhigh", "max")
ROOT = Path("experiments/e004-judge-effort")


@dataclass(frozen=True)
class EffortJob(Job):
    """A fresh replication whose identity cannot reuse an earlier study's answer."""

    @property
    def identity(self) -> str:
        """Include experiment, effort, case and repetition in the recording name."""
        return f"e004-v1/{self.request.reasoning}/{self.case.id}/{self.replicate}"


def build_jobs(cases: tuple[AttributionCase, ...], config: dict[str, Any]) -> list[EffortJob]:
    """Validate the prospective protocol and construct all 180 requests."""
    expected = {
        "protocol_version": 1,
        "source_revision": REVISION,
        "model": "gpt-6-astra",
        "efforts": list(EFFORTS),
        "tasks_per_source_stratum": 3,
        "replicates": list(range(10)),
        "max_output_tokens": 4096,
        "max_workers": 180,
        "start_interval_seconds": 0.1,
        "bootstrap_seed": 20260915,
        "token_admission_per_minute": 1600000,
        "bootstrap_samples": 10000,
    }
    if config != expected:
        raise ValueError("configuration differs from the implemented effort protocol")
    selected = select_pilot(cases, config["tasks_per_source_stratum"])
    jobs = [
        EffortJob(case, replace(make_request(case, "gpt-6-astra"), reasoning=effort), rep)
        for case in selected
        for effort in EFFORTS
        for rep in config["replicates"]
    ]
    jobs.sort(key=lambda job: (job.replicate, digest("e004-dispatch-v1:" + job.identity)))
    return jobs


def observe(job: Job, journal: Journal, *, record: bool) -> dict[str, Any]:
    """Score a saved response while retaining its effort, usage and duration."""
    row = evaluate_job(job, journal, record=record)
    row.update(
        {
            "effort": job.request.reasoning,
            "historical": not isinstance(job, EffortJob),
            "elapsed_seconds": None,
        }
    )
    if "recording_id" in row:
        with sqlite3.connect(journal.path) as db:
            start, end = db.execute(
                "SELECT created,finished FROM calls WHERE id = ?", (row["recording_id"],)
            ).fetchone()
        row["elapsed_seconds"] = (
            datetime.fromisoformat(end) - datetime.fromisoformat(start)
        ).total_seconds()
    return row


def summarize(rows: list[dict[str, Any]], config: dict[str, Any]) -> dict[str, object]:
    """Compute task-level estimates and paired, stratified bootstrap differences."""
    cells: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    strata: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        cells[(row["case"], row["effort"])].append(row)
        strata[row["stratum"]].add(row["case"])
    values: dict[tuple[str, str, str], float] = {}
    per_task = []
    for (case, effort), observations in sorted(cells.items()):
        metrics = {metric: mean(float(r[metric]) for r in observations) for metric in METRICS}
        for metric, value in metrics.items():
            values[(case, effort, metric)] = value
        labels = Counter((r["agent"], r["step"]) for r in observations if r["valid"])
        valid_count = sum(labels.values())
        pairs = valid_count * (valid_count - 1) // 2
        matching_pairs = sum(n * (n - 1) // 2 for n in labels.values())
        per_task.append(
            {
                "case": case,
                "effort": effort,
                "requests": len(observations),
                **metrics,
                "label_variants": len(labels),
                "valid_repeat_pairs": pairs,
                "disagreeing_repeat_pairs": pairs - matching_pairs,
            }
        )
    rng = random.Random(config["bootstrap_seed"])
    source_groups = [sorted(strata[s]) for s in STRATA]
    task_ids = [case for group in source_groups for case in group]
    samples = [
        [case for group in source_groups for case in rng.choices(group, k=len(group))]
        for _ in range(config["bootstrap_samples"])
    ]
    estimates = []
    for metric in METRICS:
        for effort in ("medium", *EFFORTS, *(e + "_minus_medium" for e in EFFORTS)):

            def task_value(case: str, level: str = effort, name: str = metric) -> float:
                if level.endswith("_minus_medium"):
                    return (
                        values[(case, level.removesuffix("_minus_medium"), name)]
                        - values[(case, "medium", name)]
                    )
                return values[(case, level, name)]

            distribution = [mean(task_value(case) for case in sample) for sample in samples]
            low, high = percentile(distribution, 0.025), percentile(distribution, 0.975)
            estimates.append(
                {
                    "effort": effort,
                    "metric": metric,
                    "mean": mean(task_value(case) for case in task_ids),
                    "ci_low": low,
                    "ci_high": high,
                    "degenerate_interval": low == high,
                }
            )
    totals = []
    for effort in ("medium", *EFFORTS):
        selected = [r for r in rows if r["effort"] == effort]
        usage = [r["usage"] for r in selected if isinstance(r.get("usage"), dict)]
        elapsed = [
            float(r["elapsed_seconds"]) for r in selected if r["elapsed_seconds"] is not None
        ]
        totals.append(
            {
                "effort": effort,
                "requests": len(selected),
                "valid": sum(r["valid"] for r in selected),
                "exact_joint_matches": sum(r["joint_correct"] for r in selected),
                "output_tokens": sum(u["output_tokens"] for u in usage),
                "reasoning_tokens": sum(
                    u.get("output_tokens_details", {}).get("reasoning_tokens", 0) for u in usage
                ),
                "mean_elapsed_seconds": mean(elapsed) if elapsed else None,
            }
        )
    return {
        "question_groups": len(task_ids),
        "per_task": per_task,
        "estimates": estimates,
        "totals": totals,
        "limitation": "Exploratory follow-up on six previously examined tasks.",
    }


def save_manifest(jobs: list[EffortJob], config: dict[str, Any], folder: Path) -> None:
    """Freeze source hashes and all requests before dispatch."""
    paths = [
        Path("evaluation/effort.py"),
        Path("evaluation/attribution.py"),
        Path("evaluation/recording.py"),
        Path("evaluation/pilot.py"),
        Path("evaluation/usage.py"),
        ROOT / "README.md",
        ROOT / "config.yaml",
        Path("pyproject.toml"),
        Path("uv.lock"),
    ]
    frozen = {
        "config": config,
        "source_hashes": {str(p): digest(p.read_text()) for p in paths},
        "requests": [
            {
                "case": j.case.id,
                "group": j.case.group,
                "source_sha256": j.case.source_sha256,
                "effort": j.request.reasoning,
                "replicate": j.replicate,
                "identity": j.identity,
                "request_sha256": digest(canonical(j.request.body())),
            }
            for j in jobs
        ],
    }
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "manifest.json"
    serialized = canonical(frozen) + "\n"
    if path.exists():
        if path.read_text() != serialized:
            raise RecordingError("existing effort manifest differs")
    else:
        with path.open("x") as stream:
            stream.write(serialized)
    for source in paths:
        target = folder / "source" / source
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            if target.read_bytes() != source.read_bytes():
                raise RecordingError("archived source differs from the frozen manifest")
        else:
            shutil.copyfile(source, target)


def baseline(cases: tuple[AttributionCase, ...]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Replay the exact previous medium judgments and their measured input counts."""
    previous = Journal(Path("artifacts/judge/calibration-e003-initial-v1.sqlite"))
    rows = []
    input_tokens: dict[str, int] = {}
    for case in select_pilot(cases):
        for rep in range(10):
            row = observe(Job(case, make_request(case, "gpt-6-astra"), rep), previous, record=False)
            rows.append(row)
            input_tokens[case.id] = max(input_tokens.get(case.id, 0), row["usage"]["input_tokens"])
    return rows, input_tokens


def dispatch(
    jobs: list[EffortJob],
    journal: Journal,
    input_tokens: dict[str, int],
    config: dict[str, Any],
    *,
    record: bool,
) -> list[dict[str, Any]]:
    """Admit the largest in-flight set within the journal token cap and token pacing.

    Cap reservations use the journal's byte-based token bound. Rate pacing uses
    previous measured input counts plus 8,192 framing tokens and the entire
    output cap. Requests waiting for the cap are not failed observations and
    are not dispatched until reservations have settled. Replay admits every
    request without either check.
    """
    remaining = deque(jobs)
    recent: deque[tuple[float, int]] = deque()
    rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=config["max_workers"]) as executor:
        active: dict[Future[dict[str, Any]], EffortJob] = {}
        while remaining or active:
            for future in list(active):
                if not future.done():
                    continue
                active.pop(future)
                row = future.result()
                rows.append(row)
                print(
                    json.dumps(
                        {
                            "completed": len(rows),
                            "total": len(jobs),
                            "case": row["case"],
                            "effort": row["effort"],
                            "error": row["error"],
                        }
                    ),
                    flush=True,
                )
            if not remaining:
                if active:
                    time.sleep(0.25)
                continue
            job = remaining[0]
            now = time.monotonic()
            while recent and now - recent[0][0] >= 60:
                recent.popleft()
            tokens = input_tokens[job.case.id] + 8192 + job.request.max_output_tokens
            rate_ok = (
                sum(count for _, count in recent) + tokens <= config["token_admission_per_minute"]
            )
            projected: int | None = None
            cap_ok = True
            if record:
                pending_requests = [(j.request, j.identity) for j in active.values()]
                projected, cap_ok = journal.fits([*pending_requests, (job.request, job.identity)])
            if not record or (rate_ok and cap_ok):
                remaining.popleft()
                recent.append((now, tokens))
                active[executor.submit(observe, job, journal, record=record)] = job
                print(
                    json.dumps(
                        {
                            "started_or_replayed": len(jobs) - len(remaining),
                            "active": len(active),
                            "remaining": len(remaining),
                            "projected_upper_tokens": projected,
                        }
                    ),
                    flush=True,
                )
                if record:
                    time.sleep(config["start_interval_seconds"])
            elif not cap_ok and not active:
                raise RecordingError("remaining request cannot fit the settled token cap")
            else:
                time.sleep(0.25)
    return rows


def main() -> None:
    """Run the fixed-cohort effort sweep, with explicit live-recording selection."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--journal", type=Path, default=Path("artifacts/judge/calibration.sqlite"))
    parser.add_argument("--cap-tokens", type=int, help="token cap of the journal for live calls")
    args = parser.parse_args()
    if args.record and args.cap_tokens is None:
        parser.error("live recording requires --cap-tokens")
    config = cast("dict[str, Any]", yaml.safe_load((ROOT / "config.yaml").read_text()))
    cases = load_cases(Path("artifacts/sources/whowhen"))
    jobs = build_jobs(cases, config)
    journal = Journal(args.journal, cap_tokens=args.cap_tokens)
    old_rows, input_tokens = baseline(cases)
    save_manifest(jobs, config, args.journal.parent / "e004-v1")
    if args.prepare_only:
        print(
            json.dumps(
                {
                    "new_requests": len(jobs),
                    "historical_medium": len(old_rows),
                    "input_tokens": input_tokens,
                    "journal": journal.summary(),
                }
            )
        )
        return
    rows = [*old_rows, *dispatch(jobs, journal, input_tokens, config, record=args.record)]
    rows.sort(key=lambda r: (r["case"], r["effort"], r["replicate"]))
    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    (results / "judgments.json").write_text(json.dumps(rows, indent=2) + "\n")
    summary = summarize(rows, config)
    summary["levels_with_60_of_60"] = [
        effort
        for effort in EFFORTS
        if len([r for r in rows if r["effort"] == effort]) == 60
        and all(r["joint_correct"] for r in rows if r["effort"] == effort)
    ]
    summary["new_requests"] = len(jobs)
    (results / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()

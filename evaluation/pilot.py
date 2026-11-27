"""Run and replay the prespecified initial judge-repeatability diagnostic."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any, cast

import yaml

from evaluation.attribution import (
    REVISION,
    STRATA,
    AttributionCase,
    load_cases,
    make_request,
    score,
    select_pilot,
)
from evaluation.recording import Journal, JudgeRequest, Model, RecordingError, canonical, digest

MODELS: tuple[Model, ...] = ("gpt-5.6-sol", "gpt-6-astra")
METRICS = ("valid", "agent_correct", "step_correct", "joint_correct", "speaker_consistent")


@dataclass(frozen=True)
class Job:
    """One fresh judgment, with a stable replicate name independent of timing."""

    case: AttributionCase
    request: JudgeRequest
    replicate: int

    @property
    def identity(self) -> str:
        """The namespace distinguishing independently recorded repetitions."""
        return f"e003-initial-v1/{self.case.id}/{self.replicate}"


def build_jobs(cases: tuple[AttributionCase, ...], config: dict[str, Any]) -> list[Job]:
    """Check the frozen protocol and construct its complete request manifest."""
    expected = {
        "protocol_version": 1,
        "phase": "initial_repeatability_diagnostic",
        "source_revision": REVISION,
        "tasks_per_source_stratum": 3,
        "selection_namespace": "judge-pilot-v1",
        "models": list(MODELS),
        "replicates": list(range(10)),
        "provider_seed": None,
        "endpoint": "responses",
        "reasoning_effort": "medium",
        "max_output_tokens": 4096,
        "processing": "standard",
        "ground_truth_answer_visible": False,
        "source_owner_mismatch_policy": "exclude_before_calibration",
        "score": "exact_agent_and_integer_step",
        "resampling_unit": "question",
        "bootstrap_strata": "source_system_type",
        "bootstrap_seed": 20260914,
        "bootstrap_samples": 10000,
        "confidence_level": 0.95,
    }
    if config != expected:
        raise ValueError("configuration differs from the implemented diagnostic protocol")
    chosen = select_pilot(cases, config["tasks_per_source_stratum"])
    jobs = [
        Job(case, make_request(case, model), repetition)
        for repetition in config["replicates"]
        for case in chosen
        for model in MODELS
    ]
    # Randomized dispatch order prevents all repetitions of one model arriving
    # in one temporal block. This order is independent of labels and predictions.
    jobs.sort(key=lambda j: digest(f"dispatch-v1:{j.identity}:{j.request.model}"))
    return jobs


def manifest(jobs: list[Job], root: Path, config: dict[str, Any]) -> dict[str, object]:
    """Describe the complete source and request identity before live calls."""
    sources = [
        Path(__file__),
        Path(__file__).with_name("attribution.py"),
        Path(__file__).with_name("recording.py"),
        root / "README.md",
        root / "config.yaml",
        Path("pyproject.toml"),
        Path("uv.lock"),
    ]
    return {
        "config": config,
        "source_hashes": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        "requests": [
            {
                "case": j.case.id,
                "group": j.case.group,
                "stratum": j.case.stratum,
                "source_sha256": j.case.source_sha256,
                "model": j.request.model,
                "replicate": j.replicate,
                "identity": j.identity,
                "body_sha256": digest(canonical(j.request.body())),
            }
            for j in jobs
        ],
    }


def evaluate_job(job: Job, journal: Journal, *, record: bool) -> dict[str, Any]:
    """Preserve every outcome, including incomplete judgments and refusals."""
    row: dict[str, Any] = {
        "case": job.case.id,
        "group": job.case.group,
        "stratum": job.case.stratum,
        "model": job.request.model,
        "replicate": job.replicate,
        "agent": None,
        "step": None,
        "error": None,
        **dict.fromkeys(METRICS, False),
    }
    try:
        result = journal.record(job.request, replicate=job.identity, replay_only=not record)
        row["recording_id"] = result.recording_id
        row["provider_status"] = result.payload.get("status")
        row["usage"] = result.payload.get("usage")
        prediction = json.loads(result.output_text())
        if not isinstance(prediction, dict):
            raise ValueError("judgment is not an object")
        row.update(score(job.case, prediction))
        row["agent"] = prediction.get("agent")
        row["step"] = prediction.get("step")
    except RecordingError as error:
        if not record and "replay miss" in str(error):
            raise
        row["error"] = "recording_unavailable_or_incomplete"
    except ValueError:
        row["error"] = "invalid_judgment_json"
    return row


def percentile(values: list[float], q: float) -> float:
    """Compute a linearly interpolated quantile of a nonempty sample."""
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def summarize(rows: list[dict[str, Any]], config: dict[str, Any]) -> dict[str, object]:
    """Aggregate within tasks and retain pairs in a stratified task bootstrap."""
    cells: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    strata: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        cells[(row["case"], row["model"])].append(row)
        strata[row["stratum"]].add(row["case"])
    per_task = []
    values: dict[tuple[str, str, str], float] = {}
    for (case, model), observations in sorted(cells.items()):
        valid = [r for r in observations if r["valid"]]
        pairs = [(a, b) for i, a in enumerate(valid) for b in valid[i + 1 :]]
        disagreement = sum((a["agent"], a["step"]) != (b["agent"], b["step"]) for a, b in pairs)
        metrics = {metric: mean(float(r[metric]) for r in observations) for metric in METRICS}
        for metric, value in metrics.items():
            values[(case, model, metric)] = value
        per_task.append(
            {
                "case": case,
                "model": model,
                "requests": len(observations),
                **metrics,
                "valid_repeat_pairs": len(pairs),
                "disagreeing_repeat_pairs": disagreement,
                "repeat_disagreement": disagreement / len(pairs) if pairs else None,
            }
        )
    rng = random.Random(config["bootstrap_seed"])
    task_strata = [sorted(strata[s]) for s in STRATA]
    all_tasks = [case for group in task_strata for case in group]
    samples = [
        [case for group in task_strata for case in rng.choices(group, k=len(group))]
        for _ in range(config["bootstrap_samples"])
    ]
    estimates = []
    for metric in METRICS:
        for model in (*MODELS, "astra_minus_sol"):

            def task_value(
                case: str, selected_model: str = model, selected_metric: str = metric
            ) -> float:
                if selected_model == "astra_minus_sol":
                    return (
                        values[(case, MODELS[1], selected_metric)]
                        - values[(case, MODELS[0], selected_metric)]
                    )
                return values[(case, selected_model, selected_metric)]

            distribution = [mean(task_value(case) for case in sample) for sample in samples]
            low, high = percentile(distribution, 0.025), percentile(distribution, 0.975)
            estimates.append(
                {
                    "model": model,
                    "metric": metric,
                    "mean": mean(task_value(case) for case in all_tasks),
                    "ci_low": low,
                    "ci_high": high,
                    "degenerate_interval": low == high,
                }
            )
    return {
        "independent_question_groups": len(all_tasks),
        "requests": len(rows),
        "per_task": per_task,
        "estimates": estimates,
        "limitation": "Six question groups support a diagnostic, not general judge validation.",
    }


def main() -> None:
    """Run the diagnostic, requiring explicit flags and a token cap for live recording."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--experiment", type=Path, default=Path("experiments/e003-judge-calibration")
    )
    parser.add_argument("--source", type=Path, default=Path("artifacts/sources/whowhen"))
    parser.add_argument("--journal", type=Path, default=Path("artifacts/judge/calibration.sqlite"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--cap-tokens", type=int, help="token cap of the journal for live calls")
    args = parser.parse_args()
    if not 1 <= args.workers <= 4:
        parser.error("workers must be between one and four")
    if args.record and args.cap_tokens is None:
        parser.error("live recording requires --cap-tokens")
    config = cast("dict[str, Any]", yaml.safe_load((args.experiment / "config.yaml").read_text()))
    cases = load_cases(args.source)
    jobs = build_jobs(cases, config)
    journal = Journal(args.journal, cap_tokens=args.cap_tokens)
    projected: int | None = None
    fits = True
    if args.cap_tokens is not None:
        projected, fits = journal.fits([(j.request, j.identity) for j in jobs])
    frozen = manifest(jobs, args.experiment, config)
    folder = args.journal.parent / "e003-initial-v1"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "manifest.json"
    serialized = canonical(frozen) + "\n"
    if path.exists() and path.read_text() != serialized:
        original = json.loads(path.read_text())
        same_inputs = all(original[key] == frozen[key] for key in ("config", "requests"))
        if args.record or not same_inputs:
            raise RecordingError("existing manifest differs; do not mix protocol versions")
        # Compatible offline analysis may use revised code. Preserve its own
        # source identity without altering the original recording manifest.
        replay_manifest = folder / f"replay-source-{digest(serialized)}.json"
        if not replay_manifest.exists():
            with replay_manifest.open("x") as stream:
                stream.write(serialized)
    if not path.exists():
        with path.open("x") as stream:
            stream.write(serialized)
    print(
        json.dumps(
            {
                "requests": len(jobs),
                "projected_upper_tokens": projected,
                "record": args.record,
                "prepare_only": args.prepare_only,
            }
        ),
        flush=True,
    )
    if args.prepare_only:
        return
    if args.record and not fits:
        raise RecordingError("complete manifest does not fit the journal token cap")
    rows = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(evaluate_job, j, journal, record=args.record) for j in jobs]
        for future in as_completed(futures):
            row = future.result()
            rows.append(row)
            print(
                json.dumps(
                    {
                        "completed": len(rows),
                        "total": len(jobs),
                        "case": row["case"],
                        "model": row["model"],
                        "error": row["error"],
                        "accounted_upper_tokens": journal.summary()["accounted_upper_tokens"],
                    }
                ),
                flush=True,
            )
    rows.sort(key=lambda r: (r["case"], r["model"], r["replicate"]))
    results = args.experiment / "results"
    results.mkdir(parents=True, exist_ok=True)
    (results / "judgments.json").write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
    (results / "summary.json").write_text(json.dumps(summarize(rows, config), indent=2) + "\n")


if __name__ == "__main__":
    main()

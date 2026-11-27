"""Add workers to an existing judgment manifest without duplicate API calls.

Workers consume the unstarted end of the original queue. SQLite reservation
transactions arbitrate any race with the original runner and share its token
cap. This process writes only to the shared recording journal; final analysis
is regenerated from that journal after every worker has finished.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, cast

import yaml

from evaluation.attribution import load_cases
from evaluation.pilot import Job, build_jobs, manifest
from evaluation.recording import ENDPOINT, Journal, RecordingError, canonical, digest


def assist(job: Job, journal: Journal) -> dict[str, object]:
    """Claim an unstarted request, allowing the journal to resolve claim races."""
    body = canonical(job.request.body())
    ident = digest(canonical([ENDPOINT, body, job.identity]))
    with sqlite3.connect(journal.path) as db:
        existing = db.execute("SELECT status FROM calls WHERE id = ?", (ident,)).fetchone()
    if existing:
        return {"recording_id": ident, "status": "already_claimed"}
    try:
        response = journal.record(job.request, replicate=job.identity)
        return {
            "recording_id": ident,
            "status": "received",
            "model": job.request.model,
            "case": job.case.id,
            "replayed": response.replayed,
        }
    except RecordingError as error:
        return {"recording_id": ident, "status": "not_dispatched_or_failed", "error": str(error)}


def main() -> None:
    """Supplement a live run while retaining its frozen requests and token cap."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--start-interval", type=float, default=0.1)
    parser.add_argument(
        "--cap-tokens", type=int, required=True, help="token cap of the shared journal"
    )
    args = parser.parse_args()
    if not 1 <= args.workers <= 120:
        parser.error("worker count must be between one and the 120-request manifest size")
    if args.start_interval < 0.1:
        parser.error("request starts must be separated by at least 0.1 seconds")
    root = Path("experiments/e003-judge-calibration")
    journal = Journal(Path("artifacts/judge/calibration.sqlite"), cap_tokens=args.cap_tokens)
    config = cast("dict[str, Any]", yaml.safe_load((root / "config.yaml").read_text()))
    jobs = build_jobs(load_cases(Path("artifacts/sources/whowhen")), config)
    frozen = journal.path.parent / "e003-initial-v1/manifest.json"
    if json.loads(frozen.read_text()) != manifest(jobs, root, config):
        raise RecordingError("source or requests differ from the existing manifest")
    projected, fits = journal.fits([(j.request, j.identity) for j in jobs])
    if not fits:
        raise RecordingError("remaining manifest exceeds the shared token cap")
    print(
        json.dumps({"additional_workers": args.workers, "projected_upper_tokens": projected}),
        flush=True,
    )
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = []
        for job in reversed(jobs):
            futures.append(executor.submit(assist, job, journal))
            time.sleep(args.start_interval)
        for future in as_completed(futures):
            result = future.result()
            if result["status"] != "already_claimed":
                print(json.dumps(result), flush=True)
    print(json.dumps({"done": True, "journal": journal.summary()}), flush=True)


if __name__ == "__main__":
    main()

"""Reduce the raw run records of E051 to the per-run label tables of ``results/``.

The raw records (one gzipped JSON file per run, with the recorded calls, the
tool calls and the pages they returned) contain the text of third-party web
pages and are not part of this repository. This program reads them together
with three label files and writes one CSV row of labels per run, with no text:

- ``--grades``: JSONL rows ``{"system", "question", "replicate", "grade"}``,
  the grade given by the grader to the final answer of every run (a run with
  no final answer is ``NOT_ATTEMPTED``);
- ``--page-labels``: JSONL rows ``{"index", "doc", "label"}``, one per question
  and gold page, where ``label`` holds ``supports`` (``full``, ``partial`` or
  ``none``) and ``key_parts`` (part numbers), written by the decisive-part
  labeller with the reference answer;
- ``--readings`` (main and earlier collections): JSONL rows ``{"question",
  "replicate", "member_stated_reference"}`` for the team runs whose member
  reports the grader read, the boolean being the string comparison of the
  answer asserted by the last member report with the reference answer.

Labels of a run:

- ``decisive_part_returned``: some (page, part) returned by a tool call of the
  run is a key part of a gold page labelled ``full`` or ``partial``;
- ``total_tokens``: the sum of ``usage.total_token_count`` over the recorded
  calls of the run;
- ``error_class`` of a wrong run (grade other than ``CORRECT``):
  ``not_returned`` when no decisive part was returned; otherwise, for the team,
  ``reported_and_lost`` when its reports were read and the answer of the last
  member report that asserts one matches the reference answer by the string
  rule (``member_stated_reference``; the final answer is not compared with it),
  and ``returned_not_derived`` in every other case (also when the reports were
  not read); for the single agent ``returned_not_derived``.

Usage, for the main collection::

    uv run python experiments/e051-web-research-team/analysis/extract_runs.py \
        --team-dir RUNS/team --single-agent-dir RUNS/single_agent \
        --replicates 15,16 --grades GRADES.jsonl --page-labels PAGES.jsonl \
        --readings READINGS.jsonl \
        --question-sets experiments/e051-web-research-team/results/question_sets.json \
        --questions development,held_out --out runs_main.csv

The earlier collections add ``--single-agent-replicates 11,12`` to
``--replicates 11,12,13,14``; the gpt-6.1-terra collection has no
``--readings`` and ``--questions held_out``.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import sys
from collections import defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

SYSTEMS = ("team", "single_agent")
MAIN_COLUMNS = (
    "question",
    "question_set",
    "system",
    "replicate",
    "status",
    "technical_error",
    "grade",
    "decisive_part_returned",
    "total_tokens",
    "error_class",
    "reports_read",
    "member_stated_reference",
)
TERRA_COLUMNS = (
    "question",
    "question_set",
    "system",
    "replicate",
    "status",
    "grade",
    "total_tokens",
)


def jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a JSONL file, skipping blank lines."""
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def key_parts(page_labels: Iterable[dict[str, Any]]) -> dict[int, set[tuple[str, int]]]:
    """Return, per question, the key parts of the gold pages with full or partial support."""
    parts: dict[int, set[tuple[str, int]]] = defaultdict(set)
    for row in page_labels:
        label = row.get("label") or {}
        if label.get("supports") not in ("full", "partial"):
            continue
        for k in label.get("key_parts") or []:
            if isinstance(k, int) or str(k).isdigit():
                parts[int(row["index"])].add((str(row["doc"]), int(k)))
    return dict(parts)


def returned_parts(record: dict[str, Any]) -> set[tuple[str, int]]:
    """Return the (page, part) pairs returned by the tool calls of a run."""
    return {
        (str(part["doc"]), int(part["part"]))
        for tool in record.get("tools") or []
        for part in tool.get("parts") or []
    }


def total_tokens(record: dict[str, Any]) -> int:
    """Return the sum of the total tokens of the recorded calls of a run."""
    return sum(
        int((call.get("usage") or {}).get("total_token_count") or 0)
        for call in record.get("calls") or []
    )


def error_class(system: str, correct: bool, returned: bool, stated: bool | None) -> str:
    """Return the first point at which a wrong run loses the answer; empty if correct."""
    if correct:
        return ""
    if not returned:
        return "not_returned"
    if system == "team" and stated:
        return "reported_and_lost"
    return "returned_not_derived"


def load_record(path: Path) -> dict[str, Any]:
    """Read one gzipped run record."""
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        record: dict[str, Any] = json.load(handle)
    return record


def extract(args: argparse.Namespace) -> list[dict[str, object]]:
    """Return the per-run rows described in the module docstring."""
    sets = json.loads(args.question_sets.read_text(encoding="utf-8"))
    names = args.questions.split(",")
    question_set = {q: name for name in names for q in sets[name]}
    replicates = {
        "team": [int(r) for r in args.replicates.split(",")],
        "single_agent": [
            int(r) for r in (args.single_agent_replicates or args.replicates).split(",")
        ],
    }
    grades = {
        (g["system"], int(g["question"]), int(g["replicate"])): g["grade"]
        for g in jsonl(args.grades)
    }
    parts = key_parts(jsonl(args.page_labels))
    readings = (
        {
            (int(r["question"]), int(r["replicate"])): bool(r["member_stated_reference"])
            for r in jsonl(args.readings)
        }
        if args.readings
        else None
    )
    folders = {"team": args.team_dir, "single_agent": args.single_agent_dir}
    rows: list[dict[str, object]] = []
    for question in sorted(question_set):
        for replicate in sorted(set(replicates["team"]) | set(replicates["single_agent"])):
            for system in (s for s in SYSTEMS if replicate in replicates[s]):
                record = load_record(folders[system] / f"q{question:03d}-r{replicate}.json.gz")
                grade = grades[(system, question, replicate)]
                status = str(record.get("status"))
                row: dict[str, object] = {
                    "question": question,
                    "question_set": question_set[question],
                    "system": system,
                    "replicate": replicate,
                    "status": status,
                    "grade": grade,
                    "total_tokens": total_tokens(record),
                }
                if readings is not None:
                    returned = bool(parts.get(question, set()) & returned_parts(record))
                    read = system == "team" and (question, replicate) in readings
                    stated = readings[(question, replicate)] if read else None
                    row |= {
                        "technical_error": int(
                            status != "ok" and record.get("error_class") == "technical"
                        ),
                        "decisive_part_returned": int(returned),
                        "error_class": error_class(system, grade == "CORRECT", returned, stated),
                        "reports_read": "" if system == "single_agent" else int(read),
                        "member_stated_reference": "" if stated is None else int(stated),
                    }
                rows.append(row)
    return rows


def main(argv: Sequence[str] | None = None) -> int:
    """Write the per-run table.

    Args:
        argv: Command-line arguments (defaults to ``sys.argv``).

    Returns:
        0 on success.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--team-dir", type=Path, required=True)
    parser.add_argument("--single-agent-dir", type=Path, required=True)
    parser.add_argument("--replicates", required=True, help="comma-separated replicate numbers")
    parser.add_argument(
        "--single-agent-replicates", help="replicates of the single agent, if they differ"
    )
    parser.add_argument("--grades", type=Path, required=True)
    parser.add_argument("--page-labels", type=Path, required=True)
    parser.add_argument("--readings", type=Path, help="omit for the gpt-6.1-terra collection")
    parser.add_argument("--question-sets", type=Path, required=True)
    parser.add_argument("--questions", required=True, help="comma-separated names of question sets")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    rows = extract(args)
    columns = MAIN_COLUMNS if args.readings else TERRA_COLUMNS
    with args.out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {args.out}: {len(rows)} runs")
    return 0


if __name__ == "__main__":
    sys.exit(main())

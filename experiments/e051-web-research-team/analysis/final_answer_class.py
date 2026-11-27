"""Wrong runs whose final answer states the reference answer among other statements.

A run is wrong by the grade of its final answer (``grade`` in
``results/runs_main.csv``). This analysis, descriptive and made after the
data, asks of every wrong run of the main collection whether its final answer
nevertheless states the reference answer as its answer, together with other
statements that are incorrect or contradictory. gpt-6-astra reads the final
answer with the question, the reference answer and its accepted alternative
forms (``prompts/final_answer_class.json``) and returns three booleans and a
one-line reason. The new class comes first; every other wrong run keeps the
class of ``runs_main.csv``, and the team runs whose reports were not read stay
apart, because the passage between the members was not checked there.

Three commands, from the repository root::

    # One call per wrong run; the key is read from OPENAI_API_KEY. TEXTS.jsonl
    # has one object per wrong run: question, system, replicate, and the texts
    # question_text, reference, alternatives, final_answer (from SealQA and the
    # raw records, which are not in this repository).
    uv run python experiments/e051-web-research-team/analysis/final_answer_class.py \
        label --texts TEXTS.jsonl --out LABELS_DIR --cap-tokens N
    # The labels without any text.
    uv run python experiments/e051-web-research-team/analysis/final_answer_class.py \
        table --labels LABELS_DIR/labels.jsonl \
        --out experiments/e051-web-research-team/results/final_answer_labels.csv
    # Counts with Wilson intervals, and the data of the figure (--check compares).
    uv run python experiments/e051-web-research-team/analysis/final_answer_class.py \
        count --results experiments/e051-web-research-team/results \
        --figure figures/data/res-error-types-final-answer.csv [--check]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any

EXPERIMENT = Path(__file__).resolve().parents[1]
PROMPT = EXPERIMENT / "prompts" / "final_answer_class.json"
PROMPT_SHA256 = "487b1846aa9bfdf7222b4cf131bf171abc3ec964e376ed95f792050e53b448bb"
MODEL = "gpt-6-astra"
EFFORT = "max"
TIER = "flex"
MAX_OUTPUT_TOKENS = 12000
WORKERS = 4
Z95 = 1.959963984540054
CLASSES = (
    (
        "states_reference",
        "the final answer states the reference answer, together with other incorrect statements",
    ),
    ("not_returned", "no tool returns a decisive part of a page"),
    (
        "returned_read_not_derived",
        "a decisive part is returned and the reports are read;"
        " no report gives the reference answer",
    ),
    ("reported_and_lost", "a member gives the reference answer; the final answer is wrong"),
    (
        "returned_not_derived",
        "a decisive part is returned; the final answer does not derive the reference answer",
    ),
    ("returned_not_read", "a decisive part is returned; the reports of the members were not read"),
)
FIGURE_ROWS = {
    "states_reference": 1,
    "not_returned": 2,
    "returned_read_not_derived": 3,
    "returned_not_derived": 3,
    "reported_and_lost": 4,
    "returned_not_read": 5,
}
SYSTEM_CODES = {"team": 1, "single_agent": 2}
LABEL_FIELDS = ("states_reference_as_answer", "other_incorrect_or_contradicting", "abstains")


def load_prompt(path: Path = PROMPT) -> dict[str, Any]:
    """Return the prompt (instructions, template, schema).

    Raises:
        ValueError: The prompt differs from the one used for the recorded labels.
    """
    prompt: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    if fingerprint(prompt) != PROMPT_SHA256:
        raise ValueError("the prompt differs from the recorded one")
    return prompt


def fingerprint(prompt: Mapping[str, Any]) -> str:
    """Return the SHA-256 of instructions, template and schema, serialised with sorted keys."""
    blob = json.dumps(dict(prompt), sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def request_body(prompt: Mapping[str, Any], entry: Mapping[str, str]) -> dict[str, Any]:
    """Return the body of the Responses API request for one wrong run."""
    text = str(prompt["template"]).format(
        question=entry["question_text"],
        reference=entry["reference"],
        alternatives=entry["alternatives"] or "none",
        final=entry["final_answer"],
    )
    return {
        "model": MODEL,
        "instructions": prompt["instructions"],
        "input": text,
        "reasoning": {"effort": EFFORT},
        "service_tier": TIER,
        "store": False,
        "max_output_tokens": MAX_OUTPUT_TOKENS,
        "text": {
            "format": {
                "type": "json_schema",
                "name": "final_answer_class",
                "schema": prompt["schema"],
                "strict": True,
            }
        },
    }


def used_tokens(usage: Mapping[str, Any]) -> int:
    """Return the input plus the output tokens of one call; the reasoning is part of the output."""
    return int(usage.get("input_tokens") or 0) + int(usage.get("output_tokens") or 0)


def worst_case_tokens(prompt: Mapping[str, Any], entry: Mapping[str, str]) -> int:
    """Return the worst case of a call: its characters / 3 as input tokens plus the output cap.

    The characters are those of the instructions and of the texts of the entry,
    plus 400 for the template.
    """
    characters = len(str(prompt["instructions"])) + sum(len(v) for v in entry.values()) + 400
    return math.ceil(characters / 3) + MAX_OUTPUT_TOKENS


def run_key(entry: Mapping[str, Any]) -> str:
    """Return the identifier of a run, ``<system> q<question> r<replicate>``."""
    return f"{entry['system']} q{int(entry['question'])} r{int(entry['replicate'])}"


def output_text(response: Mapping[str, Any]) -> str:
    """Return the text of the message items of a Responses API answer."""
    parts = []
    for item in response.get("output", []):
        if item.get("type") == "message":
            for content in item.get("content", []):
                if content.get("type") == "output_text":
                    parts.append(str(content.get("text", "")))
    return "".join(parts)


def call(body: Mapping[str, Any], key: str) -> dict[str, Any]:
    """Send one request, retrying on rate limits, server errors and timeouts.

    Raises:
        RuntimeError: Another HTTP error, or no answer after six attempts.
    """
    data = json.dumps(body).encode()
    for attempt in range(6):
        request = urllib.request.Request(
            "https://api.openai.com/v1/responses",
            data=data,
            method="POST",
            headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=900) as answer:
                result: dict[str, Any] = json.loads(answer.read())
                return result
        except urllib.error.HTTPError as error:
            error.read()
            if error.code not in (429, 500, 502, 503, 504):
                raise RuntimeError(f"HTTP {error.code}") from error
        except (urllib.error.URLError, TimeoutError):
            pass
        time.sleep(30 * (attempt + 1))
    raise RuntimeError("no answer after six attempts")


def label(texts: Path, out: Path, cap_tokens: int) -> int:
    """Label every wrong run of ``texts`` not yet labelled in ``out``; stop before the token cap.

    Writes ``labels.jsonl`` (the three booleans and the reason, which may quote
    the answer and is therefore not published) and ``ledger.jsonl`` (the tokens
    of every call). Before a call its worst case (``worst_case_tokens``) is
    reserved; after it the reservation is replaced by the input and output
    tokens reported. No call starts once the tokens of the ledger, the open
    reservations and its worst case together would pass ``cap_tokens``. An
    existing ledger counts towards the cap. Returns the number of calls made.

    Raises:
        RuntimeError: ``OPENAI_API_KEY`` is not set.
    """
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("OPENAI_API_KEY is not set")
    prompt = load_prompt()
    out.mkdir(parents=True, exist_ok=True)
    labels, ledger = out / "labels.jsonl", out / "ledger.jsonl"
    entries = [json.loads(line) for line in texts.read_text(encoding="utf-8").splitlines() if line]
    done = set()
    if labels.exists():
        done = {json.loads(x)["run"] for x in labels.read_text(encoding="utf-8").splitlines() if x}
    closed = 0
    if ledger.exists():
        closed = sum(
            int(json.loads(x)["tokens"])
            for x in ledger.read_text(encoding="utf-8").splitlines()
            if x
        )
    lock = threading.Lock()
    state = {"reserved": 0, "closed": closed, "calls": 0, "stop": False}

    def task(entry: dict[str, Any]) -> None:
        texts_only = {
            k: str(entry[k]) for k in ("question_text", "reference", "alternatives", "final_answer")
        }
        reserve = worst_case_tokens(prompt, texts_only)
        with lock:
            if state["stop"] or state["closed"] + state["reserved"] + reserve > cap_tokens:
                state["stop"] = True
                return
            state["reserved"] += reserve
        try:
            response = call(request_body(prompt, texts_only), key)
        finally:
            with lock:
                state["reserved"] -= reserve
        tier = str(response.get("service_tier") or "unknown")
        usage = response.get("usage") or {}
        tokens = used_tokens(usage)
        parsed = json.loads(output_text(response))
        stamp = datetime.now().astimezone().isoformat(timespec="seconds")
        with lock:
            state["closed"] += tokens
            state["calls"] += 1
            with labels.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"run": run_key(entry), **parsed}, ensure_ascii=False) + "\n")
            with ledger.open("a", encoding="utf-8") as f:
                f.write(
                    json.dumps(
                        {
                            "run": run_key(entry),
                            "model": response.get("model"),
                            "tier": tier,
                            "input_tokens": usage.get("input_tokens"),
                            "output_tokens": usage.get("output_tokens"),
                            "tokens": tokens,
                            "time": stamp,
                        }
                    )
                    + "\n"
                )

    todo = [e for e in entries if run_key(e) not in done]
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        list(pool.map(task, todo))
    return int(state["calls"])


def table(labels: Path, out: Path) -> None:
    """Write the per-run labels without any text: question, system, replicate, three booleans."""
    rows = []
    for line in labels.read_text(encoding="utf-8").splitlines():
        if not line:
            continue
        item = json.loads(line)
        system, question, replicate = item["run"].split(" ")
        rows.append(
            [int(question[1:]), system, int(replicate[1:])]
            + [int(bool(item[f])) for f in LABEL_FIELDS]
        )
    rows.sort(key=lambda r: (r[1] != "team", r[0], r[2]))
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["question", "system", "replicate", *LABEL_FIELDS])
        writer.writerows(rows)


def wilson(successes: int, total: int) -> tuple[float, float]:
    """Return the 95% Wilson interval of a proportion."""
    p = successes / total
    denominator = 1 + Z95 * Z95 / total
    centre = (p + Z95 * Z95 / (2 * total)) / denominator
    half = Z95 * math.sqrt(p * (1 - p) / total + Z95 * Z95 / (4 * total * total)) / denominator
    return max(0.0, centre - half), min(1.0, centre + half)


def class_of(run: Mapping[str, str], states_reference: bool) -> str:
    """Return the class of a wrong run: the new class first, then the class of ``runs_main.csv``."""
    if states_reference:
        return "states_reference"
    if run["error_class"] in ("not_returned", "reported_and_lost"):
        return run["error_class"]
    if run["system"] == "team":
        return "returned_not_read" if run["reports_read"] == "0" else "returned_read_not_derived"
    return "returned_not_derived"


def counts(
    runs: Sequence[Mapping[str, str]], labels: Sequence[Mapping[str, str]]
) -> dict[str, Any]:
    """Return, by system and class, the wrong runs, their share with its interval and the questions.

    Raises:
        ValueError: A wrong run has no label, or a label has no wrong run.
    """
    by_run = {(r["system"], r["question"], r["replicate"]): r for r in labels}
    wrong = [r for r in runs if r["grade"] != "CORRECT"]
    keys = {(r["system"], r["question"], r["replicate"]) for r in wrong}
    if keys != set(by_run):
        raise ValueError("the labels and the wrong runs differ")
    out: dict[str, Any] = {}
    for system in SYSTEM_CODES:
        runs_of = [r for r in wrong if r["system"] == system]
        grouped: dict[str, list[Mapping[str, str]]] = {}
        for r in runs_of:
            lab = by_run[(r["system"], r["question"], r["replicate"])]
            grouped.setdefault(class_of(r, lab["states_reference_as_answer"] == "1"), []).append(r)
        block = {}
        for name, description in CLASSES:
            members = grouped.get(name, [])
            if not members:
                continue
            low, high = wilson(len(members), len(runs_of))
            labs = [by_run[(r["system"], r["question"], r["replicate"])] for r in members]
            block[name] = {
                "description": description,
                "runs": len(members),
                "wrong_runs": len(runs_of),
                "share": len(members) / len(runs_of),
                "ci95": [low, high],
                "questions": len({r["question"] for r in members}),
                "other_incorrect_or_contradicting": sum(
                    x["other_incorrect_or_contradicting"] == "1" for x in labs
                ),
                "abstains": sum(x["abstains"] == "1" for x in labs),
            }
        out[system] = block
    return out


def figure_rows(classes: Mapping[str, Any]) -> str:
    """Return the figure data, every value rounded once to three decimals."""
    rows = []
    for system, block in classes.items():
        for name, entry in block.items():
            rows.append(
                [
                    FIGURE_ROWS[name],
                    SYSTEM_CODES[system],
                    entry["runs"],
                    entry["wrong_runs"],
                    f"{entry['share']:.3f}",
                    f"{entry['ci95'][0]:.3f}",
                    f"{entry['ci95'][1]:.3f}",
                    entry["questions"],
                    int(name == "reported_and_lost"),
                    int(name == "returned_not_read"),
                ]
            )
    rows.sort(key=lambda r: (int(r[0]), int(r[1])))
    header = (
        "plot_row,system,runs_in_class,wrong_runs,share,ci_low,ci_high,questions,"
        "lower_bound,not_checked"
    )
    return header + "\n" + "\n".join(",".join(str(v) for v in r) for r in rows) + "\n"


def count(results: Path, figure: Path, check: bool) -> int:
    """Write (or, with ``check``, compare) ``final_answer_classes.json`` and the figure data."""
    with (results / "runs_main.csv").open(encoding="utf-8") as f:
        runs = list(csv.DictReader(f))
    with (results / "final_answer_labels.csv").open(encoding="utf-8") as f:
        labels = list(csv.DictReader(f))
    classes = counts(runs, labels)
    summary: dict[str, Any] = {
        "prompt_sha256": PROMPT_SHA256,
        "model": MODEL,
        "reasoning_effort": EFFORT,
        "service_tier": TIER,
        "labelled_runs": len(labels),
        "classes": classes,
    }
    text = json.dumps(summary, indent=1) + "\n"
    figure_text = figure_rows(classes)
    targets = ((results / "final_answer_classes.json", text), (figure, figure_text))
    if check:
        stale = [str(p) for p, t in targets if not p.exists() or p.read_text(encoding="utf-8") != t]
        for p in stale:
            print("differs: " + p, file=sys.stderr)
        return 1 if stale else 0
    for path, content in targets:
        path.write_text(content, encoding="utf-8")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run ``label``, ``table`` or ``count``."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    p_label = commands.add_parser("label")
    p_label.add_argument("--texts", type=Path, required=True)
    p_label.add_argument("--out", type=Path, required=True)
    p_label.add_argument("--cap-tokens", type=int, required=True)
    p_table = commands.add_parser("table")
    p_table.add_argument("--labels", type=Path, required=True)
    p_table.add_argument("--out", type=Path, required=True)
    p_count = commands.add_parser("count")
    p_count.add_argument("--results", type=Path, required=True)
    p_count.add_argument("--figure", type=Path, required=True)
    p_count.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "label":
        print(f"calls: {label(args.texts, args.out, args.cap_tokens)}")
        return 0
    if args.command == "table":
        table(args.labels, args.out)
        return 0
    return count(args.results, args.figure, args.check)


if __name__ == "__main__":
    raise SystemExit(main())

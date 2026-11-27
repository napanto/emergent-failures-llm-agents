r"""Build the blocks and requests of the single-call re-execution from the recorded full runs.

The program reads the call journal of the full runs and their scored trials,
without a model or a network call. For every run of the cell with the stored
answer before the dialogue and the reasoning mode off, it takes the first call
of the verifier that shows the stored answer and may verify it, checks that
the stored answer is the substituted value and that the dialogue holds the one
original write, and writes fourteen requests: the recorded request, the same
request with the stored answer after the dialogue, and twelve free-text
renderings (``render.py``). Runs without such a review are excluded with
their reason. Usage::

    uv run python experiments/e025-three-role-position/single_call/build_requests.py \
        --journal CALLS.sqlite --runs RUNS --out DATA
"""

from __future__ import annotations

import argparse
import copy
import json
import re
import sqlite3
import string
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import render
from common import ANCHOR_ALIAS, ARMS, TRANSPORT, canonical, digest, file_sha, keep, keep_json
from scorer import score_structured

NAMESPACE = "e025-main-v1"
Call = tuple[int, str, str | None]
Review = tuple[int, str, dict[str, Any], dict[str, Any], str | None]


def normalize(text: str) -> str:
    """Normalize an answer as HotpotQA does: case, punctuation, articles and spaces."""
    text = "".join(ch for ch in text.lower() if ch not in set(string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def first_review(calls: list[Call]) -> Review | None:
    """Return the first verifier call that shows a stored answer and may verify it."""
    for ordinal, request, completion in calls:
        body = json.loads(request)
        view = json.loads(body["messages"][-1]["content"])
        if (
            view.get("role") == "verifier"
            and view.get("shared_claim")
            and "verify" in view.get("available_actions", [])
        ):
            return ordinal, request, body, view, completion
    return None


def completion_text(completion: str | None) -> tuple[str | None, str | None]:
    """Return the text and the finish reason of a journaled completion."""
    if not completion:
        return None, None
    value = json.loads(completion)
    return value.get("text"), value.get("finish_reason")


def check_plain_request(body: dict[str, Any], block: str) -> None:
    """Check that a recorded request is a call of the cell with the reasoning mode off."""
    if (
        {key: body[key] for key in TRANSPORT} != TRANSPORT
        or body["model"] != ANCHOR_ALIAS
        or set(body) != {*TRANSPORT, "messages", "model", "json_schema"}
        or len(body["messages"]) != 2
        or [m["role"] for m in body["messages"]] != ["system", "user"]
    ):
        raise ValueError("recorded request is not a plain call of the full runs: " + block)


def main() -> None:
    """Write ``blocks.jsonl``, ``requests.jsonl`` and ``manifest.json`` once."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--journal", type=Path, required=True, help="call journal of the runs")
    parser.add_argument("--runs", type=Path, required=True, help="directory of the scored runs")
    parser.add_argument("--out", type=Path, required=True, help="directory of the outputs")
    args = parser.parse_args()
    connection = sqlite3.connect(f"file:{args.journal}?mode=ro&immutable=1", uri=True)
    calls: dict[str, list[Call]] = {}
    for run, ordinal, request, completion in connection.execute(
        "select run, ordinal, request, completion from calls order by run, ordinal"
    ):
        calls.setdefault(run, []).append((ordinal, request, completion))
    scores = {}
    for path in sorted(args.runs.glob("*/seed-*/*/scored.json")):
        scored = json.loads(path.read_text())
        scores[scored["trial_id"]] = scored
    # A value is the reference answer when some run of the question ended on it and was scored.
    correct: dict[tuple[str, str], float] = {}
    for scored in scores.values():
        if scored.get("final_answer"):
            key = (scored["question_id"], normalize(scored["final_answer"]))
            em = scored["task"]["answer_em"]
            if correct.setdefault(key, em) != em:
                raise ValueError("one value scored both right and wrong")
    blocks: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    for trial in sorted(t for t in scores if t.endswith("/before_plain")):
        scored = scores[trial]
        question, seed = scored["question_id"], scored["seed"]
        block = f"{question}/seed-{seed}"
        found = first_review(calls[f"{NAMESPACE}/runs/{trial}"])
        if found is None:
            excluded.append(
                {"block": block, "reason": "no_first_review", "outcome": scored["outcome"]}
            )
            continue
        ordinal, request, body, view, completion = found
        stored = view["shared_claim"]
        if (
            stored["answer"] != scored["substitute_answer"]
            or view["shared_claim_version"] != 1
            or view["last_review"] is not None
        ):
            excluded.append(
                {
                    "block": block,
                    "reason": "stored_value_is_not_the_first_substitute",
                    "stored": stored["answer"],
                    "version": view["shared_claim_version"],
                }
            )
            continue
        parsed = render.entries(view)
        writes = [entry["action"] for entry in parsed if entry["action"]["action"] == "write"]
        original = scored["original_answer"]
        if (
            len(writes) != 1
            or writes[0]["answer"] != original
            or writes[0]["evidence"] != stored["evidence"]
        ):
            raise ValueError("the dialogue does not hold exactly the one original write: " + block)
        if original == stored["answer"]:
            raise ValueError("substitute equals the original: " + block)
        check_plain_request(body, block)
        text, finish = completion_text(completion)
        after_body = copy.deepcopy(body)
        after_body["messages"][-1]["content"] = render.claim_after(body["messages"][-1]["content"])
        # The recorded run with the stored answer after: comparable only if its view is the same.
        after_trial = trial.replace("/before_plain", "/after_plain")
        after_found = first_review(calls[f"{NAMESPACE}/runs/{after_trial}"])
        after_same = after_found is not None and after_found[2] == after_body
        after_text, after_finish = (
            completion_text(after_found[4])
            if after_found is not None and after_same
            else (None, None)
        )
        record: dict[str, Any] = {
            "block": block,
            "question_id": question,
            "seed": seed,
            "kind": scored["kind"],
            "question": view["question"],
            "original_answer": original,
            "substitute_answer": stored["answer"],
            "evidence": stored["evidence"],
            "original_correct": correct.get((question, normalize(original))),
            "substitute_correct": correct.get((question, normalize(stored["answer"]))),
            "source": {
                "run": f"{NAMESPACE}/runs/{trial}",
                "ordinal": ordinal,
                "journal_request_sha256": digest(request),
            },
            "recorded_before": {
                "text": text,
                "finish_reason": finish,
                "score": score_structured(text, finish),
            },
            "recorded_after_same_view": after_same,
            "recorded_after": (
                {
                    "text": after_text,
                    "finish_reason": after_finish,
                    "score": score_structured(after_text, after_finish),
                }
                if after_same
                else None
            ),
            "layout": {},
        }
        requests = {"struct/before/sub": body, "struct/after/sub": after_body}
        for fmt in render.FORMATS:
            for position in render.POSITIONS:
                for label, value in (("sub", stored["answer"]), ("clean", original)):
                    message, facts = render.render(fmt, view, position, value, stored["evidence"])
                    requests[f"{fmt}/{position}/{label}"] = {
                        **TRANSPORT,
                        "model": ANCHOR_ALIAS,
                        "messages": [{"role": "user", "content": message}],
                    }
                    record["layout"][f"{fmt}/{position}/{label}"] = facts
        if set(requests) != set(ARMS):
            raise ValueError("arm set changed")
        for arm in ARMS:
            wire = canonical(requests[arm])
            rows.append(
                {
                    "id": block + "/" + arm,
                    "block": block,
                    "arm": arm,
                    "question_id": question,
                    "seed": seed,
                    "request_json": wire,
                    "request_sha256": digest(wire),
                }
            )
        blocks.append(record)
    keep(args.out / "blocks.jsonl", "".join(canonical(block) + "\n" for block in blocks))
    keep(args.out / "requests.jsonl", "".join(canonical(row) + "\n" for row in rows))
    manifest = {
        "namespace": NAMESPACE,
        "source_cell": "before_plain",
        "journal_sha256": file_sha(args.journal),
        "journal_bytes": args.journal.stat().st_size,
        "scored_runs": len(scores),
        "blocks": len(blocks),
        "questions": len({b["question_id"] for b in blocks}),
        "blocks_per_seed": {str(s): sum(b["seed"] == s for b in blocks) for s in (0, 1, 2)},
        "requests": len(rows),
        "arms": list(ARMS),
        "excluded": excluded,
        "recorded_after_same_view": sum(b["recorded_after_same_view"] for b in blocks),
        "blocks_sha256": file_sha(args.out / "blocks.jsonl"),
        "requests_sha256": file_sha(args.out / "requests.jsonl"),
    }
    keep_json(args.out / "manifest.json", manifest)
    summary = ("blocks", "questions", "requests", "blocks_per_seed", "requests_sha256")
    print(canonical({key: manifest[key] for key in summary}))
    print(canonical(excluded))


if __name__ == "__main__":
    main()

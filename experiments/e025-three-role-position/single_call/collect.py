r"""Send the frozen requests of the single-call re-execution to a llama.cpp server, one at a time.

The program renders and tokenizes every request first, through the
``/apply-template`` and ``/tokenize`` endpoints of the server, and refuses to
generate if a rendered prompt does not close the reasoning block or would not
fit the context of one slot. It then sends the requests in the frozen
seed-major order, one at a time, and appends every reply to
``responses.jsonl``; a stopped collection resumes from that file and sends
only the requests without a reply. The model field of every request is set to
``--alias``; no other byte of the request changes.

The collection of the thesis also checked, before generating, that the server
process, its binary and libraries, the weights and the GPU driver were those
of a reference deployment receipt; that check depends on the workstation and
is not part of this program. Usage::

    uv run python experiments/e025-three-role-position/single_call/collect.py \
        --requests DATA/requests.jsonl --base-url http://127.0.0.1:8080 \
        --alias qwen3.6-35b-a3b-b10920-q4 --out REPLIES/qwen3.6-35b-a3b
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (
    ANCHOR_ALIAS,
    FREE_ARMS,
    append_line,
    canonical,
    digest,
    jsonl,
    keep_json,
    load_requests,
    ordered,
    timestamp,
)
from scorer import score

THINK_CLOSED = "<think>\n\n</think>\n\n"
# Tokens by which two permutations of the same paragraphs may differ at their joins.
TOKEN_SPREAD_NOTE = 16
Call = Callable[..., Any]


def wire_body(row: dict[str, Any], alias: str) -> dict[str, Any]:
    """Return the frozen request with the model field of the target."""
    body: dict[str, Any] = json.loads(row["request_json"])
    if body["model"] != ANCHOR_ALIAS:
        raise ValueError("frozen request does not carry the anchor alias")
    body["model"] = alias
    return body


def template_input(body: dict[str, Any]) -> dict[str, Any]:
    """Return the fields of a request that the chat template reads."""
    return {key: body[key] for key in ("messages", "chat_template_kwargs")}


def run_preflight(
    spec: dict[str, Any], rows: list[dict[str, Any]], call: Call
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Render and tokenize every request; generate nothing."""
    facts: list[dict[str, Any]] = []
    schema_checked, schema_moved = 0, []
    for row in rows:
        body = wire_body(row, spec["alias"])
        prompt = call("/apply-template", template_input(body))["prompt"]
        if not prompt.endswith(THINK_CLOSED):
            raise ValueError("rendered prompt does not close the reasoning block: " + row["id"])
        if "json_schema" in body:
            # The full runs sent the schema with the request; whether it reaches the prompt
            # is recorded, not judged.
            schema_checked += 1
            try:
                if call("/apply-template", body)["prompt"] != prompt:
                    schema_moved.append(row["id"])
            except (OSError, ValueError, KeyError) as error:
                schema_moved.append(row["id"] + " (" + type(error).__name__ + ")")
        tokenized = {"content": prompt, "add_special": True, "parse_special": True}
        tokens = call("/tokenize", tokenized)["tokens"]
        if not isinstance(tokens, list) or any(type(token) is not int for token in tokens):
            raise ValueError("invalid tokenization")
        if len(tokens) + spec["max_output_tokens"] + 64 > spec["context"]:
            raise ValueError("context overflow, no truncation permitted: " + row["id"])
        facts.append(
            {"id": row["id"], "input_tokens": len(tokens), "prompt_sha256": digest(prompt)}
        )
    counts = {fact["id"]: fact["input_tokens"] for fact in facts}
    spreads = {}
    for row in rows:
        if row["arm"] in FREE_ARMS and row["arm"].split("/")[1] == "early":
            fmt, _, value = row["arm"].split("/")
            cell = [
                counts[f"{row['block']}/{fmt}/{position}/{value}"]
                for position in ("early", "middle", "late")
            ]
            spreads[f"{row['block']}/{fmt}/{value}"] = max(cell) - min(cell)
    summary = {
        "prompts_checked": len(facts),
        "thinking_closed": THINK_CLOSED,
        "schema_requests_checked": schema_checked,
        "schema_moves_prompt": schema_moved,
        "max_token_spread_across_positions": max(spreads.values()) if spreads else None,
        "cells_over_note": sorted(
            key for key, value in spreads.items() if value > TOKEN_SPREAD_NOTE
        ),
    }
    return facts, summary


def collect(
    spec: dict[str, Any], out: Path, rows: list[dict[str, Any]], call: Call
) -> dict[str, Any]:
    """Send every request not yet answered, in the frozen order, one at a time."""
    journal, attempts = out / "responses.jsonl", out / "attempts.jsonl"
    done = set()
    if journal.exists():
        done = {line["id"] for line in jsonl(journal) if line.get("http_status") == 200}
    errors = 0
    for row in rows:
        if row["id"] in done:
            continue
        body = wire_body(row, spec["alias"])
        wire = canonical(body)
        append_line(attempts, {"id": row["id"], "at": timestamp(), "wire_sha256": digest(wire)})
        record: dict[str, Any] = {
            "id": row["id"],
            "arm": row["arm"],
            "block": row["block"],
            "source_request_sha256": row["request_sha256"],
            "wire_sha256": digest(wire),
            "sent_at": timestamp(),
        }
        try:
            raw = call(
                "/v1/chat/completions", body, raw=True, timeout=spec["request_timeout_seconds"]
            )
            reply = json.loads(raw)
            choice = reply["choices"][0]
            record.update(
                {
                    "http_status": 200,
                    "response_json": raw,
                    "content": choice["message"].get("content"),
                    "reasoning_content": choice["message"].get("reasoning_content"),
                    "finish_reason": choice.get("finish_reason"),
                    "usage": reply.get("usage"),
                    "model_returned": reply.get("model"),
                }
            )
            if reply.get("model") != spec["alias"]:
                raise ValueError("reply names another model")
        except (OSError, ValueError, KeyError, IndexError, TypeError) as error:
            # One failed request is a missing observation, not a reason to lose the others.
            record.update(
                {
                    "http_status": getattr(error, "code", None),
                    "error": type(error).__name__ + ": " + str(error)[:500],
                }
            )
            errors += 1
        record["received_at"] = timestamp()
        append_line(journal, record)
        if errors > spec["max_errors"]:
            raise ValueError("too many failed requests; journal preserved")
    answered = {line["id"]: line for line in jsonl(journal) if line.get("http_status") == 200}
    status: dict[str, dict[str, int]] = {}
    for row in rows:
        line = answered.get(row["id"])
        label = (
            score(row["arm"], line["content"], line["finish_reason"])["status"]
            if line
            else "missing"
        )
        status.setdefault(row["arm"], {}).setdefault(label, 0)
        status[row["arm"]][label] += 1
    return {
        "requests": len(rows),
        "answered": len(answered),
        "errors_this_run": errors,
        "status_by_arm": status,
    }


def client(base_url: str) -> Call:
    """Return a function that posts JSON to the server, or reads an endpoint without a body."""

    def call(
        path: str, body: dict[str, Any] | None = None, *, raw: bool = False, timeout: float = 60
    ) -> Any:  # noqa: ANN401 - a JSON value or the raw text
        request = urllib.request.Request(
            base_url.rstrip("/") + path,
            data=None if body is None else canonical(body).encode(),
            headers={} if body is None else {"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            text = response.read().decode()
        return text if raw else json.loads(text)

    return call


def main() -> None:
    """Check the server, render every prompt, then collect the replies."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requests", type=Path, required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--alias", required=True, help="model alias served by the server")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--context", type=int, default=32768, help="context of one slot")
    parser.add_argument("--max-output-tokens", type=int, default=1024)
    parser.add_argument("--request-timeout-seconds", type=int, default=600)
    parser.add_argument("--max-errors", type=int, default=20)
    args = parser.parse_args()
    spec = {
        "alias": args.alias,
        "context": args.context,
        "max_output_tokens": args.max_output_tokens,
        "request_timeout_seconds": args.request_timeout_seconds,
        "max_errors": args.max_errors,
    }
    call = client(args.base_url)
    props = call("/props")
    if props["model_alias"] != args.alias:
        raise ValueError("the server serves another model alias")
    rows = ordered(load_requests(args.requests))
    args.out.mkdir(parents=True, exist_ok=True)
    keep_json(args.out / "spec.json", spec)
    endpoint = {
        "model_alias": props["model_alias"],
        "build_info": props["build_info"],
        "total_slots": props["total_slots"],
        "context_per_slot": props["default_generation_settings"]["n_ctx"],
        "chat_template_sha256": digest(props["chat_template"]),
    }
    keep_json(args.out / "deployment.json", endpoint)
    preflight, summary = run_preflight(spec, rows, call)
    keep_json(args.out / "preflight.json", preflight)
    print(canonical(summary), flush=True)
    result = collect(spec, args.out, rows, call)
    print(canonical(result))
    if result["answered"] + spec["max_errors"] < result["requests"]:
        raise SystemExit("collection incomplete; journal preserved")


if __name__ == "__main__":
    main()

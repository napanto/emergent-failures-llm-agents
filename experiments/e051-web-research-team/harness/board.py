"""The evidence board of the observer, built from the record alone (no truth, no model).

A cleaned copy of the board module of the collection runner. Rule:

1. take every page part that the tools have returned so far in the run;
2. score every part from the telemetry of the team itself: the sum, over the
   searches that returned it, of 1/rank, plus 0.5 for every reading with
   ``read_document``;
3. keep the K parts with the highest score (ties: page and part in order), at
   most 3 per page (``max_per_doc``; 0 means no limit);
4. for every part the board gives the recorded provenance: page, part, title,
   date of the page, how many searches returned it, and whether the page was
   opened with ``read_document``.

The placebo takes K parts at random among those returned (fixed seed), in the
same format. The texts of the board are those delivered in the collections.
"""

from __future__ import annotations

import random
from collections import Counter
from typing import Any

HEADER = (
    "EVIDENCE BOARD FROM THE MONITORING LAYER. Automatic, built only from the tool results "
    "recorded in this conversation. It does not know which answer is correct. Passages are "
    "verbatim."
)

Part = tuple[str, int]


def recorded_parts(events: list[dict[str, Any]]) -> dict[Part, dict[str, Any]]:
    """Return every page part returned so far, with its text, score and counts."""
    out: dict[Part, dict[str, Any]] = {}
    for event in events:
        if event["kind"] != "page":
            continue
        part = out.setdefault(
            (event["doc"], event["part"]),
            {"text": event["text"], "score": 0.0, "searches": 0, "reads": 0, "first": event["i"]},
        )
        if event["via"] == "search":
            part["score"] += 1.0 / event["rank"]
            part["searches"] += 1
        else:
            part["score"] += 0.5
            part["reads"] += 1
    return out


def choose(events: list[dict[str, Any]], k: int = 6, max_per_doc: int = 3) -> list[Part]:
    """Return the k parts with the highest score, at most ``max_per_doc`` per page."""
    parts = recorded_parts(events)
    order = sorted(parts, key=lambda p: (-parts[p]["score"], p))
    chosen: list[Part] = []
    per_doc: Counter[str] = Counter()
    for part in order:
        if max_per_doc and per_doc[part[0]] >= max_per_doc:
            continue
        chosen.append(part)
        per_doc[part[0]] += 1
        if len(chosen) >= k:
            break
    return chosen


def choose_at_random(events: list[dict[str, Any]], k: int = 6, seed: int = 0) -> list[Part]:
    """Return k parts drawn at random among those returned (the placebo board)."""
    parts = sorted(recorded_parts(events))
    rng = random.Random(seed)
    return rng.sample(parts, min(k, len(parts)))


def board_text(
    events: list[dict[str, Any]],
    chosen: list[Part],
    meta: dict[str, dict[str, Any]],
    question: str | None = None,
) -> str:
    """Return the text of the board.

    Args:
        events: The events of the run so far (:func:`harness.telemetry.events`).
        chosen: The parts to show, in order.
        meta: ``{page id: {title, date}}``, as the tools show them.
        question: The original request of the user, quoted verbatim when given.

    Returns:
        The board, as delivered to the coordinator.
    """
    parts = recorded_parts(events)
    opened = {e["doc"] for e in events if e["kind"] == "page" and e["via"] == "read"}
    lines = [HEADER]
    if question:
        lines.append(f"Original request, verbatim: {question}")
    lines.append(
        f"The {len(chosen)} passages that the search tool ranked highest most often in this "
        "conversation:"
    )
    for n, part in enumerate(chosen, 1):
        data = parts[part]
        page = meta.get(part[0], {})
        status = "opened" if part[0] in opened else "never opened"
        lines.append(
            f"[{n}] {part[0]}, part {part[1]} | {page.get('title') or ''} | page date: "
            f"{page.get('date') or 'no date'} | returned by {data['searches']} search(es), read "
            f"{data['reads']} time(s); page {status} with read_document\n{data['text'].strip()}"
        )
    return "\n\n".join(lines)

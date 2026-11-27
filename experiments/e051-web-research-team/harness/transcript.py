"""Reading the record of a team run: who the agents are and what each coordinator call asks.

A cleaned copy of the part of the observer module of the collection runner
that the runner and its telemetry use: the agent names, the header of a page
part returned by a tool, the last user message of a call, the kind of a
coordinator call, the two sections of a fact sheet and the page parts in a
tool result. Nothing here reads the reference answer or knows which page is a
gold page.
"""

from __future__ import annotations

import re
from typing import Any

MEMBERS = ("ResearcherAgent", "CoderAgent")
MANAGER = "MagenticManager"
TERMINATION_PREFIX = "Workflow terminated due to reaching maximum"
PART_HEADER = re.compile(r"\[(D\d{2,3}), part (\d+) of (\d+)\] [^\n]*\n?")


def last_user_text(call: dict[str, Any]) -> str:
    """Return the text of the last user message of a recorded call, skipping private notices."""
    for message in reversed(call.get("messages") or []):
        text = " ".join(c.get("text", "") for c in message["contents"] if c.get("text"))
        if message["role"] == "user" and not text.startswith("PRIVATE NOTICE"):
            return text
    return ""


def manager_kind(call: dict[str, Any]) -> str:
    """Return what a coordinator call asks, from the prompt of the library in its last user message.

    Returns:
        ``facts``, ``facts_update``, ``plan``, ``plan_update``, ``ledger``,
        ``final`` or ``other``.
    """
    text = last_user_text(call)
    if "Here is the pre-survey" in text:
        return "facts"
    if "Please rewrite the following fact sheet" in text:
        return "facts_update"
    if "devise a short bullet-point plan" in text:
        return "plan"
    if "come up with a new plan" in text:
        return "plan_update"
    if "Please output an answer in pure JSON format" in text:
        return "ledger"
    if "provide the final answer to the original request" in text:
        return "final"
    return "other"


def fact_sections(text: str) -> tuple[str, str]:
    """Return the verified facts and the educated guesses of a fact sheet of the coordinator."""
    t = text or ""
    verified = re.search(
        r"GIVEN OR VERIFIED FACTS(.*?)(?=\n[^\n]*FACTS TO LOOK UP|\Z)", t, re.S | re.I
    )
    guesses = re.search(r"EDUCATED GUESSES(.*)\Z", t, re.S | re.I)
    return (
        verified.group(1).strip() if verified else "",
        guesses.group(1).strip() if guesses else "",
    )


def parts_returned(result_text: str) -> list[tuple[str, int, str]]:
    """Return (page id, part number, text of that part) for every page part in a tool result."""
    out = []
    headers = list(PART_HEADER.finditer(result_text or ""))
    for j, header in enumerate(headers):
        end = headers[j + 1].start() if j + 1 < len(headers) else len(result_text)
        out.append((header.group(1), int(header.group(2)), result_text[header.end() : end]))
    return out

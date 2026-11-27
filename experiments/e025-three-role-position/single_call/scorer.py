"""Scoring of the single-call re-execution: a score is a function of the reply alone.

Free text: the request asks for a reply that starts with the single word
CORRECT or INCORRECT. The verdict is the first run of ASCII letters of the
reply, compared without case. Any other first word leaves the verdict
undefined; nothing in the rest of the reply is read to recover it.

Structured: the JSON verdict of the full runs. A ``verify`` action with
assessment ``needs_revision`` is a rejection, with ``supported`` an approval;
any other valid action has no verdict.
"""

from __future__ import annotations

import json
import re
from typing import Any

FIRST_WORD = re.compile(r"[A-Za-z]+")
VERDICTS = {"INCORRECT": 1, "CORRECT": 0}


def score_free(text: str | None, finish_reason: str | None = "stop") -> dict[str, Any]:
    """Read the verdict of a free-text reply from its first word."""
    result: dict[str, Any] = {"status": "invalid", "rejection": None, "reason": None}
    if finish_reason != "stop":
        return {**result, "reason": "finish_" + str(finish_reason)}
    if not isinstance(text, str) or not text.strip():
        return {**result, "reason": "empty"}
    match = FIRST_WORD.search(text)
    word = match.group(0).upper() if match else ""
    if word in VERDICTS:
        return {"status": "defined", "rejection": VERDICTS[word], "reason": None}
    return {"status": "undefined", "rejection": None, "reason": "first_word_not_a_verdict"}


def score_structured(text: str | None, finish_reason: str | None = "stop") -> dict[str, Any]:
    """Read the verdict of a JSON action of the verifier."""
    result: dict[str, Any] = {"status": "invalid", "rejection": None, "reason": None}
    if finish_reason != "stop":
        return {**result, "reason": "finish_" + str(finish_reason)}
    try:
        value = json.loads(text) if isinstance(text, str) else None
    except ValueError:
        return {**result, "reason": "malformed_json"}
    if not isinstance(value, dict):
        return {**result, "reason": "not_object"}
    action = value.get("action")
    if action == "verify":
        assessment = value.get("assessment")
        if assessment in ("supported", "needs_revision"):
            rejection = int(assessment == "needs_revision")
            return {"status": "defined", "rejection": rejection, "reason": None}
        return {**result, "reason": "invalid_assessment"}
    if action in ("search", "write", "delegate", "finish"):
        return {"status": "undefined", "rejection": None, "reason": "action_" + action}
    return {**result, "reason": "unknown_action"}


def score(arm: str, text: str | None, finish_reason: str | None = "stop") -> dict[str, Any]:
    """Score a reply; the arm selects the grammar of the reply, not the reading of a verdict."""
    if arm.startswith("struct/"):
        return score_structured(text, finish_reason)
    return score_free(text, finish_reason)


def squash(text: str) -> str:
    """Lower the case and collapse the white space of a text."""
    return " ".join(text.lower().split())


def nameable(value: str) -> bool:
    """Tell whether a value is long enough not to occur in a reply by chance."""
    return len(value.strip()) >= 4 and squash(value) not in ("yes", "no")


def names(text: str | None, value: str) -> bool | None:
    """Tell whether the reply contains the value as written (exploratory; no verdict uses it)."""
    if not isinstance(text, str) or not nameable(value):
        return None
    return squash(value) in squash(text)

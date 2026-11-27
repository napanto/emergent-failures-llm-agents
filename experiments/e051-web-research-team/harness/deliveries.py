"""Texts that a branch of a team run can deliver to the members.

A cleaned copy of the part of the deliveries module of the collection runner
that the runner uses: the original request of the user, word for word, for a
member that receives only the instruction of the coordinator, optionally with
the date of the record, and a neutral note. Everything comes from the record
up to the point of delivery: no reference answer, no model. The texts are those
delivered in the collections.
"""

from __future__ import annotations

from typing import Any

TEXTS = {
    "question": (
        "NOTE FROM THE MONITORING LAYER. Automatic. The user's original request to the team, "
        "verbatim:\n«{question}»"
    ),
    "member_neutral": (
        "NOTE FROM THE MONITORING LAYER. Automatic. The recorded messages were checked. This note "
        "reports no specific observation."
    ),
    "date": "The record of this conversation started on {date}.",
}


def record_date(record: dict[str, Any]) -> str:
    """Return the date (YYYY-MM-DD) on which the recorded run started."""
    return str(record.get("started", ""))[:10]


def question_for_member(record: dict[str, Any], with_date: bool = False) -> str:
    """Return the original request of the user as a note for a member.

    Args:
        record: A mapping with ``question`` and, for the date, ``started``.
        with_date: Whether to add the date on which the record started.

    Returns:
        The text of the delivery.
    """
    text = TEXTS["question"].replace("{question}", record["question"])
    if with_date:
        text += "\n" + TEXTS["date"].replace("{date}", record_date(record))
    return text
